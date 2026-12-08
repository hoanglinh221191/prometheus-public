#include "hpcmd/remd/exchange.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace hpcmd::remd {
namespace {

void require_positive_finite(double value, const char* label) {
    if (!std::isfinite(value) || value <= 0.0) {
        throw std::runtime_error(std::string(label) + " must be finite and > 0.");
    }
}

void require_finite(double value, const char* label) {
    if (!std::isfinite(value)) {
        throw std::runtime_error(std::string(label) + " must be finite.");
    }
}

[[nodiscard]] double beta_for_temperature(double temperature_k) {
    require_positive_finite(temperature_k, "temperature");
    return 1.0 / (kGasConstantKjMolK * temperature_k);
}

[[nodiscard]] double sanitize_random_unit(double random_unit) {
    if (!std::isfinite(random_unit)) {
        throw std::runtime_error("Exchange random variate must be finite.");
    }
    if (random_unit <= 0.0) {
        return 0.0;
    }
    if (random_unit >= 1.0) {
        return std::nextafter(1.0, 0.0);
    }
    return random_unit;
}

void validate_pair(const ExchangePair& pair, std::size_t temperature_count) {
    if (pair.lower_temperature_index >= temperature_count ||
        pair.upper_temperature_index >= temperature_count ||
        pair.lower_temperature_index + 1 != pair.upper_temperature_index) {
        throw std::runtime_error("Invalid REMD exchange pair.");
    }
}

void validate_slot_pair(const ExchangePair& pair, std::size_t slot_count) {
    if (pair.lower_temperature_index >= slot_count ||
        pair.upper_temperature_index >= slot_count ||
        pair.lower_temperature_index == pair.upper_temperature_index) {
        throw std::runtime_error("Invalid replica exchange slot pair.");
    }
}

[[nodiscard]] std::size_t choose_lambda_count(
    const hpcmd::core::RemdConfig& config) noexcept {
    if (config.replicas <= 1) {
        return 1;
    }
    if (config.ensemble == hpcmd::core::EnsembleKind::kHamiltonianRemd ||
        config.ensemble == hpcmd::core::EnsembleKind::kRest2 ||
        config.ensemble == hpcmd::core::EnsembleKind::kAlchemicalHrex ||
        config.ensemble == hpcmd::core::EnsembleKind::kExpandedAlchemy) {
        return config.replicas;
    }
    if (config.ensemble != hpcmd::core::EnsembleKind::kTemperatureLambdaRemd &&
        config.ensemble != hpcmd::core::EnsembleKind::kTemperatureLambdaAlchemy) {
        return 1;
    }

    const auto root = static_cast<std::size_t>(std::sqrt(static_cast<double>(config.replicas)));
    for (std::size_t candidate = std::max<std::size_t>(2, root); candidate >= 2; --candidate) {
        if (config.replicas % candidate == 0) {
            return candidate;
        }
        if (candidate == 2) {
            break;
        }
    }
    return config.replicas;
}

[[nodiscard]] bool is_alchemical_ensemble(hpcmd::core::EnsembleKind ensemble) noexcept {
    return ensemble == hpcmd::core::EnsembleKind::kAlchemicalHrex ||
           ensemble == hpcmd::core::EnsembleKind::kExpandedAlchemy ||
           ensemble == hpcmd::core::EnsembleKind::kTemperatureLambdaAlchemy;
}

[[nodiscard]] double lambda_for_index(
    hpcmd::core::EnsembleKind ensemble,
    std::size_t lambda_index,
    std::size_t lambda_count) noexcept {
    if (lambda_count <= 1) {
        return 1.0;
    }
    const double t = static_cast<double>(lambda_index) / static_cast<double>(lambda_count - 1);
    if (is_alchemical_ensemble(ensemble)) {
        return 1.0 - t;
    }
    return 1.0 - 0.5 * t;
}

[[nodiscard]] std::pair<double, double> alchemical_lambdas_for_index(
    std::string_view preset,
    std::size_t lambda_index,
    std::size_t lambda_count) {
    const double lambda = lambda_for_index(
        hpcmd::core::EnsembleKind::kAlchemicalHrex,
        lambda_index,
        lambda_count);
    if (preset == "legacy-simultaneous-linear" || preset == "alchemical-default-32") {
        return {lambda, lambda};
    }
    if (preset != "elec-then-nb") {
        throw std::runtime_error("Unknown alchemical lambda schedule preset: " + std::string(preset));
    }
    if (lambda_count <= 1U) {
        return {1.0, 1.0};
    }
    const double t = static_cast<double>(lambda_index) / static_cast<double>(lambda_count - 1U);
    return {
        std::max(0.0, 1.0 - 2.0 * t),
        std::min(1.0, 2.0 - 2.0 * t),
    };
}

[[nodiscard]] std::string trim(std::string value) {
    const auto begin = value.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) {
        return {};
    }
    const auto end = value.find_last_not_of(" \t\r\n");
    return value.substr(begin, end - begin + 1U);
}

[[nodiscard]] std::vector<std::string> split_csv_row(const std::string& row) {
    std::vector<std::string> fields;
    std::istringstream input(row);
    std::string field;
    while (std::getline(input, field, ',')) {
        fields.push_back(trim(field));
    }
    return fields;
}

[[nodiscard]] std::string hex_u64(std::uint64_t value) {
    std::ostringstream output;
    output << std::hex << std::setfill('0') << std::setw(16) << value;
    return output.str();
}

[[nodiscard]] std::string fnv1a64_hex(const std::string& text) {
    std::uint64_t hash = 14695981039346656037ULL;
    for (const unsigned char ch : text) {
        hash ^= ch;
        hash *= 1099511628211ULL;
    }
    return hex_u64(hash);
}

void validate_alchemical_lambda_states(
    const std::vector<hpcmd::core::AlchemicalLambdaState>& states,
    std::size_t expected_count) {
    if (states.size() != expected_count) {
        throw std::runtime_error(
            "Alchemical lambda schedule row count must match the lambda dimension.");
    }
    if (states.empty()) {
        throw std::runtime_error("Alchemical lambda schedule must contain at least one state.");
    }
    for (std::size_t index = 0; index < states.size(); ++index) {
        const auto& state = states[index];
        if (state.id != index) {
            throw std::runtime_error("Alchemical lambda schedule indices must be contiguous and zero-based.");
        }
        if (!std::isfinite(state.lambda_elec) || !std::isfinite(state.lambda_nb) ||
            state.lambda_elec < 0.0 || state.lambda_elec > 1.0 ||
            state.lambda_nb < 0.0 || state.lambda_nb > 1.0) {
            throw std::runtime_error("Alchemical lambda schedule values must be finite and within [0, 1].");
        }
        if (index > 0U &&
            (state.lambda_elec > states[index - 1U].lambda_elec ||
             state.lambda_nb > states[index - 1U].lambda_nb)) {
            throw std::runtime_error("Alchemical lambda schedule values must be monotonic non-increasing.");
        }
    }
    if (std::abs(states.front().lambda_elec - 1.0) > 1.0e-12 ||
        std::abs(states.front().lambda_nb - 1.0) > 1.0e-12 ||
        std::abs(states.back().lambda_elec) > 1.0e-12 ||
        std::abs(states.back().lambda_nb) > 1.0e-12) {
        throw std::runtime_error(
            "Alchemical lambda schedule must start at (1,1) and end at (0,0).");
    }
}

[[nodiscard]] std::vector<hpcmd::core::AlchemicalLambdaState> read_alchemical_lambda_schedule(
    const std::filesystem::path& path,
    std::size_t expected_count,
    std::string& normalized_hash) {
    std::ifstream input(path);
    if (!input.is_open()) {
        throw std::runtime_error("Unable to open alchemical lambda schedule: " + path.string());
    }
    std::string line;
    if (!std::getline(input, line) ||
        trim(line) != "lambda_index,lambda_elec,lambda_nb") {
        throw std::runtime_error(
            "Alchemical lambda schedule header must be lambda_index,lambda_elec,lambda_nb.");
    }
    std::vector<hpcmd::core::AlchemicalLambdaState> states;
    std::ostringstream normalized;
    normalized << "lambda_index,lambda_elec,lambda_nb\n";
    while (std::getline(input, line)) {
        if (trim(line).empty()) {
            continue;
        }
        const auto fields = split_csv_row(line);
        if (fields.size() != 3U) {
            throw std::runtime_error("Alchemical lambda schedule rows must contain exactly three CSV fields.");
        }
        std::size_t consumed = 0;
        const std::size_t id = static_cast<std::size_t>(std::stoull(fields[0], &consumed));
        if (consumed != fields[0].size()) {
            throw std::runtime_error("Alchemical lambda schedule index is invalid.");
        }
        const double lambda_elec = std::stod(fields[1], &consumed);
        if (consumed != fields[1].size()) {
            throw std::runtime_error("Alchemical lambda_elec value is invalid.");
        }
        const double lambda_nb = std::stod(fields[2], &consumed);
        if (consumed != fields[2].size()) {
            throw std::runtime_error("Alchemical lambda_nb value is invalid.");
        }
        const double progress = expected_count <= 1U
            ? 1.0
            : 1.0 - static_cast<double>(id) / static_cast<double>(expected_count - 1U);
        states.push_back(hpcmd::core::AlchemicalLambdaState{id, progress, lambda_elec, lambda_nb});
        normalized << id << ',' << std::setprecision(17) << lambda_elec << ',' << lambda_nb << '\n';
    }
    validate_alchemical_lambda_states(states, expected_count);
    normalized_hash = fnv1a64_hex(normalized.str());
    return states;
}

[[nodiscard]] std::vector<hpcmd::core::AlchemicalLambdaState> make_alchemical_lambda_schedule(
    const hpcmd::core::RemdConfig& config,
    std::size_t lambda_count,
    std::string& normalized_hash) {
    if (!config.resolved_lambda_states.empty()) {
        auto states = config.resolved_lambda_states;
        validate_alchemical_lambda_states(states, lambda_count);
        normalized_hash = config.lambda_schedule_hash;
        return states;
    }
    if (!config.lambda_schedule_path.empty()) {
        return read_alchemical_lambda_schedule(config.lambda_schedule_path, lambda_count, normalized_hash);
    }
    std::vector<hpcmd::core::AlchemicalLambdaState> states;
    states.reserve(lambda_count);
    std::ostringstream normalized;
    normalized << "lambda_index,lambda_elec,lambda_nb\n";
    for (std::size_t index = 0; index < lambda_count; ++index) {
        const double progress = lambda_for_index(
            hpcmd::core::EnsembleKind::kAlchemicalHrex,
            index,
            lambda_count);
        const auto [lambda_elec, lambda_nb] =
            alchemical_lambdas_for_index(config.lambda_schedule_preset, index, lambda_count);
        states.push_back(hpcmd::core::AlchemicalLambdaState{index, progress, lambda_elec, lambda_nb});
        normalized << index << ',' << std::setprecision(17) << lambda_elec << ',' << lambda_nb << '\n';
    }
    if (lambda_count > 1U) {
        validate_alchemical_lambda_states(states, lambda_count);
    }
    normalized_hash = fnv1a64_hex(normalized.str());
    return states;
}

[[nodiscard]] double temperature_for_index(
    const hpcmd::core::RemdConfig& config,
    std::size_t temperature_index,
    std::size_t temperature_count) {
    require_positive_finite(config.t_min_k, "t_min_k");
    require_positive_finite(config.t_max_k, "t_max_k");
    if (config.t_max_k < config.t_min_k) {
        throw std::runtime_error("REMD ladder requires t_max_k >= t_min_k.");
    }
    if (temperature_count <= 1) {
        return config.t_min_k;
    }
    const double ratio =
        std::pow(config.t_max_k / config.t_min_k, 1.0 / static_cast<double>(temperature_count - 1));
    return temperature_index + 1 == temperature_count
        ? config.t_max_k
        : config.t_min_k * std::pow(ratio, static_cast<double>(temperature_index));
}

[[nodiscard]] std::size_t slot_index_for(
    const ReplicaExchangePlan& plan,
    std::size_t temperature_index,
    std::size_t lambda_index) noexcept {
    return temperature_index * plan.lambda_count + lambda_index;
}

}  // namespace

TemperatureLadder make_geometric_temperature_ladder(
    const hpcmd::core::RemdConfig& config) {
    if (config.replicas == 0) {
        throw std::runtime_error("REMD ladder requires at least one replica.");
    }
    require_positive_finite(config.t_min_k, "t_min_k");
    require_positive_finite(config.t_max_k, "t_max_k");
    if (config.t_max_k < config.t_min_k) {
        throw std::runtime_error("REMD ladder requires t_max_k >= t_min_k.");
    }

    TemperatureLadder ladder;
    ladder.temperatures_k.resize(config.replicas);
    ladder.beta_mol_per_kj.resize(config.replicas);

    if (config.replicas == 1) {
        ladder.temperatures_k[0] = config.t_min_k;
        ladder.beta_mol_per_kj[0] = beta_for_temperature(config.t_min_k);
        return ladder;
    }

    const double ratio =
        std::pow(config.t_max_k / config.t_min_k, 1.0 / static_cast<double>(config.replicas - 1));
    double temperature = config.t_min_k;
    for (std::size_t i = 0; i < config.replicas; ++i) {
        ladder.temperatures_k[i] = (i + 1 == config.replicas) ? config.t_max_k : temperature;
        ladder.beta_mol_per_kj[i] = beta_for_temperature(ladder.temperatures_k[i]);
        temperature *= ratio;
    }
    return ladder;
}

ReplicaExchangePlan make_replica_exchange_plan(
    const hpcmd::core::RemdConfig& config) {
    ReplicaExchangePlan plan;
    plan.ensemble = config.ensemble;
    plan.exchange_mode = config.exchange_mode;
    if (config.replicas == 0) {
        throw std::runtime_error("Replica exchange plan requires at least one replica.");
    }

    plan.lambda_count = choose_lambda_count(config);
    plan.temperature_count = std::max<std::size_t>(1, config.replicas / plan.lambda_count);
    if (plan.temperature_count * plan.lambda_count != config.replicas) {
        throw std::runtime_error("Replica exchange grid dimensions do not match replica count.");
    }

    plan.lambda_schedule_preset = config.lambda_schedule_preset;
    plan.lambda_schedule_path = config.lambda_schedule_path;
    if (is_alchemical_ensemble(config.ensemble)) {
        plan.resolved_lambda_states =
            make_alchemical_lambda_schedule(config, plan.lambda_count, plan.lambda_schedule_hash);
    }
    plan.hamiltonian_states.reserve(plan.lambda_count);
    for (std::size_t lambda_index = 0; lambda_index < plan.lambda_count; ++lambda_index) {
        const double lambda = lambda_for_index(config.ensemble, lambda_index, plan.lambda_count);
        const auto [lambda_elec, lambda_nb] = is_alchemical_ensemble(config.ensemble)
            ? std::pair<double, double>{
                  plan.resolved_lambda_states[lambda_index].lambda_elec,
                  plan.resolved_lambda_states[lambda_index].lambda_nb}
            : std::pair<double, double>{lambda, lambda};
        plan.hamiltonian_states.push_back(HamiltonianState{
            lambda_index,
            lambda,
            lambda_nb,
            lambda_elec,
            std::sqrt(std::max(0.0, lambda_elec))});
    }

    plan.ladder.temperatures_k.reserve(config.replicas);
    plan.ladder.beta_mol_per_kj.reserve(config.replicas);
    plan.slots.reserve(config.replicas);
    for (std::size_t temperature_index = 0; temperature_index < plan.temperature_count; ++temperature_index) {
        const double temperature = temperature_for_index(config, temperature_index, plan.temperature_count);
        for (std::size_t lambda_index = 0; lambda_index < plan.lambda_count; ++lambda_index) {
            const HamiltonianState& hamiltonian = plan.hamiltonian_states[lambda_index];
            plan.ladder.temperatures_k.push_back(temperature);
            plan.ladder.beta_mol_per_kj.push_back(beta_for_temperature(temperature));
            plan.slots.push_back(ReplicaExchangeSlot{
                temperature_index,
                lambda_index,
                temperature,
                hamiltonian.lambda,
                hamiltonian.id});
        }
    }
    return plan;
}

ExchangeParity exchange_parity_for_iteration(std::size_t iteration) noexcept {
    return (iteration % 2U) == 0U ? ExchangeParity::kEven : ExchangeParity::kOdd;
}

std::string_view exchange_parity_name(ExchangeParity parity) noexcept {
    switch (parity) {
        case ExchangeParity::kOdd:
            return "odd";
        case ExchangeParity::kEven:
        default:
            return "even";
    }
}

std::string_view exchange_axis_name(ExchangeAxis axis) noexcept {
    switch (axis) {
        case ExchangeAxis::kHamiltonian:
            return "hamiltonian";
        case ExchangeAxis::kTemperature:
        default:
            return "temperature";
    }
}

ExchangeAxis exchange_axis_for_sweep(
    const ReplicaExchangePlan& plan,
    std::size_t sweep) noexcept {
    if (plan.exchange_mode == hpcmd::core::ExchangeMode::kHamiltonian) {
        return plan.lambda_count > 1 ? ExchangeAxis::kHamiltonian : ExchangeAxis::kTemperature;
    }
    if (plan.exchange_mode == hpcmd::core::ExchangeMode::kMixed) {
        return (sweep % 2U) == 0U ? ExchangeAxis::kTemperature : ExchangeAxis::kHamiltonian;
    }
    if (plan.temperature_count <= 1 && plan.lambda_count > 1) {
        return ExchangeAxis::kHamiltonian;
    }
    return ExchangeAxis::kTemperature;
}

std::vector<ExchangePair> make_exchange_pairs(
    std::size_t temperature_count,
    ExchangeParity parity) {
    std::vector<ExchangePair> pairs;
    const std::size_t start = parity == ExchangeParity::kEven ? 0U : 1U;
    for (std::size_t lower = start; lower + 1 < temperature_count; lower += 2U) {
        pairs.push_back(ExchangePair{lower, lower + 1});
    }
    return pairs;
}

std::vector<ExchangePair> make_exchange_pairs_for_axis(
    const ReplicaExchangePlan& plan,
    ExchangeAxis axis,
    ExchangeParity parity) {
    std::vector<ExchangePair> pairs;
    if (plan.slots.empty() || plan.temperature_count == 0 || plan.lambda_count == 0) {
        return pairs;
    }

    const std::size_t start = parity == ExchangeParity::kEven ? 0U : 1U;
    if (axis == ExchangeAxis::kTemperature) {
        for (std::size_t lambda_index = 0; lambda_index < plan.lambda_count; ++lambda_index) {
            for (std::size_t temperature_index = start;
                 temperature_index + 1 < plan.temperature_count;
                 temperature_index += 2U) {
                pairs.push_back(ExchangePair{
                    slot_index_for(plan, temperature_index, lambda_index),
                    slot_index_for(plan, temperature_index + 1, lambda_index)});
            }
        }
        return pairs;
    }

    for (std::size_t temperature_index = 0; temperature_index < plan.temperature_count; ++temperature_index) {
        for (std::size_t lambda_index = start; lambda_index + 1 < plan.lambda_count; lambda_index += 2U) {
            pairs.push_back(ExchangePair{
                slot_index_for(plan, temperature_index, lambda_index),
                slot_index_for(plan, temperature_index, lambda_index + 1)});
        }
    }
    return pairs;
}

ExchangeDecision evaluate_temperature_exchange(
    double lower_temperature_potential_kjmol,
    double upper_temperature_potential_kjmol,
    double lower_temperature_k,
    double upper_temperature_k,
    double random_unit) {
    require_finite(lower_temperature_potential_kjmol, "lower temperature potential");
    require_finite(upper_temperature_potential_kjmol, "upper temperature potential");
    require_positive_finite(lower_temperature_k, "lower temperature");
    require_positive_finite(upper_temperature_k, "upper temperature");
    if (upper_temperature_k < lower_temperature_k) {
        throw std::runtime_error("REMD exchange requires upper_temperature_k >= lower_temperature_k.");
    }

    const double beta_lower = beta_for_temperature(lower_temperature_k);
    const double beta_upper = beta_for_temperature(upper_temperature_k);
    const double exponent =
        (beta_lower - beta_upper) *
        (lower_temperature_potential_kjmol - upper_temperature_potential_kjmol);

    ExchangeDecision decision;
    decision.exponent = exponent;
    decision.random_unit = sanitize_random_unit(random_unit);
    decision.probability = exponent >= 0.0 ? 1.0 : std::exp(exponent);
    decision.accepted = decision.random_unit < decision.probability;
    return decision;
}

WalkerAssignment::WalkerAssignment(std::size_t slot_count) {
    reset(slot_count);
}

void WalkerAssignment::reset(std::size_t slot_count) {
    slot_to_walker_.resize(slot_count);
    walker_to_slot_.resize(slot_count);
    std::iota(slot_to_walker_.begin(), slot_to_walker_.end(), std::size_t{0});
    std::iota(walker_to_slot_.begin(), walker_to_slot_.end(), std::size_t{0});
}

std::size_t WalkerAssignment::slot_count() const noexcept {
    return slot_to_walker_.size();
}

std::size_t WalkerAssignment::walker_for_slot(std::size_t slot_index) const {
    if (slot_index >= slot_to_walker_.size()) {
        throw std::runtime_error("Walker slot index is out of range.");
    }
    return slot_to_walker_[slot_index];
}

std::size_t WalkerAssignment::slot_for_walker(std::size_t walker_id) const {
    if (walker_id >= walker_to_slot_.size()) {
        throw std::runtime_error("Walker id is out of range.");
    }
    return walker_to_slot_[walker_id];
}

void WalkerAssignment::swap_slots(
    std::size_t lower_slot_index,
    std::size_t upper_slot_index) {
    if (lower_slot_index >= slot_to_walker_.size() ||
        upper_slot_index >= slot_to_walker_.size()) {
        throw std::runtime_error("Walker slot index is out of range.");
    }

    const std::size_t lower_walker = slot_to_walker_[lower_slot_index];
    const std::size_t upper_walker = slot_to_walker_[upper_slot_index];
    std::swap(slot_to_walker_[lower_slot_index], slot_to_walker_[upper_slot_index]);
    walker_to_slot_[lower_walker] = upper_slot_index;
    walker_to_slot_[upper_walker] = lower_slot_index;
}

void WalkerAssignment::restore(
    std::vector<std::size_t> slot_to_walker,
    std::vector<std::size_t> walker_to_slot) {
    const std::size_t slot_count = slot_to_walker.size();
    if (slot_count == 0 || walker_to_slot.size() != slot_count) {
        throw std::runtime_error("REMD walker assignment maps must have the same non-zero size.");
    }

    std::vector<bool> seen_slot(slot_count, false);
    std::vector<bool> seen_walker(slot_count, false);
    for (std::size_t slot_index = 0; slot_index < slot_count; ++slot_index) {
        const std::size_t walker_id = slot_to_walker[slot_index];
        if (walker_id >= slot_count || seen_walker[walker_id]) {
            throw std::runtime_error("REMD slot-to-walker map is not a permutation.");
        }
        seen_walker[walker_id] = true;
        if (walker_to_slot[walker_id] != slot_index) {
            throw std::runtime_error("REMD walker assignment maps are not inverse permutations.");
        }
    }

    for (std::size_t walker_id = 0; walker_id < slot_count; ++walker_id) {
        const std::size_t slot_index = walker_to_slot[walker_id];
        if (slot_index >= slot_count || seen_slot[slot_index]) {
            throw std::runtime_error("REMD walker-to-slot map is not a permutation.");
        }
        seen_slot[slot_index] = true;
    }

    slot_to_walker_ = std::move(slot_to_walker);
    walker_to_slot_ = std::move(walker_to_slot);
}

const std::vector<std::size_t>& WalkerAssignment::slot_to_walker() const noexcept {
    return slot_to_walker_;
}

const std::vector<std::size_t>& WalkerAssignment::walker_to_slot() const noexcept {
    return walker_to_slot_;
}

ExchangeAttempt attempt_temperature_exchange(
    std::size_t iteration,
    std::size_t sweep,
    ExchangeParity parity,
    const ExchangePair& pair,
    const TemperatureLadder& ladder,
    const std::vector<double>& potential_by_slot_kjmol,
    const WalkerAssignment& walker_assignment,
    hpcmd::rng::Pcg32& rng) {
    const std::size_t temperature_count = ladder.temperatures_k.size();
    if (temperature_count != ladder.beta_mol_per_kj.size()) {
        throw std::runtime_error("Temperature ladder is internally inconsistent.");
    }
    if (walker_assignment.slot_count() != temperature_count ||
        potential_by_slot_kjmol.size() != temperature_count) {
        throw std::runtime_error("REMD exchange input sizes must match slot count.");
    }
    validate_pair(pair, temperature_count);

    ExchangeAttempt attempt;
    attempt.iteration = iteration;
    attempt.sweep = sweep;
    attempt.parity = parity;
    attempt.axis = ExchangeAxis::kTemperature;
    attempt.lower_temperature_index = pair.lower_temperature_index;
    attempt.upper_temperature_index = pair.upper_temperature_index;
    attempt.lower_replica_index = pair.lower_temperature_index;
    attempt.upper_replica_index = pair.upper_temperature_index;
    attempt.lower_slot_temperature_index = pair.lower_temperature_index;
    attempt.upper_slot_temperature_index = pair.upper_temperature_index;
    attempt.lower_walker_id_before = walker_assignment.walker_for_slot(pair.lower_temperature_index);
    attempt.upper_walker_id_before = walker_assignment.walker_for_slot(pair.upper_temperature_index);
    attempt.lower_walker_id_after = attempt.lower_walker_id_before;
    attempt.upper_walker_id_after = attempt.upper_walker_id_before;
    attempt.lower_temperature_k = ladder.temperatures_k[pair.lower_temperature_index];
    attempt.upper_temperature_k = ladder.temperatures_k[pair.upper_temperature_index];
    attempt.lower_potential_kjmol = potential_by_slot_kjmol[pair.lower_temperature_index];
    attempt.upper_potential_kjmol = potential_by_slot_kjmol[pair.upper_temperature_index];
    attempt.cross_energies = ExchangeCrossEnergies{
        attempt.lower_potential_kjmol,
        attempt.upper_potential_kjmol,
        attempt.upper_potential_kjmol,
        attempt.lower_potential_kjmol};
    attempt.decision = evaluate_temperature_exchange(
        attempt.lower_potential_kjmol,
        attempt.upper_potential_kjmol,
        attempt.lower_temperature_k,
        attempt.upper_temperature_k,
        rng.next_unit_double());

    if (attempt.decision.accepted) {
        attempt.lower_walker_id_after = attempt.upper_walker_id_before;
        attempt.upper_walker_id_after = attempt.lower_walker_id_before;
        attempt.lower_velocity_scale =
            std::sqrt(attempt.lower_temperature_k / attempt.upper_temperature_k);
        attempt.upper_velocity_scale =
            std::sqrt(attempt.upper_temperature_k / attempt.lower_temperature_k);
    }

    return attempt;
}

ExchangeAttempt attempt_replica_exchange_v3(
    std::size_t iteration,
    std::size_t sweep,
    ExchangeParity parity,
    ExchangeAxis axis,
    const ExchangePair& pair,
    const ReplicaExchangePlan& plan,
    const ExchangeCrossEnergies& energies,
    const WalkerAssignment& walker_assignment,
    hpcmd::rng::Pcg32& rng) {
    const std::size_t slot_count = plan.slots.size();
    if (slot_count == 0 ||
        slot_count != plan.ladder.temperatures_k.size() ||
        walker_assignment.slot_count() != slot_count) {
        throw std::runtime_error("Replica exchange v3 input sizes must match slot count.");
    }
    validate_slot_pair(pair, slot_count);
    require_finite(energies.lower_state_at_lower_slot_kjmol, "lower state at lower slot energy");
    require_finite(energies.upper_state_at_upper_slot_kjmol, "upper state at upper slot energy");
    require_finite(energies.upper_state_at_lower_slot_kjmol, "upper state at lower slot energy");
    require_finite(energies.lower_state_at_upper_slot_kjmol, "lower state at upper slot energy");

    const auto& lower_slot = plan.slots[pair.lower_temperature_index];
    const auto& upper_slot = plan.slots[pair.upper_temperature_index];
    const double beta_lower = beta_for_temperature(lower_slot.temperature_k);
    const double beta_upper = beta_for_temperature(upper_slot.temperature_k);
    const double old_reduced =
        beta_lower * energies.lower_state_at_lower_slot_kjmol +
        beta_upper * energies.upper_state_at_upper_slot_kjmol;
    const double swapped_reduced =
        beta_lower * energies.upper_state_at_lower_slot_kjmol +
        beta_upper * energies.lower_state_at_upper_slot_kjmol;
    const double exponent = old_reduced - swapped_reduced;

    ExchangeAttempt attempt;
    attempt.iteration = iteration;
    attempt.sweep = sweep;
    attempt.parity = parity;
    attempt.axis = axis;
    attempt.lower_temperature_index = pair.lower_temperature_index;
    attempt.upper_temperature_index = pair.upper_temperature_index;
    attempt.lower_replica_index = pair.lower_temperature_index;
    attempt.upper_replica_index = pair.upper_temperature_index;
    attempt.lower_slot_temperature_index = lower_slot.temperature_index;
    attempt.upper_slot_temperature_index = upper_slot.temperature_index;
    attempt.lower_walker_id_before = walker_assignment.walker_for_slot(pair.lower_temperature_index);
    attempt.upper_walker_id_before = walker_assignment.walker_for_slot(pair.upper_temperature_index);
    attempt.lower_walker_id_after = attempt.lower_walker_id_before;
    attempt.upper_walker_id_after = attempt.upper_walker_id_before;
    attempt.lower_lambda_index = lower_slot.lambda_index;
    attempt.upper_lambda_index = upper_slot.lambda_index;
    attempt.lower_hamiltonian_state_id = lower_slot.hamiltonian_state_id;
    attempt.upper_hamiltonian_state_id = upper_slot.hamiltonian_state_id;
    attempt.lower_temperature_k = lower_slot.temperature_k;
    attempt.upper_temperature_k = upper_slot.temperature_k;
    attempt.lower_lambda = lower_slot.lambda;
    attempt.upper_lambda = upper_slot.lambda;
    attempt.lower_potential_kjmol = energies.lower_state_at_lower_slot_kjmol;
    attempt.upper_potential_kjmol = energies.upper_state_at_upper_slot_kjmol;
    attempt.cross_energies = energies;
    attempt.decision.exponent = exponent;
    attempt.decision.random_unit = sanitize_random_unit(rng.next_unit_double());
    attempt.decision.probability = exponent >= 0.0 ? 1.0 : std::exp(exponent);
    attempt.decision.accepted = attempt.decision.random_unit < attempt.decision.probability;

    if (attempt.decision.accepted) {
        attempt.lower_walker_id_after = attempt.upper_walker_id_before;
        attempt.upper_walker_id_after = attempt.lower_walker_id_before;
        attempt.lower_velocity_scale =
            std::sqrt(lower_slot.temperature_k / upper_slot.temperature_k);
        attempt.upper_velocity_scale =
            std::sqrt(upper_slot.temperature_k / lower_slot.temperature_k);
    }
    return attempt;
}

ExchangeAttempt attempt_replica_exchange_v2(
    std::size_t iteration,
    std::size_t sweep,
    ExchangeParity parity,
    const ExchangePair& pair,
    const ReplicaExchangePlan& plan,
    const std::vector<double>& potential_by_slot_kjmol,
    const WalkerAssignment& walker_assignment,
    hpcmd::rng::Pcg32& rng) {
    const std::size_t slot_count = plan.slots.size();
    if (slot_count != plan.ladder.temperatures_k.size() ||
        slot_count != potential_by_slot_kjmol.size() ||
        walker_assignment.slot_count() != slot_count) {
        throw std::runtime_error("Replica exchange v2 input sizes must match slot count.");
    }
    validate_pair(pair, slot_count);

    const auto& lower_slot = plan.slots[pair.lower_temperature_index];
    const auto& upper_slot = plan.slots[pair.upper_temperature_index];
    const double lower_potential = potential_by_slot_kjmol[pair.lower_temperature_index];
    const double upper_potential = potential_by_slot_kjmol[pair.upper_temperature_index];
    require_finite(lower_potential, "lower slot potential");
    require_finite(upper_potential, "upper slot potential");

    const double beta_lower = beta_for_temperature(lower_slot.temperature_k);
    const double beta_upper = beta_for_temperature(upper_slot.temperature_k);
    const double u_ll = beta_lower * lower_slot.lambda * lower_potential;
    const double u_uu = beta_upper * upper_slot.lambda * upper_potential;
    const double u_lu = beta_lower * lower_slot.lambda * upper_potential;
    const double u_ul = beta_upper * upper_slot.lambda * lower_potential;
    const double exponent = (u_ll + u_uu) - (u_lu + u_ul);

    ExchangeAttempt attempt;
    attempt.iteration = iteration;
    attempt.sweep = sweep;
    attempt.parity = parity;
    attempt.axis = ExchangeAxis::kHamiltonian;
    attempt.lower_temperature_index = pair.lower_temperature_index;
    attempt.upper_temperature_index = pair.upper_temperature_index;
    attempt.lower_replica_index = pair.lower_temperature_index;
    attempt.upper_replica_index = pair.upper_temperature_index;
    attempt.lower_slot_temperature_index = lower_slot.temperature_index;
    attempt.upper_slot_temperature_index = upper_slot.temperature_index;
    attempt.lower_walker_id_before = walker_assignment.walker_for_slot(pair.lower_temperature_index);
    attempt.upper_walker_id_before = walker_assignment.walker_for_slot(pair.upper_temperature_index);
    attempt.lower_walker_id_after = attempt.lower_walker_id_before;
    attempt.upper_walker_id_after = attempt.upper_walker_id_before;
    attempt.lower_lambda_index = lower_slot.lambda_index;
    attempt.upper_lambda_index = upper_slot.lambda_index;
    attempt.lower_hamiltonian_state_id = lower_slot.hamiltonian_state_id;
    attempt.upper_hamiltonian_state_id = upper_slot.hamiltonian_state_id;
    attempt.lower_temperature_k = lower_slot.temperature_k;
    attempt.upper_temperature_k = upper_slot.temperature_k;
    attempt.lower_lambda = lower_slot.lambda;
    attempt.upper_lambda = upper_slot.lambda;
    attempt.lower_potential_kjmol = lower_potential;
    attempt.upper_potential_kjmol = upper_potential;
    attempt.cross_energies = ExchangeCrossEnergies{
        lower_potential,
        upper_potential,
        upper_potential,
        lower_potential};
    attempt.decision.exponent = exponent;
    attempt.decision.random_unit = sanitize_random_unit(rng.next_unit_double());
    attempt.decision.probability = exponent >= 0.0 ? 1.0 : std::exp(exponent);
    attempt.decision.accepted = attempt.decision.random_unit < attempt.decision.probability;

    if (attempt.decision.accepted) {
        attempt.lower_walker_id_after = attempt.upper_walker_id_before;
        attempt.upper_walker_id_after = attempt.lower_walker_id_before;
        attempt.lower_velocity_scale =
            std::sqrt(lower_slot.temperature_k / upper_slot.temperature_k);
        attempt.upper_velocity_scale =
            std::sqrt(upper_slot.temperature_k / lower_slot.temperature_k);
    }
    return attempt;
}

ExchangeLogWriter::ExchangeLogWriter(
    const std::filesystem::path& path,
    bool append_existing) {
    if (!path.empty()) {
        const auto parent = path.parent_path();
        if (!parent.empty()) {
            std::filesystem::create_directories(parent);
        }
    }
    output_.open(
        path,
        append_existing ? (std::ios::out | std::ios::app) : (std::ios::out | std::ios::trunc));
    if (!output_.is_open()) {
        throw std::runtime_error("Unable to open exchange log: " + path.string());
    }
    if (!append_existing) {
        output_
            << "iteration,sweep,parity,lower_temperature_index,upper_temperature_index,"
            << "lower_replica_index,upper_replica_index,"
            << "lower_walker_id_before,upper_walker_id_before,lower_walker_id_after,upper_walker_id_after,"
            << "lower_temperature_k,upper_temperature_k,lower_potential_kjmol,upper_potential_kjmol,"
            << "lower_velocity_scale,upper_velocity_scale,metropolis_exponent,"
            << "acceptance_probability,random_unit,accepted,axis\n";
    }
}

void ExchangeLogWriter::write_attempt(const ExchangeAttempt& attempt) {
    output_
        << attempt.iteration << ','
        << attempt.sweep << ','
        << exchange_parity_name(attempt.parity) << ','
        << attempt.lower_temperature_index << ','
        << attempt.upper_temperature_index << ','
        << attempt.lower_replica_index << ','
        << attempt.upper_replica_index << ','
        << attempt.lower_walker_id_before << ','
        << attempt.upper_walker_id_before << ','
        << attempt.lower_walker_id_after << ','
        << attempt.upper_walker_id_after << ','
        << attempt.lower_temperature_k << ','
        << attempt.upper_temperature_k << ','
        << attempt.lower_potential_kjmol << ','
        << attempt.upper_potential_kjmol << ','
        << attempt.lower_velocity_scale << ','
        << attempt.upper_velocity_scale << ','
        << attempt.decision.exponent << ','
        << attempt.decision.probability << ','
        << attempt.decision.random_unit << ','
        << (attempt.decision.accepted ? 1 : 0) << ','
        << exchange_axis_name(attempt.axis) << '\n';
    if (!output_) {
        throw std::runtime_error("Failed while writing exchange log.");
    }
}

void ExchangeLogWriter::flush() {
    output_.flush();
}

}  // namespace hpcmd::remd
