#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include "hpcmd/core/run_config.hpp"
#include "hpcmd/rng/pcg32.hpp"

namespace hpcmd::remd {

inline constexpr double kGasConstantKjMolK = 0.00831446261815324;

enum class ExchangeParity {
    kEven,
    kOdd,
};

enum class ExchangeAxis {
    kTemperature,
    kHamiltonian,
};

struct TemperatureLadder {
    std::vector<double> temperatures_k;
    std::vector<double> beta_mol_per_kj;
};

struct ExchangePair {
    std::size_t lower_temperature_index = 0;
    std::size_t upper_temperature_index = 0;
};

struct ReplicaExchangeSlot {
    std::size_t temperature_index = 0;
    std::size_t lambda_index = 0;
    double temperature_k = 0.0;
    double lambda = 1.0;
    std::size_t hamiltonian_state_id = 0;
};

struct HamiltonianState {
    std::size_t id = 0;
    double lambda = 1.0;
    double hps_scale = 1.0;
    double debye_scale = 1.0;
    double charge_scale = 1.0;
};

struct ReplicaExchangePlan {
    hpcmd::core::EnsembleKind ensemble = hpcmd::core::EnsembleKind::kTemperatureRemd;
    hpcmd::core::ExchangeMode exchange_mode = hpcmd::core::ExchangeMode::kTemperature;
    TemperatureLadder ladder{};
    std::size_t temperature_count = 0;
    std::size_t lambda_count = 1;
    std::string lambda_schedule_preset{};
    std::string lambda_schedule_path{};
    std::string lambda_schedule_hash{};
    std::vector<hpcmd::core::AlchemicalLambdaState> resolved_lambda_states{};
    std::vector<HamiltonianState> hamiltonian_states{};
    std::vector<ReplicaExchangeSlot> slots{};
};

struct ExchangeDecision {
    double exponent = 0.0;
    double probability = 0.0;
    double random_unit = 0.0;
    bool accepted = false;
};

struct ExchangeCrossEnergies {
    double lower_state_at_lower_slot_kjmol = 0.0;
    double upper_state_at_upper_slot_kjmol = 0.0;
    double upper_state_at_lower_slot_kjmol = 0.0;
    double lower_state_at_upper_slot_kjmol = 0.0;
};

struct ExchangeAttempt {
    std::size_t iteration = 0;
    std::size_t sweep = 0;
    ExchangeParity parity = ExchangeParity::kEven;
    ExchangeAxis axis = ExchangeAxis::kTemperature;
    std::size_t lower_temperature_index = 0;
    std::size_t upper_temperature_index = 0;
    std::size_t lower_replica_index = 0;
    std::size_t upper_replica_index = 0;
    std::size_t lower_slot_temperature_index = 0;
    std::size_t upper_slot_temperature_index = 0;
    std::size_t lower_walker_id_before = 0;
    std::size_t upper_walker_id_before = 0;
    std::size_t lower_walker_id_after = 0;
    std::size_t upper_walker_id_after = 0;
    std::size_t lower_lambda_index = 0;
    std::size_t upper_lambda_index = 0;
    std::size_t lower_hamiltonian_state_id = 0;
    std::size_t upper_hamiltonian_state_id = 0;
    double lower_temperature_k = 0.0;
    double upper_temperature_k = 0.0;
    double lower_lambda = 1.0;
    double upper_lambda = 1.0;
    double lower_potential_kjmol = 0.0;
    double upper_potential_kjmol = 0.0;
    double lower_velocity_scale = 1.0;
    double upper_velocity_scale = 1.0;
    ExchangeCrossEnergies cross_energies{};
    ExchangeDecision decision{};
};

[[nodiscard]] TemperatureLadder make_geometric_temperature_ladder(
    const hpcmd::core::RemdConfig& config);

[[nodiscard]] ReplicaExchangePlan make_replica_exchange_plan(
    const hpcmd::core::RemdConfig& config);

[[nodiscard]] ExchangeParity exchange_parity_for_iteration(std::size_t iteration) noexcept;
[[nodiscard]] std::string_view exchange_parity_name(ExchangeParity parity) noexcept;
[[nodiscard]] std::string_view exchange_axis_name(ExchangeAxis axis) noexcept;
[[nodiscard]] ExchangeAxis exchange_axis_for_sweep(
    const ReplicaExchangePlan& plan,
    std::size_t sweep) noexcept;

[[nodiscard]] std::vector<ExchangePair> make_exchange_pairs(
    std::size_t temperature_count,
    ExchangeParity parity);

[[nodiscard]] std::vector<ExchangePair> make_exchange_pairs_for_axis(
    const ReplicaExchangePlan& plan,
    ExchangeAxis axis,
    ExchangeParity parity);

[[nodiscard]] ExchangeDecision evaluate_temperature_exchange(
    double lower_temperature_potential_kjmol,
    double upper_temperature_potential_kjmol,
    double lower_temperature_k,
    double upper_temperature_k,
    double random_unit);

class WalkerAssignment {
public:
    WalkerAssignment() = default;
    explicit WalkerAssignment(std::size_t slot_count);

    void reset(std::size_t slot_count);

    [[nodiscard]] std::size_t slot_count() const noexcept;
    [[nodiscard]] std::size_t walker_for_slot(std::size_t slot_index) const;
    [[nodiscard]] std::size_t slot_for_walker(std::size_t walker_id) const;

    void swap_slots(
        std::size_t lower_slot_index,
        std::size_t upper_slot_index);
    void restore(
        std::vector<std::size_t> slot_to_walker,
        std::vector<std::size_t> walker_to_slot);

    [[nodiscard]] const std::vector<std::size_t>& slot_to_walker() const noexcept;
    [[nodiscard]] const std::vector<std::size_t>& walker_to_slot() const noexcept;

private:
    std::vector<std::size_t> slot_to_walker_;
    std::vector<std::size_t> walker_to_slot_;
};

[[nodiscard]] ExchangeAttempt attempt_temperature_exchange(
    std::size_t iteration,
    std::size_t sweep,
    ExchangeParity parity,
    const ExchangePair& pair,
    const TemperatureLadder& ladder,
    const std::vector<double>& potential_by_slot_kjmol,
    const WalkerAssignment& walker_assignment,
    hpcmd::rng::Pcg32& rng);

[[nodiscard]] ExchangeAttempt attempt_replica_exchange_v2(
    std::size_t iteration,
    std::size_t sweep,
    ExchangeParity parity,
    const ExchangePair& pair,
    const ReplicaExchangePlan& plan,
    const std::vector<double>& potential_by_slot_kjmol,
    const WalkerAssignment& walker_assignment,
    hpcmd::rng::Pcg32& rng);

[[nodiscard]] ExchangeAttempt attempt_replica_exchange_v3(
    std::size_t iteration,
    std::size_t sweep,
    ExchangeParity parity,
    ExchangeAxis axis,
    const ExchangePair& pair,
    const ReplicaExchangePlan& plan,
    const ExchangeCrossEnergies& energies,
    const WalkerAssignment& walker_assignment,
    hpcmd::rng::Pcg32& rng);

class ExchangeLogWriter {
public:
    explicit ExchangeLogWriter(
        const std::filesystem::path& path,
        bool append_existing = false);

    void write_attempt(const ExchangeAttempt& attempt);
    void flush();

private:
    std::ofstream output_;
};

}  // namespace hpcmd::remd
