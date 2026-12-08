#include "hpcmd/remd/remd_manifest.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "hpcmd/io/atomic_file.hpp"
#include "hpcmd/core/version.hpp"
#include "hpcmd/md/cv.hpp"

namespace hpcmd::remd {
namespace {

[[nodiscard]] std::string lowercase(std::string value) {
    std::transform(
        value.begin(),
        value.end(),
        value.begin(),
        [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return value;
}

[[nodiscard]] hpcmd::core::RuntimeCvKind parse_runtime_cv_kind(std::string value) {
    value = lowercase(std::move(value));
    if (value == "off") {
        return hpcmd::core::RuntimeCvKind::kOff;
    }
    if (value == "chain-com-axis") {
        return hpcmd::core::RuntimeCvKind::kChainComAxis;
    }
    if (value == "chain-distance-slab-center") {
        return hpcmd::core::RuntimeCvKind::kChainDistanceSlabCenter;
    }
    if (value == "chain-distance-cluster-com") {
        return hpcmd::core::RuntimeCvKind::kChainDistanceClusterCom;
    }
    if (value == "chain-contacts") {
        return hpcmd::core::RuntimeCvKind::kChainContacts;
    }
    if (value == "chain-rg") {
        return hpcmd::core::RuntimeCvKind::kChainRg;
    }
    throw std::runtime_error("Unsupported REMD manifest CV kind: " + value);
}

[[nodiscard]] hpcmd::core::BiasKind parse_bias_kind(std::string value) {
    value = lowercase(std::move(value));
    if (value == "off") {
        return hpcmd::core::BiasKind::kOff;
    }
    if (value == "harmonic") {
        return hpcmd::core::BiasKind::kHarmonic;
    }
    if (value == "flat-bottom") {
        return hpcmd::core::BiasKind::kFlatBottom;
    }
    if (value == "abf") {
        return hpcmd::core::BiasKind::kAbf;
    }
    throw std::runtime_error("Unsupported REMD manifest bias kind: " + value);
}

[[nodiscard]] std::string infer_trajectory_format(
    const RemdOutputFiles& files) {
    if (!files.trajectory_format.empty()) {
        return lowercase(files.trajectory_format);
    }
    if (!files.replica_trajectories.empty()) {
        const std::string extension = lowercase(files.replica_trajectories.front().extension().string());
        if (extension == ".ptraj") {
            return "ptraj";
        }
    }
    return "dcd";
}

[[nodiscard]] std::string json_escape(const std::string& value) {
    std::string escaped;
    escaped.reserve(value.size());
    for (const char ch : value) {
        switch (ch) {
            case '\\':
                escaped += "\\\\";
                break;
            case '"':
                escaped += "\\\"";
                break;
            case '\n':
                escaped += "\\n";
                break;
            case '\r':
                escaped += "\\r";
                break;
            case '\t':
                escaped += "\\t";
                break;
            default:
                escaped += ch;
                break;
        }
    }
    return escaped;
}

void write_size_array(std::ofstream& output, const std::vector<std::size_t>& values) {
    output << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) {
            output << ", ";
        }
        output << values[i];
    }
    output << ']';
}

void write_double_array(std::ofstream& output, const std::vector<double>& values) {
    output << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) {
            output << ", ";
        }
        output << std::setprecision(17) << values[i];
    }
    output << ']';
}

[[nodiscard]] std::string path_json(const std::filesystem::path& path) {
    return json_escape(path.generic_string());
}

[[nodiscard]] std::string read_text_file(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::in);
    if (!input.is_open()) {
        throw std::runtime_error("Unable to open REMD manifest: " + path.string());
    }
    return std::string(
        std::istreambuf_iterator<char>(input),
        std::istreambuf_iterator<char>());
}

[[nodiscard]] std::string json_key(const std::string& key) {
    return "\"" + key + "\"";
}

[[nodiscard]] bool has_json_key(
    const std::string& text,
    const std::string& key) {
    return text.find(json_key(key)) != std::string::npos;
}

[[nodiscard]] std::size_t skip_ws(const std::string& text, std::size_t pos) {
    while (pos < text.size() &&
           std::isspace(static_cast<unsigned char>(text[pos])) != 0) {
        ++pos;
    }
    return pos;
}

[[nodiscard]] std::size_t find_colon_after_key(
    const std::string& text,
    const std::string& key,
    std::size_t start_pos = 0) {
    const std::size_t key_pos = text.find(json_key(key), start_pos);
    if (key_pos == std::string::npos) {
        throw std::runtime_error("REMD manifest is missing key: " + key);
    }
    const std::size_t colon = text.find(':', key_pos + key.size() + 2);
    if (colon == std::string::npos) {
        throw std::runtime_error("REMD manifest key has no value: " + key);
    }
    return colon;
}

[[nodiscard]] std::string extract_balanced(
    const std::string& text,
    std::size_t open_pos,
    char open_char,
    char close_char) {
    if (open_pos >= text.size() || text[open_pos] != open_char) {
        throw std::runtime_error("REMD manifest has malformed JSON structure.");
    }

    std::size_t depth = 0;
    bool in_string = false;
    bool escaped = false;
    for (std::size_t pos = open_pos; pos < text.size(); ++pos) {
        const char ch = text[pos];
        if (in_string) {
            if (escaped) {
                escaped = false;
            } else if (ch == '\\') {
                escaped = true;
            } else if (ch == '"') {
                in_string = false;
            }
            continue;
        }

        if (ch == '"') {
            in_string = true;
            continue;
        }
        if (ch == open_char) {
            ++depth;
            continue;
        }
        if (ch == close_char) {
            --depth;
            if (depth == 0) {
                return text.substr(open_pos, pos - open_pos + 1);
            }
        }
    }

    throw std::runtime_error("REMD manifest has an unterminated JSON structure.");
}

[[nodiscard]] std::string extract_object_for_key(
    const std::string& text,
    const std::string& key) {
    const std::size_t colon = find_colon_after_key(text, key);
    const std::size_t value_pos = skip_ws(text, colon + 1);
    return extract_balanced(text, value_pos, '{', '}');
}

[[nodiscard]] std::string extract_array_for_key(
    const std::string& text,
    const std::string& key) {
    std::size_t search_pos = 0;
    while (true) {
        const std::size_t key_pos = text.find(json_key(key), search_pos);
        if (key_pos == std::string::npos) {
            throw std::runtime_error("REMD manifest is missing array key: " + key);
        }
        const std::size_t colon = text.find(':', key_pos + key.size() + 2);
        if (colon == std::string::npos) {
            throw std::runtime_error("REMD manifest key has no value: " + key);
        }
        const std::size_t value_pos = skip_ws(text, colon + 1);
        if (value_pos < text.size() && text[value_pos] == '[') {
            return extract_balanced(text, value_pos, '[', ']');
        }
        search_pos = colon + 1;
    }
}

[[nodiscard]] std::string parse_string_for_key(
    const std::string& text,
    const std::string& key) {
    const std::size_t colon = find_colon_after_key(text, key);
    std::size_t pos = skip_ws(text, colon + 1);
    if (pos >= text.size() || text[pos] != '"') {
        throw std::runtime_error("REMD manifest key is not a string: " + key);
    }
    ++pos;

    std::string value;
    bool escaped = false;
    for (; pos < text.size(); ++pos) {
        const char ch = text[pos];
        if (escaped) {
            switch (ch) {
                case 'n':
                    value += '\n';
                    break;
                case 'r':
                    value += '\r';
                    break;
                case 't':
                    value += '\t';
                    break;
                default:
                    value += ch;
                    break;
            }
            escaped = false;
            continue;
        }
        if (ch == '\\') {
            escaped = true;
            continue;
        }
        if (ch == '"') {
            return value;
        }
        value += ch;
    }

    throw std::runtime_error("REMD manifest has an unterminated string: " + key);
}

[[nodiscard]] std::string parse_number_token_for_key(
    const std::string& text,
    const std::string& key) {
    const std::size_t colon = find_colon_after_key(text, key);
    std::size_t begin = skip_ws(text, colon + 1);
    std::size_t end = begin;
    while (end < text.size()) {
        const char ch = text[end];
        if ((ch >= '0' && ch <= '9') || ch == '-' || ch == '+' ||
            ch == '.' || ch == 'e' || ch == 'E') {
            ++end;
            continue;
        }
        break;
    }
    if (begin == end) {
        throw std::runtime_error("REMD manifest key is not numeric: " + key);
    }
    return text.substr(begin, end - begin);
}

[[nodiscard]] double parse_double_for_key(
    const std::string& text,
    const std::string& key) {
    return std::stod(parse_number_token_for_key(text, key));
}

[[nodiscard]] std::uint64_t parse_u64_for_key(
    const std::string& text,
    const std::string& key) {
    return static_cast<std::uint64_t>(std::stoull(parse_number_token_for_key(text, key)));
}

[[nodiscard]] std::size_t parse_size_for_key(
    const std::string& text,
    const std::string& key) {
    const auto value = parse_u64_for_key(text, key);
    if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::runtime_error("REMD manifest integer is too large: " + key);
    }
    return static_cast<std::size_t>(value);
}

[[nodiscard]] std::vector<std::string> split_array_number_tokens(const std::string& array_text) {
    std::vector<std::string> tokens;
    std::size_t pos = 1;
    while (pos + 1 < array_text.size()) {
        pos = skip_ws(array_text, pos);
        if (pos >= array_text.size() || array_text[pos] == ']') {
            break;
        }
        const std::size_t begin = pos;
        while (pos < array_text.size()) {
            const char ch = array_text[pos];
            if ((ch >= '0' && ch <= '9') || ch == '-' || ch == '+' ||
                ch == '.' || ch == 'e' || ch == 'E') {
                ++pos;
                continue;
            }
            break;
        }
        if (begin == pos) {
            throw std::runtime_error("REMD manifest array contains a non-numeric value.");
        }
        tokens.push_back(array_text.substr(begin, pos - begin));
        pos = skip_ws(array_text, pos);
        if (pos < array_text.size() && array_text[pos] == ',') {
            ++pos;
        }
    }
    return tokens;
}

[[nodiscard]] std::vector<double> parse_double_array_for_key(
    const std::string& text,
    const std::string& key) {
    const auto tokens = split_array_number_tokens(extract_array_for_key(text, key));
    std::vector<double> values;
    values.reserve(tokens.size());
    for (const std::string& token : tokens) {
        values.push_back(std::stod(token));
    }
    return values;
}

[[nodiscard]] std::vector<std::size_t> parse_size_array_for_key(
    const std::string& text,
    const std::string& key) {
    const auto tokens = split_array_number_tokens(extract_array_for_key(text, key));
    std::vector<std::size_t> values;
    values.reserve(tokens.size());
    for (const std::string& token : tokens) {
        const auto value = static_cast<std::uint64_t>(std::stoull(token));
        if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
            throw std::runtime_error("REMD manifest array integer is too large: " + key);
        }
        values.push_back(static_cast<std::size_t>(value));
    }
    return values;
}

[[nodiscard]] std::vector<std::string> extract_objects_from_array(const std::string& array_text) {
    std::vector<std::string> objects;
    std::size_t pos = 1;
    while (pos + 1 < array_text.size()) {
        pos = skip_ws(array_text, pos);
        if (pos >= array_text.size() || array_text[pos] == ']') {
            break;
        }
        if (array_text[pos] != '{') {
            throw std::runtime_error("REMD manifest replica array contains a non-object value.");
        }
        const std::string object = extract_balanced(array_text, pos, '{', '}');
        objects.push_back(object);
        pos += object.size();
        pos = skip_ws(array_text, pos);
        if (pos < array_text.size() && array_text[pos] == ',') {
            ++pos;
        }
    }
    return objects;
}

void validate_manifest_counts(
    const RemdManifestPayload& payload,
    const hpcmd::core::Model& model) {
    if (payload.version == 1U) {
        throw std::runtime_error(
            "REMD manifest version 1 uses deprecated temperature-label swap semantics and "
            "cannot be resumed after the state-swap REMD cutover.");
    }
    if (payload.version != 4U && payload.version != 5U && payload.version != 6U) {
        throw std::runtime_error("Unsupported REMD manifest version: " + std::to_string(payload.version));
    }
    if (payload.exchange_mode != kRemdExchangeModeStateSwapVelocityRescale &&
        payload.exchange_mode != "temperature" &&
        payload.exchange_mode != "hamiltonian" &&
        payload.exchange_mode != "mixed") {
        throw std::runtime_error(
            "Unsupported REMD exchange mode in manifest: " + payload.exchange_mode);
    }
    if (payload.replicas == 0) {
        throw std::runtime_error("REMD manifest has zero replicas.");
    }
    if (payload.trajectory_format != "ptraj") {
        throw std::runtime_error("REMD manifest requires native .ptraj trajectories.");
    }
    if (payload.statistics_format != "pstat") {
        throw std::runtime_error("REMD manifest requires native .pstat statistics.");
    }
    if (payload.files.global_statistics.empty()) {
        throw std::runtime_error("REMD manifest is missing remd_global.pstat.");
    }
    if (payload.temperatures_k.size() != payload.replicas ||
        payload.beta_mol_per_kj.size() != payload.replicas ||
        payload.slot_to_walker.size() != payload.replicas ||
        payload.walker_to_slot.size() != payload.replicas ||
        payload.replica_records.size() != payload.replicas ||
        payload.files.replica_statistics.size() != payload.replicas) {
        throw std::runtime_error("REMD manifest vector sizes do not match replica count.");
    }
    if (!payload.lambda_values.empty() && payload.lambda_values.size() != payload.replicas) {
        throw std::runtime_error("REMD manifest lambda_values size does not match replica count.");
    }
    if (!payload.hamiltonian_state_ids.empty() &&
        payload.hamiltonian_state_ids.size() != payload.replicas) {
        throw std::runtime_error("REMD manifest hamiltonian_state_ids size does not match replica count.");
    }

    WalkerAssignment assignment;
    assignment.restore(payload.slot_to_walker, payload.walker_to_slot);

    std::vector<bool> seen(payload.replicas, false);
    for (const RemdManifestReplicaRecord& record : payload.replica_records) {
        if (record.replica_index >= payload.replicas || seen[record.replica_index]) {
            throw std::runtime_error("REMD manifest replica records are not a permutation.");
        }
        seen[record.replica_index] = true;
        if (record.temperature_index != record.replica_index) {
            throw std::runtime_error("REMD manifest slot record must keep replica and temperature indices aligned.");
        }
        if (record.walker_id >= payload.replicas) {
            throw std::runtime_error("REMD manifest walker id is out of range.");
        }
        if (assignment.walker_for_slot(record.replica_index) != record.walker_id ||
            assignment.slot_for_walker(record.walker_id) != record.replica_index) {
            throw std::runtime_error("REMD manifest replica record disagrees with walker assignment map.");
        }
        if (record.statistics.empty()) {
            throw std::runtime_error("REMD manifest replica record is missing slot statistics.");
        }
        const double expected_temperature = payload.temperatures_k[record.replica_index];
        if (std::abs(record.target_temperature_k - expected_temperature) >
            std::max(1.0e-9, std::abs(expected_temperature) * 1.0e-12)) {
            throw std::runtime_error("REMD manifest replica target temperature disagrees with ladder.");
        }
    }

    (void)model;
}

}  // namespace

void write_remd_manifest(
    const std::filesystem::path& path,
    const hpcmd::core::Model& model,
    const hpcmd::core::RunConfig& run_config,
    const RemdRunResult& result,
    const RemdOutputFiles& files) {
    if (files.replica_trajectories.size() != result.replica_results.size() ||
        files.replica_restarts.size() != result.replica_results.size() ||
        files.replica_statistics.size() != result.replica_results.size()) {
        throw std::runtime_error("REMD manifest file lists must match replica count.");
    }
    if (!files.replica_frame_indices.empty() &&
        files.replica_frame_indices.size() != result.replica_results.size()) {
        throw std::runtime_error("REMD manifest frame-index file list must be empty or match replica count.");
    }

    const auto parent = path.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent);
    }

    const std::filesystem::path temp_path = hpcmd::io::make_atomic_temp_path(path);
    std::ofstream output(temp_path, std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open REMD manifest: " + temp_path.string());
    }

    const std::string trajectory_format = infer_trajectory_format(files);
    const ReplicaExchangePlan exchange_plan = make_replica_exchange_plan(run_config.remd);
    output << "{\n";
    output << "  \"format\": \"PROMETHEUS_REMD_MANIFEST\",\n";
    output << "  \"version\": 6,\n";
    output << "  \"ensemble_kind\": \""
           << (run_config.remd.ensemble == hpcmd::core::EnsembleKind::kTemperatureRemd ? "temperature-remd" :
               (run_config.remd.ensemble == hpcmd::core::EnsembleKind::kHamiltonianRemd ? "hrex" :
               (run_config.remd.ensemble == hpcmd::core::EnsembleKind::kRest2 ? "rest2" :
               (run_config.remd.ensemble == hpcmd::core::EnsembleKind::kTemperatureLambdaRemd ? "t-lambda-remd" :
               (run_config.remd.ensemble == hpcmd::core::EnsembleKind::kAlchemicalHrex ? "alchemical-hrex" :
               (run_config.remd.ensemble == hpcmd::core::EnsembleKind::kExpandedAlchemy ? "expanded-alchemy" :
               (run_config.remd.ensemble == hpcmd::core::EnsembleKind::kTemperatureLambdaAlchemy ? "t-lambda-alchemy" : "single")))))))
           << "\",\n";
    output << "  \"exchange_mode\": \""
           << (run_config.remd.exchange_mode == hpcmd::core::ExchangeMode::kTemperature ? "temperature" :
               (run_config.remd.exchange_mode == hpcmd::core::ExchangeMode::kHamiltonian ? "hamiltonian" : "mixed"))
           << "\",\n";
    output << "  \"exchange_formula\": \"state_swap_cross_reduced_potential_v3_adi\",\n";
    output << "  \"legacy_exchange_semantics\": \"" << kRemdExchangeModeStateSwapVelocityRescale << "\",\n";
    output << "  \"project\": \"" << hpcmd::core::kProjectName << "\",\n";
    output << "  \"project_version\": \"" << hpcmd::core::kProjectVersion << "\",\n";
    output << "  \"build\": \"" << hpcmd::core::kProjectBuildNumber << "\",\n";
    output << "  \"model\": {\n";
    output << "    \"name\": \"" << json_escape(model.name) << "\",\n";
    output << "    \"forcefield_id\": \"" << json_escape(model.forcefield.id) << "\",\n";
    output << "    \"forcefield_hash\": \"" << json_escape(model.forcefield.hash) << "\",\n";
    output << "    \"forcefield_model\": \"" << json_escape(model.forcefield.model) << "\",\n";
    output << "    \"forcefield_parameter_set\": \"" << json_escape(model.forcefield.parameter_set) << "\",\n";
    output << "    \"forcefield_representation\": \"" << json_escape(model.forcefield.representation) << "\",\n";
    output << "    \"forcefield_residue_table_hash\": \"" << json_escape(model.forcefield.residue_table_hash) << "\",\n";
    output << "    \"forcefield_parameter_source\": \"" << json_escape(model.forcefield.parameter_source) << "\",\n";
    output << "    \"forcefield_parameter_source_file\": \"" << json_escape(model.forcefield.parameter_source_file) << "\",\n";
    output << "    \"forcefield_parameter_source_hash\": \"" << json_escape(model.forcefield.parameter_source_hash) << "\",\n";
    output << "    \"forcefield_parameter_source_date\": \"" << json_escape(model.forcefield.parameter_source_date) << "\",\n";
    output << "    \"forcefield_charge_policy\": \"" << json_escape(model.forcefield.charge_policy) << "\",\n";
    output << "    \"forcefield_ionic_strength_mM\": " << std::setprecision(17)
           << model.forcefield.ionic_strength_mM << ",\n";
    output << "    \"forcefield_electrostatic_temperature_K\": " << std::setprecision(17)
           << model.forcefield.electrostatic_temperature_K << ",\n";
    output << "    \"forcefield_relative_permittivity\": " << std::setprecision(17)
           << model.forcefield.relative_permittivity << ",\n";
    output << "    \"forcefield_solution_pH\": " << std::setprecision(17)
           << model.forcefield.solution_pH << ",\n";
    output << "    \"forcefield_charge_termini\": \""
           << json_escape(model.forcefield.charge_termini) << "\",\n";
    output << "    \"forcefield_has_elastic_network\": "
           << (model.forcefield.has_elastic_network ? "true" : "false") << ",\n";
    output << "    \"forcefield_pair_table_hash\": \"" << json_escape(model.forcefield.pair_table_hash) << "\",\n";
    output << "    \"forcefield_exclusion_policy\": \""
           << (model.forcefield.nonbonded_exclusion_policy ==
                       hpcmd::core::NonbondedExclusionPolicy::kExclude12Only
                   ? "exclude_12_only"
                   : "exclude_12_13")
           << "\",\n";
    output << "    \"forcefield_chain_bond_k_kjmol_nm2\": " << std::setprecision(17)
           << model.forcefield.chain_bond_k_kjmol_nm2 << ",\n";
    output << "    \"forcefield_chain_bond_r0_nm\": " << std::setprecision(17)
           << model.forcefield.chain_bond_r0_nm << ",\n";
    output << "    \"forcefield_alchemical_softcore_scheme\": \""
           << (model.forcefield.alchemical_softcore.scheme ==
                   hpcmd::core::AlchemicalSoftcoreScheme::kBeutlerR6
                   ? "beutler_r6"
                   : "legacy_r2")
           << "\",\n";
    output << "    \"forcefield_alchemical_softcore_alpha\": " << std::setprecision(17)
           << model.forcefield.alchemical_softcore.alpha << ",\n";
    output << "    \"forcefield_alchemical_softcore_radial_power\": "
           << model.forcefield.alchemical_softcore.radial_power << ",\n";
    output << "    \"forcefield_alchemical_softcore_lambda_power\": "
           << model.forcefield.alchemical_softcore.lambda_power << ",\n";
    output << "    \"particles\": " << model.particle_count() << ",\n";
    output << "    \"chains\": " << model.chain_count << ",\n";
    output << "    \"bonds\": " << model.bonds.size() << "\n";
    output << "  },\n";
    output << "  \"alchemical\": {\n";
    output << "    \"enabled\": " << (run_config.alchemical.enabled ? "true" : "false") << ",\n";
    output << "    \"fe_spec_path\": \"" << json_escape(run_config.alchemical.fe_spec_path) << "\",\n";
    output << "    \"reference_mode\": \"" << json_escape(run_config.alchemical.reference_mode) << "\",\n";
    output << "    \"tagged_chain\": " << run_config.alchemical.tagged_chain << ",\n";
    output << "    \"standard_state_molar\": " << std::setprecision(17) << run_config.alchemical.standard_state_molar << ",\n";
    output << "    \"restraint_axis\": \"" << run_config.alchemical.phase_axis << "\",\n";
    output << "    \"restraint_k_kjmol_nm2\": " << std::setprecision(17) << run_config.alchemical.restraint_k_kjmol_nm2 << ",\n";
    output << "    \"dense_center_nm\": " << std::setprecision(17) << run_config.alchemical.dense_center_nm << ",\n";
    output << "    \"dilute_center_nm\": " << std::setprecision(17) << run_config.alchemical.dilute_center_nm << ",\n";
    output << "    \"active_center_nm\": " << std::setprecision(17) << run_config.alchemical.active_center_nm << ",\n";
    output << "    \"restraint_half_width_nm\": " << std::setprecision(17) << run_config.alchemical.restraint_half_width_nm << ",\n";
    output << "    \"softcore_alpha\": " << std::setprecision(17) << run_config.alchemical.softcore_alpha << ",\n";
    output << "    \"softcore_scheme\": \""
           << (model.alchemical.softcore.scheme ==
                   hpcmd::core::AlchemicalSoftcoreScheme::kBeutlerR6
                   ? "beutler_r6"
                   : "legacy_r2")
           << "\",\n";
    output << "    \"softcore_radial_power\": " << model.alchemical.softcore.radial_power << ",\n";
    output << "    \"softcore_lambda_power\": " << model.alchemical.softcore.lambda_power << "\n";
    output << "  },\n";
    output << "  \"run\": {\n";
    output << "    \"replicas\": " << result.replicas << ",\n";
    output << "    \"target_warmup_steps\": " << run_config.md.warmup_steps << ",\n";
    output << "    \"warmup_steps_completed\": " << result.warmup_steps_completed << ",\n";
    output << "    \"production_steps_completed\": " << result.production_steps_completed << ",\n";
    output << "    \"iterations_completed\": " << result.iterations_completed << ",\n";
    output << "    \"time_ps\": " << std::setprecision(17) << result.final_time_ps << ",\n";
    output << "    \"timestep_fs\": " << std::setprecision(17) << run_config.md.timestep_fs << ",\n";
    output << "    \"collision_rate_ps\": " << std::setprecision(17) << run_config.md.collision_rate_ps << ",\n";
    output << "    \"steps_per_iteration\": " << run_config.md.steps_per_iteration << ",\n";
    output << "    \"checkpoint_interval_steps\": " << run_config.md.checkpoint_interval_steps << ",\n";
    output << "    \"lambda_schedule_path\": \"" << json_escape(run_config.remd.lambda_schedule_path) << "\",\n";
    output << "    \"lambda_schedule_preset\": \"" << json_escape(exchange_plan.lambda_schedule_preset) << "\",\n";
    output << "    \"lambda_schedule_hash\": \"" << json_escape(exchange_plan.lambda_schedule_hash) << "\",\n";
    output << "    \"worker_threads\": " << run_config.runtime.worker_threads << ",\n";
    output << "    \"threads_per_replica\": " << run_config.runtime.threads_per_replica << ",\n";
    output << "    \"cv_kind\": \"" << hpcmd::md::runtime_cv_kind_name(run_config.cv.kind) << "\",\n";
    output << "    \"cv_chain\": " << run_config.cv.chain << ",\n";
    output << "    \"cv_axis\": \"" << run_config.cv.axis << "\",\n";
    output << "    \"cv_center_nm\": " << std::setprecision(17) << run_config.cv.center_nm << ",\n";
    output << "    \"cv_stride_steps\": " << run_config.cv.stride_steps << ",\n";
    output << "    \"bias_kind\": \"" << hpcmd::md::bias_kind_name(run_config.bias.kind) << "\",\n";
    output << "    \"bias_k_kjmol_nm2\": " << std::setprecision(17) << run_config.bias.k_kjmol_nm2 << ",\n";
    output << "    \"bias_center_nm\": " << std::setprecision(17) << run_config.bias.center_nm << ",\n";
    output << "    \"bias_half_width_nm\": " << std::setprecision(17) << run_config.bias.half_width_nm << ",\n";
    output << "    \"abf_min_nm\": " << std::setprecision(17) << run_config.abf.min_nm << ",\n";
    output << "    \"abf_max_nm\": " << std::setprecision(17) << run_config.abf.max_nm << ",\n";
    output << "    \"abf_bin_width_nm\": " << std::setprecision(17) << run_config.abf.bin_width_nm << ",\n";
    output << "    \"abf_min_samples\": " << run_config.abf.min_samples << ",\n";
    output << "    \"abf_force_cap_kjmol_nm\": " << std::setprecision(17)
           << run_config.abf.force_cap_kjmol_nm << ",\n";
    output << "    \"abf_state_stride_steps\": " << run_config.abf.state_stride_steps << ",\n";
    output << "    \"abf_window_id\": " << run_config.abf.window_id << ",\n";
    output << "    \"abf_window_count\": " << run_config.abf.window_count << ",\n";
    output << "    \"abf_window_label\": \"" << json_escape(run_config.abf.window_label) << "\"\n";
    output << "  },\n";
    output << "  \"files\": {\n";
    output << "    \"trajectory_format\": \"" << json_escape(trajectory_format) << "\",\n";
    output << "    \"statistics_format\": \"" << json_escape(lowercase(files.statistics_format)) << "\",\n";
    if (!files.run_log.empty()) {
        output << "    \"run_log\": \"" << path_json(files.run_log) << "\",\n";
    }
    if (!files.run_status.empty()) {
        output << "    \"run_status\": \"" << path_json(files.run_status) << "\",\n";
    }
    output << "    \"global_statistics\": \"" << path_json(files.global_statistics) << "\"\n";
    output << "  },\n";
    output << "  \"ladder\": {\n";
    output << "    \"temperatures_k\": ";
    write_double_array(output, result.ladder.temperatures_k);
    output << ",\n";
    output << "    \"beta_mol_per_kj\": ";
    write_double_array(output, result.ladder.beta_mol_per_kj);
    output << ",\n";
    output << "    \"lambda_values\": ";
    std::vector<double> lambda_values;
    std::vector<std::size_t> hamiltonian_ids;
    lambda_values.reserve(exchange_plan.slots.size());
    hamiltonian_ids.reserve(exchange_plan.slots.size());
    for (const auto& slot : exchange_plan.slots) {
        lambda_values.push_back(slot.lambda);
        hamiltonian_ids.push_back(slot.hamiltonian_state_id);
    }
    write_double_array(output, lambda_values);
    output << ",\n";
    output << "    \"hamiltonian_state_ids\": ";
    write_size_array(output, hamiltonian_ids);
    output << ",\n";
    output << "    \"resolved_lambda_states\": [\n";
    for (std::size_t i = 0; i < exchange_plan.resolved_lambda_states.size(); ++i) {
        const auto& state = exchange_plan.resolved_lambda_states[i];
        output << "      {\"id\": " << state.id
               << ", \"progress_lambda\": " << std::setprecision(17) << state.progress_lambda
               << ", \"lambda_elec\": " << state.lambda_elec
               << ", \"lambda_nb\": " << state.lambda_nb << "}"
               << (i + 1U == exchange_plan.resolved_lambda_states.size() ? "\n" : ",\n");
    }
    output << "    ]\n";
    output << "  },\n";
    output << "  \"assignment\": {\n";
    output << "    \"slot_to_walker\": ";
    write_size_array(output, result.walker_assignment.slot_to_walker());
    output << ",\n";
    output << "    \"walker_to_slot\": ";
    write_size_array(output, result.walker_assignment.walker_to_slot());
    output << "\n";
    output << "  },\n";
    output << "  \"exchange_rng\": {\n";
    output << "    \"state\": " << result.exchange_rng_state << ",\n";
    output << "    \"stream\": " << result.exchange_rng_stream << "\n";
    output << "  },\n";
    output << "  \"replicas\": [\n";
    for (std::size_t i = 0; i < result.replica_results.size(); ++i) {
        const RemdReplicaResult& replica = result.replica_results[i];
        const std::size_t slot_index = replica.replica_index;
        output << "    {\n";
        output << "      \"replica\": " << replica.replica_index << ",\n";
        output << "      \"temperature_index\": " << replica.temperature_index << ",\n";
        output << "      \"walker_id\": " << replica.walker_id << ",\n";
        output << "      \"target_temperature_k\": " << std::setprecision(17) << replica.target_temperature_k << ",\n";
        output << "      \"trajectory\": \"" << path_json(files.replica_trajectories.at(slot_index)) << "\",\n";
        if (!files.replica_frame_indices.empty()) {
            output << "      \"frame_index\": \"" << path_json(files.replica_frame_indices.at(slot_index)) << "\",\n";
        }
        output << "      \"restart\": \"" << path_json(files.replica_restarts.at(slot_index)) << "\",\n";
        output << "      \"statistics\": \"" << path_json(files.replica_statistics.at(slot_index)) << "\",\n";
        output << "      \"rng_state\": " << replica.final_rng_state << ",\n";
        output << "      \"rng_stream\": " << replica.final_rng_stream << ",\n";
        output << "      \"final_potential_kjmol\": " << std::setprecision(17) << replica.final.potential_energy_kjmol << ",\n";
        output << "      \"final_temperature_k\": " << std::setprecision(17) << replica.final.temperature_k << "\n";
        output << "    }" << (i + 1 == result.replica_results.size() ? "\n" : ",\n");
    }
    output << "  ]\n";
    output << "}\n";

    hpcmd::io::finish_atomic_output(output, temp_path);
    hpcmd::io::replace_file_atomically(temp_path, path);
}

RemdManifestPayload read_remd_manifest(
    const std::filesystem::path& path,
    const hpcmd::core::Model& model) {
    const std::string text = read_text_file(path);
    if (parse_string_for_key(text, "format") != "PROMETHEUS_REMD_MANIFEST") {
        throw std::runtime_error("Input file is not a PROMETHEUS REMD manifest: " + path.string());
    }
    const std::size_t version = parse_size_for_key(text, "version");
    if (version == 1U) {
        throw std::runtime_error(
            "REMD manifest version 1 uses deprecated temperature-label swap semantics and "
            "cannot be resumed after the state-swap REMD cutover.");
    }
    if (version != 4U && version != 5U && version != 6U) {
        throw std::runtime_error("Unsupported REMD manifest version: " + std::to_string(version));
    }

    const std::string model_block = extract_object_for_key(text, "model");
    if (parse_size_for_key(model_block, "particles") != model.particle_count()) {
        throw std::runtime_error("REMD manifest particle count does not match model.");
    }
    if (parse_size_for_key(model_block, "chains") != model.chain_count) {
        throw std::runtime_error("REMD manifest chain count does not match model.");
    }
    if (parse_size_for_key(model_block, "bonds") != model.bonds.size()) {
        throw std::runtime_error("REMD manifest bond count does not match model.");
    }

    const std::string run_block = extract_object_for_key(text, "run");
    const std::string files_block = extract_object_for_key(text, "files");
    const std::string ladder_block = extract_object_for_key(text, "ladder");
    const std::string assignment_block = extract_object_for_key(text, "assignment");
    const std::string exchange_rng_block = extract_object_for_key(text, "exchange_rng");

    RemdManifestPayload payload;
    payload.base_directory = path.parent_path();
    payload.version = version;
    payload.ensemble_kind = has_json_key(text, "ensemble_kind")
        ? parse_string_for_key(text, "ensemble_kind")
        : "temperature-remd";
    payload.exchange_mode = parse_string_for_key(text, "exchange_mode");
    payload.exchange_formula = has_json_key(text, "exchange_formula")
        ? parse_string_for_key(text, "exchange_formula")
        : kRemdExchangeModeStateSwapVelocityRescale;
    payload.replicas = parse_size_for_key(run_block, "replicas");
    payload.target_warmup_steps = has_json_key(run_block, "target_warmup_steps")
        ? parse_size_for_key(run_block, "target_warmup_steps")
        : parse_size_for_key(run_block, "warmup_steps_completed");
    payload.warmup_steps_completed = parse_size_for_key(run_block, "warmup_steps_completed");
    payload.production_steps_completed = parse_size_for_key(run_block, "production_steps_completed");
    payload.iterations_completed = parse_size_for_key(run_block, "iterations_completed");
    payload.time_ps = parse_double_for_key(run_block, "time_ps");
    payload.timestep_fs = parse_double_for_key(run_block, "timestep_fs");
    payload.collision_rate_ps = parse_double_for_key(run_block, "collision_rate_ps");
    payload.steps_per_iteration = parse_size_for_key(run_block, "steps_per_iteration");
    payload.checkpoint_interval_steps = has_json_key(run_block, "checkpoint_interval_steps")
        ? parse_size_for_key(run_block, "checkpoint_interval_steps")
        : 0;
    payload.lambda_schedule_path = has_json_key(run_block, "lambda_schedule_path")
        ? parse_string_for_key(run_block, "lambda_schedule_path")
        : "";
    payload.lambda_schedule_preset = has_json_key(run_block, "lambda_schedule_preset")
        ? parse_string_for_key(run_block, "lambda_schedule_preset")
        : "legacy-simultaneous-linear";
    payload.lambda_schedule_hash = has_json_key(run_block, "lambda_schedule_hash")
        ? parse_string_for_key(run_block, "lambda_schedule_hash")
        : "";
    if (has_json_key(run_block, "cv_kind")) {
        payload.cv.kind = parse_runtime_cv_kind(parse_string_for_key(run_block, "cv_kind"));
        payload.cv.chain = has_json_key(run_block, "cv_chain")
            ? parse_size_for_key(run_block, "cv_chain")
            : 0U;
        payload.cv.chain_user_set = payload.cv.kind != hpcmd::core::RuntimeCvKind::kOff;
        if (has_json_key(run_block, "cv_axis")) {
            const std::string axis = lowercase(parse_string_for_key(run_block, "cv_axis"));
            payload.cv.axis = axis.empty() ? 'z' : axis.front();
        }
        payload.cv.center_nm = has_json_key(run_block, "cv_center_nm")
            ? parse_double_for_key(run_block, "cv_center_nm")
            : 0.0;
        payload.cv.stride_steps = has_json_key(run_block, "cv_stride_steps")
            ? parse_size_for_key(run_block, "cv_stride_steps")
            : 0U;
    }
    if (has_json_key(run_block, "bias_kind")) {
        payload.bias.kind = parse_bias_kind(parse_string_for_key(run_block, "bias_kind"));
        payload.bias.k_kjmol_nm2 = has_json_key(run_block, "bias_k_kjmol_nm2")
            ? parse_double_for_key(run_block, "bias_k_kjmol_nm2")
            : 0.0;
        payload.bias.center_nm = has_json_key(run_block, "bias_center_nm")
            ? parse_double_for_key(run_block, "bias_center_nm")
            : 0.0;
        payload.bias.half_width_nm = has_json_key(run_block, "bias_half_width_nm")
            ? parse_double_for_key(run_block, "bias_half_width_nm")
            : 0.0;
    }
    if (has_json_key(run_block, "abf_min_nm")) {
        payload.abf.min_nm = parse_double_for_key(run_block, "abf_min_nm");
        payload.abf.min_set = true;
    }
    if (has_json_key(run_block, "abf_max_nm")) {
        payload.abf.max_nm = parse_double_for_key(run_block, "abf_max_nm");
        payload.abf.max_set = true;
    }
    payload.abf.bin_width_nm = has_json_key(run_block, "abf_bin_width_nm")
        ? parse_double_for_key(run_block, "abf_bin_width_nm")
        : payload.abf.bin_width_nm;
    payload.abf.min_samples = has_json_key(run_block, "abf_min_samples")
        ? parse_size_for_key(run_block, "abf_min_samples")
        : payload.abf.min_samples;
    payload.abf.force_cap_kjmol_nm = has_json_key(run_block, "abf_force_cap_kjmol_nm")
        ? parse_double_for_key(run_block, "abf_force_cap_kjmol_nm")
        : payload.abf.force_cap_kjmol_nm;
    if (has_json_key(run_block, "abf_state_stride_steps")) {
        payload.abf.state_stride_steps = parse_size_for_key(run_block, "abf_state_stride_steps");
        payload.abf.state_stride_user_set = payload.abf.state_stride_steps > 0U;
    }
    payload.abf.window_id = has_json_key(run_block, "abf_window_id")
        ? parse_size_for_key(run_block, "abf_window_id")
        : payload.abf.window_id;
    payload.abf.window_count = has_json_key(run_block, "abf_window_count")
        ? parse_size_for_key(run_block, "abf_window_count")
        : payload.abf.window_count;
    payload.abf.window_label = has_json_key(run_block, "abf_window_label")
        ? parse_string_for_key(run_block, "abf_window_label")
        : payload.abf.window_label;
    payload.trajectory_format = has_json_key(files_block, "trajectory_format")
        ? lowercase(parse_string_for_key(files_block, "trajectory_format"))
        : "dcd";
    payload.files.trajectory_format = payload.trajectory_format;
    payload.statistics_format = has_json_key(files_block, "statistics_format")
        ? lowercase(parse_string_for_key(files_block, "statistics_format"))
        : "";
    payload.files.statistics_format = payload.statistics_format;
    payload.files.run_log = has_json_key(files_block, "run_log")
        ? std::filesystem::path(parse_string_for_key(files_block, "run_log"))
        : std::filesystem::path{};
    payload.files.run_status = has_json_key(files_block, "run_status")
        ? std::filesystem::path(parse_string_for_key(files_block, "run_status"))
        : std::filesystem::path{};
    payload.files.global_statistics = parse_string_for_key(files_block, "global_statistics");
    payload.temperatures_k = parse_double_array_for_key(ladder_block, "temperatures_k");
    payload.beta_mol_per_kj = parse_double_array_for_key(ladder_block, "beta_mol_per_kj");
    payload.lambda_values = has_json_key(ladder_block, "lambda_values")
        ? parse_double_array_for_key(ladder_block, "lambda_values")
        : std::vector<double>(payload.temperatures_k.size(), 1.0);
    payload.hamiltonian_state_ids = has_json_key(ladder_block, "hamiltonian_state_ids")
        ? parse_size_array_for_key(ladder_block, "hamiltonian_state_ids")
        : std::vector<std::size_t>(payload.temperatures_k.size(), 0U);
    if (has_json_key(ladder_block, "resolved_lambda_states")) {
        for (const auto& object :
             extract_objects_from_array(extract_array_for_key(ladder_block, "resolved_lambda_states"))) {
            payload.resolved_lambda_states.push_back(hpcmd::core::AlchemicalLambdaState{
                parse_size_for_key(object, "id"),
                parse_double_for_key(object, "progress_lambda"),
                parse_double_for_key(object, "lambda_elec"),
                parse_double_for_key(object, "lambda_nb"),
            });
        }
    }
    payload.slot_to_walker =
        parse_size_array_for_key(assignment_block, "slot_to_walker");
    payload.walker_to_slot =
        parse_size_array_for_key(assignment_block, "walker_to_slot");
    payload.exchange_rng_state = parse_u64_for_key(exchange_rng_block, "state");
    payload.exchange_rng_stream = parse_u64_for_key(exchange_rng_block, "stream");

    const auto replica_objects = extract_objects_from_array(extract_array_for_key(text, "replicas"));
    payload.replica_records.reserve(replica_objects.size());
    for (const std::string& object : replica_objects) {
        RemdManifestReplicaRecord record;
        record.replica_index = parse_size_for_key(object, "replica");
        record.temperature_index = parse_size_for_key(object, "temperature_index");
        record.walker_id = parse_size_for_key(object, "walker_id");
        record.target_temperature_k = parse_double_for_key(object, "target_temperature_k");
        record.trajectory = parse_string_for_key(object, "trajectory");
        record.frame_index = has_json_key(object, "frame_index")
            ? std::filesystem::path(parse_string_for_key(object, "frame_index"))
            : std::filesystem::path{};
        record.restart = parse_string_for_key(object, "restart");
        record.statistics = parse_string_for_key(object, "statistics");
        record.rng_state = parse_u64_for_key(object, "rng_state");
        record.rng_stream = parse_u64_for_key(object, "rng_stream");
        payload.replica_records.push_back(std::move(record));
    }
    payload.files.replica_trajectories.clear();
    payload.files.replica_frame_indices.clear();
    payload.files.replica_restarts.clear();
    payload.files.replica_trajectories.reserve(payload.replica_records.size());
    payload.files.replica_frame_indices.reserve(payload.replica_records.size());
    payload.files.replica_restarts.reserve(payload.replica_records.size());
    payload.files.replica_statistics.reserve(payload.replica_records.size());
    for (const auto& record : payload.replica_records) {
        payload.files.replica_trajectories.push_back(record.trajectory);
        if (!record.frame_index.empty()) {
            payload.files.replica_frame_indices.push_back(record.frame_index);
        }
        payload.files.replica_restarts.push_back(record.restart);
        payload.files.replica_statistics.push_back(record.statistics);
    }

    validate_manifest_counts(payload, model);
    return payload;
}

}  // namespace hpcmd::remd
