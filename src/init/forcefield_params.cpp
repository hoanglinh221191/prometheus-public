#include "hpcmd/init/forcefield_params.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

#include "hpcmd/init/mpipi2021_builtin_data.hpp"

namespace hpcmd::init {
namespace {

[[nodiscard]] std::string trim(std::string text) {
    auto not_space = [](unsigned char c) { return std::isspace(c) == 0; };
    text.erase(text.begin(), std::find_if(text.begin(), text.end(), not_space));
    text.erase(std::find_if(text.rbegin(), text.rend(), not_space).base(), text.end());
    return text;
}

[[nodiscard]] std::string lowercase(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return text;
}

[[nodiscard]] bool parse_bool(std::string value) {
    value = lowercase(trim(std::move(value)));
    return value == "1" || value == "true" || value == "yes" || value == "on";
}

[[nodiscard]] std::uint64_t fnv1a64(const std::string& text) noexcept {
    std::uint64_t hash = 14695981039346656037ULL;
    for (const unsigned char ch : text) {
        hash ^= static_cast<std::uint64_t>(ch);
        hash *= 1099511628211ULL;
    }
    return hash;
}

[[nodiscard]] std::string hex_u64(std::uint64_t value) {
    std::ostringstream stream;
    stream << std::hex << std::setw(16) << std::setfill('0') << value;
    return stream.str();
}

[[nodiscard]] bool is_builtin_calvados3_token(const std::filesystem::path& path) {
    const std::string token = lowercase(path.string());
    const std::string filename = lowercase(path.filename().string());
    return token == "calvados3" || token == "builtin:calvados3" ||
           filename == "calvados3";
}

[[nodiscard]] bool is_builtin_hps_urry_token(const std::filesystem::path& path) {
    const std::string token = lowercase(path.string());
    const std::string filename = lowercase(path.filename().string());
    return token == "hps_urry" || token == "hps-urry" ||
           token == "builtin:hps_urry" || token == "builtin:hps-urry" ||
           filename == "hps_urry" || filename == "hps-urry";
}

[[nodiscard]] bool is_builtin_hps_kr_token(const std::filesystem::path& path) {
    const std::string token = lowercase(path.string());
    const std::string filename = lowercase(path.filename().string());
    return token == "hps_kr" || token == "hps-kr" ||
           token == "builtin:hps_kr" || token == "builtin:hps-kr" ||
           filename == "hps_kr" || filename == "hps-kr";
}

[[nodiscard]] bool is_removed_hps_token(const std::filesystem::path& path) {
    std::string token = lowercase(path.string());
    if (token.starts_with("builtin:")) {
        token = token.substr(8);
    }
    return hpcmd::core::is_removed_hps_kind(token) ||
           hpcmd::core::is_removed_hps_kind(lowercase(path.filename().string()));
}

[[nodiscard]] bool is_builtin_mpipi2021_token(const std::filesystem::path& path) {
    const std::string token = lowercase(path.string());
    const std::string filename = lowercase(path.filename().string());
    return token == "mpipi" || token == "mpipi2021" ||
           token == "builtin:mpipi" || token == "builtin:mpipi2021" ||
           filename == "mpipi" || filename == "mpipi2021";
}

[[nodiscard]] char residue_code_from_value(const std::string& value) {
    const std::string token = trim(value);
    if (token.empty()) {
        throw std::runtime_error(".pff particle_type residue must not be empty.");
    }
    return static_cast<char>(std::toupper(static_cast<unsigned char>(token.front())));
}

void finish_particle_type(ParsedForcefield& parsed, ForcefieldParticleParam& current) {
    if (current.type_name.empty() && current.residue_code == '\0') {
        return;
    }
    if (current.type_name.empty()) {
        current.type_name = std::string(1, current.residue_code);
    }
    if (current.residue_code == '\0') {
        current.residue_code = residue_code_from_value(current.type_name);
    }
    const std::size_t type_index = parsed.metadata.type_names.size();
    parsed.metadata.type_names.push_back(current.type_name);
    parsed.residue_to_type[current.residue_code] = type_index;
    parsed.particle_params.push_back(current);
    current = {};
}

void finish_nonbonded_term(
    hpcmd::core::ForcefieldMetadata& metadata,
    hpcmd::core::ForcefieldTermDescriptor& current) {
    if (current.name.empty() && current.kind.empty()) {
        return;
    }
    if (current.name.empty()) {
        current.name = current.kind;
    }
    if (current.kind.empty()) {
        current.kind = current.name;
    }
    if (current.cutoff_nm <= 0.0) {
        if (current.kind == "debye_huckel") {
            current.cutoff_nm = 2.5;
        } else {
            current.cutoff_nm = 2.0;
        }
    }
    metadata.nonbonded_terms.push_back(current);
    current = {};
}

struct PendingPairOverride {
    std::string type_i{};
    std::string type_j{};
    hpcmd::core::ForcefieldPairOverride override_pair{};
};

struct PendingPairParameter {
    std::string type_i{};
    std::string type_j{};
    hpcmd::core::ForcefieldPairParameter pair{};
};

[[nodiscard]] std::uint32_t resolve_type_id(
    const hpcmd::core::ForcefieldMetadata& metadata,
    const std::string& value,
    std::size_t line_number) {
    const std::string token = trim(value);
    if (token.empty()) {
        throw std::runtime_error(".pff pair override type is empty at line " + std::to_string(line_number));
    }
    if (std::all_of(token.begin(), token.end(), [](unsigned char ch) {
            return std::isdigit(ch) != 0;
        })) {
        return static_cast<std::uint32_t>(std::stoul(token));
    }
    const auto found = std::find(metadata.type_names.begin(), metadata.type_names.end(), token);
    if (found == metadata.type_names.end()) {
        throw std::runtime_error(".pff pair override references unknown type at line " + std::to_string(line_number) + ": " + token);
    }
    return static_cast<std::uint32_t>(std::distance(metadata.type_names.begin(), found));
}

void finish_pair_override(
    hpcmd::core::ForcefieldMetadata& metadata,
    PendingPairOverride& current,
    std::size_t line_number) {
    if (current.type_i.empty() && current.type_j.empty() &&
        !current.override_pair.has_sigma &&
        !current.override_pair.has_epsilon &&
        !current.override_pair.has_lambda &&
        !current.override_pair.has_cutoff) {
        return;
    }
    current.override_pair.type_i = resolve_type_id(metadata, current.type_i, line_number);
    current.override_pair.type_j = resolve_type_id(metadata, current.type_j, line_number);
    metadata.pair_overrides.push_back(current.override_pair);
    current = {};
}

void finish_pair_parameter(
    hpcmd::core::ForcefieldMetadata& metadata,
    PendingPairParameter& current,
    std::size_t line_number) {
    if (current.type_i.empty() && current.type_j.empty() && current.pair.kind.empty()) {
        return;
    }
    current.pair.type_i = resolve_type_id(metadata, current.type_i, line_number);
    current.pair.type_j = resolve_type_id(metadata, current.type_j, line_number);
    if (current.pair.kind != "wang_frenkel") {
        throw std::runtime_error(
            ".pff pair_parameter kind must be wang_frenkel at line " +
            std::to_string(line_number) + ".");
    }
    if (current.pair.epsilon_kjmol < 0.0 || current.pair.sigma_nm <= 0.0 ||
        current.pair.nu <= 0.0 || current.pair.mu <= 0.0 ||
        current.pair.cutoff_nm <= current.pair.sigma_nm) {
        throw std::runtime_error(
            ".pff Wang-Frenkel pair parameters are invalid at line " +
            std::to_string(line_number) + ".");
    }
    metadata.pair_parameters.push_back(current.pair);
    current = {};
}

void validate_forcefield_metadata(const hpcmd::core::ForcefieldMetadata& metadata) {
    const std::string model = lowercase(metadata.model);
    const std::string parameter_set = lowercase(metadata.parameter_set);
    const std::string representation = lowercase(metadata.representation);
    if (!representation.empty() &&
        representation != "ca" && representation != "com" && representation != "sccom") {
        throw std::runtime_error(
            "Unsupported forcefield representation: " + metadata.representation +
            " (expected ca, com, or sccom).");
    }
    if (model == "calvados") {
        if (!parameter_set.empty() && parameter_set != "calvados3") {
            throw std::runtime_error(
                "Unsupported CALVADOS parameter_set: " + metadata.parameter_set +
                " (expected calvados3).");
        }
    }
    if (model == "mpipi" && !parameter_set.empty() && parameter_set != "mpipi2021") {
        throw std::runtime_error(
            "Unsupported Mpipi parameter_set: " + metadata.parameter_set +
            " (expected mpipi2021).");
    }
    std::set<std::pair<std::uint32_t, std::uint32_t>> pair_keys;
    for (const auto& pair : metadata.pair_parameters) {
        const auto key = std::minmax(pair.type_i, pair.type_j);
        if (!pair_keys.emplace(key.first, key.second).second) {
            throw std::runtime_error("Duplicate .pff pair_parameter row.");
        }
    }
    if (model == "mpipi" && metadata.pair_parameters.size() != 820U) {
        throw std::runtime_error("Mpipi2021 .pff requires exactly 820 Wang-Frenkel pair rows.");
    }
}

}  // namespace

ParsedForcefield make_hps_kr_forcefield() {
    struct ResidueRow {
        char residue;
        const char* name;
        double mass;
        double sigma;
        double lambda;
        double charge;
    };
    // Dignon et al. 2018 HPS: mass/charge from S1 Table, lambda from S1 Data,
    // sigma from S2 Data. Matches stats_module.dat of the authors' HOOMD code.
    static constexpr ResidueRow kRows[] = {
        {'A', "ALA", 71.08, 0.504, 0.72973, 0.0},
        {'C', "CYS", 103.10, 0.548, 0.594595, 0.0},
        {'D', "ASP", 115.10, 0.558, 0.378378, -1.0},
        {'E', "GLU", 129.10, 0.592, 0.459459, -1.0},
        {'F', "PHE", 147.20, 0.636, 1.0, 0.0},
        {'G', "GLY", 57.05, 0.450, 0.648649, 0.0},
        {'H', "HIS", 137.10, 0.608, 0.513514, 0.5},
        {'I', "ILE", 113.20, 0.618, 0.972973, 0.0},
        {'K', "LYS", 128.20, 0.636, 0.513514, 1.0},
        {'L', "LEU", 113.20, 0.618, 0.972973, 0.0},
        {'M', "MET", 131.20, 0.618, 0.837838, 0.0},
        {'N', "ASN", 114.10, 0.568, 0.432432, 0.0},
        {'P', "PRO", 97.12, 0.556, 1.0, 0.0},
        {'Q', "GLN", 128.10, 0.602, 0.513514, 0.0},
        {'R', "ARG", 156.20, 0.656, 0.0, 1.0},
        {'S', "SER", 87.08, 0.518, 0.594595, 0.0},
        {'T', "THR", 101.10, 0.562, 0.675676, 0.0},
        {'V', "VAL", 99.07, 0.586, 0.891892, 0.0},
        {'W', "TRP", 186.20, 0.678, 0.945946, 0.0},
        {'Y', "TYR", 163.20, 0.646, 0.864865, 0.0},
    };

    ParsedForcefield parsed;
    parsed.metadata.id = "hps_kr";
    parsed.metadata.model = "hps";
    parsed.metadata.parameter_set = "hps_kr";
    parsed.metadata.representation = "ca";
    parsed.metadata.parameter_source = "https://doi.org/10.1371/journal.pcbi.1005941";
    parsed.metadata.parameter_source_file = "S1 Table; S1 Data (lambda); S2 Data (sigma)";
    parsed.metadata.charge_policy = "fixed_residue_q";
    parsed.metadata.mixing_rule = "lorentz_berthelot";
    parsed.metadata.hps_epsilon_kjmol = 0.2 * 4.184;
    parsed.metadata.debye_screening_length_nm = 1.0;
    parsed.metadata.debye_electrostatic_coeff = 1.7367;
    parsed.metadata.electrostatic_scale = 1.0;
    // Reference HOOMD setup: 1-2 exclusions, k=8368 kJ/mol/nm^2 (0.5*k convention),
    // r0=0.38 nm, unshifted AH at 2.0 nm and Debye-Huckel at 3.5 nm.
    parsed.metadata.nonbonded_exclusion_policy =
        hpcmd::core::NonbondedExclusionPolicy::kExclude12Only;
    parsed.metadata.chain_bond_k_kjmol_nm2 = 2000.0 * 4.184;
    parsed.metadata.chain_bond_r0_nm = 0.38;
    parsed.metadata.nonbonded_terms.push_back(hpcmd::core::ForcefieldTermDescriptor{
        "hps_kr_ah", "hps_kr", "lorentz_berthelot", 2.0, 0.0, 1.0, false, false});
    parsed.metadata.nonbonded_terms.push_back(hpcmd::core::ForcefieldTermDescriptor{
        "debye", "debye_huckel", "pair_table", 3.5, 0.0, 1.0, false, false});

    std::ostringstream normalized;
    normalized << "residue,name,mass_da,sigma_nm,lambda,charge_e\n";
    for (const auto& row : kRows) {
        const std::size_t index = parsed.metadata.type_names.size();
        parsed.metadata.type_names.push_back(std::string(1, row.residue));
        parsed.residue_to_type[row.residue] = index;
        parsed.particle_params.push_back(ForcefieldParticleParam{
            row.residue,
            row.name,
            row.mass,
            row.sigma,
            row.lambda,
            row.charge,
        });
        normalized << row.residue << ',' << row.name << ','
                   << std::setprecision(17) << row.mass << ','
                   << row.sigma << ',' << row.lambda << ',' << row.charge << '\n';
    }
    parsed.metadata.residue_table_hash = hex_u64(fnv1a64(normalized.str()));
    parsed.metadata.parameter_source_hash = parsed.metadata.residue_table_hash;
    parsed.metadata.hash = "builtin-hps-kr-ah-" + parsed.metadata.residue_table_hash;
    return parsed;
}

ParsedForcefield make_hps_urry_forcefield() {
    struct ResidueRow {
        char residue;
        const char* name;
        double mass;
        double sigma;
        double raw_lambda;
        double charge;
    };
    // Regy et al. HPS-Urry optimum: lambda_ij = mu * lambda_ij^0 - delta.
    constexpr double kUrryMu = 1.0;
    constexpr double kUrryDelta = 0.08;
    static constexpr ResidueRow kRows[] = {
        {'A', "ALA", 71.08, 0.504, 0.602942, 0.0},
        {'C', "CYS", 103.10, 0.548, 0.647060, 0.0},
        {'D', "ASP", 115.10, 0.558, 0.294119, -1.0},
        {'E', "GLU", 129.10, 0.592, 0.000000, -1.0},
        {'F', "PHE", 147.20, 0.636, 0.823530, 0.0},
        {'G', "GLY", 57.05, 0.450, 0.573530, 0.0},
        {'H', "HIS", 137.10, 0.608, 0.764707, 0.0},
        {'I', "ILE", 113.20, 0.618, 0.705883, 0.0},
        {'K', "LYS", 128.20, 0.636, 0.382354, 1.0},
        {'L', "LEU", 113.20, 0.618, 0.720589, 0.0},
        {'M', "MET", 131.20, 0.618, 0.676471, 0.0},
        {'N', "ASN", 114.10, 0.568, 0.588236, 0.0},
        {'P', "PRO", 97.12, 0.556, 0.758824, 0.0},
        {'Q', "GLN", 128.10, 0.602, 0.558824, 0.0},
        {'R', "ARG", 156.20, 0.656, 0.558824, 1.0},
        {'S', "SER", 87.08, 0.518, 0.588236, 0.0},
        {'T', "THR", 101.10, 0.562, 0.588236, 0.0},
        {'V', "VAL", 99.07, 0.586, 0.664707, 0.0},
        {'W', "TRP", 186.20, 0.678, 1.000000, 0.0},
        {'Y', "TYR", 163.20, 0.646, 0.897059, 0.0},
    };

    ParsedForcefield parsed;
    parsed.metadata.id = "hps_urry";
    parsed.metadata.model = "hps";
    parsed.metadata.parameter_set = "hps_urry";
    parsed.metadata.representation = "ca";
    parsed.metadata.parameter_source = "https://doi.org/10.1002/pro.4094";
    parsed.metadata.parameter_source_file =
        "HPS_Urry_parameters.csv; mu=1.0; delta=0.08; "
        "cutoffs AH 2.0 nm, DH 3.5 nm per github.com/Roshan-M-Regy/slab_builder HOOMD script";
    parsed.metadata.charge_policy = "fixed_residue_q";
    parsed.metadata.mixing_rule = "lorentz_berthelot";
    parsed.metadata.hps_epsilon_kjmol = 0.2 * 4.184;
    parsed.metadata.debye_screening_length_nm = 1.0;
    parsed.metadata.debye_electrostatic_coeff = 1.7367;
    parsed.metadata.electrostatic_scale = 1.0;
    parsed.metadata.nonbonded_exclusion_policy =
        hpcmd::core::NonbondedExclusionPolicy::kExclude12Only;
    parsed.metadata.chain_bond_k_kjmol_nm2 = 2000.0 * 4.184;
    parsed.metadata.chain_bond_r0_nm = 0.38;
    // Cutoffs follow the authors' HOOMD 2.9.3 coexistence script
    // (github.com/Roshan-M-Regy/slab_builder, Simulation_with_HOOMD_release.py):
    // azplugins ashbaugh r_cut = 2.0 nm and yukawa r_cut = 3.5 nm for every pair.
    // HOOMD runs them unshifted; both are shifted here so the reported potential is the
    // sampled Hamiltonian (MBAR needs it). Shifting leaves the forces unchanged.
    // Kind ashbaugh_hatch would instead cut each pair at 4 * sigma_ij (HPS-SS LAMMPS).
    parsed.metadata.nonbonded_terms.push_back(hpcmd::core::ForcefieldTermDescriptor{
        "hps_urry_ah", "hps_urry", "lorentz_berthelot", 2.0, 0.0, 1.0, true, false});
    parsed.metadata.nonbonded_terms.push_back(hpcmd::core::ForcefieldTermDescriptor{
        "debye", "debye_huckel", "pair_table", 3.5, 0.0, 1.0, true, false});

    std::ostringstream normalized;
    normalized << "residue,name,mass_da,sigma_nm,raw_lambda,mu,delta,lambda,charge_e\n";
    for (const auto& row : kRows) {
        const double lambda = kUrryMu * row.raw_lambda - kUrryDelta;
        const std::size_t index = parsed.metadata.type_names.size();
        parsed.metadata.type_names.push_back(std::string(1, row.residue));
        parsed.residue_to_type[row.residue] = index;
        parsed.particle_params.push_back(ForcefieldParticleParam{
            row.residue,
            row.name,
            row.mass,
            row.sigma,
            lambda,
            row.charge,
        });
        normalized << row.residue << ',' << row.name << ','
                   << std::setprecision(17) << row.mass << ','
                   << row.sigma << ',' << row.raw_lambda << ','
                   << kUrryMu << ',' << kUrryDelta << ',' << lambda << ','
                   << row.charge << '\n';
    }
    parsed.metadata.residue_table_hash = hex_u64(fnv1a64(normalized.str()));
    parsed.metadata.parameter_source_hash = parsed.metadata.residue_table_hash;
    // "rc2": 2.0 nm AH cutoff. Builtin models before it used "ah" and a 4 * sigma_ij cutoff.
    parsed.metadata.hash = "builtin-hps-urry-rc2-" + parsed.metadata.residue_table_hash;
    return parsed;
}

ParsedForcefield make_calvados3_forcefield() {
    struct ResidueRow {
        char residue;
        const char* name;
        double mass;
        double sigma;
        double lambda;
        double charge;
    };
    static constexpr ResidueRow kRows[] = {
        {'R', "ARG", 156.19, 0.656, 0.7407902764839954, 1.0},
        {'D', "ASP", 115.09, 0.558, 0.092587557536158, -1.0},
        {'N', "ASN", 114.10, 0.568, 0.3706962163690402, 0.0},
        {'E', "GLU", 129.11, 0.592, 0.000249590539426, -1.0},
        {'K', "LYS", 128.17, 0.636, 0.1380602542039267, 1.0},
        {'H', "HIS", 137.14, 0.608, 0.4087176216525476, 0.0},
        {'Q', "GLN", 128.13, 0.602, 0.3143449791669133, 0.0},
        {'S', "SER", 87.08, 0.518, 0.4473142572693176, 0.0},
        {'C', "CYS", 103.14, 0.548, 0.5922529084601322, 0.0},
        {'G', "GLY", 57.05, 0.450, 0.7538308115197386, 0.0},
        {'T', "THR", 101.11, 0.562, 0.2672387936544146, 0.0},
        {'A', "ALA", 71.07, 0.504, 0.3377244362031627, 0.0},
        {'M', "MET", 131.20, 0.618, 0.5170874160398543, 0.0},
        {'Y', "TYR", 163.18, 0.646, 0.950628687301107, 0.0},
        {'V', "VAL", 99.13, 0.586, 0.2936174211771383, 0.0},
        {'W', "TRP", 186.22, 0.678, 1.033450123574512, 0.0},
        {'L', "LEU", 113.16, 0.618, 0.5548615312993875, 0.0},
        {'I', "ILE", 113.16, 0.618, 0.5130398874425708, 0.0},
        {'P', "PRO", 97.12, 0.556, 0.3469777523519372, 0.0},
        {'F', "PHE", 147.18, 0.636, 0.8906449355499866, 0.0},
    };

    ParsedForcefield parsed;
    parsed.metadata.id = "calvados3";
    parsed.metadata.model = "calvados";
    parsed.metadata.parameter_set = "calvados3";
    parsed.metadata.representation = "ca";
    parsed.metadata.parameter_source =
        "https://github.com/KULL-Centre/CALVADOS/blob/"
        "dc5beac158b72262f585947487c1dd8ef1602a18/"
        "examples/slab_IDR_MDP/input/residues_CALVADOS3.csv";
    parsed.metadata.parameter_source_file = "residues_CALVADOS3.csv";
    parsed.metadata.parameter_source_hash =
        "sha256:dae71e1911c3a2a89e9c6b93391ceb787ce2dc43293b5e2667468231458f3a14";
    parsed.metadata.parameter_source_date = "2026-03-06";
    parsed.metadata.charge_policy = "fixed_residue_q";
    parsed.metadata.mixing_rule = "pair_table";
    parsed.metadata.hps_epsilon_kjmol = 0.8368;
    parsed.metadata.debye_screening_length_nm = 1.0;
    parsed.metadata.debye_electrostatic_coeff = 138.935456;
    parsed.metadata.electrostatic_scale = 0.0125;
    parsed.metadata.nonbonded_exclusion_policy =
        hpcmd::core::NonbondedExclusionPolicy::kExclude12Only;
    parsed.metadata.chain_bond_k_kjmol_nm2 = 8033.0;
    parsed.metadata.chain_bond_r0_nm = 0.38;
    parsed.metadata.alchemical_softcore = {
        hpcmd::core::AlchemicalSoftcoreScheme::kBeutlerR6,
        0.5,
        6U,
        2U,
    };
    parsed.metadata.nonbonded_terms.push_back(hpcmd::core::ForcefieldTermDescriptor{
        "calvados_ah", "calvados", "pair_table", 2.0, 0.0, 1.0, true, false});
    parsed.metadata.nonbonded_terms.push_back(hpcmd::core::ForcefieldTermDescriptor{
        "debye", "debye_huckel", "pair_table", 4.0, 0.0, 1.0, true, false});

    std::ostringstream normalized;
    normalized << "residue,name,mass_da,sigma_nm,lambda,charge_e\n";
    for (const auto& row : kRows) {
        const std::size_t index = parsed.metadata.type_names.size();
        parsed.metadata.type_names.push_back(std::string(1, row.residue));
        parsed.residue_to_type[row.residue] = index;
        parsed.particle_params.push_back(ForcefieldParticleParam{
            row.residue,
            row.name,
            row.mass,
            row.sigma,
            row.lambda,
            row.charge,
        });
    }
    std::vector<const ResidueRow*> normalized_rows;
    normalized_rows.reserve(std::size(kRows));
    for (const auto& row : kRows) {
        normalized_rows.push_back(&row);
    }
    std::sort(normalized_rows.begin(), normalized_rows.end(), [](const ResidueRow* left, const ResidueRow* right) {
        return left->residue < right->residue;
    });
    for (const auto* row : normalized_rows) {
        normalized << row->residue << ',' << row->name << ','
                   << std::setprecision(17) << row->mass << ','
                   << row->sigma << ',' << row->lambda << ',' << row->charge << '\n';
    }
    parsed.metadata.residue_table_hash = hex_u64(fnv1a64(normalized.str()));
    parsed.metadata.hash = "builtin-calvados3-" + parsed.metadata.residue_table_hash;
    return parsed;
}

ParsedForcefield make_mpipi2021_forcefield() {
    ParsedForcefield parsed;
    parsed.metadata.id = "mpipi2021";
    parsed.metadata.hash = "builtin-mpipi2021-" + std::string(mpipi2021::kPairTableHash);
    parsed.metadata.model = "mpipi";
    parsed.metadata.parameter_set = "mpipi2021";
    parsed.metadata.representation = "ca";
    parsed.metadata.residue_table_hash = mpipi2021::kResidueTableHash;
    parsed.metadata.pair_table_hash = mpipi2021::kPairTableHash;
    parsed.metadata.parameter_source =
        "https://figshare.com/articles/dataset/Code_and_Data_for_Physics-driven_coarse-grained_model_for_biomolecular_phase_separation_with_near-quantitative_accuracy_/16772812";
    parsed.metadata.parameter_source_file = "set_pair_param-Mpipi.dat";
    parsed.metadata.parameter_source_hash = mpipi2021::kSourceSha256;
    parsed.metadata.parameter_source_date = "2026-06-02";
    parsed.metadata.charge_policy = "official_mpipi2021_fixed_type_charge";
    parsed.metadata.mixing_rule = "pair_table";
    parsed.metadata.debye_screening_length_nm = 0.7936507936507936;
    parsed.metadata.debye_electrostatic_coeff = 138.935456;
    parsed.metadata.electrostatic_scale = 0.0125;
    parsed.metadata.nonbonded_exclusion_policy =
        hpcmd::core::NonbondedExclusionPolicy::kExclude12Only;
    parsed.metadata.chain_bond_k_kjmol_nm2 = 8033.28;
    parsed.metadata.chain_bond_r0_nm = 0.381;
    parsed.metadata.alchemical_softcore = {
        hpcmd::core::AlchemicalSoftcoreScheme::kBeutlerR6,
        0.5,
        6U,
        2U,
    };
    parsed.metadata.nonbonded_terms.push_back(hpcmd::core::ForcefieldTermDescriptor{
        "mpipi_wf", "wang_frenkel", "pair_table", 2.5, 0.0, 1.0, false, false});
    parsed.metadata.nonbonded_terms.push_back(hpcmd::core::ForcefieldTermDescriptor{
        "debye", "debye_huckel", "pair_table", 3.5, 0.0, 1.0, false, false});

    parsed.metadata.type_names.reserve(mpipi2021::kResidues.size());
    parsed.particle_params.reserve(mpipi2021::kResidues.size());
    for (const auto& row : mpipi2021::kResidues) {
        const std::size_t type_index = parsed.metadata.type_names.size();
        const std::string type_name =
            std::string(1, row.residue) + (row.inaccessible ? ":inaccessible" : "");
        parsed.metadata.type_names.push_back(type_name);
        if (row.inaccessible) {
            parsed.residue_to_inaccessible_type[row.residue] = type_index;
        } else {
            parsed.residue_to_type[row.residue] = type_index;
        }
        parsed.particle_params.push_back(ForcefieldParticleParam{
            row.residue,
            type_name,
            row.mass_da,
            std::numeric_limits<double>::quiet_NaN(),
            0.0,
            row.charge_e,
        });
    }
    parsed.metadata.pair_parameters.reserve(mpipi2021::kPairs.size());
    for (const auto& row : mpipi2021::kPairs) {
        parsed.metadata.pair_parameters.push_back(hpcmd::core::ForcefieldPairParameter{
            row.type_i - 1U,
            row.type_j - 1U,
            "wang_frenkel",
            row.sigma_nm,
            row.epsilon_kjmol,
            row.nu,
            row.mu,
            row.cutoff_nm,
        });
    }
    return parsed;
}

ParsedForcefield read_forcefield_params(const std::filesystem::path& path) {
    if (is_removed_hps_token(path) && !std::filesystem::exists(path)) {
        throw std::runtime_error(
            "Forcefield '" + path.string() +
            "' was removed: it evaluated (1 - lambda) * LJ instead of Ashbaugh-Hatch. "
            "Use -ff hps_kr (Dignon 2018 HPS) or -ff hps_urry.");
    }
    if (is_builtin_hps_kr_token(path) && !std::filesystem::exists(path)) {
        return make_hps_kr_forcefield();
    }
    if (is_builtin_hps_urry_token(path) && !std::filesystem::exists(path)) {
        return make_hps_urry_forcefield();
    }
    if (is_builtin_calvados3_token(path) && !std::filesystem::exists(path)) {
        return make_calvados3_forcefield();
    }
    if (is_builtin_mpipi2021_token(path) && !std::filesystem::exists(path)) {
        return make_mpipi2021_forcefield();
    }
    std::ifstream input(path);
    if (!input.is_open()) {
        throw std::runtime_error("Unable to open PROMETHEUS forcefield file: " + path.string());
    }

    std::ostringstream raw_stream;
    raw_stream << input.rdbuf();
    const std::string raw_text = raw_stream.str();
    std::istringstream lines(raw_text);

    ParsedForcefield parsed;
    parsed.metadata.source_path = path.string();
    parsed.metadata.hash = hex_u64(fnv1a64(raw_text));

    enum class Section {
        kNone,
        kForcefield,
        kParticleType,
        kNonbonded,
        kPairOverride,
        kPairParameter,
    };

    Section section = Section::kNone;
    ForcefieldParticleParam current_type;
    hpcmd::core::ForcefieldTermDescriptor current_term;
    PendingPairOverride current_pair;
    PendingPairParameter current_pair_parameter;
    std::string line;
    std::size_t line_number = 0;
    while (std::getline(lines, line)) {
        ++line_number;
        const auto comment_pos = line.find('#');
        if (comment_pos != std::string::npos) {
            line.resize(comment_pos);
        }
        line = trim(std::move(line));
        if (line.empty()) {
            continue;
        }
        if (line.front() == '[' && line.back() == ']') {
            finish_particle_type(parsed, current_type);
            finish_nonbonded_term(parsed.metadata, current_term);
            finish_pair_override(parsed.metadata, current_pair, line_number);
            finish_pair_parameter(parsed.metadata, current_pair_parameter, line_number);
            const std::string name = lowercase(trim(line.substr(1, line.size() - 2)));
            if (name == "forcefield") {
                section = Section::kForcefield;
            } else if (name == "particle_type" || name == "type") {
                section = Section::kParticleType;
            } else if (name == "nonbonded" || name == "term") {
                section = Section::kNonbonded;
            } else if (name == "pair" || name == "pair_override") {
                section = Section::kPairOverride;
            } else if (name == "pair_parameter") {
                section = Section::kPairParameter;
            } else {
                throw std::runtime_error("Unknown .pff section at line " + std::to_string(line_number) + ": " + name);
            }
            continue;
        }

        const auto equal_pos = line.find('=');
        if (equal_pos == std::string::npos) {
            throw std::runtime_error(".pff line must be key=value at line " + std::to_string(line_number));
        }
        const std::string key = lowercase(trim(line.substr(0, equal_pos)));
        const std::string value = trim(line.substr(equal_pos + 1));

        switch (section) {
            case Section::kForcefield:
                if (key == "id" || key == "name") {
                    parsed.metadata.id = value;
                } else if (key == "model") {
                    parsed.metadata.model = lowercase(value);
                } else if (key == "parameter_set") {
                    parsed.metadata.parameter_set = lowercase(value);
                } else if (key == "representation") {
                    parsed.metadata.representation = lowercase(value);
                } else if (key == "residue_table_hash") {
                    parsed.metadata.residue_table_hash = value;
                } else if (key == "parameter_source" || key == "source_url") {
                    parsed.metadata.parameter_source = value;
                } else if (key == "parameter_source_file" || key == "source_file") {
                    parsed.metadata.parameter_source_file = value;
                } else if (key == "parameter_source_hash" || key == "source_hash") {
                    parsed.metadata.parameter_source_hash = value;
                } else if (key == "parameter_source_date" || key == "source_date") {
                    parsed.metadata.parameter_source_date = value;
                } else if (key == "charge_policy") {
                    parsed.metadata.charge_policy = value;
                } else if (key == "elastic_network" || key == "has_elastic_network") {
                    parsed.metadata.has_elastic_network = parse_bool(value);
                } else if (key == "mixing_rule") {
                    parsed.metadata.mixing_rule = lowercase(value);
                } else if (key == "hps_epsilon_kjmol") {
                    parsed.metadata.hps_epsilon_kjmol = std::stod(value);
                } else if (key == "debye_screening_length_nm") {
                    parsed.metadata.debye_screening_length_nm = std::stod(value);
                } else if (key == "debye_electrostatic_coeff") {
                    parsed.metadata.debye_electrostatic_coeff = std::stod(value);
                } else if (key == "electrostatic_scale") {
                    parsed.metadata.electrostatic_scale = std::stod(value);
                } else if (key == "pair_table_hash") {
                    parsed.metadata.pair_table_hash = value;
                } else if (key == "exclusion_policy") {
                    const std::string policy = lowercase(value);
                    if (policy == "exclude_12_only") {
                        parsed.metadata.nonbonded_exclusion_policy =
                            hpcmd::core::NonbondedExclusionPolicy::kExclude12Only;
                    } else if (policy == "exclude_12_13") {
                        parsed.metadata.nonbonded_exclusion_policy =
                            hpcmd::core::NonbondedExclusionPolicy::kExclude12And13;
                    } else {
                        throw std::runtime_error("Unsupported .pff exclusion_policy: " + value);
                    }
                } else if (key == "chain_bond_k_kjmol_nm2") {
                    parsed.metadata.chain_bond_k_kjmol_nm2 = std::stod(value);
                } else if (key == "chain_bond_r0_nm") {
                    parsed.metadata.chain_bond_r0_nm = std::stod(value);
                }
                break;
            case Section::kParticleType:
                if (key == "name" || key == "type") {
                    current_type.type_name = value;
                } else if (key == "residue" || key == "residue_code") {
                    current_type.residue_code = residue_code_from_value(value);
                } else if (key == "mass") {
                    current_type.mass = std::stod(value);
                } else if (key == "sigma") {
                    current_type.sigma = std::stod(value);
                } else if (key == "hydropathy" || key == "lambda") {
                    current_type.hydropathy = std::stod(value);
                } else if (key == "charge") {
                    current_type.charge = std::stod(value);
                }
                break;
            case Section::kPairParameter:
                if (key == "type_i" || key == "type1" || key == "i") {
                    current_pair_parameter.type_i = value;
                } else if (key == "type_j" || key == "type2" || key == "j") {
                    current_pair_parameter.type_j = value;
                } else if (key == "kind") {
                    current_pair_parameter.pair.kind = lowercase(value);
                } else if (key == "sigma" || key == "sigma_nm") {
                    current_pair_parameter.pair.sigma_nm = std::stod(value);
                } else if (key == "epsilon" || key == "epsilon_kjmol") {
                    current_pair_parameter.pair.epsilon_kjmol = std::stod(value);
                } else if (key == "nu") {
                    current_pair_parameter.pair.nu = std::stod(value);
                } else if (key == "mu") {
                    current_pair_parameter.pair.mu = std::stod(value);
                } else if (key == "cutoff" || key == "cutoff_nm") {
                    current_pair_parameter.pair.cutoff_nm = std::stod(value);
                }
                break;
            case Section::kNonbonded:
                if (key == "name") {
                    current_term.name = value;
                } else if (key == "kind") {
                    current_term.kind = lowercase(value);
                } else if (key == "mixing_rule") {
                    current_term.mixing_rule = lowercase(value);
                } else if (key == "cutoff_nm") {
                    current_term.cutoff_nm = std::stod(value);
                } else if (key == "switch_distance_nm") {
                    current_term.switch_distance_nm = std::stod(value);
                } else if (key == "scale") {
                    current_term.scale = std::stod(value);
                } else if (key == "shifted") {
                    current_term.shifted = parse_bool(value);
                } else if (key == "switched") {
                    current_term.switched = parse_bool(value);
                }
                break;
            case Section::kPairOverride:
                if (key == "type_i" || key == "type1" || key == "i") {
                    current_pair.type_i = value;
                } else if (key == "type_j" || key == "type2" || key == "j") {
                    current_pair.type_j = value;
                } else if (key == "kind") {
                    current_pair.override_pair.kind = lowercase(value);
                } else if (key == "sigma" || key == "sigma_nm") {
                    current_pair.override_pair.sigma_nm = std::stod(value);
                    current_pair.override_pair.has_sigma = true;
                } else if (key == "epsilon" || key == "epsilon_kjmol") {
                    current_pair.override_pair.epsilon_kjmol = std::stod(value);
                    current_pair.override_pair.has_epsilon = true;
                } else if (key == "lambda" || key == "hydropathy") {
                    current_pair.override_pair.lambda = std::stod(value);
                    current_pair.override_pair.has_lambda = true;
                } else if (key == "cutoff" || key == "cutoff_nm") {
                    current_pair.override_pair.cutoff_nm = std::stod(value);
                    current_pair.override_pair.has_cutoff = true;
                }
                break;
            case Section::kNone:
                throw std::runtime_error(".pff key appears before a section at line " + std::to_string(line_number));
        }
    }

    finish_particle_type(parsed, current_type);
    finish_nonbonded_term(parsed.metadata, current_term);
    finish_pair_override(parsed.metadata, current_pair, line_number);
    finish_pair_parameter(parsed.metadata, current_pair_parameter, line_number);
    if (parsed.metadata.id.empty()) {
        parsed.metadata.id = "custom_cg";
    }
    if (const std::string error =
            hpcmd::core::removed_hps_forcefield_error(parsed.metadata, path.string());
        !error.empty()) {
        throw std::runtime_error(error);
    }
    validate_forcefield_metadata(parsed.metadata);
    if (lowercase(parsed.metadata.model) == "calvados" &&
        parsed.metadata.parameter_set.empty()) {
        parsed.metadata.parameter_set = "calvados3";
    }
    if (lowercase(parsed.metadata.model) == "mpipi" &&
        parsed.metadata.parameter_set.empty()) {
        parsed.metadata.parameter_set = "mpipi2021";
    }
    if (lowercase(parsed.metadata.model) == "calvados" ||
        lowercase(parsed.metadata.model) == "mpipi") {
        parsed.metadata.alchemical_softcore = {
            hpcmd::core::AlchemicalSoftcoreScheme::kBeutlerR6,
            0.5,
            6U,
            2U,
        };
    }
    if (parsed.metadata.representation.empty()) {
        parsed.metadata.representation = "ca";
    }
    if (parsed.metadata.nonbonded_terms.empty()) {
        if (lowercase(parsed.metadata.model) == "calvados") {
            parsed.metadata.nonbonded_terms.push_back(hpcmd::core::ForcefieldTermDescriptor{
                "calvados_ah", "calvados", "pair_table", 2.0, 0.0, 1.0, true, false});
            parsed.metadata.nonbonded_terms.push_back(hpcmd::core::ForcefieldTermDescriptor{
                "debye", "debye_huckel", "pair_table", 2.5, 0.0, 1.0, false, false});
        } else if (lowercase(parsed.metadata.model) == "mpipi") {
            parsed.metadata.nonbonded_terms.push_back(hpcmd::core::ForcefieldTermDescriptor{
                "mpipi_wf", "wang_frenkel", "pair_table", 2.5, 0.0, 1.0, false, false});
            parsed.metadata.nonbonded_terms.push_back(hpcmd::core::ForcefieldTermDescriptor{
                "debye", "debye_huckel", "pair_table", 3.5, 0.0, 1.0, false, false});
        } else {
            parsed.metadata.nonbonded_terms.push_back(hpcmd::core::ForcefieldTermDescriptor{
                "hps", "hps_kr", parsed.metadata.mixing_rule, 2.0, 0.0, 1.0, false, false});
            parsed.metadata.nonbonded_terms.push_back(hpcmd::core::ForcefieldTermDescriptor{
                "debye", "debye_huckel", "pair_table", 2.5, 0.0, 1.0, false, false});
        }
    }
    return parsed;
}

}  // namespace hpcmd::init
