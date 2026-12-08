#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "hpcmd/core/soa_state.hpp"
#include "hpcmd/core/types.hpp"
#include "hpcmd/core/version.hpp"
#include "hpcmd/memory/aligned_buffer.hpp"

namespace hpcmd::core {

struct ParticleTable {
    std::size_t particle_count = 0;
    std::size_t padded_count = 0;

    hpcmd::memory::AlignedBuffer<double, kAlignmentBytes> mass;
    hpcmd::memory::AlignedBuffer<double, kAlignmentBytes> sigma;
    hpcmd::memory::AlignedBuffer<double, kAlignmentBytes> hydropathy;
    hpcmd::memory::AlignedBuffer<double, kAlignmentBytes> charge;
    std::vector<std::uint32_t> type_id;

    void resize(std::size_t requested_particles) {
        particle_count = requested_particles;
        padded_count = padded_particle_count(requested_particles);
        mass.resize(padded_count);
        sigma.resize(padded_count);
        hydropathy.resize(padded_count);
        charge.resize(padded_count);
        type_id.assign(particle_count, 0U);
    }
};

struct ModelSpecies {
    std::string name;
    std::string sequence;
};

enum class BondKind : std::uint32_t {
    kBackbone = 0,
    kElasticNetwork = 1,
    kAssemblyRestraint = 2,
    kOther = 3,
};

inline constexpr std::uint32_t kNoRestraintGroup =
    std::numeric_limits<std::uint32_t>::max();

struct Angle {
    std::size_t i = 0;
    std::size_t j = 0;
    std::size_t k = 0;
    double force_constant = 0.0;
    double equilibrium_angle_rad = 0.0;
};

struct Dihedral {
    std::size_t i = 0;
    std::size_t j = 0;
    std::size_t k = 0;
    std::size_t l = 0;
    double force_constant = 0.0;
    double periodicity = 0.0;
    double phase_rad = 0.0;
};

struct ForcefieldTermDescriptor {
    std::string name{};
    std::string kind{};
    std::string mixing_rule{"lorentz_berthelot"};
    double cutoff_nm = 0.0;
    double switch_distance_nm = 0.0;
    double scale = 1.0;
    bool shifted = false;
    bool switched = false;
};

struct ForcefieldPairOverride {
    std::uint32_t type_i = 0;
    std::uint32_t type_j = 0;
    std::string kind{};
    double sigma_nm = 0.0;
    double epsilon_kjmol = 0.0;
    double lambda = 0.0;
    double cutoff_nm = 0.0;
    bool has_sigma = false;
    bool has_epsilon = false;
    bool has_lambda = false;
    bool has_cutoff = false;
};

enum class NonbondedExclusionPolicy : std::uint32_t {
    kExclude12And13 = 0,
    kExclude12Only = 1,
};

enum class AlchemicalSoftcoreScheme : std::uint32_t {
    kLegacyR2 = 0,
    kBeutlerR6 = 1,
};

struct AlchemicalSoftcoreConfig {
    AlchemicalSoftcoreScheme scheme = AlchemicalSoftcoreScheme::kLegacyR2;
    double alpha = 0.5;
    std::uint32_t radial_power = 2;
    std::uint32_t lambda_power = 2;
};

struct ForcefieldPairParameter {
    std::uint32_t type_i = 0;
    std::uint32_t type_j = 0;
    std::string kind{};
    double sigma_nm = 0.0;
    double epsilon_kjmol = 0.0;
    double nu = 0.0;
    double mu = 0.0;
    double cutoff_nm = 0.0;
};

struct ForcefieldMetadata {
    std::string id{};
    std::string hash{};
    std::string source_path{};
    std::string model{};
    std::string parameter_set{};
    std::string representation{"ca"};
    std::string residue_table_hash{};
    std::string parameter_source{};
    std::string parameter_source_file{};
    std::string parameter_source_hash{};
    std::string parameter_source_date{};
    std::string charge_policy{};
    bool has_elastic_network = false;
    std::string mixing_rule{"lorentz_berthelot"};
    double hps_epsilon_kjmol = 0.2 * 4.184;
    double debye_screening_length_nm = 1.0;
    double debye_electrostatic_coeff = 1.7367;
    double electrostatic_scale = 1.0;
    double ionic_strength_mM = 0.0;
    double electrostatic_temperature_K = 0.0;
    double relative_permittivity = 0.0;
    double solution_pH = -1.0;
    std::string charge_termini{"unspecified"};
    std::string pair_table_hash{};
    NonbondedExclusionPolicy nonbonded_exclusion_policy =
        NonbondedExclusionPolicy::kExclude12And13;
    double chain_bond_k_kjmol_nm2 = 0.0;
    double chain_bond_r0_nm = 0.0;
    AlchemicalSoftcoreConfig alchemical_softcore{};
    std::vector<std::string> type_names{};
    std::vector<ForcefieldTermDescriptor> nonbonded_terms{};
    std::vector<ForcefieldPairParameter> pair_parameters{};
    std::vector<ForcefieldPairOverride> pair_overrides{};
};

// Removed kinds: they evaluated (1 - lambda) * LJ over the whole range instead
// of Ashbaugh-Hatch, inverting the HPS hydropathy scale.
[[nodiscard]] inline bool is_removed_hps_kind(std::string_view kind) noexcept {
    return kind == "hps_urry_legacy" || kind == "hps_tunable";
}

// Returns an error message when metadata still uses a removed HPS id or kind.
[[nodiscard]] inline std::string removed_hps_forcefield_error(
    const ForcefieldMetadata& metadata,
    std::string_view source) {
    std::string item;
    if (is_removed_hps_kind(metadata.id)) {
        item = "forcefield id '" + metadata.id + "'";
    }
    for (const auto& term : metadata.nonbonded_terms) {
        const std::string& kind = term.kind.empty() ? term.name : term.kind;
        if (item.empty() && is_removed_hps_kind(kind)) {
            item = "nonbonded kind '" + kind + "'";
        }
    }
    for (const auto& pair : metadata.pair_overrides) {
        if (item.empty() && is_removed_hps_kind(pair.kind)) {
            item = "pair override kind '" + pair.kind + "'";
        }
    }
    if (item.empty()) {
        return {};
    }
    return std::string(source) + " uses removed legacy HPS " + item +
           ", which evaluated (1 - lambda) * LJ instead of Ashbaugh-Hatch. "
           "Rebuild the model with init -ff hps_kr (or hps_urry).";
}

struct AlchemicalRuntimeMetadata {
    bool enabled = false;
    std::size_t tagged_chain = 0;
    std::size_t lambda_index = 0;
    std::size_t hamiltonian_state_id = 0;
    double lambda_elec = 1.0;
    double lambda_nb = 1.0;
    double softcore_alpha = 0.5;
    AlchemicalSoftcoreConfig softcore{};
    char restraint_axis = 'z';
    double restraint_center_nm = 0.0;
    double restraint_half_width_nm = 0.0;
    double restraint_k_kjmol_nm2 = 0.0;
    double standard_state_molar = 1.0;
    std::string reference_mode{"same_slab"};
    std::vector<std::size_t> tagged_particles{};
};

struct Model {
    std::string name;
    ForcefieldMetadata forcefield{};
    AlchemicalRuntimeMetadata alchemical{};
    Box box;
    std::size_t chain_count = 0;
    ParticleTable particles;
    std::vector<std::size_t> chain_offsets;
    std::vector<std::size_t> chain_species;
    std::vector<ModelSpecies> species;
    std::vector<Bond> bonds;
    std::vector<Angle> angles;
    std::vector<Dihedral> dihedrals;
    std::vector<std::string> residue_names;
    std::vector<std::string> bead_names;
    std::vector<BondKind> bond_kinds;
    std::vector<std::uint32_t> bond_group_ids;
    std::vector<std::uint32_t> particle_residue_indices;
    std::vector<std::uint32_t> particle_domain_ids;
    std::vector<std::string> chain_labels;
    std::vector<std::size_t> chain_assembly_ids;
    std::vector<std::string> restraint_group_names;
    std::vector<std::string> structure_source_files;
    std::vector<std::string> structure_source_hashes;
    SoAState initial_state;

    [[nodiscard]] std::size_t particle_count() const noexcept {
        return particles.particle_count;
    }

    [[nodiscard]] std::size_t species_count() const noexcept {
        return species.size();
    }
};

}  // namespace hpcmd::core
