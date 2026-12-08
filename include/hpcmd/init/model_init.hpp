#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "hpcmd/core/model.hpp"

namespace hpcmd::init {

enum class InitChainBuilder {
    kSelfAvoidingWalk,
    kArchimedeanSpiral,
    kZigzag,
};

enum class InitPlacementMode {
    kRandom,
    kCubicGrid,
    kSlabGrid,
    kPackedSlab,
};

struct InitDomainSpec {
    std::string name{};
    std::string chain_label{};
    std::size_t first_residue = 0;
    std::size_t last_residue = 0;
};

struct InitInterfaceSpec {
    std::string name{};
    std::string chain_a{};
    std::string chain_b{};
};

struct InitSpeciesSpec {
    std::string name{};
    std::string sequence{};
    std::size_t chain_count = 0;
    std::size_t assembly_count = 0;
    std::filesystem::path structure_file{};
    std::vector<std::string> structure_chains{};
    std::vector<InitDomainSpec> structured_domains{};
    std::vector<InitInterfaceSpec> assembly_interfaces{};
    double enm_cutoff_nm = 0.9;
    double enm_k_kjmol_nm2 = 700.0;
    double assembly_cutoff_nm = 0.9;
    double assembly_k_kjmol_nm2 = 700.0;
    std::vector<std::size_t> inaccessible_residues{};
};

struct InitPackingSpec {
    InitChainBuilder chain_builder = InitChainBuilder::kSelfAvoidingWalk;
    InitPlacementMode placement_mode = InitPlacementMode::kRandom;
    double chain_margin_nm = 1.0;
    double grid_margin_nm = 1.0;
    double jitter_nm = 0.0;
    bool random_rotate = true;
    double slab_thickness_nm = 0.0;
    double slab_center_z_nm = 0.0;
    double target_slab_protomer_concentration_mM = 0.0;
    std::size_t minimization_steps = 2000;
    double minimization_max_displacement_nm = 0.01;
    double minimization_force_tolerance = 500.0;
    double overlap_scale = 0.9;
    std::size_t packing_retry_limit = 10000;
};

struct InitForcefieldSpec {
    std::string name{};
    std::string param_file{};
    double ionic_strength_mM = -1.0;
    double electrostatic_temperature_K = 298.15;
    double relative_permittivity = -1.0;
    double debye_screening_length_nm = -1.0;
    double electrostatic_scale = -1.0;
    double solution_pH = -1.0;
    std::string charge_termini{"unspecified"};
};

struct InitSpec {
    std::string name{};
    std::filesystem::path source_directory{};
    InitForcefieldSpec forcefield{};
    double bond_k = 0.0;
    double bond_r0_nm = 0.0;
    double box_size_nm = 0.0;
    double box_x_nm = 0.0;
    double box_y_nm = 0.0;
    double box_z_nm = 0.0;
    double target_total_concentration_mM = 0.0;
    InitPackingSpec packing{};
    std::vector<InitSpeciesSpec> species{};
};

struct InitSpeciesReport {
    std::string name{};
    std::size_t chain_count = 0;
    std::size_t residues_per_chain = 0;
    double mass_per_chain_gmol = 0.0;
    double enclosing_radius_nm = 0.0;
    std::size_t assembly_count = 0;
    std::size_t chains_per_assembly = 1;
    std::size_t backbone_bonds = 0;
    std::size_t elastic_network_bonds = 0;
    std::size_t assembly_restraints = 0;
    double protomer_concentration_mM = 0.0;
    double assembly_concentration_mM = 0.0;
    double slab_protomer_concentration_mM = 0.0;
    double slab_assembly_concentration_mM = 0.0;
    std::string structure_source{};
    std::string structure_hash{};
};

struct InitBuildReport {
    bool success = false;
    std::string message{};
    std::uint64_t seed = 0;
    std::string chain_builder{};
    std::string placement_mode{};
    double box_size_nm = 0.0;
    double box_x_nm = 0.0;
    double box_y_nm = 0.0;
    double box_z_nm = 0.0;
    double target_total_concentration_mM = 0.0;
    double target_slab_protomer_concentration_mM = 0.0;
    std::size_t total_chains = 0;
    std::size_t total_assemblies = 0;
    std::size_t total_particles = 0;
    double actual_total_protomer_concentration_mM = 0.0;
    double actual_total_assembly_concentration_mM = 0.0;
    std::size_t placement_attempts = 0;
    std::size_t placement_rejections = 0;
    std::size_t placement_grid_side = 0;
    std::size_t placement_grid_x = 0;
    std::size_t placement_grid_y = 0;
    std::size_t placement_grid_z = 0;
    double placement_spacing_nm = 0.0;
    double slab_thickness_nm = 0.0;
    double slab_center_z_nm = 0.0;
    double slab_volume_nm3 = 0.0;
    double slab_total_protomer_concentration_mM = 0.0;
    double slab_total_assembly_concentration_mM = 0.0;
    double slab_mass_concentration_g_L = 0.0;
    double slab_particle_number_density_nm3 = 0.0;
    std::size_t minimization_steps_requested = 0;
    std::size_t minimization_steps_completed = 0;
    double initial_potential_kjmol = 0.0;
    double final_potential_kjmol = 0.0;
    double initial_max_force = 0.0;
    double final_max_force = 0.0;
    bool minimization_converged = false;
    double final_max_overlap_nm = 0.0;
    std::vector<InitSpeciesReport> species{};
};

struct InitBuildResult {
    bool ok = false;
    hpcmd::core::Model model{};
    InitBuildReport report{};
};

[[nodiscard]] InitSpec read_init_spec(const std::filesystem::path& path);

[[nodiscard]] InitBuildResult build_model_from_spec(
    const InitSpec& spec,
    std::uint64_t seed);

[[nodiscard]] std::string init_report_json(const InitBuildReport& report);

}  // namespace hpcmd::init
