#pragma once

#include <cstddef>
#include <cstdint>

#include "hpcmd/core/run_config.hpp"

namespace hpcmd::md {

enum class ThermoPhase {
    kInitial,
    kWarmup,
    kProduction,
};

struct ThermoSample {
    ThermoPhase phase = ThermoPhase::kInitial;
    std::size_t step = 0;
    std::size_t iteration = 0;
    double time_ps = 0.0;
    double bond_potential_kjmol = 0.0;
    double angle_potential_kjmol = 0.0;
    double dihedral_potential_kjmol = 0.0;
    double hps_potential_kjmol = 0.0;
    double debye_potential_kjmol = 0.0;
    double alchemical_restraint_kjmol = 0.0;
    double alchemical_dhdl_elec_kjmol = 0.0;
    double alchemical_dhdl_nb_kjmol = 0.0;
    double alchemical_lambda_elec = 1.0;
    double alchemical_lambda_nb = 1.0;
    std::size_t alchemical_lambda_index = 0;
    std::size_t alchemical_tagged_particles = 0;
    bool alchemical_enabled = false;
    double potential_energy_kjmol = 0.0;
    double kinetic_energy_kjmol = 0.0;
    double total_energy_kjmol = 0.0;
    double temperature_k = 0.0;
    double max_force_norm = 0.0;
    std::size_t hps_pairs = 0;
    std::size_t debye_pairs = 0;
    std::size_t neighbor_tile_pairs = 0;
    std::size_t neighbor_particle_pairs = 0;
    std::size_t pair_dynamic_chunks = 0;
    double pair_task_imbalance_ratio = 1.0;
    double dense_pair_fraction = 0.0;
    double pairlist_seconds = 0.0;
    double bond_force_seconds = 0.0;
    double nonbonded_force_seconds = 0.0;
    double hps_force_seconds = 0.0;
    double debye_force_seconds = 0.0;
    double force_reduce_seconds = 0.0;
    double force_total_seconds = 0.0;
    double integrator_seconds = 0.0;
    double thermostat_seconds = 0.0;
    double force_prepare_seconds = 0.0;
    double force_zero_seconds = 0.0;
    double barrier_seconds = 0.0;
    double finite_check_seconds = 0.0;
    double energy_refresh_seconds = 0.0;
    double touch_fraction = 0.0;
    std::size_t touched_particles = 0;
    std::uint8_t force_accumulation_kind = 0;
    std::uint8_t reduction_policy_kind = 0;
    std::size_t direct_tiles = 0;
    std::size_t local_tiles = 0;
    std::size_t colored_waves = 0;
    std::size_t reduction_bytes = 0;
    std::size_t zero_bytes = 0;
    double remote_numa_estimate = 0.0;
    double tile_wait_seconds = 0.0;
    double pairs_per_second = 0.0;
    std::size_t local_force_buffer_bytes = 0;
    bool neighbor_list_rebuilt = false;
    std::uint8_t nonbonded_kernel_kind = 0;
    double force_core_seconds = 0.0;
    double pairlist_window_seconds = 0.0;
    double pairlist_max_seconds = 0.0;
    std::size_t pairlist_rebuilds = 0;
    double pairlist_check_seconds = 0.0;
    double pairlist_rebuild_seconds = 0.0;
    double pairlist_cell_seconds = 0.0;
    double pairlist_scan_seconds = 0.0;
    double pairlist_finalize_seconds = 0.0;
    double pairlist_sort_seconds = 0.0;
    double pairlist_max_displacement_nm = 0.0;
    double pairlist_skin_nm = 0.0;
    std::uint8_t pairlist_build_kind = 0;
    double pairlist_prepare_seconds = 0.0;
    double bond_prepare_seconds = 0.0;
    double local_force_clear_seconds = 0.0;
    double prepare_wait_seconds = 0.0;
    double kernel_context_seconds = 0.0;
    std::size_t debye_table_bins = 0;
    std::size_t debye_lanes = 0;
    std::size_t charged_debye_lanes = 0;
    std::uint8_t debye_table_mode_kind = 0;
    bool cv_enabled = false;
    hpcmd::core::RuntimeCvKind cv_kind = hpcmd::core::RuntimeCvKind::kOff;
    bool bias_enabled = false;
    hpcmd::core::BiasKind bias_kind = hpcmd::core::BiasKind::kOff;
    std::size_t cv_chain = 0;
    char cv_axis = 'z';
    double cv_center_nm = 0.0;
    double cv_value_nm = 0.0;
    double bias_center_nm = 0.0;
    double bias_half_width_nm = 0.0;
    double bias_k_kjmol_nm2 = 0.0;
    double bias_energy_kjmol = 0.0;
    double bias_force_kjmol_per_nm = 0.0;
    bool abf_in_range = false;
    std::size_t abf_bin_index = 0;
    std::size_t abf_bin_samples = 0;
    std::size_t abf_total_samples = 0;
    std::size_t abf_out_of_range_samples = 0;
    std::size_t abf_histogram_bins = 0;
    double abf_mean_force_kjmol_per_nm = 0.0;
    double abf_force_m2 = 0.0;
    double abf_range_min_nm = 0.0;
    double abf_range_max_nm = 0.0;
    double abf_bin_width_nm = 0.0;
};

}  // namespace hpcmd::md
