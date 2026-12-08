#pragma once

#include <cstddef>
#include <cstdint>

#include "hpcmd/core/model.hpp"
#include "hpcmd/core/run_config.hpp"
#include "hpcmd/md/kernel_dispatch.hpp"
#include "hpcmd/md/nonbonded_forces.hpp"
#include "hpcmd/md/pair_enumerator.hpp"

namespace hpcmd::md {

enum class NonbondedKernelKind {
    kNone,
    kGenericCg,
    kFusedHpsDebye,
    kAlchemical,
};

[[nodiscard]] const char* nonbonded_kernel_name(NonbondedKernelKind kind) noexcept;

struct ScaffoldForceSummary {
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
    hpcmd::core::ForceAccumulationMode force_accumulation =
        hpcmd::core::ForceAccumulationMode::kLocalFull;
    hpcmd::core::ForceReductionPolicy reduction_policy =
        hpcmd::core::ForceReductionPolicy::kFull;
    std::size_t direct_tiles = 0;
    std::size_t local_tiles = 0;
    std::size_t colored_waves = 0;
    std::size_t reduction_bytes = 0;
    std::size_t zero_bytes = 0;
    double remote_numa_estimate = 0.0;
    double tile_wait_seconds = 0.0;
    double pairs_per_second = 0.0;
    std::size_t local_force_buffer_bytes = 0;
    NonbondedKernelKind nonbonded_kernel = NonbondedKernelKind::kNone;
    bool neighbor_list_rebuilt = false;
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
    PairlistBuildKind pairlist_build_kind = PairlistBuildKind::kOptimized;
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

[[nodiscard]] ScaffoldForceSummary compute_scaffold_forces(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state);

[[nodiscard]] ScaffoldForceSummary compute_scaffold_forces(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    PairTileEnumerator& pair_enumerator);

[[nodiscard]] ScaffoldForceSummary compute_scaffold_forces(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    PairTileEnumerator& pair_enumerator,
    std::size_t team_threads);

[[nodiscard]] ScaffoldForceSummary compute_scaffold_forces(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    PairTileEnumerator& pair_enumerator,
    const KernelDispatch& dispatch,
    std::size_t team_threads = 1);

[[nodiscard]] ScaffoldForceSummary compute_scaffold_energy_only(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    const TilePairList& tile_pairs,
    std::size_t tile_width);

[[nodiscard]] ScaffoldForceSummary compute_scaffold_energy_only(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    const PairTileEnumerator& pair_enumerator);

// compute_scaffold_energy_only() for a non-alchemical model whose nonbonded energy over the
// cached pairlist was already evaluated, for example in tile ranges on several threads.
[[nodiscard]] ScaffoldForceSummary compute_scaffold_energy_only_with_nonbonded(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    const PairTileEnumerator& pair_enumerator,
    const CgNonbondedForceSummary& nonbonded);

}  // namespace hpcmd::md
