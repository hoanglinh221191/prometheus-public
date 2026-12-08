#include "hpcmd/md/scaffold_forces.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <exception>
#include <thread>
#include <vector>

#include "hpcmd/md/alchemical_forces.hpp"
#include "hpcmd/md/bond_forces.hpp"
#include "hpcmd/md/force_registry.hpp"
#include "hpcmd/md/hps_debye_fused_forces.hpp"
#include "hpcmd/md/nonbonded_forces.hpp"

namespace hpcmd::md {
namespace {

using SteadyClock = std::chrono::steady_clock;

[[nodiscard]] double seconds_between(
    SteadyClock::time_point begin,
    SteadyClock::time_point end) noexcept {
    return std::chrono::duration<double>(end - begin).count();
}

struct LocalForceAccumulator {
    std::vector<double> fx;
    std::vector<double> fy;
    std::vector<double> fz;
    CgNonbondedForceSummary nonbonded{};
    AlchemicalForceSummary alchemical{};
    std::size_t pair_tiles = 0;
    std::size_t particle_pairs = 0;
    std::size_t chunks = 0;
};

void reset_local_accumulator(LocalForceAccumulator& local, std::size_t padded) {
    if (local.fx.size() != padded) {
        local.fx.resize(padded);
        local.fy.resize(padded);
        local.fz.resize(padded);
    }
    std::fill(local.fx.begin(), local.fx.end(), 0.0);
    std::fill(local.fy.begin(), local.fy.end(), 0.0);
    std::fill(local.fz.begin(), local.fz.end(), 0.0);
    local.nonbonded = CgNonbondedForceSummary{};
    local.alchemical = AlchemicalForceSummary{};
    local.pair_tiles = 0;
    local.particle_pairs = 0;
    local.chunks = 0;
}

template <typename Task>
void run_replica_team(std::size_t workers, const Task& task) {
    workers = std::max<std::size_t>(1, workers);
    std::vector<std::exception_ptr> errors(workers);
    std::vector<std::jthread> threads;
    threads.reserve(workers > 0 ? workers - 1 : 0);

    for (std::size_t worker = 1; worker < workers; ++worker) {
        threads.emplace_back([&, worker]() {
            try {
                task(worker);
            } catch (...) {
                errors[worker] = std::current_exception();
            }
        });
    }

    try {
        task(0);
    } catch (...) {
        errors[0] = std::current_exception();
    }

    threads.clear();

    for (const auto& error : errors) {
        if (error != nullptr) {
            std::rethrow_exception(error);
        }
    }
}

[[nodiscard]] std::size_t choose_pair_workers(
    std::size_t requested_workers,
    std::size_t tile_pair_count) noexcept {
    if (tile_pair_count == 0) {
        return 1;
    }
    return std::max<std::size_t>(
        1,
        std::min<std::size_t>(std::max<std::size_t>(1, requested_workers), tile_pair_count));
}

struct ParticleRange {
    std::size_t begin = 0;
    std::size_t end = 0;
};

[[nodiscard]] ParticleRange split_particles_evenly(
    std::size_t begin,
    std::size_t end,
    std::size_t workers,
    std::size_t worker) noexcept {
    if (begin >= end || workers == 0 || worker >= workers) {
        return {};
    }
    const std::size_t total = end - begin;
    const std::size_t chunk_begin = begin + (total * worker) / workers;
    const std::size_t chunk_end = begin + (total * (worker + 1)) / workers;
    return ParticleRange{chunk_begin, chunk_end};
}

[[nodiscard]] const KernelDispatch& dispatch_for_tile_width(std::size_t tile_width) noexcept {
    if (tile_width >= hpcmd::core::kAvx512DoubleLaneCount) {
        return resolve_kernel_dispatch(hpcmd::core::ResolvedSimdBackend::kAvx512);
    }
    return resolve_kernel_dispatch(hpcmd::core::ResolvedSimdBackend::kAvx2);
}

[[nodiscard]] std::size_t guided_pair_chunk_size(
    std::size_t tile_pair_count,
    std::size_t workers,
    double dense_tile_fraction) noexcept {
    if (tile_pair_count == 0 || workers == 0) {
        return 1;
    }
    const double density = std::clamp(dense_tile_fraction, 0.0, 1.0);
    const std::size_t chunks_per_worker =
        density > 0.50 ? 32U :
        (density > 0.25 ? 16U : 8U);
    const std::size_t target_chunks = std::max<std::size_t>(workers * chunks_per_worker, workers);
    const std::size_t max_chunk =
        density > 0.50 ? 24U :
        (density > 0.25 ? 48U : 128U);
    return std::clamp<std::size_t>((tile_pair_count + target_chunks - 1U) / target_chunks, 1U, max_chunk);
}

[[nodiscard]] std::size_t tile_particle_pair_count(const TilePair& tile_pair) noexcept {
    return static_cast<std::size_t>(std::popcount(tile_pair.lane_mask));
}

[[nodiscard]] std::size_t tile_range_particle_pair_count(
    const TilePairList& tile_pairs,
    std::size_t begin,
    std::size_t end) noexcept {
    std::size_t count = 0;
    end = std::min(end, tile_pairs.size());
    for (std::size_t index = begin; index < end; ++index) {
        count += tile_particle_pair_count(tile_pairs[index]);
    }
    return count;
}

void merge_nonbonded_summary(
    CgNonbondedForceSummary& total,
    const CgNonbondedForceSummary& partial) noexcept {
    total.hps_potential_kjmol += partial.hps_potential_kjmol;
    total.debye_potential_kjmol += partial.debye_potential_kjmol;
    total.potential_energy_kjmol += partial.potential_energy_kjmol;
    total.max_pair_force_norm =
        std::max(total.max_pair_force_norm, partial.max_pair_force_norm);
    total.hps_pairs += partial.hps_pairs;
    total.debye_pairs += partial.debye_pairs;
}

void merge_alchemical_summary(
    AlchemicalForceSummary& total,
    const AlchemicalForceSummary& partial) noexcept {
    total.hps_potential_kjmol += partial.hps_potential_kjmol;
    total.debye_potential_kjmol += partial.debye_potential_kjmol;
    total.restraint_potential_kjmol += partial.restraint_potential_kjmol;
    total.potential_energy_kjmol += partial.potential_energy_kjmol;
    total.dhdl_elec_kjmol += partial.dhdl_elec_kjmol;
    total.dhdl_nb_kjmol += partial.dhdl_nb_kjmol;
    total.max_pair_force_norm =
        std::max(total.max_pair_force_norm, partial.max_pair_force_norm);
    total.hps_pairs += partial.hps_pairs;
    total.debye_pairs += partial.debye_pairs;
    total.tagged_particles = std::max(total.tagged_particles, partial.tagged_particles);
}

[[nodiscard]] double load_imbalance_ratio(
    const std::vector<LocalForceAccumulator>& locals,
    std::size_t workers) noexcept {
    if (workers == 0) {
        return 1.0;
    }
    std::size_t total_work = 0;
    std::size_t max_work = 0;
    for (const LocalForceAccumulator& local : locals) {
        const std::size_t work = local.particle_pairs == 0 ? local.pair_tiles : local.particle_pairs;
        total_work += work;
        max_work = std::max(max_work, work);
    }
    if (total_work == 0) {
        return 1.0;
    }
    const double average = static_cast<double>(total_work) / static_cast<double>(workers);
    return average <= 0.0 ? 1.0 : static_cast<double>(max_work) / average;
}

}  // namespace

const char* nonbonded_kernel_name(NonbondedKernelKind kind) noexcept {
    switch (kind) {
        case NonbondedKernelKind::kGenericCg:
            return "generic_cg";
        case NonbondedKernelKind::kFusedHpsDebye:
            return "fused_hps_debye";
        case NonbondedKernelKind::kAlchemical:
            return "alchemical";
        case NonbondedKernelKind::kNone:
        default:
            return "none";
    }
}

ScaffoldForceSummary compute_scaffold_forces(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state) {
    const KernelDispatch& dispatch = host_preferred_kernel_dispatch();
    PairTileEnumerator pair_enumerator(
        force_plan_pair_cutoff_nm(model),
        kDefaultNeighborSkinNm,
        dispatch.tile_width,
        hpcmd::core::PairlistMode::kAuto,
        true);
    return compute_scaffold_forces(model, state, pair_enumerator, dispatch);
}

ScaffoldForceSummary compute_scaffold_forces(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    PairTileEnumerator& pair_enumerator) {
    return compute_scaffold_forces(
        model,
        state,
        pair_enumerator,
        dispatch_for_tile_width(pair_enumerator.tile_width()),
        1);
}

ScaffoldForceSummary compute_scaffold_forces(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    PairTileEnumerator& pair_enumerator,
    std::size_t team_threads) {
    return compute_scaffold_forces(
        model,
        state,
        pair_enumerator,
        dispatch_for_tile_width(pair_enumerator.tile_width()),
        team_threads);
}

ScaffoldForceSummary compute_scaffold_forces(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    PairTileEnumerator& pair_enumerator,
    const KernelDispatch& dispatch,
    std::size_t team_threads) {
    const auto total_begin = SteadyClock::now();
    const auto bond_begin = SteadyClock::now();
    const BondForceSummary bond = dispatch.compute_bond_forces(model, state);
    const auto bond_end = SteadyClock::now();
    const auto pairlist_begin = SteadyClock::now();
    const TilePairList& tile_pairs = pair_enumerator.tile_pairs(model, state);
    const auto pairlist_end = SteadyClock::now();
    const PairListMetrics pair_metrics = pair_enumerator.metrics();

    CgNonbondedForceSummary nonbonded;
    AlchemicalForceSummary alchemical;
    std::size_t dynamic_chunks = tile_pairs.empty() ? 0U : 1U;
    double imbalance_ratio = 1.0;
    double nonbonded_seconds = 0.0;
    double reduce_seconds = 0.0;
    std::size_t local_force_buffer_bytes = 0;
    const bool use_fused_hps_debye =
        !model.alchemical.enabled &&
        can_use_fused_hps_debye(model) &&
        dispatch.compute_hps_debye_fused_forces_range != nullptr;
    const NonbondedKernelKind nonbonded_kernel =
        model.alchemical.enabled
            ? NonbondedKernelKind::kAlchemical
            : (use_fused_hps_debye
                   ? NonbondedKernelKind::kFusedHpsDebye
                   : NonbondedKernelKind::kGenericCg);

    const std::size_t pair_workers = choose_pair_workers(team_threads, tile_pairs.size());
    if (pair_workers == 1) {
        (void)dispatch;
        const auto nonbonded_begin = SteadyClock::now();
        if (model.alchemical.enabled) {
            alchemical = compute_alchemical_forces(
                model,
                state,
                tile_pairs,
                pair_enumerator.tile_width());
        } else if (use_fused_hps_debye) {
            nonbonded = dispatch.compute_hps_debye_fused_forces_range(
                model,
                state,
                ForceBufferView{state.fx.data(), state.fy.data(), state.fz.data()},
                tile_pairs,
                0,
                tile_pairs.size(),
                true);
        } else {
            nonbonded = compute_cg_nonbonded_forces(
                model,
                state,
                tile_pairs,
                pair_enumerator.tile_width());
        }
        nonbonded_seconds = seconds_between(nonbonded_begin, SteadyClock::now());
    } else {
        const std::size_t padded = state.padded_count;
        static thread_local std::vector<LocalForceAccumulator> local_scratch;
        local_scratch.resize(pair_workers);
        std::vector<LocalForceAccumulator>& locals = local_scratch;
        for (LocalForceAccumulator& local : locals) {
            reset_local_accumulator(local, padded);
        }
        local_force_buffer_bytes = locals.size() * 3U * padded * sizeof(double);

        const std::size_t total_pairs = tile_pairs.size();
        const std::size_t chunk_size =
            guided_pair_chunk_size(total_pairs, pair_workers, pair_metrics.dense_tile_fraction);
        // Built once here rather than once per tile chunk inside the kernels.
        const CgNonbondedContext pair_context =
            use_fused_hps_debye ? CgNonbondedContext{} : make_cg_nonbonded_context(model);
        const AlchemicalTaggedSelection tagged =
            model.alchemical.enabled ? make_alchemical_tagged_selection(model) : AlchemicalTaggedSelection{};
        std::atomic<std::size_t> next_pair{0U};
        const auto nonbonded_begin = SteadyClock::now();
        run_replica_team(pair_workers, [&](std::size_t worker) {
            LocalForceAccumulator& local = locals[worker];
            const ForceBufferView local_forces{
                local.fx.data(),
                local.fy.data(),
                local.fz.data()};
            while (true) {
                const std::size_t begin = next_pair.fetch_add(chunk_size, std::memory_order_relaxed);
                if (begin >= total_pairs) {
                    break;
                }
                const std::size_t end = std::min(begin + chunk_size, total_pairs);
                if (model.alchemical.enabled) {
                    const AlchemicalForceSummary chunk = compute_alchemical_forces_range(
                        model,
                        state,
                        local_forces,
                        tile_pairs,
                        begin,
                        end,
                        pair_enumerator.tile_width(),
                        pair_context,
                        tagged);
                    merge_alchemical_summary(local.alchemical, chunk);
                } else if (use_fused_hps_debye) {
                    const CgNonbondedForceSummary chunk =
                        dispatch.compute_hps_debye_fused_forces_range(
                            model,
                            state,
                        local_forces,
                        tile_pairs,
                        begin,
                        end,
                        true);
                    merge_nonbonded_summary(local.nonbonded, chunk);
                } else {
                    const CgNonbondedForceSummary chunk = compute_cg_nonbonded_forces_range(
                        model,
                        state,
                        local_forces,
                        tile_pairs,
                        begin,
                        end,
                        pair_enumerator.tile_width(),
                        pair_context);
                    merge_nonbonded_summary(local.nonbonded, chunk);
                }
                local.pair_tiles += end - begin;
                local.particle_pairs += tile_range_particle_pair_count(tile_pairs, begin, end);
                ++local.chunks;
            }
        });
        nonbonded_seconds = seconds_between(nonbonded_begin, SteadyClock::now());

        dynamic_chunks = 0;
        for (const LocalForceAccumulator& local : locals) {
            if (model.alchemical.enabled) {
                merge_alchemical_summary(alchemical, local.alchemical);
            } else {
                merge_nonbonded_summary(nonbonded, local.nonbonded);
            }
            dynamic_chunks += local.chunks;
        }
        imbalance_ratio = load_imbalance_ratio(locals, pair_workers);

        const auto reduce_begin = SteadyClock::now();
        run_replica_team(pair_workers, [&](std::size_t worker) {
            const ParticleRange range = split_particles_evenly(0, padded, pair_workers, worker);
            for (std::size_t particle = range.begin; particle < range.end; ++particle) {
                double fx = 0.0;
                double fy = 0.0;
                double fz = 0.0;
                for (const LocalForceAccumulator& local : locals) {
                    fx += local.fx[particle];
                    fy += local.fy[particle];
                    fz += local.fz[particle];
                }
                state.fx[particle] += fx;
                state.fy[particle] += fy;
                state.fz[particle] += fz;
            }
        });
        reduce_seconds = seconds_between(reduce_begin, SteadyClock::now());
    }

    const auto max_force_begin = SteadyClock::now();
    const double max_force_norm = dispatch.compute_max_force_norm(model, state);
    reduce_seconds += seconds_between(max_force_begin, SteadyClock::now());

    ScaffoldForceSummary summary;
    summary.bond_potential_kjmol = bond.potential_energy_kjmol;
    summary.angle_potential_kjmol = bond.angle_potential_kjmol;
    summary.dihedral_potential_kjmol = bond.dihedral_potential_kjmol;
    summary.hps_potential_kjmol =
        model.alchemical.enabled ? alchemical.hps_potential_kjmol : nonbonded.hps_potential_kjmol;
    summary.debye_potential_kjmol =
        model.alchemical.enabled ? alchemical.debye_potential_kjmol : nonbonded.debye_potential_kjmol;
    summary.alchemical_enabled = model.alchemical.enabled;
    summary.alchemical_restraint_kjmol = alchemical.restraint_potential_kjmol;
    summary.alchemical_dhdl_elec_kjmol = alchemical.dhdl_elec_kjmol;
    summary.alchemical_dhdl_nb_kjmol = alchemical.dhdl_nb_kjmol;
    summary.alchemical_lambda_elec = model.alchemical.lambda_elec;
    summary.alchemical_lambda_nb = model.alchemical.lambda_nb;
    summary.alchemical_lambda_index = model.alchemical.lambda_index;
    summary.alchemical_tagged_particles = alchemical.tagged_particles;
    summary.potential_energy_kjmol =
        bond.potential_energy_kjmol +
        (model.alchemical.enabled ? alchemical.potential_energy_kjmol : nonbonded.potential_energy_kjmol);
    summary.max_force_norm = max_force_norm;
    summary.hps_pairs = model.alchemical.enabled ? alchemical.hps_pairs : nonbonded.hps_pairs;
    summary.debye_pairs = model.alchemical.enabled ? alchemical.debye_pairs : nonbonded.debye_pairs;
    summary.neighbor_tile_pairs = pair_metrics.tile_pairs;
    summary.neighbor_particle_pairs = pair_metrics.particle_pairs;
    summary.pair_dynamic_chunks = dynamic_chunks;
    summary.pair_task_imbalance_ratio = imbalance_ratio;
    summary.dense_pair_fraction = pair_metrics.dense_tile_fraction;
    summary.pairlist_seconds = seconds_between(pairlist_begin, pairlist_end);
    summary.bond_force_seconds = seconds_between(bond_begin, bond_end);
    summary.nonbonded_force_seconds = nonbonded_seconds;
    summary.force_reduce_seconds = reduce_seconds;
    summary.force_total_seconds = seconds_between(total_begin, SteadyClock::now());
    summary.force_core_seconds = std::max(0.0, summary.force_total_seconds - summary.pairlist_seconds);
    summary.pairlist_window_seconds = summary.pairlist_seconds;
    summary.pairlist_max_seconds = summary.pairlist_seconds;
    summary.pairlist_rebuilds = pair_metrics.rebuilt ? 1U : 0U;
    summary.pairlist_check_seconds = pair_metrics.check_seconds;
    summary.pairlist_rebuild_seconds = pair_metrics.rebuild_seconds;
    summary.pairlist_cell_seconds = pair_metrics.cell_seconds;
    summary.pairlist_scan_seconds = pair_metrics.scan_seconds;
    summary.pairlist_finalize_seconds = pair_metrics.finalize_seconds;
    summary.pairlist_sort_seconds = pair_metrics.sort_seconds;
    summary.pairlist_max_displacement_nm = pair_metrics.max_displacement_since_rebuild_nm;
    summary.pairlist_skin_nm = pair_metrics.skin_nm;
    summary.pairlist_build_kind = pair_metrics.build_kind;
    summary.pairs_per_second =
        nonbonded_seconds > 0.0
            ? static_cast<double>(pair_metrics.particle_pairs) / nonbonded_seconds
            : 0.0;
    summary.local_force_buffer_bytes = local_force_buffer_bytes;
    summary.nonbonded_kernel = nonbonded_kernel;
    summary.neighbor_list_rebuilt = pair_metrics.rebuilt;
    return summary;
}

ScaffoldForceSummary compute_scaffold_energy_only(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    const TilePairList& tile_pairs,
    std::size_t tile_width) {
    const BondForceSummary bond = compute_bond_energy_only(model, state);
    const CgNonbondedForceSummary nonbonded =
        model.alchemical.enabled
            ? CgNonbondedForceSummary{}
            : compute_cg_nonbonded_energy_only(model, state, tile_pairs, tile_width);
    const AlchemicalForceSummary alchemical =
        model.alchemical.enabled
            ? compute_alchemical_energy_only(model, state, tile_pairs, tile_width)
            : AlchemicalForceSummary{};

    ScaffoldForceSummary summary;
    summary.bond_potential_kjmol = bond.bond_potential_kjmol;
    summary.angle_potential_kjmol = bond.angle_potential_kjmol;
    summary.dihedral_potential_kjmol = bond.dihedral_potential_kjmol;
    summary.hps_potential_kjmol =
        model.alchemical.enabled ? alchemical.hps_potential_kjmol : nonbonded.hps_potential_kjmol;
    summary.debye_potential_kjmol =
        model.alchemical.enabled ? alchemical.debye_potential_kjmol : nonbonded.debye_potential_kjmol;
    summary.alchemical_enabled = model.alchemical.enabled;
    summary.alchemical_restraint_kjmol = alchemical.restraint_potential_kjmol;
    summary.alchemical_dhdl_elec_kjmol = alchemical.dhdl_elec_kjmol;
    summary.alchemical_dhdl_nb_kjmol = alchemical.dhdl_nb_kjmol;
    summary.alchemical_lambda_elec = model.alchemical.lambda_elec;
    summary.alchemical_lambda_nb = model.alchemical.lambda_nb;
    summary.alchemical_lambda_index = model.alchemical.lambda_index;
    summary.alchemical_tagged_particles = alchemical.tagged_particles;
    summary.potential_energy_kjmol =
        bond.potential_energy_kjmol +
        (model.alchemical.enabled ? alchemical.potential_energy_kjmol : nonbonded.potential_energy_kjmol);
    summary.hps_pairs = model.alchemical.enabled ? alchemical.hps_pairs : nonbonded.hps_pairs;
    summary.debye_pairs = model.alchemical.enabled ? alchemical.debye_pairs : nonbonded.debye_pairs;
    summary.neighbor_tile_pairs = tile_pairs.size();
    return summary;
}

ScaffoldForceSummary compute_scaffold_energy_only(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    const PairTileEnumerator& pair_enumerator) {
    const TilePairList& tile_pairs = pair_enumerator.cached_tile_pairs();
    ScaffoldForceSummary summary =
        compute_scaffold_energy_only(model, state, tile_pairs, pair_enumerator.tile_width());
    const PairListMetrics pair_metrics = pair_enumerator.metrics();
    summary.neighbor_particle_pairs = pair_metrics.particle_pairs;
    summary.dense_pair_fraction = pair_metrics.dense_tile_fraction;
    summary.neighbor_list_rebuilt = false;
    return summary;
}

ScaffoldForceSummary compute_scaffold_energy_only_with_nonbonded(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    const PairTileEnumerator& pair_enumerator,
    const CgNonbondedForceSummary& nonbonded) {
    if (model.alchemical.enabled) {
        throw std::runtime_error("Precomputed nonbonded energy only applies to non-alchemical models.");
    }
    const BondForceSummary bond = compute_bond_energy_only(model, state);
    ScaffoldForceSummary summary;
    summary.bond_potential_kjmol = bond.bond_potential_kjmol;
    summary.angle_potential_kjmol = bond.angle_potential_kjmol;
    summary.dihedral_potential_kjmol = bond.dihedral_potential_kjmol;
    summary.hps_potential_kjmol = nonbonded.hps_potential_kjmol;
    summary.debye_potential_kjmol = nonbonded.debye_potential_kjmol;
    summary.alchemical_enabled = false;
    summary.alchemical_lambda_elec = model.alchemical.lambda_elec;
    summary.alchemical_lambda_nb = model.alchemical.lambda_nb;
    summary.alchemical_lambda_index = model.alchemical.lambda_index;
    summary.potential_energy_kjmol = bond.potential_energy_kjmol + nonbonded.potential_energy_kjmol;
    summary.hps_pairs = nonbonded.hps_pairs;
    summary.debye_pairs = nonbonded.debye_pairs;
    summary.neighbor_tile_pairs = pair_enumerator.cached_tile_pairs().size();
    const PairListMetrics pair_metrics = pair_enumerator.metrics();
    summary.neighbor_particle_pairs = pair_metrics.particle_pairs;
    summary.dense_pair_fraction = pair_metrics.dense_tile_fraction;
    summary.neighbor_list_rebuilt = false;
    return summary;
}

}  // namespace hpcmd::md
