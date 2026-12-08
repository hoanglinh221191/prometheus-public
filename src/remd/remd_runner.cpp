#include "hpcmd/remd/remd_runner.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "hpcmd/exec/jthread_executor.hpp"
#include "hpcmd/exec/replica_plan.hpp"
#include "hpcmd/md/abf.hpp"
#include "hpcmd/md/cv.hpp"
#include "hpcmd/md/debye_exp_lut.hpp"
#include "hpcmd/md/finite_checks.hpp"
#include "hpcmd/md/force_registry.hpp"
#include "hpcmd/md/langevin_integrator.hpp"
#include "hpcmd/md/pair_enumerator.hpp"
#include "hpcmd/md/scaffold_forces.hpp"
#include "hpcmd/rng/pcg32.hpp"

namespace hpcmd::remd {
namespace {

using SteadyClock = std::chrono::steady_clock;

[[nodiscard]] double seconds_between(
    SteadyClock::time_point begin,
    SteadyClock::time_point end) noexcept {
    return std::chrono::duration<double>(end - begin).count();
}

struct RemdRuntimeTelemetry {
    double segment_wall_seconds = 0.0;
    double replica_work_seconds = 0.0;
    double wave_idle_seconds = 0.0;
    double exchange_wall_seconds = 0.0;
    double exchange_energy_only_seconds = 0.0;
    double matrix_wall_seconds = 0.0;
    double matrix_energy_only_seconds = 0.0;
    std::size_t exchange_energy_evaluations = 0;
    std::size_t matrix_energy_evaluations = 0;
    std::size_t matrix_blocks_written = 0;

    [[nodiscard]] double idle_fraction() const noexcept {
        const double capacity = replica_work_seconds + wave_idle_seconds;
        return capacity > 0.0 ? wave_idle_seconds / capacity : 0.0;
    }
};

struct MatrixEmissionStats {
    double wall_seconds = 0.0;
    double energy_only_seconds = 0.0;
    std::size_t energy_evaluations = 0;
    std::size_t blocks_written = 0;
};

struct ForceWindowAccumulator {
    std::size_t samples = 0;
    double pairlist_seconds = 0.0;
    double pairlist_max_seconds = 0.0;
    std::size_t pairlist_rebuilds = 0;
    double pairlist_check_seconds = 0.0;
    double pairlist_rebuild_seconds = 0.0;
    double pairlist_cell_seconds = 0.0;
    double pairlist_scan_seconds = 0.0;
    double pairlist_finalize_seconds = 0.0;
    double pairlist_sort_seconds = 0.0;
    double force_total_seconds = 0.0;
    double nonbonded_force_seconds = 0.0;
    double force_reduce_seconds = 0.0;
    double force_prepare_seconds = 0.0;
    double force_zero_seconds = 0.0;
    double barrier_seconds = 0.0;
    double integrator_seconds = 0.0;
    double thermostat_seconds = 0.0;
    double finite_check_seconds = 0.0;
    double energy_refresh_seconds = 0.0;
    double pairs_per_second = 0.0;
    double pairlist_max_displacement_nm = 0.0;

    void observe(const hpcmd::md::ScaffoldForceSummary& summary) noexcept {
        ++samples;
        pairlist_seconds += summary.pairlist_seconds;
        pairlist_max_seconds = std::max(pairlist_max_seconds, summary.pairlist_seconds);
        pairlist_rebuilds += summary.neighbor_list_rebuilt ? 1U : 0U;
        pairlist_check_seconds += summary.pairlist_check_seconds;
        pairlist_rebuild_seconds += summary.pairlist_rebuild_seconds;
        pairlist_cell_seconds += summary.pairlist_cell_seconds;
        pairlist_scan_seconds += summary.pairlist_scan_seconds;
        pairlist_finalize_seconds += summary.pairlist_finalize_seconds;
        pairlist_sort_seconds += summary.pairlist_sort_seconds;
        force_total_seconds += summary.force_total_seconds;
        nonbonded_force_seconds += summary.nonbonded_force_seconds;
        force_reduce_seconds += summary.force_reduce_seconds;
        force_prepare_seconds += summary.force_prepare_seconds;
        force_zero_seconds += summary.force_zero_seconds;
        barrier_seconds += summary.barrier_seconds;
        integrator_seconds += summary.integrator_seconds;
        thermostat_seconds += summary.thermostat_seconds;
        finite_check_seconds += summary.finite_check_seconds;
        energy_refresh_seconds += summary.energy_refresh_seconds;
        pairs_per_second += summary.pairs_per_second;
        pairlist_max_displacement_nm =
            std::max(pairlist_max_displacement_nm, summary.pairlist_max_displacement_nm);
    }

    void apply_to(hpcmd::md::ScaffoldForceSummary& summary) const noexcept {
        if (samples == 0) {
            return;
        }
        const double inv = 1.0 / static_cast<double>(samples);
        summary.pairlist_seconds = pairlist_seconds * inv;
        summary.pairlist_window_seconds = summary.pairlist_seconds;
        summary.pairlist_max_seconds = pairlist_max_seconds;
        summary.pairlist_rebuilds = pairlist_rebuilds;
        summary.neighbor_list_rebuilt = pairlist_rebuilds > 0;
        summary.pairlist_check_seconds = pairlist_check_seconds * inv;
        summary.pairlist_rebuild_seconds = pairlist_rebuild_seconds * inv;
        summary.pairlist_cell_seconds = pairlist_cell_seconds * inv;
        summary.pairlist_scan_seconds = pairlist_scan_seconds * inv;
        summary.pairlist_finalize_seconds = pairlist_finalize_seconds * inv;
        summary.pairlist_sort_seconds = pairlist_sort_seconds * inv;
        summary.force_total_seconds = force_total_seconds * inv;
        summary.force_core_seconds = std::max(0.0, summary.force_total_seconds - summary.pairlist_seconds);
        summary.nonbonded_force_seconds = nonbonded_force_seconds * inv;
        summary.force_reduce_seconds = force_reduce_seconds * inv;
        summary.force_prepare_seconds = force_prepare_seconds * inv;
        summary.force_zero_seconds = force_zero_seconds * inv;
        summary.barrier_seconds = barrier_seconds * inv;
        summary.integrator_seconds = integrator_seconds * inv;
        summary.thermostat_seconds = thermostat_seconds * inv;
        summary.finite_check_seconds = finite_check_seconds * inv;
        summary.energy_refresh_seconds = energy_refresh_seconds * inv;
        summary.pairs_per_second = pairs_per_second * inv;
        summary.pairlist_max_displacement_nm = pairlist_max_displacement_nm;
    }
};

[[nodiscard]] hpcmd::core::Model clone_model_for_runtime(
    const hpcmd::core::Model& source) {
    hpcmd::core::Model target;
    target.name = source.name;
    target.forcefield = source.forcefield;
    target.alchemical = source.alchemical;
    target.box = source.box;
    target.chain_count = source.chain_count;
    target.chain_offsets = source.chain_offsets;
    target.chain_species = source.chain_species;
    target.chain_assembly_ids = source.chain_assembly_ids;
    target.species = source.species;
    target.bonds = source.bonds;
    target.angles = source.angles;
    target.dihedrals = source.dihedrals;
    target.residue_names = source.residue_names;
    target.bead_names = source.bead_names;
    target.bond_kinds = source.bond_kinds;
    target.bond_group_ids = source.bond_group_ids;
    target.particle_residue_indices = source.particle_residue_indices;
    target.particle_domain_ids = source.particle_domain_ids;
    target.chain_labels = source.chain_labels;
    target.restraint_group_names = source.restraint_group_names;
    target.structure_source_files = source.structure_source_files;
    target.structure_source_hashes = source.structure_source_hashes;
    target.particles.resize(source.particle_count());
    const std::size_t padded = source.particles.padded_count;
    if (padded > 0) {
        std::memcpy(target.particles.mass.data(), source.particles.mass.data(), padded * sizeof(double));
        std::memcpy(target.particles.sigma.data(), source.particles.sigma.data(), padded * sizeof(double));
        std::memcpy(target.particles.hydropathy.data(), source.particles.hydropathy.data(), padded * sizeof(double));
        std::memcpy(target.particles.charge.data(), source.particles.charge.data(), padded * sizeof(double));
    }
    target.particles.type_id = source.particles.type_id;
    target.initial_state = hpcmd::md::clone_soa_state(source.initial_state);
    return target;
}

struct ReplicaRuntime {
    hpcmd::core::Model model{};
    hpcmd::core::SoAState state{};
    hpcmd::rng::Pcg32 rng{};
    hpcmd::md::PairTileEnumerator pair_enumerator;
    hpcmd::md::LangevinTeam team;
    hpcmd::md::ScaffoldForceSummary force_summary{};
    hpcmd::md::ThermoSample final_sample{};
    hpcmd::md::AbfState abf_state{};
    std::size_t walker_id = 0;

    ReplicaRuntime(
        const hpcmd::core::Model& base_model,
        const hpcmd::core::MdConfig& md_config,
        const hpcmd::md::KernelDispatch& dispatch,
        std::size_t team_threads)
        : model(clone_model_for_runtime(base_model)),
          pair_enumerator(
              hpcmd::md::force_plan_pair_cutoff_nm(this->model),
              md_config.pairlist_skin_nm,
              dispatch.tile_width,
              md_config.pairlist_mode,
              true),
          team(team_threads, dispatch) {}
};

void apply_hamiltonian_slot_to_model(
    const hpcmd::core::Model& base_model,
    const ReplicaExchangePlan& exchange_plan,
    const ReplicaExchangeSlot& slot,
    hpcmd::core::Model& target_model) {
    target_model.forcefield = base_model.forcefield;
    target_model.alchemical = base_model.alchemical;
    const HamiltonianState* hamiltonian = nullptr;
    if (slot.hamiltonian_state_id < exchange_plan.hamiltonian_states.size()) {
        hamiltonian = &exchange_plan.hamiltonian_states[slot.hamiltonian_state_id];
    }
    if (base_model.alchemical.enabled) {
        target_model.alchemical.enabled = true;
        target_model.alchemical.lambda_index = slot.lambda_index;
        target_model.alchemical.hamiltonian_state_id = slot.hamiltonian_state_id;
        target_model.alchemical.lambda_elec = hamiltonian == nullptr ? slot.lambda : hamiltonian->debye_scale;
        target_model.alchemical.lambda_nb = hamiltonian == nullptr ? slot.lambda : hamiltonian->hps_scale;
        return;
    }
    const double hps_scale = hamiltonian == nullptr ? slot.lambda : hamiltonian->hps_scale;
    const double debye_scale = hamiltonian == nullptr ? slot.lambda : hamiltonian->debye_scale;
    const double charge_scale = hamiltonian == nullptr ? std::sqrt(std::max(0.0, debye_scale))
                                                       : hamiltonian->charge_scale;

    target_model.forcefield.hps_epsilon_kjmol =
        base_model.forcefield.hps_epsilon_kjmol * hps_scale;
    for (std::size_t index = 0; index < target_model.forcefield.pair_overrides.size(); ++index) {
        const auto& base_override = base_model.forcefield.pair_overrides[index];
        auto& target_override = target_model.forcefield.pair_overrides[index];
        if (base_override.has_epsilon) {
            target_override.epsilon_kjmol = base_override.epsilon_kjmol * hps_scale;
        }
    }

    const std::size_t padded = base_model.particles.padded_count;
    for (std::size_t particle = 0; particle < padded; ++particle) {
        target_model.particles.charge[particle] =
            base_model.particles.charge[particle] * charge_scale;
    }
}

void apply_hamiltonian_slot_to_replica(
    const hpcmd::core::Model& base_model,
    const ReplicaExchangePlan& exchange_plan,
    std::size_t slot_index,
    ReplicaRuntime& replica) {
    if (slot_index >= exchange_plan.slots.size()) {
        throw std::runtime_error("Replica slot index is out of range.");
    }
    apply_hamiltonian_slot_to_model(
        base_model,
        exchange_plan,
        exchange_plan.slots[slot_index],
        replica.model);
}

[[nodiscard]] std::uint64_t replica_seed(std::uint64_t seed, std::size_t replica_index) noexcept {
    return seed + (static_cast<std::uint64_t>(replica_index) + 1ULL) * 0x9E3779B97F4A7C15ULL;
}

[[nodiscard]] std::uint64_t replica_stream(std::uint64_t seed, std::size_t replica_index) noexcept {
    return (seed ^ 0xD1B54A32D192ED03ULL) +
           (static_cast<std::uint64_t>(replica_index) + 1ULL) * 0xBF58476D1CE4E5B9ULL;
}

void emit_replica_sample(
    const RemdThermoCallback& on_sample,
    std::size_t replica_index,
    const ReplicaExchangePlan& exchange_plan,
    std::size_t walker_id,
    const hpcmd::md::ThermoSample& sample) {
    if (!on_sample) {
        return;
    }

    on_sample(ReplicaThermoSample{
        replica_index,
        replica_index,
        walker_id,
        exchange_plan.slots[replica_index].lambda_index,
        exchange_plan.slots[replica_index].hamiltonian_state_id,
        exchange_plan.slots[replica_index].temperature_k,
        exchange_plan.slots[replica_index].lambda,
        sample});
}

void scale_velocities(
    hpcmd::core::SoAState& state,
    double velocity_scale) {
    if (velocity_scale == 1.0) {
        return;
    }
    for (std::size_t i = 0; i < state.padded_count; ++i) {
        state.vx[i] *= velocity_scale;
        state.vy[i] *= velocity_scale;
        state.vz[i] *= velocity_scale;
    }
}

[[nodiscard]] bool should_run_finite_check(
    std::size_t local_step,
    std::size_t segment_steps,
    std::size_t global_step,
    std::size_t interval_steps,
    hpcmd::core::MdFastMode fast_mode) noexcept {
    if (fast_mode == hpcmd::core::MdFastMode::kOff || interval_steps <= 1U) {
        return true;
    }
    if (local_step + 1U >= segment_steps) {
        return true;
    }
    return interval_steps > 0U && (global_step % interval_steps) == 0U;
}

void run_replica_steps(
    ReplicaRuntime& replica,
    const hpcmd::md::LangevinStepConfig& step_config,
    const hpcmd::core::MdConfig& md_config,
    std::size_t steps,
    std::size_t replica_index,
    std::size_t starting_global_step,
    std::string_view phase_label) {
    ForceWindowAccumulator force_window;
    for (std::size_t local_step = 0; local_step < steps; ++local_step) {
        const std::size_t global_step = starting_global_step + local_step + 1U;
        const bool run_finite_check =
            should_run_finite_check(
                local_step,
                steps,
                global_step,
                md_config.finite_check_interval_steps,
                md_config.fast_mode);
        replica.team.advance_step(
            replica.model,
            replica.state,
            step_config,
            replica.rng,
            replica.pair_enumerator,
            replica.force_summary,
            run_finite_check
                ? hpcmd::md::ForceEvaluationMode::kForcesWithMax
                : hpcmd::md::ForceEvaluationMode::kForcesOnly);

        const bool force_summary_bad =
            !std::isfinite(replica.force_summary.max_force_norm) ||
            !std::isfinite(replica.force_summary.potential_energy_kjmol);
        if (force_summary_bad || run_finite_check) {
            const auto finite_begin = SteadyClock::now();
            const auto check = hpcmd::md::check_state_finite(replica.model, replica.state);
            replica.force_summary.finite_check_seconds +=
                seconds_between(finite_begin, SteadyClock::now());
            if (!check.ok || force_summary_bad) {
                throw std::runtime_error(
                    (check.ok ? std::string("Non-finite force/energy summary") : check.message) +
                    " during REMD " + std::string(phase_label) +
                    " replica " + std::to_string(replica_index) +
                    " step " + std::to_string(global_step));
            }
        }
        force_window.observe(replica.force_summary);
    }
    force_window.apply_to(replica.force_summary);
}

void merge_energy_only_summary(
    hpcmd::md::ScaffoldForceSummary& force_summary,
    const hpcmd::md::ScaffoldForceSummary& energy_summary) noexcept {
    force_summary.bond_potential_kjmol = energy_summary.bond_potential_kjmol;
    force_summary.angle_potential_kjmol = energy_summary.angle_potential_kjmol;
    force_summary.dihedral_potential_kjmol = energy_summary.dihedral_potential_kjmol;
    force_summary.hps_potential_kjmol = energy_summary.hps_potential_kjmol;
    force_summary.debye_potential_kjmol = energy_summary.debye_potential_kjmol;
    force_summary.alchemical_restraint_kjmol = energy_summary.alchemical_restraint_kjmol;
    force_summary.alchemical_dhdl_elec_kjmol = energy_summary.alchemical_dhdl_elec_kjmol;
    force_summary.alchemical_dhdl_nb_kjmol = energy_summary.alchemical_dhdl_nb_kjmol;
    force_summary.alchemical_lambda_elec = energy_summary.alchemical_lambda_elec;
    force_summary.alchemical_lambda_nb = energy_summary.alchemical_lambda_nb;
    force_summary.alchemical_lambda_index = energy_summary.alchemical_lambda_index;
    force_summary.alchemical_tagged_particles = energy_summary.alchemical_tagged_particles;
    force_summary.alchemical_enabled = energy_summary.alchemical_enabled;
    force_summary.potential_energy_kjmol = energy_summary.potential_energy_kjmol;
    force_summary.cv_enabled = energy_summary.cv_enabled;
    force_summary.cv_kind = energy_summary.cv_kind;
    force_summary.bias_enabled = energy_summary.bias_enabled;
    force_summary.bias_kind = energy_summary.bias_kind;
    force_summary.cv_chain = energy_summary.cv_chain;
    force_summary.cv_axis = energy_summary.cv_axis;
    force_summary.cv_center_nm = energy_summary.cv_center_nm;
    force_summary.cv_value_nm = energy_summary.cv_value_nm;
    force_summary.bias_center_nm = energy_summary.bias_center_nm;
    force_summary.bias_half_width_nm = energy_summary.bias_half_width_nm;
    force_summary.bias_k_kjmol_nm2 = energy_summary.bias_k_kjmol_nm2;
    force_summary.bias_energy_kjmol = energy_summary.bias_energy_kjmol;
    force_summary.bias_force_kjmol_per_nm = energy_summary.bias_force_kjmol_per_nm;
}

void refresh_replica_energy_only(
    ReplicaRuntime& replica,
    const hpcmd::core::CvConfig& cv_config,
    const hpcmd::core::BiasConfig& bias_config) {
    const auto begin = SteadyClock::now();
    // The replica's team threads idle between segments; they split the nonbonded sum.
    hpcmd::md::ScaffoldForceSummary energy_summary =
        replica.model.alchemical.enabled
            ? hpcmd::md::compute_scaffold_energy_only(
                  replica.model,
                  replica.state,
                  replica.pair_enumerator)
            : hpcmd::md::compute_scaffold_energy_only_with_nonbonded(
                  replica.model,
                  replica.state,
                  replica.pair_enumerator,
                  replica.team.compute_nonbonded_energy_only(
                      replica.model,
                      replica.state,
                      replica.pair_enumerator.cached_tile_pairs(),
                      replica.pair_enumerator.tile_width()));
    const auto cv_bias =
        hpcmd::md::evaluate_cv_bias(replica.model, replica.state, cv_config, bias_config);
    hpcmd::md::apply_cv_bias_evaluation_to_summary(cv_bias, energy_summary);
    merge_energy_only_summary(replica.force_summary, energy_summary);
    replica.force_summary.energy_refresh_seconds =
        seconds_between(begin, SteadyClock::now());
}

void refresh_all_replica_energies(
    const hpcmd::exec::ReplicaExecutionPlan& plan,
    hpcmd::exec::JThreadExecutor& executor,
    std::vector<ReplicaRuntime>& replicas,
    const hpcmd::core::CvConfig& cv_config,
    const hpcmd::core::BiasConfig& bias_config) {
    std::atomic<std::size_t> next_replica{0U};
    const std::size_t worker_slots = std::min(plan.active_replicas, replicas.size());
    executor.parallel_for(
        0,
        worker_slots,
        [&](hpcmd::exec::IndexRange range) {
            for (std::size_t worker_slot = range.begin; worker_slot < range.end; ++worker_slot) {
                (void)worker_slot;
                while (true) {
                    const std::size_t replica_index =
                        next_replica.fetch_add(1U, std::memory_order_relaxed);
                    if (replica_index >= replicas.size()) {
                        break;
                    }
                    refresh_replica_energy_only(replicas[replica_index], cv_config, bias_config);
                }
            }
        });
}

void run_segment_for_all_replicas(
    const hpcmd::core::RunConfig& run_config,
    const hpcmd::exec::ReplicaExecutionPlan& plan,
    hpcmd::exec::JThreadExecutor& executor,
    const ReplicaExchangePlan& exchange_plan,
    std::vector<ReplicaRuntime>& replicas,
    std::size_t steps,
    std::size_t starting_global_step,
    std::string_view phase_label,
    double collision_rate_ps,
    RemdRuntimeTelemetry& telemetry) {
    const auto segment_begin = SteadyClock::now();
    std::atomic<std::size_t> next_replica{0U};
    const std::size_t worker_slots = std::min(plan.active_replicas, replicas.size());
    std::vector<double> replica_seconds(replicas.size(), 0.0);
    executor.parallel_for(
        0,
        worker_slots,
        [&](hpcmd::exec::IndexRange range) {
            for (std::size_t worker_slot = range.begin; worker_slot < range.end; ++worker_slot) {
                (void)worker_slot;
                while (true) {
                    const std::size_t replica_index =
                        next_replica.fetch_add(1U, std::memory_order_relaxed);
                    if (replica_index >= replicas.size()) {
                        break;
                    }
                    const hpcmd::md::LangevinStepConfig step_config{
                        run_config.md.timestep_fs * 0.001,
                        collision_rate_ps,
                        exchange_plan.slots[replica_index].temperature_k,
                        plan.team_threads,
                        run_config.md.integrator,
                        run_config.md.fast_mode,
                        run_config.md.force_accumulation,
                        run_config.md.reduction_policy,
                        run_config.md.force_buffer_touch_threshold,
                        run_config.cv,
                        run_config.bias,
                        run_config.abf,
                        run_config.bias.kind == hpcmd::core::BiasKind::kAbf
                            ? &replicas[replica_index].abf_state
                            : nullptr};
                    const auto replica_begin = SteadyClock::now();
                    run_replica_steps(
                        replicas[replica_index],
                        step_config,
                        run_config.md,
                        steps,
                        replica_index,
                        starting_global_step,
                        phase_label);
                    replica_seconds[replica_index] = seconds_between(replica_begin, SteadyClock::now());
                }
            }
        });
    const double segment_seconds = seconds_between(segment_begin, SteadyClock::now());
    double work_seconds = 0.0;
    for (double value : replica_seconds) {
        work_seconds += value;
    }
    const double capacity_seconds = static_cast<double>(std::max<std::size_t>(1U, worker_slots)) * segment_seconds;
    telemetry.segment_wall_seconds += segment_seconds;
    telemetry.replica_work_seconds += work_seconds;
    telemetry.wave_idle_seconds += std::max(0.0, capacity_seconds - work_seconds);
}

[[nodiscard]] std::size_t steps_until_next_checkpoint(
    std::size_t completed_steps,
    std::size_t checkpoint_interval_steps) noexcept {
    if (checkpoint_interval_steps == 0) {
        return std::numeric_limits<std::size_t>::max();
    }
    const std::size_t offset = completed_steps % checkpoint_interval_steps;
    return offset == 0 ? checkpoint_interval_steps : checkpoint_interval_steps - offset;
}

[[nodiscard]] bool checkpoint_due(
    std::size_t completed_steps,
    std::size_t checkpoint_interval_steps) noexcept {
    return
        checkpoint_interval_steps > 0 &&
        completed_steps > 0 &&
        completed_steps % checkpoint_interval_steps == 0;
}

void emit_checkpoint(
    const ReplicaExchangePlan& exchange_plan,
    const WalkerAssignment& walker_assignment,
    const std::vector<ReplicaRuntime>& replicas,
    std::size_t warmup_steps_completed,
    std::size_t production_steps_completed,
    std::size_t iterations_completed,
    double elapsed_time_ps,
    const hpcmd::rng::Pcg32& exchange_rng,
    const hpcmd::md::KernelDispatch& dispatch,
    const RemdCheckpointCallback& on_checkpoint) {
    if (!on_checkpoint) {
        return;
    }

    RemdCheckpointView checkpoint;
    checkpoint.warmup_steps_completed = warmup_steps_completed;
    checkpoint.production_steps_completed = production_steps_completed;
    checkpoint.iterations_completed = iterations_completed;
    checkpoint.time_ps = elapsed_time_ps;
    checkpoint.exchange_rng_state = exchange_rng.state();
    checkpoint.exchange_rng_stream = exchange_rng.stream();
    checkpoint.slot_to_walker = walker_assignment.slot_to_walker();
    checkpoint.walker_to_slot = walker_assignment.walker_to_slot();
    checkpoint.replicas.reserve(replicas.size());

    const std::size_t global_step = warmup_steps_completed + production_steps_completed;
    for (std::size_t replica_index = 0; replica_index < replicas.size(); ++replica_index) {
        const auto sample = hpcmd::md::build_thermo_sample(
            replicas[replica_index].model,
            replicas[replica_index].state,
            replicas[replica_index].force_summary,
            dispatch,
            production_steps_completed == 0 ? hpcmd::md::ThermoPhase::kWarmup
                                            : hpcmd::md::ThermoPhase::kProduction,
            global_step,
            iterations_completed,
            elapsed_time_ps);
        checkpoint.replicas.push_back(RemdReplicaCheckpointView{
            replica_index,
            replica_index,
            replicas[replica_index].walker_id,
            exchange_plan.slots[replica_index].temperature_k,
            sample.potential_energy_kjmol,
            sample.temperature_k,
            &replicas[replica_index].state,
            replicas[replica_index].rng.state(),
            replicas[replica_index].rng.stream()});
    }

    on_checkpoint(checkpoint);
}

void refresh_replica_after_exchange(
    std::vector<ReplicaRuntime>& replicas,
    std::size_t replica_index,
    hpcmd::md::ThermoPhase phase,
    std::size_t global_step,
    std::size_t iteration,
    double elapsed_time_ps,
    const hpcmd::md::KernelDispatch& dispatch,
    const hpcmd::core::CvConfig& cv_config,
    const hpcmd::core::BiasConfig& bias_config) {
    replicas[replica_index].team.compute_forces(
        replicas[replica_index].model,
        replicas[replica_index].state,
        replicas[replica_index].pair_enumerator,
        replicas[replica_index].force_summary,
        hpcmd::md::ForceEvaluationMode::kFull,
        cv_config,
        bias_config);

    const auto finite_begin = SteadyClock::now();
    const auto check = hpcmd::md::check_state_finite(replicas[replica_index].model, replicas[replica_index].state);
    replicas[replica_index].force_summary.finite_check_seconds +=
        seconds_between(finite_begin, SteadyClock::now());
    if (!check.ok) {
        throw std::runtime_error(
            check.message + " during REMD exchange replica " + std::to_string(replica_index));
    }

    replicas[replica_index].final_sample = hpcmd::md::build_thermo_sample(
        replicas[replica_index].model,
        replicas[replica_index].state,
        replicas[replica_index].force_summary,
        dispatch,
        phase,
        global_step,
        iteration,
        elapsed_time_ps);
}

[[nodiscard]] double compute_cross_potential_energy_kjmol(
    const hpcmd::core::Model& target_slot_model,
    const ReplicaRuntime& source_replica,
    const hpcmd::core::CvConfig& cv_config,
    const hpcmd::core::BiasConfig& bias_config) {
    if (!source_replica.pair_enumerator.has_cached_tile_pairs()) {
        throw std::runtime_error("HREX cross-evaluation requires an existing pairlist cache.");
    }
    hpcmd::md::ScaffoldForceSummary summary = hpcmd::md::compute_scaffold_energy_only(
        target_slot_model,
        source_replica.state,
        source_replica.pair_enumerator);
    const auto cv_bias =
        hpcmd::md::evaluate_cv_bias(target_slot_model, source_replica.state, cv_config, bias_config);
    hpcmd::md::apply_cv_bias_evaluation_to_summary(cv_bias, summary);
    return summary.potential_energy_kjmol;
}

[[nodiscard]] bool should_emit_reduced_potential_matrix_blocks(
    const hpcmd::core::RunConfig& run_config,
    const ReplicaExchangePlan& exchange_plan) noexcept {
    if (exchange_plan.slots.size() < 2U) {
        return false;
    }
    if (run_config.alchemical.enabled || exchange_plan.lambda_count > 1U) {
        return true;
    }
    return run_config.remd.exchange_mode != hpcmd::core::ExchangeMode::kTemperature;
}

[[nodiscard]] MatrixEmissionStats emit_reduced_potential_matrix_blocks(
    const RemdReducedPotentialMatrixCallback& on_reduced_potential_matrix,
    const ReplicaExchangePlan& exchange_plan,
    const std::vector<ReplicaRuntime>& replicas,
    const std::vector<double>& potential_by_slot,
    std::size_t global_step,
    std::size_t iteration,
    double elapsed_time_ps,
    const hpcmd::core::CvConfig& cv_config,
    const hpcmd::core::BiasConfig& bias_config) {
    MatrixEmissionStats stats;
    if (!on_reduced_potential_matrix) {
        return stats;
    }
    const auto wall_begin = SteadyClock::now();
    const std::size_t state_count = exchange_plan.slots.size();
    const std::size_t sweep = iteration == 0U ? 0U : iteration - 1U;
    for (std::size_t configuration_slot = 0; configuration_slot < replicas.size(); ++configuration_slot) {
        const auto& sampled_slot = exchange_plan.slots[configuration_slot];
        ReducedPotentialMatrixBlockView block;
        block.step = global_step;
        block.iteration = iteration;
        block.sweep = sweep;
        block.configuration_slot = configuration_slot;
        block.configuration_walker_id = replicas[configuration_slot].walker_id;
        block.temperature_index = sampled_slot.temperature_index;
        block.lambda_index = sampled_slot.lambda_index;
        block.hamiltonian_state_id = sampled_slot.hamiltonian_state_id;
        block.time_ps = elapsed_time_ps;
        block.sampled_temperature_k = sampled_slot.temperature_k;
        block.sampled_lambda = sampled_slot.lambda;
        block.target_temperature_index.reserve(state_count);
        block.target_lambda_index.reserve(state_count);
        block.target_hamiltonian_state_id.reserve(state_count);
        block.target_temperature_k.reserve(state_count);
        block.target_lambda.reserve(state_count);
        block.beta_mol_per_kj.reserve(state_count);
        block.potential_kjmol.reserve(state_count);
        block.reduced_potential.reserve(state_count);
        for (std::size_t target_slot = 0; target_slot < state_count; ++target_slot) {
            const auto& target = exchange_plan.slots[target_slot];
            double potential = potential_by_slot[configuration_slot];
            if (target_slot != configuration_slot) {
                const auto energy_begin = SteadyClock::now();
                potential = compute_cross_potential_energy_kjmol(
                    replicas[target_slot].model,
                    replicas[configuration_slot],
                    cv_config,
                    bias_config);
                stats.energy_only_seconds += seconds_between(energy_begin, SteadyClock::now());
                ++stats.energy_evaluations;
            }
            const double beta = target_slot < exchange_plan.ladder.beta_mol_per_kj.size()
                ? exchange_plan.ladder.beta_mol_per_kj[target_slot]
                : (target.temperature_k > 0.0
                       ? 1.0 / (kGasConstantKjMolK * target.temperature_k)
                       : 0.0);
            block.target_temperature_index.push_back(target.temperature_index);
            block.target_lambda_index.push_back(target.lambda_index);
            block.target_hamiltonian_state_id.push_back(target.hamiltonian_state_id);
            block.target_temperature_k.push_back(target.temperature_k);
            block.target_lambda.push_back(target.lambda);
            block.beta_mol_per_kj.push_back(beta);
            block.potential_kjmol.push_back(potential);
            block.reduced_potential.push_back(beta * potential);
        }
        on_reduced_potential_matrix(block);
        ++stats.blocks_written;
    }
    stats.wall_seconds = seconds_between(wall_begin, SteadyClock::now());
    return stats;
}

void validate_continuation_shape(
    const hpcmd::core::Model& model,
    const RemdContinuationState& continuation,
    std::size_t replica_count,
    std::size_t target_warmup_steps,
    std::size_t target_production_steps,
    std::size_t steps_per_iteration) {
    if (continuation.replicas.size() != replica_count ||
        continuation.slot_to_walker.size() != replica_count ||
        continuation.walker_to_slot.size() != replica_count) {
        throw std::runtime_error("REMD restart replica count does not match the requested run config.");
    }
    if (continuation.warmup_steps_completed > target_warmup_steps) {
        throw std::runtime_error("REMD restart warmup step exceeds requested warmup length.");
    }
    if (continuation.production_steps_completed > target_production_steps) {
        throw std::runtime_error("REMD restart production step exceeds requested run length.");
    }
    if (continuation.iterations_completed != continuation.production_steps_completed / steps_per_iteration) {
        throw std::runtime_error("REMD restart iteration count does not match production steps.");
    }
    if (continuation.warmup_steps_completed < target_warmup_steps &&
        continuation.production_steps_completed != 0) {
        throw std::runtime_error("REMD restart cannot resume production before warmup is complete.");
    }
    if (continuation.warmup_steps_completed == target_warmup_steps &&
        continuation.production_steps_completed == target_production_steps) {
        throw std::runtime_error("REMD restart already reached the requested simulation length.");
    }

    std::vector<bool> seen(replica_count, false);
    for (const RemdReplicaContinuationState& replica : continuation.replicas) {
        if (replica.replica_index >= replica_count || seen[replica.replica_index]) {
            throw std::runtime_error("REMD restart replica records are not a permutation.");
        }
        seen[replica.replica_index] = true;
        if (replica.temperature_index != replica.replica_index) {
            throw std::runtime_error("REMD restart slot record must keep replica and temperature indices aligned.");
        }
        if (replica.walker_id >= replica_count) {
            throw std::runtime_error("REMD restart walker id is out of range.");
        }
        if (replica.state.particle_count != model.particle_count()) {
            throw std::runtime_error("REMD restart state particle count does not match the loaded model.");
        }
    }
}

}  // namespace

void validate_remd_forcefield_compatibility(
    const hpcmd::core::Model& model,
    const hpcmd::core::RunConfig& run_config) {
    if (model.forcefield.model != "mpipi") {
        return;
    }
    const bool supported_alchemical =
        run_config.remd.ensemble == hpcmd::core::EnsembleKind::kAlchemicalHrex ||
        run_config.remd.ensemble == hpcmd::core::EnsembleKind::kExpandedAlchemy ||
        run_config.remd.ensemble == hpcmd::core::EnsembleKind::kTemperatureLambdaAlchemy;
    if (run_config.remd.ensemble != hpcmd::core::EnsembleKind::kSingle &&
        run_config.remd.ensemble != hpcmd::core::EnsembleKind::kTemperatureRemd &&
        !supported_alchemical) {
        throw std::runtime_error(
            "Mpipi2021 supports single MD, temperature REMD, and alchemical FE ensembles only; "
            "REST2 and generic Hamiltonian scaling are not supported.");
    }
}

RemdRunResult run_remd_impl(
    const hpcmd::core::Model& model,
    const hpcmd::core::RunConfig& run_config,
    const RemdContinuationState* continuation,
    const RemdThermoCallback& on_sample,
    const RemdExchangeCallback& on_exchange,
    const RemdFrameCallback& on_frame,
    const RemdCheckpointCallback& on_checkpoint,
    const RemdReducedPotentialMatrixCallback& on_reduced_potential_matrix) {
    validate_remd_forcefield_compatibility(model, run_config);
    hpcmd::md::set_debye_exp_mode(run_config.md.debye_exp_mode);
    if (model.particle_count() == 0) {
        throw std::runtime_error("Cannot run REMD on an empty model.");
    }
    if (run_config.remd.replicas == 0) {
        throw std::runtime_error("Cannot run REMD with zero replicas.");
    }

    const std::size_t replica_count = run_config.remd.replicas;
    const std::size_t target_warmup_steps = run_config.md.warmup_steps;
    const std::size_t steps_per_iteration = std::max<std::size_t>(1, run_config.md.steps_per_iteration);
    const std::size_t target_iterations = std::max<std::size_t>(1, run_config.remd.iterations);
    const std::size_t target_production_steps = target_iterations * steps_per_iteration;
    const double dt_ps = run_config.md.timestep_fs * 0.001;
    const auto plan = hpcmd::exec::build_replica_execution_plan(run_config.runtime, run_config.remd);
    const hpcmd::md::KernelDispatch& dispatch =
        hpcmd::md::resolve_kernel_dispatch(run_config.runtime.resolved_simd_backend);
    hpcmd::exec::JThreadExecutor executor(plan.active_replicas, run_config.runtime);

    RemdRunResult result;
    result.replicas = replica_count;
    RemdRuntimeTelemetry telemetry;
    const ReplicaExchangePlan exchange_plan = make_replica_exchange_plan(run_config.remd);
    const bool emit_matrix_blocks =
        on_reduced_potential_matrix &&
        should_emit_reduced_potential_matrix_blocks(run_config, exchange_plan);
    result.ladder = exchange_plan.ladder;
    result.walker_assignment.reset(replica_count);
    std::vector<ReplicaRuntime> replicas;
    replicas.reserve(replica_count);
    for (std::size_t replica_index = 0; replica_index < replica_count; ++replica_index) {
        replicas.emplace_back(model, run_config.md, dispatch, plan.team_threads);
        if (run_config.bias.kind == hpcmd::core::BiasKind::kAbf) {
            replicas.back().abf_state = hpcmd::md::AbfState::from_config(run_config.abf);
        }
    }
    std::size_t warmup_steps_completed = 0;
    std::size_t production_steps_completed = 0;
    std::size_t iterations_completed = 0;
    double elapsed_time_ps = 0.0;
    hpcmd::rng::Pcg32 exchange_rng;

    if (continuation == nullptr) {
        hpcmd::core::SoAState minimized_state = hpcmd::md::clone_soa_state(model.initial_state);
        result.minimization =
            hpcmd::md::run_steepest_descent_minimizer(
                model,
                minimized_state,
                run_config.md,
                dispatch,
                plan.team_threads);

        for (std::size_t replica_index = 0; replica_index < replica_count; ++replica_index) {
            apply_hamiltonian_slot_to_replica(model, exchange_plan, replica_index, replicas[replica_index]);
            replicas[replica_index].state = hpcmd::md::clone_soa_state(minimized_state);
            if (run_config.md.initial_velocities == hpcmd::core::InitialVelocityKind::kMaxwellBoltzmann) {
                hpcmd::md::assign_maxwell_boltzmann_velocities(
                    replicas[replica_index].model,
                    replicas[replica_index].state,
                    exchange_plan.slots[replica_index].temperature_k,
                    run_config.runtime.seed,
                    replica_index);
            }
            replicas[replica_index].walker_id = replica_index;
            replicas[replica_index].rng.seed(
                replica_seed(run_config.runtime.seed, replica_index),
                replica_stream(run_config.runtime.seed, replica_index));
            replicas[replica_index].team.compute_forces(
                replicas[replica_index].model,
                replicas[replica_index].state,
                replicas[replica_index].pair_enumerator,
                replicas[replica_index].force_summary,
                hpcmd::md::ForceEvaluationMode::kFull,
                run_config.cv,
                run_config.bias);

            const auto initial_check =
                hpcmd::md::check_state_finite(replicas[replica_index].model, replicas[replica_index].state);
            if (!initial_check.ok) {
                throw std::runtime_error(
                    initial_check.message + " during REMD initialization replica " +
                    std::to_string(replica_index));
            }
        }

        exchange_rng.seed(
            run_config.runtime.seed ^ 0xA5A5A5A5A5A5A5A5ULL,
            run_config.runtime.seed ^ 0x5A5A5A5A5A5A5A5AULL);
    } else {
        validate_continuation_shape(
            model,
            *continuation,
            replica_count,
            target_warmup_steps,
            target_production_steps,
            steps_per_iteration);
        result.walker_assignment.restore(
            continuation->slot_to_walker,
            continuation->walker_to_slot);
        warmup_steps_completed = continuation->warmup_steps_completed;
        production_steps_completed = continuation->production_steps_completed;
        iterations_completed = continuation->iterations_completed;
        elapsed_time_ps = continuation->time_ps;
        exchange_rng.restore_state(
            continuation->exchange_rng_state,
            continuation->exchange_rng_stream);

        for (const RemdReplicaContinuationState& replica : continuation->replicas) {
            const std::size_t replica_index = replica.replica_index;
            if (result.walker_assignment.walker_for_slot(replica_index) != replica.walker_id ||
                result.walker_assignment.slot_for_walker(replica.walker_id) != replica_index) {
                throw std::runtime_error("REMD restart replica record disagrees with walker assignment map.");
            }
            if (std::abs(replica.target_temperature_k - result.ladder.temperatures_k[replica_index]) >
                std::max(1.0e-9, std::abs(result.ladder.temperatures_k[replica_index]) * 1.0e-12)) {
                throw std::runtime_error("REMD restart target temperature disagrees with slot ladder.");
            }
            replicas[replica_index].state = hpcmd::md::clone_soa_state(replica.state);
            replicas[replica_index].walker_id = replica.walker_id;
            replicas[replica_index].rng.restore_state(replica.rng_state, replica.rng_stream);
            apply_hamiltonian_slot_to_replica(model, exchange_plan, replica_index, replicas[replica_index]);
            if (run_config.bias.kind == hpcmd::core::BiasKind::kAbf) {
                for (const auto& bin : replica.abf_bins) {
                    replicas[replica_index].abf_state.restore_bin(
                        bin,
                        replica.abf_total_samples,
                        replica.abf_out_of_range_samples);
                }
            }
            replicas[replica_index].team.compute_forces(
                replicas[replica_index].model,
                replicas[replica_index].state,
                replicas[replica_index].pair_enumerator,
                replicas[replica_index].force_summary,
                hpcmd::md::ForceEvaluationMode::kFull,
                run_config.cv,
                run_config.bias);

            const auto resume_check =
                hpcmd::md::check_state_finite(replicas[replica_index].model, replicas[replica_index].state);
            if (!resume_check.ok) {
                throw std::runtime_error(
                    resume_check.message + " during REMD resume replica " +
                    std::to_string(replica_index));
            }
        }
    }

    result.warmup_steps_completed = warmup_steps_completed;
    result.production_steps_completed = production_steps_completed;
    result.iterations_completed = iterations_completed;
    const std::size_t initial_warmup_steps_completed = warmup_steps_completed;
    for (std::size_t replica_index = 0; replica_index < replica_count; ++replica_index) {
        replicas[replica_index].final_sample = hpcmd::md::build_thermo_sample(
            replicas[replica_index].model,
            replicas[replica_index].state,
            replicas[replica_index].force_summary,
            dispatch,
            hpcmd::md::ThermoPhase::kInitial,
            warmup_steps_completed + production_steps_completed,
            iterations_completed,
            elapsed_time_ps);
        emit_replica_sample(
            on_sample,
            replica_index,
            exchange_plan,
            replicas[replica_index].walker_id,
            replicas[replica_index].final_sample);
    }

    while (warmup_steps_completed < target_warmup_steps) {
        const std::size_t total_completed = warmup_steps_completed + production_steps_completed;
        const std::size_t remaining_warmup = target_warmup_steps - warmup_steps_completed;
        const std::size_t checkpoint_budget =
            steps_until_next_checkpoint(total_completed, run_config.md.checkpoint_interval_steps);
        const std::size_t segment_steps = std::min(remaining_warmup, checkpoint_budget);
        run_segment_for_all_replicas(
            run_config,
            plan,
            executor,
            exchange_plan,
            replicas,
            segment_steps,
            total_completed,
            "warmup",
            hpcmd::core::warmup_collision_rate_ps(run_config.md),
            telemetry);
        warmup_steps_completed += segment_steps;
        result.warmup_steps_completed = warmup_steps_completed;
        elapsed_time_ps = static_cast<double>(warmup_steps_completed + production_steps_completed) * dt_ps;
        refresh_all_replica_energies(plan, executor, replicas, run_config.cv, run_config.bias);
        if (checkpoint_due(
                warmup_steps_completed + production_steps_completed,
                run_config.md.checkpoint_interval_steps)) {
            emit_checkpoint(
                exchange_plan,
                result.walker_assignment,
                replicas,
                warmup_steps_completed,
                production_steps_completed,
                iterations_completed,
                elapsed_time_ps,
                exchange_rng,
                dispatch,
                on_checkpoint);
        }
    }

    if (production_steps_completed == 0) {
        for (std::size_t replica_index = 0; replica_index < replica_count; ++replica_index) {
            replicas[replica_index].final_sample = hpcmd::md::build_thermo_sample(
                replicas[replica_index].model,
                replicas[replica_index].state,
                replicas[replica_index].force_summary,
                dispatch,
                hpcmd::md::ThermoPhase::kWarmup,
                warmup_steps_completed,
                0,
                elapsed_time_ps);
            // Without warmup steps in this call, the initial sample already covers this step.
            if (warmup_steps_completed > initial_warmup_steps_completed) {
                emit_replica_sample(
                    on_sample,
                    replica_index,
                    exchange_plan,
                    replicas[replica_index].walker_id,
                    replicas[replica_index].final_sample);
            }
        }
    }

    // The frame at the end of the warmup. Production frames exist only at iteration ends, so a run
    // resumed from a checkpoint inside an iteration emits none here: an uninterrupted run has none
    // at that step. At an iteration end the frame was written before the checkpoint and the
    // caller drops the duplicate.
    if (on_frame && production_steps_completed % steps_per_iteration == 0U) {
        for (std::size_t replica_index = 0; replica_index < replica_count; ++replica_index) {
            on_frame(
                replicas[replica_index].state,
                replica_index,
                warmup_steps_completed + production_steps_completed,
                iterations_completed);
            ++result.trajectory_frames_written;
        }
    }

    std::vector<double> potential_by_slot(replica_count, 0.0);

    while (production_steps_completed < target_production_steps) {
        const std::size_t next_iteration = production_steps_completed / steps_per_iteration + 1;
        std::size_t iteration_progress = production_steps_completed % steps_per_iteration;
        while (iteration_progress < steps_per_iteration) {
            const std::size_t global_step_before = target_warmup_steps + production_steps_completed;
            const std::size_t remaining_iteration = steps_per_iteration - iteration_progress;
            const std::size_t checkpoint_budget = steps_until_next_checkpoint(
                warmup_steps_completed + production_steps_completed,
                run_config.md.checkpoint_interval_steps);
            const std::size_t segment_steps = std::min(remaining_iteration, checkpoint_budget);
            run_segment_for_all_replicas(
                run_config,
                plan,
                executor,
                exchange_plan,
                replicas,
                segment_steps,
                global_step_before,
                "production",
                run_config.md.collision_rate_ps,
                telemetry);

            production_steps_completed += segment_steps;
            iteration_progress += segment_steps;
            result.production_steps_completed = production_steps_completed;
            iterations_completed = production_steps_completed / steps_per_iteration;
            result.iterations_completed = iterations_completed;
            const std::size_t global_step = target_warmup_steps + production_steps_completed;
            elapsed_time_ps = static_cast<double>(global_step) * dt_ps;
            if (iteration_progress < steps_per_iteration &&
                checkpoint_due(global_step, run_config.md.checkpoint_interval_steps)) {
                refresh_all_replica_energies(plan, executor, replicas, run_config.cv, run_config.bias);
                emit_checkpoint(
                    exchange_plan,
                    result.walker_assignment,
                    replicas,
                    warmup_steps_completed,
                    production_steps_completed,
                    iterations_completed,
                    elapsed_time_ps,
                    exchange_rng,
                    dispatch,
                    on_checkpoint);
            }
        }

        const std::size_t iteration = next_iteration;
        const std::size_t global_step = target_warmup_steps + production_steps_completed;
        refresh_all_replica_energies(plan, executor, replicas, run_config.cv, run_config.bias);
        for (std::size_t replica_index = 0; replica_index < replica_count; ++replica_index) {
            replicas[replica_index].final_sample = hpcmd::md::build_thermo_sample(
                replicas[replica_index].model,
                replicas[replica_index].state,
                replicas[replica_index].force_summary,
                dispatch,
                hpcmd::md::ThermoPhase::kProduction,
                global_step,
                iteration,
                elapsed_time_ps);
            potential_by_slot[replica_index] =
                replicas[replica_index].final_sample.potential_energy_kjmol;
            emit_replica_sample(
                on_sample,
                replica_index,
                exchange_plan,
                replicas[replica_index].walker_id,
                replicas[replica_index].final_sample);
        }

        if (on_frame) {
            for (std::size_t replica_index = 0; replica_index < replica_count; ++replica_index) {
                on_frame(replicas[replica_index].state, replica_index, global_step, iteration);
                ++result.trajectory_frames_written;
            }
        }

        if (emit_matrix_blocks) {
            const MatrixEmissionStats matrix_stats = emit_reduced_potential_matrix_blocks(
                on_reduced_potential_matrix,
                exchange_plan,
                replicas,
                potential_by_slot,
                global_step,
                iteration,
                elapsed_time_ps,
                run_config.cv,
                run_config.bias);
            telemetry.matrix_wall_seconds += matrix_stats.wall_seconds;
            telemetry.matrix_energy_only_seconds += matrix_stats.energy_only_seconds;
            telemetry.matrix_energy_evaluations += matrix_stats.energy_evaluations;
            telemetry.matrix_blocks_written += matrix_stats.blocks_written;
        }

        const std::size_t sweep = iteration - 1;
        const ExchangeParity parity = exchange_parity_for_iteration(sweep);
        const ExchangeAxis axis = exchange_axis_for_sweep(exchange_plan, sweep);
        const bool legacy_temperature_exchange =
            run_config.remd.exchange_mode == hpcmd::core::ExchangeMode::kTemperature &&
            exchange_plan.lambda_count == 1;
        const auto pairs = legacy_temperature_exchange
            ? make_exchange_pairs(replica_count, parity)
            : make_exchange_pairs_for_axis(exchange_plan, axis, parity);
        std::vector<ExchangePair> accepted_pairs;
        const auto exchange_begin = SteadyClock::now();
        for (const ExchangePair& pair : pairs) {
            ExchangeAttempt attempt;
            if (legacy_temperature_exchange) {
                attempt = attempt_temperature_exchange(
                    iteration,
                    sweep,
                    parity,
                    pair,
                    result.ladder,
                    potential_by_slot,
                    result.walker_assignment,
                    exchange_rng);
            } else {
                const auto energy_begin = SteadyClock::now();
                const double upper_state_at_lower_slot =
                    compute_cross_potential_energy_kjmol(
                        replicas[pair.lower_temperature_index].model,
                        replicas[pair.upper_temperature_index],
                        run_config.cv,
                        run_config.bias);
                const double lower_state_at_upper_slot =
                    compute_cross_potential_energy_kjmol(
                        replicas[pair.upper_temperature_index].model,
                        replicas[pair.lower_temperature_index],
                        run_config.cv,
                        run_config.bias);
                telemetry.exchange_energy_only_seconds +=
                    seconds_between(energy_begin, SteadyClock::now());
                telemetry.exchange_energy_evaluations += 2U;
                const ExchangeCrossEnergies cross_energies{
                    potential_by_slot[pair.lower_temperature_index],
                    potential_by_slot[pair.upper_temperature_index],
                    upper_state_at_lower_slot,
                    lower_state_at_upper_slot,
                };
                attempt = attempt_replica_exchange_v3(
                    iteration,
                    sweep,
                    parity,
                    axis,
                    pair,
                    exchange_plan,
                    cross_energies,
                    result.walker_assignment,
                    exchange_rng);
            }
            ++result.exchange_attempts;
            if (attempt.decision.accepted) {
                ++result.accepted_exchanges;
                std::swap(
                    replicas[pair.lower_temperature_index],
                    replicas[pair.upper_temperature_index]);
                result.walker_assignment.swap_slots(
                    pair.lower_temperature_index,
                    pair.upper_temperature_index);
                scale_velocities(
                    replicas[pair.lower_temperature_index].state,
                    attempt.lower_velocity_scale);
                scale_velocities(
                    replicas[pair.upper_temperature_index].state,
                    attempt.upper_velocity_scale);
                apply_hamiltonian_slot_to_replica(
                    model,
                    exchange_plan,
                    pair.lower_temperature_index,
                    replicas[pair.lower_temperature_index]);
                apply_hamiltonian_slot_to_replica(
                    model,
                    exchange_plan,
                    pair.upper_temperature_index,
                    replicas[pair.upper_temperature_index]);
                accepted_pairs.push_back(pair);
            }
            if (on_exchange) {
                on_exchange(attempt);
            }
        }
        if (accepted_pairs.size() == 1) {
            const ExchangePair pair = accepted_pairs.front();
            refresh_replica_after_exchange(
                replicas,
                pair.lower_temperature_index,
                hpcmd::md::ThermoPhase::kProduction,
                global_step,
                iteration,
                elapsed_time_ps,
                dispatch,
                run_config.cv,
                run_config.bias);
            refresh_replica_after_exchange(
                replicas,
                pair.upper_temperature_index,
                hpcmd::md::ThermoPhase::kProduction,
                global_step,
                iteration,
                elapsed_time_ps,
                dispatch,
                run_config.cv,
                run_config.bias);
        } else if (!accepted_pairs.empty()) {
            executor.parallel_for(
                0,
                accepted_pairs.size(),
                [&](hpcmd::exec::IndexRange range) {
                    for (std::size_t index = range.begin; index < range.end; ++index) {
                        const ExchangePair pair = accepted_pairs[index];
                        refresh_replica_after_exchange(
                            replicas,
                            pair.lower_temperature_index,
                            hpcmd::md::ThermoPhase::kProduction,
                            global_step,
                            iteration,
                            elapsed_time_ps,
                            dispatch,
                            run_config.cv,
                            run_config.bias);
                        refresh_replica_after_exchange(
                            replicas,
                            pair.upper_temperature_index,
                            hpcmd::md::ThermoPhase::kProduction,
                            global_step,
                            iteration,
                            elapsed_time_ps,
                            dispatch,
                            run_config.cv,
                            run_config.bias);
                    }
                });
        }
        for (const ExchangePair& pair : accepted_pairs) {
            potential_by_slot[pair.lower_temperature_index] =
                replicas[pair.lower_temperature_index].final_sample.potential_energy_kjmol;
            potential_by_slot[pair.upper_temperature_index] =
                replicas[pair.upper_temperature_index].final_sample.potential_energy_kjmol;
        }
        telemetry.exchange_wall_seconds += seconds_between(exchange_begin, SteadyClock::now());
        if (checkpoint_due(global_step, run_config.md.checkpoint_interval_steps)) {
            emit_checkpoint(
                exchange_plan,
                result.walker_assignment,
                replicas,
                warmup_steps_completed,
                production_steps_completed,
                iterations_completed,
                elapsed_time_ps,
                exchange_rng,
                dispatch,
                on_checkpoint);
        }
    }

    result.final_time_ps = elapsed_time_ps;
    result.segment_wall_seconds = telemetry.segment_wall_seconds;
    result.replica_work_seconds = telemetry.replica_work_seconds;
    result.wave_idle_seconds = telemetry.wave_idle_seconds;
    result.wave_idle_fraction = telemetry.idle_fraction();
    result.exchange_wall_seconds = telemetry.exchange_wall_seconds;
    result.exchange_energy_only_seconds = telemetry.exchange_energy_only_seconds;
    result.matrix_wall_seconds = telemetry.matrix_wall_seconds;
    result.matrix_energy_only_seconds = telemetry.matrix_energy_only_seconds;
    result.exchange_energy_evaluations = telemetry.exchange_energy_evaluations;
    result.matrix_energy_evaluations = telemetry.matrix_energy_evaluations;
    result.matrix_blocks_written = telemetry.matrix_blocks_written;
    result.exchange_rng_state = exchange_rng.state();
    result.exchange_rng_stream = exchange_rng.stream();
    result.replica_results.reserve(replica_count);
    for (std::size_t replica_index = 0; replica_index < replica_count; ++replica_index) {
        RemdReplicaResult replica_result;
        replica_result.replica_index = replica_index;
        replica_result.temperature_index = replica_index;
        replica_result.walker_id = replicas[replica_index].walker_id;
        replica_result.target_temperature_k = result.ladder.temperatures_k[replica_index];
        replica_result.final = replicas[replica_index].final_sample;
        replica_result.final_state = std::move(replicas[replica_index].state);
        replica_result.final_rng_state = replicas[replica_index].rng.state();
        replica_result.final_rng_stream = replicas[replica_index].rng.stream();
        result.replica_results.push_back(std::move(replica_result));
    }

    return result;
}

RemdRunResult run_remd(
    const hpcmd::core::Model& model,
    const hpcmd::core::RunConfig& run_config,
    const RemdThermoCallback& on_sample,
    const RemdExchangeCallback& on_exchange,
    const RemdFrameCallback& on_frame,
    const RemdCheckpointCallback& on_checkpoint,
    const RemdReducedPotentialMatrixCallback& on_reduced_potential_matrix) {
    return run_remd_impl(
        model,
        run_config,
        nullptr,
        on_sample,
        on_exchange,
        on_frame,
        on_checkpoint,
        on_reduced_potential_matrix);
}

RemdRunResult resume_remd(
    const hpcmd::core::Model& model,
    const hpcmd::core::RunConfig& run_config,
    const RemdContinuationState& continuation,
    const RemdThermoCallback& on_sample,
    const RemdExchangeCallback& on_exchange,
    const RemdFrameCallback& on_frame,
    const RemdCheckpointCallback& on_checkpoint,
    const RemdReducedPotentialMatrixCallback& on_reduced_potential_matrix) {
    return run_remd_impl(
        model,
        run_config,
        &continuation,
        on_sample,
        on_exchange,
        on_frame,
        on_checkpoint,
        on_reduced_potential_matrix);
}

}  // namespace hpcmd::remd
