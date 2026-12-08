#include "hpcmd/md/preview_runner.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <stdexcept>

#include "hpcmd/md/debye_exp_lut.hpp"
#include "hpcmd/md/cv.hpp"
#include "hpcmd/md/finite_checks.hpp"
#include "hpcmd/md/force_registry.hpp"
#include "hpcmd/md/langevin_integrator.hpp"
#include "hpcmd/md/minimizer.hpp"
#include "hpcmd/md/pair_enumerator.hpp"
#include "hpcmd/rng/pcg32.hpp"
#include "hpcmd/md/scaffold_forces.hpp"

namespace hpcmd::md {
namespace {

inline constexpr double kGasConstantKjMolPerKelvin = 0.00831446261815324;

[[nodiscard]] __m256d inverse_mass_or_zero(__m256d mass) noexcept {
    const __m256d zero = _mm256_setzero_pd();
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d positive_mask = _mm256_cmp_pd(mass, zero, _CMP_GT_OQ);
    const __m256d safe_mass = _mm256_blendv_pd(one, mass, positive_mask);
    const __m256d inv_mass = _mm256_div_pd(one, safe_mass);
    return _mm256_and_pd(inv_mass, positive_mask);
}

[[nodiscard]] hpcmd::core::SoAState clone_state(const hpcmd::core::SoAState& source) {
    hpcmd::core::SoAState copy;
    copy.resize(source.particle_count);

    auto copy_buffer = [padded = source.padded_count](const auto& from, auto& to) {
        std::memcpy(to.data(), from.data(), padded * sizeof(double));
    };

    copy_buffer(source.x, copy.x);
    copy_buffer(source.y, copy.y);
    copy_buffer(source.z, copy.z);
    copy_buffer(source.vx, copy.vx);
    copy_buffer(source.vy, copy.vy);
    copy_buffer(source.vz, copy.vz);
    copy_buffer(source.fx, copy.fx);
    copy_buffer(source.fy, copy.fy);
    copy_buffer(source.fz, copy.fz);
    return copy;
}

void half_kick_and_half_drift(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    double dt_ps) {
    const __m256d half_dt = _mm256_set1_pd(0.5 * dt_ps);
    const std::size_t padded = state.padded_count;

    for (std::size_t i = 0; i < padded; i += 4) {
        const __m256d inv_mass = inverse_mass_or_zero(_mm256_load_pd(model.particles.mass.data() + i));
        __m256d vx = _mm256_load_pd(state.vx.data() + i);
        __m256d vy = _mm256_load_pd(state.vy.data() + i);
        __m256d vz = _mm256_load_pd(state.vz.data() + i);

        vx = _mm256_fmadd_pd(half_dt, _mm256_mul_pd(_mm256_load_pd(state.fx.data() + i), inv_mass), vx);
        vy = _mm256_fmadd_pd(half_dt, _mm256_mul_pd(_mm256_load_pd(state.fy.data() + i), inv_mass), vy);
        vz = _mm256_fmadd_pd(half_dt, _mm256_mul_pd(_mm256_load_pd(state.fz.data() + i), inv_mass), vz);

        _mm256_store_pd(state.vx.data() + i, vx);
        _mm256_store_pd(state.vy.data() + i, vy);
        _mm256_store_pd(state.vz.data() + i, vz);

        _mm256_store_pd(
            state.x.data() + i,
            _mm256_fmadd_pd(half_dt, vx, _mm256_load_pd(state.x.data() + i)));
        _mm256_store_pd(
            state.y.data() + i,
            _mm256_fmadd_pd(half_dt, vy, _mm256_load_pd(state.y.data() + i)));
        _mm256_store_pd(
            state.z.data() + i,
            _mm256_fmadd_pd(half_dt, vz, _mm256_load_pd(state.z.data() + i)));
    }
}

void apply_langevin_thermostat(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    double dt_ps,
    double collision_rate_ps,
    double temperature_k,
    hpcmd::rng::Pcg32& rng) {
    const double c = std::exp(-collision_rate_ps * dt_ps);
    const double thermal_prefactor = std::sqrt(std::max(0.0, 1.0 - c * c) * kGasConstantKjMolPerKelvin * temperature_k);
    const __m256d c_vec = _mm256_set1_pd(c);
    const std::size_t padded = state.padded_count;

    alignas(32) std::array<double, 4> noise_x{};
    alignas(32) std::array<double, 4> noise_y{};
    alignas(32) std::array<double, 4> noise_z{};
    alignas(32) std::array<double, 4> sigma_lane{};

    for (std::size_t i = 0; i < padded; i += 4) {
        for (std::size_t lane = 0; lane < 4; ++lane) {
            const std::size_t index = i + lane;
            const double mass = model.particles.mass[index];
            sigma_lane[lane] = (mass > 0.0) ? (thermal_prefactor / std::sqrt(mass)) : 0.0;

            const auto pair_x = rng.next_normal_pair();
            const auto pair_y = rng.next_normal_pair();
            noise_x[lane] = pair_x.first;
            noise_y[lane] = pair_x.second;
            noise_z[lane] = pair_y.first;
        }

        const __m256d sigma = _mm256_load_pd(sigma_lane.data());
        const __m256d noise_vx = _mm256_mul_pd(sigma, _mm256_load_pd(noise_x.data()));
        const __m256d noise_vy = _mm256_mul_pd(sigma, _mm256_load_pd(noise_y.data()));
        const __m256d noise_vz = _mm256_mul_pd(sigma, _mm256_load_pd(noise_z.data()));

        _mm256_store_pd(
            state.vx.data() + i,
            _mm256_add_pd(_mm256_mul_pd(c_vec, _mm256_load_pd(state.vx.data() + i)), noise_vx));
        _mm256_store_pd(
            state.vy.data() + i,
            _mm256_add_pd(_mm256_mul_pd(c_vec, _mm256_load_pd(state.vy.data() + i)), noise_vy));
        _mm256_store_pd(
            state.vz.data() + i,
            _mm256_add_pd(_mm256_mul_pd(c_vec, _mm256_load_pd(state.vz.data() + i)), noise_vz));
    }
}

void second_half_drift(
    hpcmd::core::SoAState& state,
    double dt_ps) {
    const __m256d half_dt = _mm256_set1_pd(0.5 * dt_ps);
    const std::size_t padded = state.padded_count;

    for (std::size_t i = 0; i < padded; i += 4) {
        __m256d vx = _mm256_load_pd(state.vx.data() + i);
        __m256d vy = _mm256_load_pd(state.vy.data() + i);
        __m256d vz = _mm256_load_pd(state.vz.data() + i);

        _mm256_store_pd(
            state.x.data() + i,
            _mm256_fmadd_pd(half_dt, vx, _mm256_load_pd(state.x.data() + i)));
        _mm256_store_pd(
            state.y.data() + i,
            _mm256_fmadd_pd(half_dt, vy, _mm256_load_pd(state.y.data() + i)));
        _mm256_store_pd(
            state.z.data() + i,
            _mm256_fmadd_pd(half_dt, vz, _mm256_load_pd(state.z.data() + i)));
    }
}

void second_half_kick(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    double dt_ps) {
    const __m256d half_dt = _mm256_set1_pd(0.5 * dt_ps);
    const std::size_t padded = state.padded_count;

    for (std::size_t i = 0; i < padded; i += 4) {
        __m256d vx = _mm256_load_pd(state.vx.data() + i);
        __m256d vy = _mm256_load_pd(state.vy.data() + i);
        __m256d vz = _mm256_load_pd(state.vz.data() + i);
        const __m256d inv_mass = inverse_mass_or_zero(_mm256_load_pd(model.particles.mass.data() + i));
        vx = _mm256_fmadd_pd(half_dt, _mm256_mul_pd(_mm256_load_pd(state.fx.data() + i), inv_mass), vx);
        vy = _mm256_fmadd_pd(half_dt, _mm256_mul_pd(_mm256_load_pd(state.fy.data() + i), inv_mass), vy);
        vz = _mm256_fmadd_pd(half_dt, _mm256_mul_pd(_mm256_load_pd(state.fz.data() + i), inv_mass), vz);

        _mm256_store_pd(state.vx.data() + i, vx);
        _mm256_store_pd(state.vy.data() + i, vy);
        _mm256_store_pd(state.vz.data() + i, vz);
    }
}

[[nodiscard]] ThermoSample build_sample(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    const ScaffoldForceSummary& force_summary,
    const KernelDispatch& dispatch,
    ThermoPhase phase,
    std::size_t step,
    std::size_t iteration,
    double time_ps) {
    const double kinetic = dispatch.compute_kinetic_energy(model, state);
    const double temperature = dispatch.compute_temperature(model, state);
    return ThermoSample{
        phase,
        step,
        iteration,
        time_ps,
        force_summary.bond_potential_kjmol,
        force_summary.angle_potential_kjmol,
        force_summary.dihedral_potential_kjmol,
        force_summary.hps_potential_kjmol,
        force_summary.debye_potential_kjmol,
        force_summary.alchemical_restraint_kjmol,
        force_summary.alchemical_dhdl_elec_kjmol,
        force_summary.alchemical_dhdl_nb_kjmol,
        force_summary.alchemical_lambda_elec,
        force_summary.alchemical_lambda_nb,
        force_summary.alchemical_lambda_index,
        force_summary.alchemical_tagged_particles,
        force_summary.alchemical_enabled,
        force_summary.potential_energy_kjmol,
        kinetic,
        force_summary.potential_energy_kjmol + kinetic,
        temperature,
        force_summary.max_force_norm,
        force_summary.hps_pairs,
        force_summary.debye_pairs,
        force_summary.neighbor_tile_pairs,
        force_summary.neighbor_particle_pairs,
        force_summary.pair_dynamic_chunks,
        force_summary.pair_task_imbalance_ratio,
        force_summary.dense_pair_fraction,
        force_summary.pairlist_seconds,
        force_summary.bond_force_seconds,
        force_summary.nonbonded_force_seconds,
        force_summary.hps_force_seconds,
        force_summary.debye_force_seconds,
        force_summary.force_reduce_seconds,
        force_summary.force_total_seconds,
        force_summary.integrator_seconds,
        force_summary.thermostat_seconds,
        force_summary.force_prepare_seconds,
        force_summary.force_zero_seconds,
        force_summary.barrier_seconds,
        force_summary.finite_check_seconds,
        force_summary.energy_refresh_seconds,
        force_summary.touch_fraction,
        force_summary.touched_particles,
        static_cast<std::uint8_t>(force_summary.force_accumulation),
        static_cast<std::uint8_t>(force_summary.reduction_policy),
        force_summary.direct_tiles,
        force_summary.local_tiles,
        force_summary.colored_waves,
        force_summary.reduction_bytes,
        force_summary.zero_bytes,
        force_summary.remote_numa_estimate,
        force_summary.tile_wait_seconds,
        force_summary.pairs_per_second,
        force_summary.local_force_buffer_bytes,
        force_summary.neighbor_list_rebuilt,
        static_cast<std::uint8_t>(force_summary.nonbonded_kernel),
        force_summary.force_core_seconds,
        force_summary.pairlist_window_seconds,
        force_summary.pairlist_max_seconds,
        force_summary.pairlist_rebuilds,
        force_summary.pairlist_check_seconds,
        force_summary.pairlist_rebuild_seconds,
        force_summary.pairlist_cell_seconds,
        force_summary.pairlist_scan_seconds,
        force_summary.pairlist_finalize_seconds,
        force_summary.pairlist_sort_seconds,
        force_summary.pairlist_max_displacement_nm,
        force_summary.pairlist_skin_nm,
        static_cast<std::uint8_t>(force_summary.pairlist_build_kind),
        force_summary.pairlist_prepare_seconds,
        force_summary.bond_prepare_seconds,
        force_summary.local_force_clear_seconds,
        force_summary.prepare_wait_seconds,
        force_summary.kernel_context_seconds,
        force_summary.debye_table_bins,
        force_summary.debye_lanes,
        force_summary.charged_debye_lanes,
        force_summary.debye_table_mode_kind,
        force_summary.cv_enabled,
        force_summary.cv_kind,
        force_summary.bias_enabled,
        force_summary.bias_kind,
        force_summary.cv_chain,
        force_summary.cv_axis,
        force_summary.cv_center_nm,
        force_summary.cv_value_nm,
        force_summary.bias_center_nm,
        force_summary.bias_half_width_nm,
        force_summary.bias_k_kjmol_nm2,
        force_summary.bias_energy_kjmol,
        force_summary.bias_force_kjmol_per_nm,
        force_summary.abf_in_range,
        force_summary.abf_bin_index,
        force_summary.abf_bin_samples,
        force_summary.abf_total_samples,
        force_summary.abf_out_of_range_samples,
        force_summary.abf_histogram_bins,
        force_summary.abf_mean_force_kjmol_per_nm,
        force_summary.abf_force_m2,
        force_summary.abf_range_min_nm,
        force_summary.abf_range_max_nm,
        force_summary.abf_bin_width_nm,
    };
}

[[nodiscard]] std::size_t choose_preview_sample_interval(std::size_t total_steps) noexcept {
    if (total_steps <= 20) {
        return 1;
    }
    return std::max<std::size_t>(1, std::min<std::size_t>(1000, total_steps / 20));
}

void advance_single_step(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    double dt_ps,
    double collision_rate_ps,
    double temperature_k,
    hpcmd::core::IntegratorKind integrator,
    hpcmd::rng::Pcg32& rng,
    PairTileEnumerator& pair_enumerator,
    const KernelDispatch& dispatch,
    const hpcmd::core::CvConfig& cv_config,
    const hpcmd::core::BiasConfig& bias_config,
    const hpcmd::core::AbfConfig& abf_config,
    AbfState* abf_state,
    ScaffoldForceSummary& force_summary) {
    half_kick_and_half_drift(model, state, dt_ps);
    if (integrator == hpcmd::core::IntegratorKind::kLangevin) {
        apply_langevin_thermostat(
            model,
            state,
            dt_ps,
            collision_rate_ps,
            temperature_k,
            rng);
    } else if (integrator == hpcmd::core::IntegratorKind::kDeterministicNvt) {
        rescale_velocities_to_temperature(model, state, temperature_k);
    }
    second_half_drift(state, dt_ps);
    force_summary = compute_scaffold_forces(model, state, pair_enumerator, dispatch);
    apply_cv_bias_forces(model, state, cv_config, bias_config, force_summary, abf_config, abf_state);
    second_half_kick(model, state, dt_ps);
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
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    const ScaffoldForceSummary& force_summary,
    const KernelDispatch& dispatch,
    double target_temperature_k,
    std::size_t warmup_steps_completed,
    std::size_t production_steps_completed,
    std::size_t iterations_completed,
    double elapsed_time_ps,
    const hpcmd::rng::Pcg32& rng,
    const CheckpointCallback& on_checkpoint) {
    if (!on_checkpoint) {
        return;
    }

    const auto sample = build_sample(
        model,
        state,
        force_summary,
        dispatch,
        production_steps_completed == 0 ? ThermoPhase::kWarmup : ThermoPhase::kProduction,
        warmup_steps_completed + production_steps_completed,
        iterations_completed,
        elapsed_time_ps);
    on_checkpoint(SingleReplicaCheckpointView{
        &state,
        warmup_steps_completed,
        production_steps_completed,
        iterations_completed,
        elapsed_time_ps,
        sample.temperature_k,
        target_temperature_k,
        rng.state(),
        rng.stream()});
}

}  // namespace

SingleReplicaRunResult run_single_replica_md_impl(
    const hpcmd::core::Model& model,
    const hpcmd::core::RunConfig& run_config,
    const SingleReplicaContinuationState* continuation,
    const ThermoCallback& on_sample,
    const FrameCallback& on_frame,
    const CheckpointCallback& on_checkpoint) {
    set_debye_exp_mode(run_config.md.debye_exp_mode);
    if (model.particle_count() == 0) {
        throw std::runtime_error("Cannot run single-replica MD on an empty model.");
    }

    const double dt_ps = run_config.md.timestep_fs * 0.001;
    const double temperature_k = run_config.remd.t_min_k;
    const KernelDispatch& dispatch =
        resolve_kernel_dispatch(run_config.runtime.resolved_simd_backend);
    const std::size_t target_warmup_steps = run_config.md.warmup_steps;
    const std::size_t steps_per_iteration = std::max<std::size_t>(1, run_config.md.steps_per_iteration);
    const std::size_t target_iterations = std::max<std::size_t>(1, run_config.remd.iterations);
    const std::size_t target_production_steps = target_iterations * steps_per_iteration;

    hpcmd::core::SoAState state;
    std::size_t warmup_steps_completed = 0;
    std::size_t production_steps_completed = 0;
    std::size_t iterations_completed = 0;
    double elapsed_time_ps = 0.0;
    hpcmd::rng::Pcg32 rng;
    SingleReplicaRunResult result;
    result.trajectory_stride = steps_per_iteration;

    if (continuation == nullptr) {
        state = clone_state(model.initial_state);
        rng.seed(
            run_config.runtime.seed,
            run_config.runtime.seed ^ 0x9E3779B97F4A7C15ULL);
        result.minimization = run_energy_minimizer(
            model,
            state,
            run_config.md,
            dispatch,
            run_config.runtime.threads_per_replica);
        if (run_config.md.initial_velocities == hpcmd::core::InitialVelocityKind::kMaxwellBoltzmann) {
            assign_maxwell_boltzmann_velocities(model, state, temperature_k, run_config.runtime.seed, 0);
        }
    } else {
        if (continuation->state.particle_count != model.particle_count()) {
            throw std::runtime_error("Resume state particle count does not match the loaded model.");
        }
        state = clone_state(continuation->state);
        warmup_steps_completed = continuation->warmup_steps_completed;
        production_steps_completed = continuation->production_steps_completed;
        iterations_completed = continuation->iterations_completed;
        elapsed_time_ps = continuation->time_ps;
        rng.restore_state(continuation->rng_state, continuation->rng_stream);

        if (warmup_steps_completed > target_warmup_steps) {
            throw std::runtime_error("Restart warmup step exceeds requested warmup length.");
        }
        if (production_steps_completed > target_production_steps) {
            throw std::runtime_error("Restart production step exceeds requested run length.");
        }
        if (iterations_completed != production_steps_completed / steps_per_iteration) {
            throw std::runtime_error("Restart iteration count does not match production steps.");
        }
        if (warmup_steps_completed == target_warmup_steps &&
            production_steps_completed == target_production_steps) {
            throw std::runtime_error("Restart already reached the requested simulation length.");
        }
    }

    PairTileEnumerator pair_enumerator(
        force_plan_pair_cutoff_nm(model),
        run_config.md.pairlist_skin_nm,
        dispatch.tile_width,
        run_config.md.pairlist_mode,
        true);
    LangevinTeam integration_team(
        run_config.runtime.threads_per_replica,
        dispatch);
    ScaffoldForceSummary force_summary =
        compute_scaffold_forces(model, state, pair_enumerator, dispatch);
    AbfState abf_state =
        run_config.bias.kind == hpcmd::core::BiasKind::kAbf ? AbfState::from_config(run_config.abf) : AbfState{};
    if (continuation != nullptr && run_config.bias.kind == hpcmd::core::BiasKind::kAbf) {
        for (const auto& bin : continuation->abf_bins) {
            abf_state.restore_bin(
                bin,
                continuation->abf_total_samples,
                continuation->abf_out_of_range_samples);
        }
    }
    AbfState* abf_state_ptr =
        run_config.bias.kind == hpcmd::core::BiasKind::kAbf ? &abf_state : nullptr;
    const LangevinStepConfig step_config{
        dt_ps,
        run_config.md.collision_rate_ps,
        temperature_k,
        integration_team.worker_count(),
        run_config.md.integrator,
        run_config.md.fast_mode,
        run_config.md.force_accumulation,
        run_config.md.reduction_policy,
        run_config.md.force_buffer_touch_threshold,
        run_config.cv,
        run_config.bias,
        run_config.abf,
        abf_state_ptr};
    LangevinStepConfig warmup_step_config = step_config;
    warmup_step_config.collision_rate_ps = hpcmd::core::warmup_collision_rate_ps(run_config.md);
    apply_cv_bias_forces(model, state, run_config.cv, run_config.bias, force_summary, run_config.abf, abf_state_ptr);
    const auto initial_check = check_state_finite(model, state);
    if (!initial_check.ok) {
        throw std::runtime_error(initial_check.message);
    }

    result.thermo_sample_interval = choose_preview_sample_interval(std::max<std::size_t>(1, target_warmup_steps));
    result.warmup_steps_completed = warmup_steps_completed;
    result.production_steps_completed = production_steps_completed;
    result.iterations_completed = iterations_completed;
    result.initial = build_sample(
        model,
        state,
        force_summary,
        dispatch,
        ThermoPhase::kInitial,
        warmup_steps_completed + production_steps_completed,
        iterations_completed,
        elapsed_time_ps);
    result.post_warmup = result.initial;
    result.final = result.initial;
    if (on_sample) {
        on_sample(result.initial);
    }

    for (std::size_t step = warmup_steps_completed + 1; step <= target_warmup_steps; ++step) {
        integration_team.advance_step(
            model,
            state,
            warmup_step_config,
            rng,
            pair_enumerator,
            force_summary,
            ForceEvaluationMode::kFull);

        // From the step count, as in REMD: summing dt over 1e11 steps drifts by up to ~1e4 ps.
        elapsed_time_ps = static_cast<double>(step) * dt_ps;
        const auto check = check_state_finite(model, state);
        if (!check.ok) {
            throw std::runtime_error(check.message + " during warmup step " + std::to_string(step));
        }

        warmup_steps_completed = step;
        result.warmup_steps_completed = warmup_steps_completed;
        if (checkpoint_due(
                warmup_steps_completed + production_steps_completed,
                run_config.md.checkpoint_interval_steps)) {
            emit_checkpoint(
                model,
                state,
                force_summary,
                dispatch,
                temperature_k,
                warmup_steps_completed,
                production_steps_completed,
                iterations_completed,
                elapsed_time_ps,
                rng,
                on_checkpoint);
        }
        if (step % result.thermo_sample_interval == 0 || step == target_warmup_steps) {
            result.post_warmup = build_sample(
                model,
                state,
                force_summary,
                dispatch,
                ThermoPhase::kWarmup,
                step,
                0,
                elapsed_time_ps);
            if (on_sample) {
                on_sample(result.post_warmup);
            }
        }
    }

    if (target_warmup_steps == 0 || warmup_steps_completed == target_warmup_steps) {
        result.post_warmup = build_sample(
            model,
            state,
            force_summary,
            dispatch,
            ThermoPhase::kWarmup,
            warmup_steps_completed,
            0,
            elapsed_time_ps);
    }

    // The frame at the end of the warmup. Production frames exist only at iteration ends, so a run
    // resumed from a checkpoint inside an iteration emits none here, like an uninterrupted run.
    if (on_frame && production_steps_completed % steps_per_iteration == 0U) {
        on_frame(state, warmup_steps_completed + production_steps_completed, iterations_completed);
        ++result.trajectory_frames_written;
    }

    for (std::size_t production_step = production_steps_completed;
         production_step < target_production_steps;
         ++production_step) {
        integration_team.advance_step(
            model,
            state,
            step_config,
            rng,
            pair_enumerator,
            force_summary,
            ForceEvaluationMode::kFull);

        const std::size_t new_production_steps = production_step + 1;
        const std::size_t global_step = target_warmup_steps + new_production_steps;
        elapsed_time_ps = static_cast<double>(global_step) * dt_ps;
        const auto check = check_state_finite(model, state);
        if (!check.ok) {
            throw std::runtime_error(
                check.message + " during production step " + std::to_string(global_step));
        }

        result.production_steps_completed = new_production_steps;
        const std::size_t completed_iterations = new_production_steps / steps_per_iteration;
        if (checkpoint_due(global_step, run_config.md.checkpoint_interval_steps)) {
            emit_checkpoint(
                model,
                state,
                force_summary,
                dispatch,
                temperature_k,
                warmup_steps_completed,
                new_production_steps,
                completed_iterations,
                elapsed_time_ps,
                rng,
                on_checkpoint);
        }
        if (new_production_steps % steps_per_iteration == 0) {
            iterations_completed = completed_iterations;
            result.iterations_completed = iterations_completed;
            result.final = build_sample(
                model,
                state,
                force_summary,
                dispatch,
                ThermoPhase::kProduction,
                global_step,
                iterations_completed,
                elapsed_time_ps);
            if (on_sample) {
                on_sample(result.final);
            }
            if (on_frame) {
                on_frame(state, global_step, iterations_completed);
                ++result.trajectory_frames_written;
            }
        }
    }

    if (result.production_steps_completed == production_steps_completed) {
        result.final = result.post_warmup;
    }

    result.final_time_ps = elapsed_time_ps;
    result.final_rng_state = rng.state();
    result.final_rng_stream = rng.stream();
    result.final_state = std::move(state);
    return result;
}

PreviewResult run_single_replica_bond_preview(
    const hpcmd::core::Model& model,
    const hpcmd::core::RunConfig& run_config,
    const ThermoCallback& on_sample) {
    set_debye_exp_mode(run_config.md.debye_exp_mode);
    if (model.particle_count() == 0) {
        throw std::runtime_error("Cannot run bond preview on an empty model.");
    }

    hpcmd::core::SoAState state = clone_state(model.initial_state);
    const double dt_ps = run_config.md.timestep_fs * 0.001;
    const std::size_t total_steps = std::max<std::size_t>(1, run_config.md.warmup_steps);
    const std::size_t sample_interval = choose_preview_sample_interval(total_steps);

    hpcmd::rng::Pcg32 rng(
        run_config.runtime.seed,
        run_config.runtime.seed ^ 0x9E3779B97F4A7C15ULL);

    const double temperature_k = run_config.remd.t_min_k;
    const KernelDispatch& dispatch =
        resolve_kernel_dispatch(run_config.runtime.resolved_simd_backend);
    PreviewResult result;
    result.sample_interval = sample_interval;
    result.minimization = run_energy_minimizer(
        model,
        state,
        run_config.md,
        dispatch,
        run_config.runtime.threads_per_replica);
    if (run_config.md.initial_velocities == hpcmd::core::InitialVelocityKind::kMaxwellBoltzmann) {
        assign_maxwell_boltzmann_velocities(model, state, temperature_k, run_config.runtime.seed, 0);
    }
    PairTileEnumerator pair_enumerator(
        force_plan_pair_cutoff_nm(model),
        run_config.md.pairlist_skin_nm,
        dispatch.tile_width,
        run_config.md.pairlist_mode,
        true);
    ScaffoldForceSummary force_summary =
        compute_scaffold_forces(model, state, pair_enumerator, dispatch);
    AbfState abf_state =
        run_config.bias.kind == hpcmd::core::BiasKind::kAbf ? AbfState::from_config(run_config.abf) : AbfState{};
    AbfState* abf_state_ptr =
        run_config.bias.kind == hpcmd::core::BiasKind::kAbf ? &abf_state : nullptr;
    apply_cv_bias_forces(model, state, run_config.cv, run_config.bias, force_summary, run_config.abf, abf_state_ptr);
    const auto initial_check = check_state_finite(model, state);
    if (!initial_check.ok) {
        throw std::runtime_error(initial_check.message);
    }

    result.initial = build_sample(model, state, force_summary, dispatch, ThermoPhase::kInitial, 0, 0, 0.0);
    result.final = result.initial;
    if (on_sample) {
        on_sample(result.initial);
    }

    for (std::size_t step = 1; step <= total_steps; ++step) {
        advance_single_step(
            model,
            state,
            dt_ps,
            hpcmd::core::warmup_collision_rate_ps(run_config.md),
            temperature_k,
            run_config.md.integrator,
            rng,
            pair_enumerator,
            dispatch,
            run_config.cv,
            run_config.bias,
            run_config.abf,
            abf_state_ptr,
            force_summary);

        const auto check = check_state_finite(model, state);
        if (!check.ok) {
            throw std::runtime_error(check.message + " during bond preview step " + std::to_string(step));
        }

        if (step % sample_interval == 0 || step == total_steps) {
            result.final = build_sample(
                model,
                state,
                force_summary,
                dispatch,
                ThermoPhase::kWarmup,
                step,
                0,
                static_cast<double>(step) * dt_ps);
            if (on_sample) {
                on_sample(result.final);
            }
        }
        result.steps_completed = step;
    }

    return result;
}

SingleReplicaRunResult run_single_replica_md(
    const hpcmd::core::Model& model,
    const hpcmd::core::RunConfig& run_config,
    const ThermoCallback& on_sample,
    const FrameCallback& on_frame,
    const CheckpointCallback& on_checkpoint) {
    return run_single_replica_md_impl(model, run_config, nullptr, on_sample, on_frame, on_checkpoint);
}

SingleReplicaRunResult resume_single_replica_md(
    const hpcmd::core::Model& model,
    const hpcmd::core::RunConfig& run_config,
    const SingleReplicaContinuationState& continuation,
    const ThermoCallback& on_sample,
    const FrameCallback& on_frame,
    const CheckpointCallback& on_checkpoint) {
    return run_single_replica_md_impl(model, run_config, &continuation, on_sample, on_frame, on_checkpoint);
}

}  // namespace hpcmd::md
