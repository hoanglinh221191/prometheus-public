#include "hpcmd/md/minimizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include "hpcmd/md/finite_checks.hpp"
#include "hpcmd/md/force_registry.hpp"
#include "hpcmd/md/langevin_integrator.hpp"
#include "hpcmd/md/pair_enumerator.hpp"
#include "hpcmd/md/scaffold_forces.hpp"

namespace hpcmd::md {
namespace {

void backup_positions(
    const hpcmd::core::SoAState& state,
    std::vector<double>& x,
    std::vector<double>& y,
    std::vector<double>& z) {
    const std::size_t padded = state.padded_count;
    x.resize(padded);
    y.resize(padded);
    z.resize(padded);
    std::memcpy(x.data(), state.x.data(), padded * sizeof(double));
    std::memcpy(y.data(), state.y.data(), padded * sizeof(double));
    std::memcpy(z.data(), state.z.data(), padded * sizeof(double));
}

void restore_positions(
    hpcmd::core::SoAState& state,
    const std::vector<double>& x,
    const std::vector<double>& y,
    const std::vector<double>& z) {
    const std::size_t padded = state.padded_count;
    std::memcpy(state.x.data(), x.data(), padded * sizeof(double));
    std::memcpy(state.y.data(), y.data(), padded * sizeof(double));
    std::memcpy(state.z.data(), z.data(), padded * sizeof(double));
}

void apply_descent_step(
    hpcmd::core::SoAState& state,
    std::size_t particle_count,
    double displacement_scale) {
    for (std::size_t i = 0; i < particle_count; ++i) {
        state.x[i] += displacement_scale * state.fx[i];
        state.y[i] += displacement_scale * state.fy[i];
        state.z[i] += displacement_scale * state.fz[i];
    }
}

void zero_velocities(hpcmd::core::SoAState& state) {
    const std::size_t padded = state.padded_count;
    for (std::size_t i = 0; i < padded; ++i) {
        state.vx[i] = 0.0;
        state.vy[i] = 0.0;
        state.vz[i] = 0.0;
    }
}

[[nodiscard]] double velocity_force_dot(
    const hpcmd::core::SoAState& state,
    std::size_t particle_count) noexcept {
    double value = 0.0;
    for (std::size_t i = 0; i < particle_count; ++i) {
        value += state.vx[i] * state.fx[i] + state.vy[i] * state.fy[i] + state.vz[i] * state.fz[i];
    }
    return value;
}

[[nodiscard]] double velocity_norm(
    const hpcmd::core::SoAState& state,
    std::size_t particle_count) noexcept {
    double value = 0.0;
    for (std::size_t i = 0; i < particle_count; ++i) {
        value += state.vx[i] * state.vx[i] + state.vy[i] * state.vy[i] + state.vz[i] * state.vz[i];
    }
    return std::sqrt(value);
}

[[nodiscard]] double force_norm(
    const hpcmd::core::SoAState& state,
    std::size_t particle_count) noexcept {
    double value = 0.0;
    for (std::size_t i = 0; i < particle_count; ++i) {
        value += state.fx[i] * state.fx[i] + state.fy[i] * state.fy[i] + state.fz[i] * state.fz[i];
    }
    return std::sqrt(value);
}

void mix_fire_velocity(
    hpcmd::core::SoAState& state,
    std::size_t particle_count,
    double alpha) noexcept {
    const double v_norm = velocity_norm(state, particle_count);
    const double f_norm = force_norm(state, particle_count);
    if (v_norm <= std::numeric_limits<double>::epsilon() ||
        f_norm <= std::numeric_limits<double>::epsilon()) {
        return;
    }
    const double projection_scale = v_norm / f_norm;
    for (std::size_t i = 0; i < particle_count; ++i) {
        state.vx[i] = (1.0 - alpha) * state.vx[i] + alpha * projection_scale * state.fx[i];
        state.vy[i] = (1.0 - alpha) * state.vy[i] + alpha * projection_scale * state.fy[i];
        state.vz[i] = (1.0 - alpha) * state.vz[i] + alpha * projection_scale * state.fz[i];
    }
}

void advance_fire_velocity(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    double dt_ps) noexcept {
    for (std::size_t i = 0; i < model.particle_count(); ++i) {
        const double inv_mass = model.particles.mass[i] > 0.0 ? 1.0 / model.particles.mass[i] : 0.0;
        state.vx[i] += dt_ps * state.fx[i] * inv_mass;
        state.vy[i] += dt_ps * state.fy[i] * inv_mass;
        state.vz[i] += dt_ps * state.fz[i] * inv_mass;
    }
}

void apply_fire_displacement(
    hpcmd::core::SoAState& state,
    std::size_t particle_count,
    double dt_ps,
    double max_displacement_nm) noexcept {
    double max_trial = 0.0;
    for (std::size_t i = 0; i < particle_count; ++i) {
        const double dx = dt_ps * state.vx[i];
        const double dy = dt_ps * state.vy[i];
        const double dz = dt_ps * state.vz[i];
        max_trial = std::max(max_trial, std::sqrt(dx * dx + dy * dy + dz * dz));
    }
    const double scale =
        max_trial > max_displacement_nm && max_trial > 0.0 ? max_displacement_nm / max_trial : 1.0;
    for (std::size_t i = 0; i < particle_count; ++i) {
        state.x[i] += scale * dt_ps * state.vx[i];
        state.y[i] += scale * dt_ps * state.vy[i];
        state.z[i] += scale * dt_ps * state.vz[i];
    }
}

}  // namespace

MinimizerResult run_steepest_descent_minimizer(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    const hpcmd::core::MdConfig& md_config) {
    return run_steepest_descent_minimizer(
        model,
        state,
        md_config,
        host_preferred_kernel_dispatch(),
        1);
}

MinimizerResult run_steepest_descent_minimizer(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    const hpcmd::core::MdConfig& md_config,
    const KernelDispatch& dispatch,
    std::size_t team_threads) {
    MinimizerResult result;
    PairTileEnumerator pair_enumerator(
        force_plan_pair_cutoff_nm(model),
        md_config.pairlist_skin_nm,
        dispatch.tile_width,
        md_config.pairlist_mode,
        true);
    LangevinTeam team(std::max<std::size_t>(1, team_threads), dispatch);

    ScaffoldForceSummary current;
    team.compute_forces(model, state, pair_enumerator, current);
    result.initial_potential_kjmol = current.potential_energy_kjmol;
    result.final_potential_kjmol = current.potential_energy_kjmol;
    result.initial_max_force_norm = current.max_force_norm;
    result.final_max_force_norm = current.max_force_norm;

    if (md_config.minimize_steps == 0) {
        zero_velocities(state);
        return result;
    }

    if (current.max_force_norm <= md_config.minimize_force_tolerance) {
        result.converged = true;
        zero_velocities(state);
        return result;
    }

    std::vector<double> backup_x;
    std::vector<double> backup_y;
    std::vector<double> backup_z;
    double target_max_displacement = md_config.minimize_max_displacement_nm;

    for (std::size_t step = 1; step <= md_config.minimize_steps; ++step) {
        backup_positions(state, backup_x, backup_y, backup_z);

        bool accepted = false;
        double trial_max_displacement = target_max_displacement;
        ScaffoldForceSummary trial_summary = current;

        for (int attempt = 0; attempt < 8; ++attempt) {
            restore_positions(state, backup_x, backup_y, backup_z);

            const double displacement_scale =
                trial_max_displacement /
                std::max(current.max_force_norm, std::numeric_limits<double>::epsilon());
            apply_descent_step(state, model.particle_count(), displacement_scale);

            const auto finite_before_force = check_state_finite(model, state);
            if (!finite_before_force.ok) {
                trial_max_displacement *= 0.5;
                continue;
            }

            team.compute_forces(model, state, pair_enumerator, trial_summary);
            const auto finite_after_force = check_state_finite(model, state);
            if (!finite_after_force.ok) {
                trial_max_displacement *= 0.5;
                continue;
            }

            if (trial_summary.potential_energy_kjmol <= current.potential_energy_kjmol) {
                accepted = true;
                break;
            }

            trial_max_displacement *= 0.5;
        }

        if (!accepted) {
            restore_positions(state, backup_x, backup_y, backup_z);
            team.compute_forces(model, state, pair_enumerator, current);
            break;
        }

        current = trial_summary;
        result.steps_completed = step;
        result.final_potential_kjmol = current.potential_energy_kjmol;
        result.final_max_force_norm = current.max_force_norm;
        target_max_displacement = std::max(trial_max_displacement, md_config.minimize_max_displacement_nm * 0.25);

        if (current.max_force_norm <= md_config.minimize_force_tolerance) {
            result.converged = true;
            break;
        }
    }

    zero_velocities(state);
    return result;
}

MinimizerResult run_fire_minimizer(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    const hpcmd::core::MdConfig& md_config,
    const KernelDispatch& dispatch,
    std::size_t team_threads) {
    MinimizerResult result;
    PairTileEnumerator pair_enumerator(
        force_plan_pair_cutoff_nm(model),
        md_config.pairlist_skin_nm,
        dispatch.tile_width,
        md_config.pairlist_mode,
        true);
    LangevinTeam team(std::max<std::size_t>(1, team_threads), dispatch);

    ScaffoldForceSummary current;
    team.compute_forces(model, state, pair_enumerator, current);
    result.initial_potential_kjmol = current.potential_energy_kjmol;
    result.final_potential_kjmol = current.potential_energy_kjmol;
    result.initial_max_force_norm = current.max_force_norm;
    result.final_max_force_norm = current.max_force_norm;

    zero_velocities(state);
    if (md_config.minimize_steps == 0) {
        return result;
    }
    if (current.max_force_norm <= md_config.minimize_force_tolerance) {
        result.converged = true;
        return result;
    }

    std::vector<double> backup_x;
    std::vector<double> backup_y;
    std::vector<double> backup_z;
    constexpr double alpha_start = 0.1;
    constexpr double alpha_decay = 0.99;
    constexpr double dt_increase = 1.1;
    constexpr double dt_decrease = 0.5;
    constexpr std::size_t positive_delay = 5;
    double alpha = alpha_start;
    double dt_ps = std::max(1.0e-5, md_config.timestep_fs * 0.001);
    const double dt_max_ps = std::max(10.0 * dt_ps, 1.0e-4);
    std::size_t positive_steps = 0;

    for (std::size_t step = 1; step <= md_config.minimize_steps; ++step) {
        const double power = velocity_force_dot(state, model.particle_count());
        if (power > 0.0) {
            ++positive_steps;
            mix_fire_velocity(state, model.particle_count(), alpha);
            if (positive_steps > positive_delay) {
                dt_ps = std::min(dt_max_ps, dt_ps * dt_increase);
                alpha *= alpha_decay;
            }
        } else {
            positive_steps = 0;
            dt_ps *= dt_decrease;
            alpha = alpha_start;
            zero_velocities(state);
        }

        backup_positions(state, backup_x, backup_y, backup_z);
        advance_fire_velocity(model, state, dt_ps);
        apply_fire_displacement(
            state,
            model.particle_count(),
            dt_ps,
            std::max(md_config.minimize_max_displacement_nm, 1.0e-6));

        const auto finite_before_force = check_state_finite(model, state);
        ScaffoldForceSummary trial = current;
        if (finite_before_force.ok) {
            team.compute_forces(model, state, pair_enumerator, trial);
        }
        const auto finite_after_force = finite_before_force.ok ? check_state_finite(model, state) : finite_before_force;
        if (!finite_before_force.ok ||
            !finite_after_force.ok ||
            trial.potential_energy_kjmol > current.potential_energy_kjmol) {
            restore_positions(state, backup_x, backup_y, backup_z);
            zero_velocities(state);
            dt_ps *= dt_decrease;
            alpha = alpha_start;
            positive_steps = 0;
            team.compute_forces(model, state, pair_enumerator, current);
            continue;
        }

        current = trial;
        result.steps_completed = step;
        result.final_potential_kjmol = current.potential_energy_kjmol;
        result.final_max_force_norm = current.max_force_norm;
        if (current.max_force_norm <= md_config.minimize_force_tolerance) {
            result.converged = true;
            break;
        }
    }

    zero_velocities(state);
    return result;
}

MinimizerResult run_energy_minimizer(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    const hpcmd::core::MdConfig& md_config,
    const KernelDispatch& dispatch,
    std::size_t team_threads) {
    if (md_config.minimizer == hpcmd::core::MinimizerKind::kFire) {
        return run_fire_minimizer(model, state, md_config, dispatch, team_threads);
    }
    return run_steepest_descent_minimizer(model, state, md_config, dispatch, team_threads);
}

}  // namespace hpcmd::md
