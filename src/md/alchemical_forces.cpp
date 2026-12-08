#include "hpcmd/md/alchemical_forces.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "hpcmd/md/force_registry.hpp"
#include "hpcmd/md/native_pair_evaluator.hpp"

namespace hpcmd::md {
namespace {

inline constexpr double kMinimumDistanceNm = 0.1;

struct BoxLengths {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

struct PairEval {
    double hps = 0.0;
    double debye = 0.0;
    double dhdl_nb = 0.0;
    double dhdl_elec = 0.0;
    double force_over_r = 0.0;
};

[[nodiscard]] BoxLengths extract_box_lengths(const hpcmd::core::Box& box) noexcept {
    return BoxLengths{std::abs(box.a.x), std::abs(box.b.y), std::abs(box.c.z)};
}

[[nodiscard]] double minimum_image(double delta, double box_length) noexcept {
    if (box_length <= 0.0) {
        return delta;
    }
    return delta - box_length * std::nearbyint(delta / box_length);
}

[[nodiscard]] double debye_base_energy(
    const hpcmd::core::Model& model,
    double qi,
    double qj,
    double r,
    double cutoff_nm = kDebyeCutoffNm,
    bool shifted = false) noexcept {
    const double qiqj = qi * qj;
    if (qiqj == 0.0 || model.forcefield.debye_screening_length_nm <= 0.0 || r > cutoff_nm) {
        return 0.0;
    }
    const double safe_r = std::max(r, kMinimumDistanceNm);
    const double screening = model.forcefield.debye_screening_length_nm;
    const double exp_term = std::exp(-safe_r / screening);
    const double offset = shifted ? std::exp(-cutoff_nm / screening) / cutoff_nm : 0.0;
    return model.forcefield.debye_electrostatic_coeff *
           model.forcefield.electrostatic_scale *
           qiqj *
           (exp_term / safe_r - offset);
}

[[nodiscard]] double debye_base_force_over_r(
    const hpcmd::core::Model& model,
    double qi,
    double qj,
    double r,
    double cutoff_nm = kDebyeCutoffNm) noexcept {
    const double qiqj = qi * qj;
    if (qiqj == 0.0 || model.forcefield.debye_screening_length_nm <= 0.0 || r > cutoff_nm) {
        return 0.0;
    }
    const double safe_r = std::max(r, kMinimumDistanceNm);
    const double coeff =
        model.forcefield.debye_electrostatic_coeff * model.forcefield.electrostatic_scale * qiqj;
    const double exp_term = std::exp(-safe_r / model.forcefield.debye_screening_length_nm);
    return -coeff * exp_term *
           (1.0 / (safe_r * safe_r)) *
           (1.0 / model.forcefield.debye_screening_length_nm + 1.0 / safe_r);
}

[[nodiscard]] PairParameters resolved_pair_parameters(
    const hpcmd::core::Model& model,
    const CgNonbondedContext& context,
    std::size_t particle_i,
    std::size_t particle_j) {
    const std::uint32_t type_i =
        particle_i < model.particles.type_id.size() ? model.particles.type_id[particle_i] : 0U;
    const std::uint32_t type_j =
        particle_j < model.particles.type_id.size() ? model.particles.type_id[particle_j] : 0U;
    PairParameters params = context.matrix.at(type_i, type_j);
    if (!params.has_sigma || params.sigma_nm <= 0.0) {
        params.sigma_nm =
            0.5 * (model.particles.sigma[particle_i] + model.particles.sigma[particle_j]);
    }
    if (!params.has_epsilon) {
        params.epsilon_kjmol = model.forcefield.hps_epsilon_kjmol;
    }
    return params;
}

[[nodiscard]] PairEval evaluate_native_pair(
    const hpcmd::core::Model& model,
    const CgNonbondedContext& context,
    std::size_t particle_i,
    std::size_t particle_j,
    double r,
    bool tagged_environment_pair) {
    PairEval eval;
    const PairParameters pair_params =
        resolved_pair_parameters(model, context, particle_i, particle_j);
    const double particle_lambda =
        0.5 * (model.particles.hydropathy[particle_i] + model.particles.hydropathy[particle_j]);
    for (const auto& resolved : context.terms) {
        const auto& term = resolved.descriptor;
        if (term.scale == 0.0) {
            continue;
        }
        if (resolved.family == NonbondedTermKind::kDebyeHuckel) {
            const double cutoff = resolved.debye_cutoff_nm;
            const double base_debye = debye_base_energy(
                model,
                model.particles.charge[particle_i],
                model.particles.charge[particle_j],
                r,
                cutoff,
                term.shifted) * term.scale;
            const double scale =
                tagged_environment_pair ? std::clamp(model.alchemical.lambda_elec, 0.0, 1.0) : 1.0;
            eval.debye += scale * base_debye;
            eval.dhdl_elec += tagged_environment_pair ? base_debye : 0.0;
            eval.force_over_r += scale * debye_base_force_over_r(
                model,
                model.particles.charge[particle_i],
                model.particles.charge[particle_j],
                r,
                cutoff) * term.scale;
            continue;
        }
        const NativePairEval native = tagged_environment_pair
            ? evaluate_softcore_native_pair_term(
                  resolved.native,
                  term,
                  pair_params,
                  particle_lambda,
                  r,
                  model.alchemical.lambda_nb,
                  model.alchemical.softcore)
            : evaluate_native_pair_term(resolved.native, term, pair_params, particle_lambda, r);
        eval.hps += native.energy;
        eval.force_over_r += native.force_over_r;
        eval.dhdl_nb += tagged_environment_pair ? native.dhdl : 0.0;
    }
    return eval;
}

void accumulate_pair_force(
    ForceBufferView forces,
    std::size_t particle_i,
    std::size_t particle_j,
    double dx,
    double dy,
    double dz,
    double force_over_r) noexcept {
    const double fx = force_over_r * dx;
    const double fy = force_over_r * dy;
    const double fz = force_over_r * dz;
    forces.fx[particle_i] += fx;
    forces.fy[particle_i] += fy;
    forces.fz[particle_i] += fz;
    forces.fx[particle_j] -= fx;
    forces.fy[particle_j] -= fy;
    forces.fz[particle_j] -= fz;
}

[[nodiscard]] double axis_value(
    const hpcmd::core::SoAState& state,
    std::size_t particle,
    char axis) noexcept {
    if (axis == 'x' || axis == 'X') {
        return state.x[particle];
    }
    if (axis == 'y' || axis == 'Y') {
        return state.y[particle];
    }
    return state.z[particle];
}

void add_restraint(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    ForceBufferView forces,
    const AlchemicalTaggedSelection& selection,
    AlchemicalForceSummary& summary) {
    const double k = model.alchemical.restraint_k_kjmol_nm2;
    if (k <= 0.0 || summary.tagged_particles == 0) {
        return;
    }
    double weighted_sum = 0.0;
    double mass_sum = 0.0;
    for (std::size_t particle = 0; particle < model.particle_count(); ++particle) {
        if (!selection.contains(particle)) {
            continue;
        }
        const double mass = model.particles.mass[particle] > 0.0 ? model.particles.mass[particle] : 1.0;
        weighted_sum += mass * axis_value(state, particle, model.alchemical.restraint_axis);
        mass_sum += mass;
    }
    if (mass_sum <= 0.0) {
        return;
    }
    const double com = weighted_sum / mass_sum;
    const double delta = com - model.alchemical.restraint_center_nm;
    const double excess = std::abs(delta) - std::max(0.0, model.alchemical.restraint_half_width_nm);
    if (excess <= 0.0) {
        return;
    }
    summary.restraint_potential_kjmol += 0.5 * k * excess * excess;
    if (forces.fx == nullptr || forces.fy == nullptr || forces.fz == nullptr) {
        return;
    }
    const double sign = delta >= 0.0 ? 1.0 : -1.0;
    const double force_on_com = -k * excess * sign;
    for (std::size_t particle = 0; particle < model.particle_count(); ++particle) {
        if (!selection.contains(particle)) {
            continue;
        }
        const double mass = model.particles.mass[particle] > 0.0 ? model.particles.mass[particle] : 1.0;
        const double force = force_on_com * mass / mass_sum;
        if (model.alchemical.restraint_axis == 'x' || model.alchemical.restraint_axis == 'X') {
            forces.fx[particle] += force;
        } else if (model.alchemical.restraint_axis == 'y' || model.alchemical.restraint_axis == 'Y') {
            forces.fy[particle] += force;
        } else {
            forces.fz[particle] += force;
        }
        summary.max_pair_force_norm = std::max(summary.max_pair_force_norm, std::abs(force));
    }
}

[[nodiscard]] AlchemicalForceSummary compute_range_impl(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    ForceBufferView forces,
    const TilePairList& tile_pairs,
    std::size_t begin,
    std::size_t end,
    std::size_t tile_width,
    bool write_forces,
    bool write_restraint,
    const CgNonbondedContext& native_context,
    const AlchemicalTaggedSelection& tagged_selection) {
    AlchemicalForceSummary summary;
    if (model.particle_count() < 2) {
        return summary;
    }
    summary.tagged_particles = tagged_selection.count;
    const BoxLengths box = extract_box_lengths(model.box);
    const std::size_t particle_count = model.particle_count();
    tile_width = std::clamp<std::size_t>(tile_width, 1U, kMaxPairTileWidth);
    end = std::min(end, tile_pairs.size());
    const std::uint64_t row_mask_bits =
        tile_width >= 64U ? std::uint64_t{0xFFFFFFFFFFFFFFFFULL} : ((1ULL << tile_width) - 1ULL);

    for (std::size_t tile_index = begin; tile_index < end; ++tile_index) {
        const TilePair& tile_pair = tile_pairs[tile_index];
        const std::size_t base_i = static_cast<std::size_t>(tile_pair.tile_i) * tile_width;
        const std::size_t base_j = static_cast<std::size_t>(tile_pair.tile_j) * tile_width;
        for (std::size_t lane_i = 0; lane_i < tile_width; ++lane_i) {
            const auto shift = static_cast<unsigned>(lane_i * tile_width);
            const std::uint64_t row_mask = (tile_pair.lane_mask >> shift) & row_mask_bits;
            if (row_mask == 0U) {
                continue;
            }
            const std::size_t particle_i = base_i + lane_i;
            if (particle_i >= particle_count) {
                continue;
            }
            for (std::size_t lane_j = 0; lane_j < tile_width; ++lane_j) {
                if ((row_mask & (1ULL << static_cast<unsigned>(lane_j))) == 0U) {
                    continue;
                }
                const std::size_t particle_j = base_j + lane_j;
                if (particle_j >= particle_count) {
                    continue;
                }
                const double dx = minimum_image(state.x[particle_j] - state.x[particle_i], box.x);
                const double dy = minimum_image(state.y[particle_j] - state.y[particle_i], box.y);
                const double dz = minimum_image(state.z[particle_j] - state.z[particle_i], box.z);
                const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (r <= 0.0) {
                    continue;
                }
                const bool tagged_env =
                    tagged_selection.contains(particle_i) != tagged_selection.contains(particle_j);
                const PairEval eval =
                    evaluate_native_pair(model, native_context, particle_i, particle_j, r, tagged_env);
                if (eval.hps != 0.0) {
                    summary.hps_potential_kjmol += eval.hps;
                    ++summary.hps_pairs;
                }
                if (eval.debye != 0.0) {
                    summary.debye_potential_kjmol += eval.debye;
                    ++summary.debye_pairs;
                }
                summary.dhdl_nb_kjmol += eval.dhdl_nb;
                summary.dhdl_elec_kjmol += eval.dhdl_elec;
                summary.max_pair_force_norm =
                    std::max(summary.max_pair_force_norm, std::abs(eval.force_over_r) * r);
                if (write_forces && eval.force_over_r != 0.0) {
                    accumulate_pair_force(forces, particle_i, particle_j, dx, dy, dz, eval.force_over_r);
                }
            }
        }
    }
    if (write_restraint) {
        add_restraint(model, state, forces, tagged_selection, summary);
    }
    summary.potential_energy_kjmol =
        summary.hps_potential_kjmol + summary.debye_potential_kjmol +
        summary.restraint_potential_kjmol;
    return summary;
}

}  // namespace

AlchemicalTaggedSelection make_alchemical_tagged_selection(
    const hpcmd::core::Model& model) {
    AlchemicalTaggedSelection selection;
    if (!model.alchemical.tagged_particles.empty()) {
        selection.explicit_mask.assign(model.particle_count(), 0U);
        for (const std::size_t particle : model.alchemical.tagged_particles) {
            if (particle < selection.explicit_mask.size() && selection.explicit_mask[particle] == 0U) {
                selection.explicit_mask[particle] = 1U;
                ++selection.count;
            }
        }
        return selection;
    }
    const std::size_t chain = model.alchemical.tagged_chain;
    if (chain + 1 >= model.chain_offsets.size()) {
        return selection;
    }
    selection.begin = std::min(model.chain_offsets[chain], model.particle_count());
    selection.end = std::min(model.chain_offsets[chain + 1U], model.particle_count());
    selection.count = selection.end - selection.begin;
    return selection;
}

AlchemicalForceSummary compute_alchemical_forces(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    const TilePairList& tile_pairs,
    std::size_t tile_width) {
    return compute_alchemical_forces_range(
        model,
        state,
        ForceBufferView{state.fx.data(), state.fy.data(), state.fz.data()},
        tile_pairs,
        0,
        tile_pairs.size(),
        tile_width);
}

AlchemicalForceSummary compute_alchemical_forces_range(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    ForceBufferView forces,
    const TilePairList& tile_pairs,
    std::size_t begin,
    std::size_t end,
    std::size_t tile_width) {
    if (model.particle_count() < 2) {
        return {};
    }
    return compute_range_impl(
        model, state, forces, tile_pairs, begin, end, tile_width, true, begin == 0U,
        make_cg_nonbonded_context(model), make_alchemical_tagged_selection(model));
}

AlchemicalForceSummary compute_alchemical_forces_range(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    ForceBufferView forces,
    const TilePairList& tile_pairs,
    std::size_t begin,
    std::size_t end,
    std::size_t tile_width,
    const CgNonbondedContext& context,
    const AlchemicalTaggedSelection& tagged) {
    return compute_range_impl(
        model, state, forces, tile_pairs, begin, end, tile_width, true, begin == 0U, context, tagged);
}

AlchemicalForceSummary compute_alchemical_energy_only(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    const TilePairList& tile_pairs,
    std::size_t tile_width) {
    return compute_alchemical_energy_only_range(model, state, tile_pairs, 0, tile_pairs.size(), tile_width);
}

AlchemicalForceSummary compute_alchemical_energy_only_range(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    const TilePairList& tile_pairs,
    std::size_t begin,
    std::size_t end,
    std::size_t tile_width) {
    if (model.particle_count() < 2) {
        return {};
    }
    return compute_range_impl(
        model, state, ForceBufferView{}, tile_pairs, begin, end, tile_width, false, begin == 0U,
        make_cg_nonbonded_context(model), make_alchemical_tagged_selection(model));
}

AlchemicalForceSummary compute_alchemical_energy_only_range(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    const TilePairList& tile_pairs,
    std::size_t begin,
    std::size_t end,
    std::size_t tile_width,
    const CgNonbondedContext& context,
    const AlchemicalTaggedSelection& tagged) {
    return compute_range_impl(
        model, state, ForceBufferView{}, tile_pairs, begin, end, tile_width, false, begin == 0U,
        context, tagged);
}

}  // namespace hpcmd::md
