#include "hpcmd/md/nonbonded_forces.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

#include "hpcmd/md/force_registry.hpp"
#include "hpcmd/md/native_pair_evaluator.hpp"

namespace hpcmd::md {
namespace {

inline constexpr double kMinimumDistanceNm = 0.1;
inline constexpr double kWcaMinimumFactor = 1.1224620483093729814;

struct BoxLengths {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

struct TermEval {
    double energy = 0.0;
    double force_over_r = 0.0;
};

struct TermEnergyEval {
    double energy = 0.0;
};

[[nodiscard]] BoxLengths extract_box_lengths(const hpcmd::core::Box& box) noexcept {
    return BoxLengths{
        std::abs(box.a.x),
        std::abs(box.b.y),
        std::abs(box.c.z),
    };
}

[[nodiscard]] double minimum_image(double delta, double box_length) noexcept {
    if (box_length <= 0.0) {
        return delta;
    }
    return delta - box_length * std::nearbyint(delta / box_length);
}

[[nodiscard]] double default_cutoff_for_family(
    NonbondedTermKind family,
    double sigma_nm) noexcept {
    if (family == NonbondedTermKind::kDebyeHuckel) {
        return kDebyeCutoffNm;
    }
    if (family == NonbondedTermKind::kWca) {
        return kWcaMinimumFactor * sigma_nm;
    }
    return kHpsCutoffNm;
}

[[nodiscard]] double lj_energy_at(
    double epsilon_kjmol,
    double sigma_nm,
    double cutoff_nm) noexcept {
    if (epsilon_kjmol == 0.0 || sigma_nm <= 0.0 || cutoff_nm <= 0.0) {
        return 0.0;
    }
    const double sr = sigma_nm / cutoff_nm;
    const double sr2 = sr * sr;
    const double sr6 = sr2 * sr2 * sr2;
    const double sr12 = sr6 * sr6;
    return 4.0 * epsilon_kjmol * (sr12 - sr6);
}

void apply_switch_or_shift(
    const hpcmd::core::ForcefieldTermDescriptor& term,
    double r,
    double cutoff,
    TermEval& eval) noexcept {
    if (!term.switched || term.switch_distance_nm <= 0.0 ||
        term.switch_distance_nm >= cutoff || r <= term.switch_distance_nm) {
        return;
    }
    const double width = cutoff - term.switch_distance_nm;
    const double t = std::clamp((r - term.switch_distance_nm) / width, 0.0, 1.0);
    const double switch_value = 1.0 - 3.0 * t * t + 2.0 * t * t * t;
    const double switch_derivative = (-6.0 * t + 6.0 * t * t) / width;
    const double unswitched_energy = eval.energy;
    eval.energy *= switch_value;
    eval.force_over_r =
        switch_value * eval.force_over_r + unswitched_energy * switch_derivative / std::max(r, kMinimumDistanceNm);
}

void apply_energy_switch(
    const hpcmd::core::ForcefieldTermDescriptor& term,
    double r,
    double cutoff,
    TermEnergyEval& eval) noexcept {
    if (!term.switched || term.switch_distance_nm <= 0.0 ||
        term.switch_distance_nm >= cutoff || r <= term.switch_distance_nm) {
        return;
    }
    const double width = cutoff - term.switch_distance_nm;
    const double t = std::clamp((r - term.switch_distance_nm) / width, 0.0, 1.0);
    const double switch_value = 1.0 - 3.0 * t * t + 2.0 * t * t * t;
    eval.energy *= switch_value;
}

[[nodiscard]] TermEval evaluate_lj_like(
    const ResolvedNonbondedTerm& resolved,
    const PairParameters& pair_params,
    double particle_lambda,
    double r) noexcept {
    const auto& term = resolved.descriptor;
    if (resolved.family == NonbondedTermKind::kNativePair) {
        const NativePairEval eval =
            evaluate_native_pair_term(resolved.native, term, pair_params, particle_lambda, r);
        return TermEval{eval.energy, eval.force_over_r};
    }
    const bool is_wca = resolved.family == NonbondedTermKind::kWca;
    const double sigma = pair_params.sigma_nm;
    if (sigma <= 0.0) {
        return {};
    }
    const double epsilon = pair_params.epsilon_kjmol * term.scale;
    if (epsilon == 0.0) {
        return {};
    }
    const double safe_r = std::max(r, kMinimumDistanceNm);
    const double cutoff =
        pair_params.has_cutoff && pair_params.cutoff_nm > 0.0 ? pair_params.cutoff_nm :
        (term.cutoff_nm > 0.0 ? term.cutoff_nm : default_cutoff_for_family(resolved.family, sigma));
    const double wca_cutoff = kWcaMinimumFactor * sigma;
    const double active_cutoff = is_wca ? std::min(cutoff, wca_cutoff) : cutoff;
    if (r > cutoff || (is_wca && r > wca_cutoff)) {
        return {};
    }

    const double sr = sigma / safe_r;
    const double sr2 = sr * sr;
    const double sr6 = sr2 * sr2 * sr2;
    const double sr12 = sr6 * sr6;
    const double lj = 4.0 * epsilon * (sr12 - sr6);
    const double lj_force_over_r = 4.0 * epsilon * (-12.0 * sr12 + 6.0 * sr6) / (safe_r * safe_r);

    TermEval eval;
    if (is_wca) {
        eval.energy = lj + epsilon;
        eval.force_over_r = lj_force_over_r;
        return eval;
    }
    eval.energy = lj;
    eval.force_over_r = lj_force_over_r;
    if (term.shifted) {
        eval.energy -= lj_energy_at(epsilon, sigma, active_cutoff);
    }
    return eval;
}

[[nodiscard]] TermEnergyEval evaluate_lj_like_energy(
    const ResolvedNonbondedTerm& resolved,
    const PairParameters& pair_params,
    double particle_lambda,
    double r) noexcept {
    const auto& term = resolved.descriptor;
    if (resolved.family == NonbondedTermKind::kNativePair) {
        return TermEnergyEval{
            evaluate_native_pair_term(resolved.native, term, pair_params, particle_lambda, r).energy};
    }
    const bool is_wca = resolved.family == NonbondedTermKind::kWca;
    const double sigma = pair_params.sigma_nm;
    if (sigma <= 0.0) {
        return {};
    }
    const double epsilon = pair_params.epsilon_kjmol * term.scale;
    if (epsilon == 0.0) {
        return {};
    }
    const double safe_r = std::max(r, kMinimumDistanceNm);
    const double cutoff =
        pair_params.has_cutoff && pair_params.cutoff_nm > 0.0 ? pair_params.cutoff_nm :
        (term.cutoff_nm > 0.0 ? term.cutoff_nm : default_cutoff_for_family(resolved.family, sigma));
    const double wca_cutoff = kWcaMinimumFactor * sigma;
    const double active_cutoff = is_wca ? std::min(cutoff, wca_cutoff) : cutoff;
    if (r > cutoff || (is_wca && r > wca_cutoff)) {
        return {};
    }

    const double sr = sigma / safe_r;
    const double sr2 = sr * sr;
    const double sr6 = sr2 * sr2 * sr2;
    const double sr12 = sr6 * sr6;
    const double lj = 4.0 * epsilon * (sr12 - sr6);

    TermEnergyEval eval;
    if (is_wca) {
        eval.energy = lj + epsilon;
        return eval;
    }
    eval.energy = lj;
    if (term.shifted) {
        eval.energy -= lj_energy_at(epsilon, sigma, active_cutoff);
    }
    return eval;
}

// Debye-Huckel with the per-term constants precomputed in the context.
[[nodiscard]] TermEval evaluate_debye(
    const ResolvedNonbondedTerm& resolved,
    double screening,
    double charge_i,
    double charge_j,
    double r) noexcept {
    const double qiqj = charge_i * charge_j;
    if (qiqj == 0.0 || screening <= 0.0 || r > resolved.debye_cutoff_nm) {
        return {};
    }
    const double safe_r = std::max(r, kMinimumDistanceNm);
    const double coeff = resolved.debye_coeff;
    const double exp_term = std::exp(-safe_r / screening);

    TermEval eval;
    eval.energy = coeff * qiqj * (exp_term / safe_r - resolved.debye_shift);
    eval.force_over_r =
        -coeff * qiqj * exp_term *
        (1.0 / (safe_r * safe_r)) *
        (1.0 / screening + 1.0 / safe_r);
    return eval;
}

[[nodiscard]] TermEnergyEval evaluate_debye_energy(
    const ResolvedNonbondedTerm& resolved,
    double screening,
    double charge_i,
    double charge_j,
    double r) noexcept {
    const double qiqj = charge_i * charge_j;
    if (qiqj == 0.0 || screening <= 0.0 || r > resolved.debye_cutoff_nm) {
        return {};
    }
    const double safe_r = std::max(r, kMinimumDistanceNm);
    const double exp_term = std::exp(-safe_r / screening);
    return TermEnergyEval{resolved.debye_coeff * qiqj * (exp_term / safe_r - resolved.debye_shift)};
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

// Pair parameters with per-particle sigma and the model epsilon filled in where the
// type matrix has no explicit value.
[[nodiscard]] PairParameters resolve_pair_parameters(
    const hpcmd::core::Model& model,
    const PairParamMatrix& matrix,
    std::size_t particle_i,
    std::size_t particle_j) {
    const std::uint32_t type_i =
        particle_i < model.particles.type_id.size() ? model.particles.type_id[particle_i] : 0U;
    const std::uint32_t type_j =
        particle_j < model.particles.type_id.size() ? model.particles.type_id[particle_j] : 0U;
    PairParameters pair_params = matrix.at(type_i, type_j);
    if (!pair_params.has_sigma || pair_params.sigma_nm <= 0.0) {
        pair_params.sigma_nm = 0.5 * (model.particles.sigma[particle_i] + model.particles.sigma[particle_j]);
    }
    if (!pair_params.has_epsilon) {
        pair_params.epsilon_kjmol = model.forcefield.hps_epsilon_kjmol;
    }
    return pair_params;
}

// Visits every in-list particle pair of tiles [begin, end) with its minimum-image
// separation.
template <typename Visitor>
void for_each_tile_pair(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    const TilePairList& tile_pairs,
    std::size_t begin,
    std::size_t end,
    std::size_t tile_width,
    Visitor&& visit) {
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
                visit(particle_i, particle_j, dx, dy, dz, r);
            }
        }
    }
}

}  // namespace

CgNonbondedForceSummary compute_cg_nonbonded_forces(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    const TilePairList& tile_pairs,
    std::size_t tile_width) {
    return compute_cg_nonbonded_forces_range(
        model,
        state,
        ForceBufferView{state.fx.data(), state.fy.data(), state.fz.data()},
        tile_pairs,
        0,
        tile_pairs.size(),
        tile_width);
}

CgNonbondedForceSummary compute_cg_nonbonded_forces_range(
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
    return compute_cg_nonbonded_forces_range(
        model, state, forces, tile_pairs, begin, end, tile_width, make_cg_nonbonded_context(model));
}

CgNonbondedForceSummary compute_cg_nonbonded_forces_range(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    ForceBufferView forces,
    const TilePairList& tile_pairs,
    std::size_t begin,
    std::size_t end,
    std::size_t tile_width,
    const CgNonbondedContext& context) {
    CgNonbondedForceSummary summary;
    if (model.particle_count() < 2 || forces.fx == nullptr || forces.fy == nullptr || forces.fz == nullptr) {
        return summary;
    }
    const double screening = model.forcefield.debye_screening_length_nm;
    for_each_tile_pair(model, state, tile_pairs, begin, end, tile_width, [&](
            std::size_t particle_i,
            std::size_t particle_j,
            double dx,
            double dy,
            double dz,
            double r) {
        const PairParameters pair_params =
            resolve_pair_parameters(model, context.matrix, particle_i, particle_j);
        const double particle_lambda =
            0.5 * (model.particles.hydropathy[particle_i] + model.particles.hydropathy[particle_j]);
        for (const auto& resolved : context.terms) {
            const auto& term = resolved.descriptor;
            if (term.scale == 0.0) {
                continue;
            }
            const bool is_debye = resolved.family == NonbondedTermKind::kDebyeHuckel;
            TermEval eval = is_debye
                ? evaluate_debye(
                      resolved,
                      screening,
                      model.particles.charge[particle_i],
                      model.particles.charge[particle_j],
                      r)
                : evaluate_lj_like(resolved, pair_params, particle_lambda, r);
            if (eval.energy == 0.0 && eval.force_over_r == 0.0) {
                continue;
            }
            if (term.switched) {
                const double cutoff =
                    pair_params.has_cutoff && pair_params.cutoff_nm > 0.0 ? pair_params.cutoff_nm :
                    (term.cutoff_nm > 0.0 ? term.cutoff_nm :
                     default_cutoff_for_family(resolved.family, pair_params.sigma_nm));
                apply_switch_or_shift(term, r, cutoff, eval);
            }
            accumulate_pair_force(forces, particle_i, particle_j, dx, dy, dz, eval.force_over_r);

            const double force_norm = std::abs(eval.force_over_r) * r;
            summary.potential_energy_kjmol += eval.energy;
            summary.max_pair_force_norm = std::max(summary.max_pair_force_norm, force_norm);
            if (is_debye) {
                summary.debye_potential_kjmol += eval.energy;
                ++summary.debye_pairs;
            } else {
                summary.hps_potential_kjmol += eval.energy;
                ++summary.hps_pairs;
            }
        }
    });
    return summary;
}

CgNonbondedForceSummary compute_cg_nonbonded_energy_only(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    const TilePairList& tile_pairs,
    std::size_t tile_width) {
    return compute_cg_nonbonded_energy_only_range(
        model,
        state,
        tile_pairs,
        0,
        tile_pairs.size(),
        tile_width);
}

CgNonbondedForceSummary compute_cg_nonbonded_energy_only_range(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    const TilePairList& tile_pairs,
    std::size_t begin,
    std::size_t end,
    std::size_t tile_width) {
    if (model.particle_count() < 2) {
        return {};
    }
    return compute_cg_nonbonded_energy_only_range(
        model, state, tile_pairs, begin, end, tile_width, make_cg_nonbonded_context(model));
}

CgNonbondedForceSummary compute_cg_nonbonded_energy_only_range(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    const TilePairList& tile_pairs,
    std::size_t begin,
    std::size_t end,
    std::size_t tile_width,
    const CgNonbondedContext& context) {
    CgNonbondedForceSummary summary;
    if (model.particle_count() < 2) {
        return summary;
    }
    const double screening = model.forcefield.debye_screening_length_nm;
    for_each_tile_pair(model, state, tile_pairs, begin, end, tile_width, [&](
            std::size_t particle_i,
            std::size_t particle_j,
            double,
            double,
            double,
            double r) {
        const PairParameters pair_params =
            resolve_pair_parameters(model, context.matrix, particle_i, particle_j);
        const double particle_lambda =
            0.5 * (model.particles.hydropathy[particle_i] + model.particles.hydropathy[particle_j]);
        for (const auto& resolved : context.terms) {
            const auto& term = resolved.descriptor;
            if (term.scale == 0.0) {
                continue;
            }
            const bool is_debye = resolved.family == NonbondedTermKind::kDebyeHuckel;
            TermEnergyEval eval = is_debye
                ? evaluate_debye_energy(
                      resolved,
                      screening,
                      model.particles.charge[particle_i],
                      model.particles.charge[particle_j],
                      r)
                : evaluate_lj_like_energy(resolved, pair_params, particle_lambda, r);
            if (eval.energy == 0.0) {
                continue;
            }
            if (term.switched) {
                const double cutoff =
                    pair_params.has_cutoff && pair_params.cutoff_nm > 0.0 ? pair_params.cutoff_nm :
                    (term.cutoff_nm > 0.0 ? term.cutoff_nm :
                     default_cutoff_for_family(resolved.family, pair_params.sigma_nm));
                apply_energy_switch(term, r, cutoff, eval);
            }

            summary.potential_energy_kjmol += eval.energy;
            if (is_debye) {
                summary.debye_potential_kjmol += eval.energy;
                ++summary.debye_pairs;
            } else {
                summary.hps_potential_kjmol += eval.energy;
                ++summary.hps_pairs;
            }
        }
    });
    return summary;
}

}  // namespace hpcmd::md
