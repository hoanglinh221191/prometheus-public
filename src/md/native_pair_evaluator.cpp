#include "hpcmd/md/native_pair_evaluator.hpp"

#include <algorithm>
#include <cmath>

#include "hpcmd/md/pair_enumerator.hpp"

namespace hpcmd::md {
namespace {

inline constexpr double kMinimumDistanceNm = 0.1;
inline constexpr double kWcaMinimumFactor = 1.1224620483093729814;

[[nodiscard]] double lj_energy_at(
    double epsilon_kjmol,
    double sigma_nm,
    double r) noexcept {
    if (epsilon_kjmol == 0.0 || sigma_nm <= 0.0 || r <= 0.0) {
        return 0.0;
    }
    const double safe_r = std::max(r, kMinimumDistanceNm);
    const double sr = sigma_nm / safe_r;
    const double sr2 = sr * sr;
    const double sr6 = sr2 * sr2 * sr2;
    return 4.0 * epsilon_kjmol * (sr6 * sr6 - sr6);
}

[[nodiscard]] NativePairEval evaluate_ashbaugh_hatch(
    const hpcmd::core::ForcefieldTermDescriptor& term,
    const PairParameters& pair_params,
    double particle_lambda,
    double r,
    bool pair_sigma_cutoff,
    bool clamp_lambda,
    double default_cutoff_nm = 0.0) noexcept {
    const double sigma = pair_params.sigma_nm;
    const double epsilon = pair_params.epsilon_kjmol * term.scale;
    const double term_cutoff = term.cutoff_nm > 0.0 ? term.cutoff_nm : default_cutoff_nm;
    const double cutoff =
        pair_params.has_cutoff && pair_params.cutoff_nm > 0.0
            ? pair_params.cutoff_nm
            : (pair_sigma_cutoff ? 4.0 * sigma : term_cutoff);
    if (sigma <= 0.0 || epsilon == 0.0 || cutoff <= 0.0 || r > cutoff) {
        return {};
    }
    const double raw_lambda = pair_params.has_lambda ? pair_params.lambda : particle_lambda;
    const double lambda = clamp_lambda ? std::clamp(raw_lambda, 0.0, 1.0) : raw_lambda;
    const double safe_r = std::max(r, kMinimumDistanceNm);
    const double sr = sigma / safe_r;
    const double sr2 = sr * sr;
    const double sr6 = sr2 * sr2 * sr2;
    const double sr12 = sr6 * sr6;
    const double lj = 4.0 * epsilon * (sr12 - sr6);
    const double lj_force_over_r =
        4.0 * epsilon * (-12.0 * sr12 + 6.0 * sr6) / (safe_r * safe_r);
    const double wca_cutoff = kWcaMinimumFactor * sigma;

    NativePairEval eval;
    if (r <= wca_cutoff) {
        eval.energy = lj + epsilon * (1.0 - lambda);
        eval.force_over_r = lj_force_over_r;
    } else {
        eval.energy = lambda * lj;
        eval.force_over_r = lambda * lj_force_over_r;
    }
    if (term.shifted) {
        eval.energy -= lambda * lj_energy_at(epsilon, sigma, cutoff);
    }
    return eval;
}

[[nodiscard]] NativePairEval evaluate_wang_frenkel(
    const hpcmd::core::ForcefieldTermDescriptor& term,
    const PairParameters& pair_params,
    double r) noexcept {
    const double sigma = pair_params.sigma_nm;
    const double epsilon = pair_params.epsilon_kjmol * term.scale;
    const double nu = pair_params.nu;
    const double mu = pair_params.mu;
    const double cutoff =
        pair_params.has_cutoff && pair_params.cutoff_nm > 0.0
            ? pair_params.cutoff_nm
            : term.cutoff_nm;
    if (sigma <= 0.0 || epsilon == 0.0 || nu <= 0.0 || mu <= 0.0 ||
        cutoff <= sigma || r >= cutoff) {
        return {};
    }
    const double safe_r = std::max(r, kMinimumDistanceNm);
    const double p = 2.0 * mu;
    const double q = 2.0 * nu;
    const double rc_sigma_p = std::pow(cutoff / sigma, p);
    const double alpha =
        2.0 * nu * rc_sigma_p *
        std::pow((1.0 + 2.0 * nu) / (2.0 * nu * (rc_sigma_p - 1.0)), 2.0 * nu + 1.0);
    const double sigma_r_p = std::pow(sigma / safe_r, p);
    const double rc_r_p = std::pow(cutoff / safe_r, p);
    const double attraction = sigma_r_p - 1.0;
    const double cutoff_factor = rc_r_p - 1.0;
    const double cutoff_factor_q = std::pow(cutoff_factor, q);
    const double d_attraction_dr = -p * sigma_r_p / safe_r;
    const double d_cutoff_factor_dr = -p * rc_r_p / safe_r;

    NativePairEval eval;
    eval.energy = epsilon * alpha * attraction * cutoff_factor_q;
    eval.force_over_r =
        epsilon * alpha *
        (d_attraction_dr * cutoff_factor_q +
         attraction * q * std::pow(cutoff_factor, q - 1.0) * d_cutoff_factor_dr) /
        safe_r;
    return eval;
}

}  // namespace

NativePairEval evaluate_native_pair_term(
    NativePairKind kind,
    const hpcmd::core::ForcefieldTermDescriptor& term,
    const PairParameters& pair_params,
    double particle_lambda,
    double r) noexcept {
    switch (kind) {
        case NativePairKind::kHpsKr:
            return evaluate_ashbaugh_hatch(
                term, pair_params, particle_lambda, r, false, true, kHpsCutoffNm);
        case NativePairKind::kHpsUrry:
            // Regy 2021 HOOMD setup: one cutoff for every pair, lambda_ij unclamped (Glu < 0).
            return evaluate_ashbaugh_hatch(
                term, pair_params, particle_lambda, r, false, false, kHpsCutoffNm);
        case NativePairKind::kAshbaughHatch:
            // HPS-SS LAMMPS convention: per-pair cutoff 4 * sigma_ij, lambda_ij unclamped.
            return evaluate_ashbaugh_hatch(term, pair_params, particle_lambda, r, true, false);
        case NativePairKind::kCalvados:
            // CALVADOS uses lambda_ij = (lambda_i + lambda_j) / 2 unclamped (Trp has lambda > 1).
            return evaluate_ashbaugh_hatch(term, pair_params, particle_lambda, r, false, false);
        case NativePairKind::kWangFrenkel:
            return evaluate_wang_frenkel(term, pair_params, r);
        case NativePairKind::kNone:
            break;
    }
    return {};
}

NativePairEval evaluate_native_pair_term(
    std::string_view kind,
    const hpcmd::core::ForcefieldTermDescriptor& term,
    const PairParameters& pair_params,
    double particle_lambda,
    double r) noexcept {
    return evaluate_native_pair_term(
        native_pair_kind_from_name(kind), term, pair_params, particle_lambda, r);
}

bool native_pair_kind_supported(std::string_view kind) noexcept {
    return native_pair_kind_from_name(kind) != NativePairKind::kNone;
}

NativePairEval evaluate_softcore_native_pair_term(
    std::string_view kind,
    const hpcmd::core::ForcefieldTermDescriptor& term,
    const PairParameters& pair_params,
    double particle_lambda,
    double r,
    double lambda_nb,
    const hpcmd::core::AlchemicalSoftcoreConfig& softcore) noexcept {
    return evaluate_softcore_native_pair_term(
        native_pair_kind_from_name(kind), term, pair_params, particle_lambda, r, lambda_nb, softcore);
}

NativePairEval evaluate_softcore_native_pair_term(
    NativePairKind kind,
    const hpcmd::core::ForcefieldTermDescriptor& term,
    const PairParameters& pair_params,
    double particle_lambda,
    double r,
    double lambda_nb,
    const hpcmd::core::AlchemicalSoftcoreConfig& softcore) noexcept {
    const double lambda = std::clamp(lambda_nb, 0.0, 1.0);
    if (r <= 0.0 || pair_params.sigma_nm <= 0.0) {
        return {};
    }
    const double radial_power = static_cast<double>(std::max<std::uint32_t>(1U, softcore.radial_power));
    const double lambda_power = static_cast<double>(std::max<std::uint32_t>(1U, softcore.lambda_power));
    const double one_minus = 1.0 - lambda;
    const double sigma_power = std::pow(pair_params.sigma_nm, radial_power);
    const double r_power = std::pow(r, radial_power);
    const double extra =
        std::max(0.0, softcore.alpha) * std::pow(one_minus, lambda_power) * sigma_power;
    const double rsc = std::pow(std::max(0.0, r_power + extra), 1.0 / radial_power);
    const NativePairEval base = evaluate_native_pair_term(kind, term, pair_params, particle_lambda, rsc);
    if (base.energy == 0.0 && base.force_over_r == 0.0) {
        return {};
    }
    const double drsc_dr = std::pow(r / rsc, radial_power - 1.0);
    const double drsc_dlambda =
        -std::max(0.0, softcore.alpha) * lambda_power *
        std::pow(one_minus, lambda_power - 1.0) * sigma_power /
        (radial_power * std::pow(rsc, radial_power - 1.0));
    const double dbase_drsc = base.force_over_r * rsc;
    NativePairEval eval;
    eval.energy = lambda * base.energy;
    eval.force_over_r = lambda * dbase_drsc * drsc_dr / r;
    eval.dhdl = base.energy + lambda * dbase_drsc * drsc_dlambda;
    return eval;
}

}  // namespace hpcmd::md
