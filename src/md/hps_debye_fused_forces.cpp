#include "hpcmd/md/hps_debye_fused_forces.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <immintrin.h>
#include <string>

#include "hpcmd/md/debye_exp_lut.hpp"

namespace hpcmd::md {
namespace {

inline constexpr double kFusedMinimumDistanceNm = 0.1;
inline constexpr double kFusedMinimumDistanceSqNm =
    kFusedMinimumDistanceNm * kFusedMinimumDistanceNm;
// (2^(1/6))^2: Ashbaugh-Hatch switches from full LJ to lambda * LJ at r_min.
inline constexpr double kAshbaughHatchRminFactorSq =
    1.1224620483093729814 * 1.1224620483093729814;
inline constexpr double kEligibilityTolerance = 1.0e-12;

struct BoxLengths {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

[[nodiscard]] BoxLengths extract_box_lengths(const hpcmd::core::Box& box) noexcept {
    return BoxLengths{
        std::abs(box.a.x),
        std::abs(box.b.y),
        std::abs(box.c.z),
    };
}

[[nodiscard]] __m256d apply_minimum_image(__m256d delta, double box_length) noexcept {
    if (box_length <= 0.0) {
        return delta;
    }
    const __m256d box = _mm256_set1_pd(box_length);
    const __m256d inv_box = _mm256_set1_pd(1.0 / box_length);
    const __m256d scaled = _mm256_mul_pd(delta, inv_box);
    const __m256d nearest =
        _mm256_round_pd(scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return _mm256_fnmadd_pd(box, nearest, delta);
}

[[nodiscard]] __m256d lane_mask_vector(std::uint64_t mask) noexcept {
    return _mm256_castsi256_pd(_mm256_set_epi64x(
        (mask & 8U) != 0U ? -1LL : 0LL,
        (mask & 4U) != 0U ? -1LL : 0LL,
        (mask & 2U) != 0U ? -1LL : 0LL,
        (mask & 1U) != 0U ? -1LL : 0LL));
}

[[nodiscard]] double horizontal_sum(__m256d values) noexcept {
    const __m128d low = _mm256_castpd256_pd128(values);
    const __m128d high = _mm256_extractf128_pd(values, 1);
    const __m128d pair_sum = _mm_add_pd(low, high);
    const __m128d total = _mm_hadd_pd(pair_sum, pair_sum);
    return _mm_cvtsd_f64(total);
}

[[nodiscard]] std::string descriptor_kind(
    const hpcmd::core::ForcefieldTermDescriptor& term) {
    return term.kind.empty() ? term.name : term.kind;
}

[[nodiscard]] bool nearly_equal(double lhs, double rhs) noexcept {
    return std::abs(lhs - rhs) <= kEligibilityTolerance;
}

[[nodiscard]] bool is_ashbaugh_hatch_kind(const std::string& kind) {
    return kind == "hps_kr" || kind == "hps_urry" || kind == "calvados" ||
           kind == "ashbaugh_hatch";
}

[[nodiscard]] std::string fused_ineligibility_reason(
    const hpcmd::core::Model& model) {
    if (model.alchemical.enabled) {
        return "alchemical force path active";
    }
    if (!model.forcefield.pair_overrides.empty() ||
        !model.forcefield.pair_parameters.empty()) {
        return "pair parameters require generic CG path";
    }
    if (model.forcefield.nonbonded_terms.empty()) {
        return "eligible: default HPS-Debye terms";
    }

    bool saw_hps = false;
    bool saw_debye = false;
    for (const auto& term : model.forcefield.nonbonded_terms) {
        if (term.scale == 0.0) {
            continue;
        }
        if (!nearly_equal(term.scale, 1.0)) {
            return "term scale is not 1.0";
        }
        if (term.switched || term.switch_distance_nm > 0.0) {
            return "switch policy requires generic CG path";
        }
        const std::string kind = descriptor_kind(term);
        if (is_ashbaugh_hatch_kind(kind)) {
            if (saw_hps) {
                return "multiple Ashbaugh-Hatch terms require generic CG path";
            }
            if (kind == "calvados" && term.cutoff_nm <= 0.0) {
                return "calvados term without a cutoff requires generic CG path";
            }
            saw_hps = true;
        } else if (kind == "debye_huckel") {
            if (saw_debye) {
                return "multiple Debye terms require generic CG path";
            }
            saw_debye = true;
        } else {
            return "non-HPS/Debye term requires generic CG path";
        }
    }
    if (!saw_hps || !saw_debye) {
        return "requires both HPS and Debye terms";
    }
    return "eligible: Ashbaugh-Hatch + Debye descriptor set";
}

void accumulate_tile_pair_avx2(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    ForceBufferView forces,
    const BoxLengths& box,
    const TilePair& tile_pair,
    const DebyeKernelContext& debye_context,
    const FusedHpsDebyeTerms& terms,
    CgNonbondedForceSummary& summary,
    bool collect_energy) {
    alignas(32) std::array<double, 4> dx_lane{};
    alignas(32) std::array<double, 4> dy_lane{};
    alignas(32) std::array<double, 4> dz_lane{};
    alignas(32) std::array<double, 4> r2_lane{};
    alignas(32) std::array<double, 4> safe_r2_lane{};
    alignas(32) std::array<double, 4> qj_lane{};

    const std::size_t particle_count = model.particle_count();
    const std::size_t base_i = static_cast<std::size_t>(tile_pair.tile_i) * kPairTileWidth;
    const std::size_t base_j = static_cast<std::size_t>(tile_pair.tile_j) * kPairTileWidth;
    const __m256d xj = _mm256_load_pd(state.x.data() + base_j);
    const __m256d yj = _mm256_load_pd(state.y.data() + base_j);
    const __m256d zj = _mm256_load_pd(state.z.data() + base_j);
    const __m256d sigma_j = _mm256_load_pd(model.particles.sigma.data() + base_j);
    const __m256d hydropathy_j = _mm256_load_pd(model.particles.hydropathy.data() + base_j);
    const __m256d qj = _mm256_load_pd(model.particles.charge.data() + base_j);
    _mm256_store_pd(qj_lane.data(), qj);
    std::uint64_t charged_j_mask = 0U;
    for (std::size_t lane_j = 0; lane_j < kPairTileWidth; ++lane_j) {
        if (base_j + lane_j < particle_count && qj_lane[lane_j] != 0.0) {
            charged_j_mask |= 1ULL << static_cast<unsigned>(lane_j);
        }
    }

    const __m256d epsilon = _mm256_set1_pd(model.forcefield.hps_epsilon_kjmol);
    const __m256d half = _mm256_set1_pd(0.5);
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d zero = _mm256_setzero_pd();
    const __m256d minimum_distance_sq = _mm256_set1_pd(kFusedMinimumDistanceSqNm);
    const __m256d four_epsilon = _mm256_mul_pd(_mm256_set1_pd(4.0), epsilon);
    const __m256d rmin_factor_sq = _mm256_set1_pd(kAshbaughHatchRminFactorSq);
    const __m256d hps_cutoff_sq = _mm256_set1_pd(terms.hps_nm * terms.hps_nm);
    const __m256d inv_hps_cutoff_sq = _mm256_set1_pd(1.0 / (terms.hps_nm * terms.hps_nm));
    const __m256d sixteen = _mm256_set1_pd(16.0);
    const __m256d one_sixteenth = _mm256_set1_pd(1.0 / 16.0);
    const __m256d debye_cutoff_sq = _mm256_set1_pd(terms.debye_nm * terms.debye_nm);
    const double screening_length_nm = model.forcefield.debye_screening_length_nm;
    const double electrostatic_coeff =
        model.forcefield.debye_electrostatic_coeff * model.forcefield.electrostatic_scale;

    for (std::size_t lane_i = 0; lane_i < kPairTileWidth; ++lane_i) {
        const auto shift = static_cast<unsigned>(lane_i * kPairTileWidth);
        const std::uint64_t row_mask = (tile_pair.lane_mask >> shift) & 0xFULL;
        const std::uint64_t hps_row_mask =
            (tile_pair.hps_lane_mask >> shift) & 0xFULL;
        if (row_mask == 0U) {
            continue;
        }

        const std::size_t particle_i = base_i + lane_i;
        if (particle_i >= particle_count) {
            continue;
        }

        const __m256d xi = _mm256_set1_pd(state.x[particle_i]);
        const __m256d yi = _mm256_set1_pd(state.y[particle_i]);
        const __m256d zi = _mm256_set1_pd(state.z[particle_i]);
        const __m256d sigma_i = _mm256_set1_pd(model.particles.sigma[particle_i]);
        const __m256d hydropathy_i = _mm256_set1_pd(model.particles.hydropathy[particle_i]);
        const double qi_scalar = model.particles.charge[particle_i];
        const std::uint64_t charged_row_mask =
            qi_scalar == 0.0 ? 0U : (row_mask & charged_j_mask);

        const __m256d dx = apply_minimum_image(_mm256_sub_pd(xj, xi), box.x);
        const __m256d dy = apply_minimum_image(_mm256_sub_pd(yj, yi), box.y);
        const __m256d dz = apply_minimum_image(_mm256_sub_pd(zj, zi), box.z);
        const __m256d r2 =
            _mm256_fmadd_pd(dx, dx, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dz, dz)));
        const __m256d safe_r2 = _mm256_max_pd(r2, minimum_distance_sq);

        double sum_fx_i = 0.0;
        double sum_fy_i = 0.0;
        double sum_fz_i = 0.0;
        const std::uint64_t positive_distance_mask =
            static_cast<std::uint64_t>(_mm256_movemask_pd(
                _mm256_cmp_pd(r2, zero, _CMP_GT_OQ)));
        if (hps_row_mask != 0U) {
            const __m256d sigma_avg =
                _mm256_mul_pd(half, _mm256_add_pd(sigma_i, sigma_j));
            const __m256d sigma_sq = _mm256_mul_pd(sigma_avg, sigma_avg);
            const __m256d pair_cutoff_sq = terms.hps_cutoff_4sigma
                ? _mm256_mul_pd(sixteen, sigma_sq)
                : hps_cutoff_sq;
            const std::uint64_t hps_active_mask =
                hps_row_mask &
                positive_distance_mask &
                static_cast<std::uint64_t>(_mm256_movemask_pd(
                    _mm256_cmp_pd(r2, pair_cutoff_sq, _CMP_LE_OQ)));
            const __m256d active_mask = lane_mask_vector(hps_active_mask);
            const __m256d raw_lambda =
                _mm256_mul_pd(half, _mm256_add_pd(hydropathy_i, hydropathy_j));
            const __m256d lambda = terms.clamp_lambda
                ? _mm256_min_pd(one, _mm256_max_pd(zero, raw_lambda))
                : raw_lambda;
            // Ashbaugh-Hatch: LJ + (1 - lambda) eps for r <= r_min, lambda * LJ beyond.
            const __m256d inner_mask = _mm256_cmp_pd(
                r2, _mm256_mul_pd(rmin_factor_sq, sigma_sq), _CMP_LE_OQ);
            const __m256d lj_scale = _mm256_blendv_pd(lambda, one, inner_mask);
            const __m256d prefactor = _mm256_mul_pd(four_epsilon, lj_scale);
            const __m256d inv_safe_r2 = _mm256_div_pd(one, safe_r2);
            const __m256d sr2 = _mm256_mul_pd(sigma_sq, inv_safe_r2);
            const __m256d sr6 = _mm256_mul_pd(_mm256_mul_pd(sr2, sr2), sr2);
            const __m256d sr12 = _mm256_mul_pd(sr6, sr6);
            const __m256d hps_force_over_r = _mm256_mul_pd(
                prefactor,
                _mm256_mul_pd(
                    _mm256_add_pd(
                        _mm256_mul_pd(_mm256_set1_pd(-12.0), sr12),
                        _mm256_mul_pd(_mm256_set1_pd(6.0), sr6)),
                    inv_safe_r2));
            const __m256d hps_fx =
                _mm256_and_pd(_mm256_mul_pd(hps_force_over_r, dx), active_mask);
            const __m256d hps_fy =
                _mm256_and_pd(_mm256_mul_pd(hps_force_over_r, dy), active_mask);
            const __m256d hps_fz =
                _mm256_and_pd(_mm256_mul_pd(hps_force_over_r, dz), active_mask);
            _mm256_storeu_pd(
                forces.fx + base_j,
                _mm256_sub_pd(
                    _mm256_loadu_pd(forces.fx + base_j),
                    hps_fx));
            _mm256_storeu_pd(
                forces.fy + base_j,
                _mm256_sub_pd(
                    _mm256_loadu_pd(forces.fy + base_j),
                    hps_fy));
            _mm256_storeu_pd(
                forces.fz + base_j,
                _mm256_sub_pd(
                    _mm256_loadu_pd(forces.fz + base_j),
                    hps_fz));
            sum_fx_i += horizontal_sum(hps_fx);
            sum_fy_i += horizontal_sum(hps_fy);
            sum_fz_i += horizontal_sum(hps_fz);
            summary.hps_pairs +=
                static_cast<std::size_t>(std::popcount(hps_active_mask));
            if (collect_energy && hps_active_mask != 0U) {
                const __m256d inner_shift = _mm256_and_pd(
                    _mm256_mul_pd(epsilon, _mm256_sub_pd(one, lambda)),
                    inner_mask);
                __m256d pair_energy =
                    _mm256_fmadd_pd(prefactor, _mm256_sub_pd(sr12, sr6), inner_shift);
                if (terms.hps_shifted) {
                    // Both regions subtract lambda * LJ(rc); (sigma / rc)^2 = 1/16 at rc = 4 sigma.
                    const __m256d src2 = terms.hps_cutoff_4sigma
                        ? one_sixteenth
                        : _mm256_mul_pd(sigma_sq, inv_hps_cutoff_sq);
                    const __m256d src6 = _mm256_mul_pd(_mm256_mul_pd(src2, src2), src2);
                    pair_energy = _mm256_sub_pd(
                        pair_energy,
                        _mm256_mul_pd(
                            _mm256_mul_pd(four_epsilon, lambda),
                            _mm256_sub_pd(_mm256_mul_pd(src6, src6), src6)));
                }
                const __m256d hps_energy = _mm256_and_pd(pair_energy, active_mask);
                const double energy = horizontal_sum(hps_energy);
                summary.hps_potential_kjmol += energy;
                summary.potential_energy_kjmol += energy;
                alignas(32) std::array<double, 4> pair_force_norm{};
                _mm256_store_pd(
                    pair_force_norm.data(),
                    _mm256_and_pd(
                        _mm256_mul_pd(
                            _mm256_andnot_pd(
                                _mm256_set1_pd(-0.0),
                                hps_force_over_r),
                            _mm256_sqrt_pd(r2)),
                        active_mask));
                for (std::size_t lane = 0; lane < kPairTileWidth; ++lane) {
                    summary.max_pair_force_norm =
                        std::max(summary.max_pair_force_norm, pair_force_norm[lane]);
                }
            }
        }

        if (screening_length_nm > 0.0 && electrostatic_coeff != 0.0) {
            const std::uint64_t debye_active_mask =
                row_mask &
                positive_distance_mask &
                static_cast<std::uint64_t>(_mm256_movemask_pd(
                    _mm256_cmp_pd(r2, debye_cutoff_sq, _CMP_LE_OQ)));
            const std::size_t debye_lanes =
                static_cast<std::size_t>(std::popcount(debye_active_mask));
            summary.debye_pairs += debye_lanes;
            summary.debye_lanes += debye_lanes;
            std::uint64_t charged_active_mask =
                debye_active_mask & charged_row_mask;
            summary.charged_debye_lanes +=
                static_cast<std::size_t>(std::popcount(charged_active_mask));
            if (charged_active_mask != 0U) {
                _mm256_store_pd(safe_r2_lane.data(), safe_r2);
                _mm256_store_pd(dx_lane.data(), dx);
                _mm256_store_pd(dy_lane.data(), dy);
                _mm256_store_pd(dz_lane.data(), dz);
                _mm256_store_pd(r2_lane.data(), r2);
            }
            while (charged_active_mask != 0U) {
                const unsigned lane_j =
                    static_cast<unsigned>(std::countr_zero(charged_active_mask));
                charged_active_mask &= charged_active_mask - 1U;
                const std::size_t particle_j = base_j + lane_j;
                const double qiqj_scalar = qi_scalar * qj_lane[lane_j];
                const DebyeKernelValue debye_value =
                    debye_context.evaluate_r2(safe_r2_lane[lane_j]);
                const double debye_force_over_r =
                    electrostatic_coeff * qiqj_scalar *
                    debye_value.force_over_r_base;
                const double fx = debye_force_over_r * dx_lane[lane_j];
                const double fy = debye_force_over_r * dy_lane[lane_j];
                const double fz = debye_force_over_r * dz_lane[lane_j];
                sum_fx_i += fx;
                sum_fy_i += fy;
                sum_fz_i += fz;
                forces.fx[particle_j] -= fx;
                forces.fy[particle_j] -= fy;
                forces.fz[particle_j] -= fz;
                if (collect_energy) {
                    const double debye_energy =
                        electrostatic_coeff * qiqj_scalar *
                        (debye_value.energy_base - terms.debye_energy_shift);
                    summary.debye_potential_kjmol += debye_energy;
                    summary.potential_energy_kjmol += debye_energy;
                    summary.max_pair_force_norm = std::max(
                        summary.max_pair_force_norm,
                        std::abs(debye_force_over_r) *
                            std::sqrt(r2_lane[lane_j]));
                }
            }
        }
        forces.fx[particle_i] += sum_fx_i;
        forces.fy[particle_i] += sum_fy_i;
        forces.fz[particle_i] += sum_fz_i;
    }
}

}  // namespace

FusedHpsDebyeTerms fused_hps_debye_terms(const hpcmd::core::Model& model) noexcept {
    FusedHpsDebyeTerms terms;
    bool debye_shifted = false;
    for (const auto& term : model.forcefield.nonbonded_terms) {
        if (term.scale == 0.0) {
            continue;
        }
        const std::string& kind = term.kind.empty() ? term.name : term.kind;
        if (is_ashbaugh_hatch_kind(kind)) {
            if (term.cutoff_nm > 0.0) {
                terms.hps_nm = term.cutoff_nm;
            }
            terms.clamp_lambda = kind == "hps_kr";
            terms.hps_cutoff_4sigma = kind == "ashbaugh_hatch";
            terms.hps_shifted = term.shifted;
        } else if (kind == "debye_huckel") {
            if (term.cutoff_nm > 0.0) {
                terms.debye_nm = term.cutoff_nm;
            }
            debye_shifted = term.shifted;
        }
    }
    const double screening = model.forcefield.debye_screening_length_nm;
    if (debye_shifted && screening > 0.0) {
        terms.debye_energy_shift = std::exp(-terms.debye_nm / screening) / terms.debye_nm;
    }
    return terms;
}

bool can_use_fused_hps_debye(const hpcmd::core::Model& model) noexcept {
    return fused_ineligibility_reason(model).starts_with("eligible:");
}

std::string fused_hps_debye_eligibility_reason(const hpcmd::core::Model& model) {
    return fused_ineligibility_reason(model);
}

CgNonbondedForceSummary compute_hps_debye_fused_forces_avx2_range(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    ForceBufferView forces,
    const TilePairList& tile_pairs,
    std::size_t begin,
    std::size_t end,
    bool collect_energy) {
    CgNonbondedForceSummary summary;
    if (model.particle_count() < 2 || forces.fx == nullptr || forces.fy == nullptr ||
        forces.fz == nullptr) {
        return summary;
    }
    const BoxLengths box = extract_box_lengths(model.box);
    const FusedHpsDebyeTerms terms = fused_hps_debye_terms(model);
    const DebyeKernelContext debye_context = make_debye_kernel_context(
        model.forcefield.debye_screening_length_nm,
        kFusedMinimumDistanceNm,
        terms.debye_nm);
    summary.debye_table_bins = debye_context.table_bins;
    summary.debye_table_mode_kind =
        static_cast<std::uint8_t>(debye_context.resolved_mode);
    end = std::min(end, tile_pairs.size());
    for (std::size_t index = begin; index < end; ++index) {
        accumulate_tile_pair_avx2(
            model,
            state,
            forces,
            box,
            tile_pairs[index],
            debye_context,
            terms,
            summary,
            collect_energy);
    }
    return summary;
}

#if !HPCMD_ENABLE_AVX512_BACKEND
CgNonbondedForceSummary compute_hps_debye_fused_forces_avx512_range(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    ForceBufferView forces,
    const TilePairList& tile_pairs,
    std::size_t begin,
    std::size_t end,
    bool collect_energy) {
    return compute_hps_debye_fused_forces_avx2_range(
        model,
        state,
        forces,
        tile_pairs,
        begin,
        end,
        collect_energy);
}
#endif

}  // namespace hpcmd::md
