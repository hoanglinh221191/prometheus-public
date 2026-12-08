#include "hpcmd/md/hps_debye_fused_forces.hpp"

#if HPCMD_ENABLE_AVX512_BACKEND

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <immintrin.h>

#include "hpcmd/md/debye_exp_lut.hpp"

namespace hpcmd::md {
namespace {

inline constexpr double kFusedMinimumDistanceNm = 0.1;
inline constexpr double kFusedMinimumDistanceSqNm =
    kFusedMinimumDistanceNm * kFusedMinimumDistanceNm;
// (2^(1/6))^2: Ashbaugh-Hatch switches from full LJ to lambda * LJ at r_min.
inline constexpr double kAshbaughHatchRminFactorSq =
    1.1224620483093729814 * 1.1224620483093729814;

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

[[nodiscard]] __m512d apply_minimum_image(__m512d delta, double box_length) noexcept {
    if (box_length <= 0.0) {
        return delta;
    }
    const __m512d box = _mm512_set1_pd(box_length);
    const __m512d inv_box = _mm512_set1_pd(1.0 / box_length);
    const __m512d scaled = _mm512_mul_pd(delta, inv_box);
    const __m512d nearest =
        _mm512_roundscale_pd(scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return _mm512_fnmadd_pd(box, nearest, delta);
}

void accumulate_tile_pair_avx512(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    ForceBufferView forces,
    const BoxLengths& box,
    const TilePair& tile_pair,
    const DebyeKernelContext& debye_context,
    const FusedHpsDebyeTerms& terms,
    CgNonbondedForceSummary& summary,
    bool collect_energy) {
    alignas(64) std::array<double, 8> dx_lane{};
    alignas(64) std::array<double, 8> dy_lane{};
    alignas(64) std::array<double, 8> dz_lane{};
    alignas(64) std::array<double, 8> r2_lane{};
    alignas(64) std::array<double, 8> safe_r2_lane{};
    alignas(64) std::array<double, 8> qj_lane{};

    const std::size_t tile_width = hpcmd::core::kAvx512DoubleLaneCount;
    const std::size_t particle_count = model.particle_count();
    const std::size_t base_i = static_cast<std::size_t>(tile_pair.tile_i) * tile_width;
    const std::size_t base_j = static_cast<std::size_t>(tile_pair.tile_j) * tile_width;
    const __m512d xj = _mm512_loadu_pd(state.x.data() + base_j);
    const __m512d yj = _mm512_loadu_pd(state.y.data() + base_j);
    const __m512d zj = _mm512_loadu_pd(state.z.data() + base_j);
    const __m512d sigma_j = _mm512_loadu_pd(model.particles.sigma.data() + base_j);
    const __m512d hydropathy_j = _mm512_loadu_pd(model.particles.hydropathy.data() + base_j);
    const __m512d qj = _mm512_loadu_pd(model.particles.charge.data() + base_j);
    _mm512_store_pd(qj_lane.data(), qj);
    std::uint64_t charged_j_mask = 0U;
    for (std::size_t lane_j = 0; lane_j < tile_width; ++lane_j) {
        if (base_j + lane_j < particle_count && qj_lane[lane_j] != 0.0) {
            charged_j_mask |= 1ULL << static_cast<unsigned>(lane_j);
        }
    }

    const __m512d epsilon = _mm512_set1_pd(model.forcefield.hps_epsilon_kjmol);
    const __m512d half = _mm512_set1_pd(0.5);
    const __m512d one = _mm512_set1_pd(1.0);
    const __m512d zero = _mm512_setzero_pd();
    const __m512d minimum_distance_sq = _mm512_set1_pd(kFusedMinimumDistanceSqNm);
    const __m512d four_epsilon = _mm512_mul_pd(_mm512_set1_pd(4.0), epsilon);
    const __m512d rmin_factor_sq = _mm512_set1_pd(kAshbaughHatchRminFactorSq);
    const __m512d hps_cutoff_sq = _mm512_set1_pd(terms.hps_nm * terms.hps_nm);
    const __m512d inv_hps_cutoff_sq = _mm512_set1_pd(1.0 / (terms.hps_nm * terms.hps_nm));
    const __m512d sixteen = _mm512_set1_pd(16.0);
    const __m512d one_sixteenth = _mm512_set1_pd(1.0 / 16.0);
    const __m512d debye_cutoff_sq = _mm512_set1_pd(terms.debye_nm * terms.debye_nm);
    const double screening_length_nm = model.forcefield.debye_screening_length_nm;
    const double electrostatic_coeff =
        model.forcefield.debye_electrostatic_coeff * model.forcefield.electrostatic_scale;

    for (std::size_t lane_i = 0; lane_i < tile_width; ++lane_i) {
        const auto shift = static_cast<unsigned>(lane_i * tile_width);
        const std::uint64_t row_mask = (tile_pair.lane_mask >> shift) & 0xFFULL;
        const std::uint64_t hps_row_mask =
            (tile_pair.hps_lane_mask >> shift) & 0xFFULL;
        if (row_mask == 0U) {
            continue;
        }
        const std::size_t particle_i = base_i + lane_i;
        if (particle_i >= particle_count) {
            continue;
        }

        const __m512d xi = _mm512_set1_pd(state.x[particle_i]);
        const __m512d yi = _mm512_set1_pd(state.y[particle_i]);
        const __m512d zi = _mm512_set1_pd(state.z[particle_i]);
        const __m512d sigma_i = _mm512_set1_pd(model.particles.sigma[particle_i]);
        const __m512d hydropathy_i = _mm512_set1_pd(model.particles.hydropathy[particle_i]);
        const double qi_scalar = model.particles.charge[particle_i];
        const std::uint64_t charged_row_mask =
            qi_scalar == 0.0 ? 0U : (row_mask & charged_j_mask);

        const __m512d dx = apply_minimum_image(_mm512_sub_pd(xj, xi), box.x);
        const __m512d dy = apply_minimum_image(_mm512_sub_pd(yj, yi), box.y);
        const __m512d dz = apply_minimum_image(_mm512_sub_pd(zj, zi), box.z);
        const __m512d r2 =
            _mm512_fmadd_pd(dx, dx, _mm512_fmadd_pd(dy, dy, _mm512_mul_pd(dz, dz)));
        const __m512d safe_r2 = _mm512_max_pd(r2, minimum_distance_sq);

        double sum_fx_i = 0.0;
        double sum_fy_i = 0.0;
        double sum_fz_i = 0.0;
        const __mmask8 positive_distance_mask =
            _mm512_cmp_pd_mask(r2, zero, _CMP_GT_OQ);
        if (hps_row_mask != 0U) {
            const __m512d sigma_avg =
                _mm512_mul_pd(half, _mm512_add_pd(sigma_i, sigma_j));
            const __m512d sigma_sq = _mm512_mul_pd(sigma_avg, sigma_avg);
            const __m512d pair_cutoff_sq = terms.hps_cutoff_4sigma
                ? _mm512_mul_pd(sixteen, sigma_sq)
                : hps_cutoff_sq;
            const __mmask8 hps_active_mask =
                static_cast<__mmask8>(hps_row_mask) &
                positive_distance_mask &
                _mm512_cmp_pd_mask(r2, pair_cutoff_sq, _CMP_LE_OQ);
            const __m512d raw_lambda =
                _mm512_mul_pd(half, _mm512_add_pd(hydropathy_i, hydropathy_j));
            const __m512d lambda = terms.clamp_lambda
                ? _mm512_min_pd(one, _mm512_max_pd(zero, raw_lambda))
                : raw_lambda;
            // Ashbaugh-Hatch: LJ + (1 - lambda) eps for r <= r_min, lambda * LJ beyond.
            const __mmask8 inner_mask = _mm512_cmp_pd_mask(
                r2, _mm512_mul_pd(rmin_factor_sq, sigma_sq), _CMP_LE_OQ);
            const __m512d lj_scale = _mm512_mask_blend_pd(inner_mask, lambda, one);
            const __m512d prefactor = _mm512_mul_pd(four_epsilon, lj_scale);
            const __m512d inv_safe_r2 = _mm512_div_pd(one, safe_r2);
            const __m512d sr2 = _mm512_mul_pd(sigma_sq, inv_safe_r2);
            const __m512d sr6 = _mm512_mul_pd(_mm512_mul_pd(sr2, sr2), sr2);
            const __m512d sr12 = _mm512_mul_pd(sr6, sr6);
            const __m512d hps_force_over_r = _mm512_mul_pd(
                prefactor,
                _mm512_mul_pd(
                    _mm512_add_pd(
                        _mm512_mul_pd(_mm512_set1_pd(-12.0), sr12),
                        _mm512_mul_pd(_mm512_set1_pd(6.0), sr6)),
                    inv_safe_r2));
            const __m512d hps_fx = _mm512_mul_pd(hps_force_over_r, dx);
            const __m512d hps_fy = _mm512_mul_pd(hps_force_over_r, dy);
            const __m512d hps_fz = _mm512_mul_pd(hps_force_over_r, dz);
            _mm512_mask_storeu_pd(
                forces.fx + base_j,
                hps_active_mask,
                _mm512_mask_sub_pd(
                    _mm512_loadu_pd(forces.fx + base_j),
                    hps_active_mask,
                    _mm512_loadu_pd(forces.fx + base_j),
                    hps_fx));
            _mm512_mask_storeu_pd(
                forces.fy + base_j,
                hps_active_mask,
                _mm512_mask_sub_pd(
                    _mm512_loadu_pd(forces.fy + base_j),
                    hps_active_mask,
                    _mm512_loadu_pd(forces.fy + base_j),
                    hps_fy));
            _mm512_mask_storeu_pd(
                forces.fz + base_j,
                hps_active_mask,
                _mm512_mask_sub_pd(
                    _mm512_loadu_pd(forces.fz + base_j),
                    hps_active_mask,
                    _mm512_loadu_pd(forces.fz + base_j),
                    hps_fz));
            sum_fx_i += _mm512_mask_reduce_add_pd(hps_active_mask, hps_fx);
            sum_fy_i += _mm512_mask_reduce_add_pd(hps_active_mask, hps_fy);
            sum_fz_i += _mm512_mask_reduce_add_pd(hps_active_mask, hps_fz);
            summary.hps_pairs +=
                static_cast<std::size_t>(std::popcount(static_cast<unsigned>(hps_active_mask)));
            if (collect_energy && hps_active_mask != 0U) {
                const __m512d lj_energy =
                    _mm512_mul_pd(prefactor, _mm512_sub_pd(sr12, sr6));
                __m512d hps_energy = _mm512_mask_add_pd(
                    lj_energy,
                    inner_mask,
                    lj_energy,
                    _mm512_mul_pd(epsilon, _mm512_sub_pd(one, lambda)));
                if (terms.hps_shifted) {
                    // Both regions subtract lambda * LJ(rc); (sigma / rc)^2 = 1/16 at rc = 4 sigma.
                    const __m512d src2 = terms.hps_cutoff_4sigma
                        ? one_sixteenth
                        : _mm512_mul_pd(sigma_sq, inv_hps_cutoff_sq);
                    const __m512d src6 = _mm512_mul_pd(_mm512_mul_pd(src2, src2), src2);
                    hps_energy = _mm512_sub_pd(
                        hps_energy,
                        _mm512_mul_pd(
                            _mm512_mul_pd(four_epsilon, lambda),
                            _mm512_sub_pd(_mm512_mul_pd(src6, src6), src6)));
                }
                const double energy =
                    _mm512_mask_reduce_add_pd(hps_active_mask, hps_energy);
                summary.hps_potential_kjmol += energy;
                summary.potential_energy_kjmol += energy;
                const __m512d pair_force_norm = _mm512_mul_pd(
                    _mm512_abs_pd(hps_force_over_r),
                    _mm512_sqrt_pd(r2));
                summary.max_pair_force_norm = std::max(
                    summary.max_pair_force_norm,
                    _mm512_mask_reduce_max_pd(hps_active_mask, pair_force_norm));
            }
        }

        if (screening_length_nm > 0.0 && electrostatic_coeff != 0.0) {
            const __mmask8 debye_active_mask =
                static_cast<__mmask8>(row_mask) &
                positive_distance_mask &
                _mm512_cmp_pd_mask(r2, debye_cutoff_sq, _CMP_LE_OQ);
            const std::size_t debye_lanes = static_cast<std::size_t>(
                std::popcount(static_cast<unsigned>(debye_active_mask)));
            summary.debye_pairs += debye_lanes;
            summary.debye_lanes += debye_lanes;
            std::uint64_t charged_active_mask =
                static_cast<std::uint64_t>(debye_active_mask) & charged_row_mask;
            summary.charged_debye_lanes +=
                static_cast<std::size_t>(std::popcount(charged_active_mask));
            if (charged_active_mask != 0U) {
                _mm512_store_pd(safe_r2_lane.data(), safe_r2);
                _mm512_store_pd(dx_lane.data(), dx);
                _mm512_store_pd(dy_lane.data(), dy);
                _mm512_store_pd(dz_lane.data(), dz);
                _mm512_store_pd(r2_lane.data(), r2);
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

CgNonbondedForceSummary compute_hps_debye_fused_forces_avx512_range(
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
        accumulate_tile_pair_avx512(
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

}  // namespace hpcmd::md

#endif
