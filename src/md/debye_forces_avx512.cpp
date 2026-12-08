#include "hpcmd/md/debye_forces.hpp"

#if HPCMD_ENABLE_AVX512_BACKEND

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <immintrin.h>

namespace hpcmd::md {
namespace {

inline constexpr double kDebyeMinimumDistanceNm = 0.1;
inline constexpr double kInvLn2 = 1.442695040888963407359924681001892137;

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
    const __m512d scaled = _mm512_div_pd(delta, box);
    const __m512d nearest =
        _mm512_roundscale_pd(scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return _mm512_fnmadd_pd(box, nearest, delta);
}

[[nodiscard]] __m512d exp_pd_approx(__m512d x) noexcept {
    const __m512d inv_ln2 = _mm512_set1_pd(kInvLn2);
    const __m512d ln2_hi = _mm512_set1_pd(0.693145751953125);
    const __m512d ln2_lo = _mm512_set1_pd(1.4286068203094172e-6);
    const __m512d one = _mm512_set1_pd(1.0);

    const __m512d n_real = _mm512_roundscale_pd(
        _mm512_mul_pd(x, inv_ln2),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512i n_int = _mm512_cvt_roundpd_epi64(
        _mm512_mul_pd(x, inv_ln2),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512d g = _mm512_sub_pd(
        _mm512_sub_pd(x, _mm512_mul_pd(n_real, ln2_hi)),
        _mm512_mul_pd(n_real, ln2_lo));

    const __m512d p = _mm512_fmadd_pd(
        g,
        _mm512_fmadd_pd(
            g,
            _mm512_fmadd_pd(
                g,
                _mm512_fmadd_pd(
                    g,
                    _mm512_fmadd_pd(
                        g,
                        _mm512_add_pd(
                            _mm512_set1_pd(1.0 / 720.0),
                            _mm512_mul_pd(g, _mm512_set1_pd(1.0 / 5040.0))),
                        _mm512_set1_pd(1.0 / 120.0)),
                    _mm512_set1_pd(1.0 / 24.0)),
                _mm512_set1_pd(1.0 / 6.0)),
            _mm512_set1_pd(0.5)),
        one);

    const __m512i exponent = _mm512_slli_epi64(
        _mm512_add_epi64(n_int, _mm512_set1_epi64(1023)),
        52);
    const __m512d two_pow_n = _mm512_castsi512_pd(exponent);
    return _mm512_mul_pd(p, two_pow_n);
}

void accumulate_tile_pair(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    ForceBufferView forces,
    const BoxLengths& box,
    const TilePair& tile_pair,
    DebyeForceSummary& summary) {
    const double screening_length_nm = model.forcefield.debye_screening_length_nm;
    const double electrostatic_coeff =
        model.forcefield.debye_electrostatic_coeff * model.forcefield.electrostatic_scale;
    const __m512d screening_length = _mm512_set1_pd(screening_length_nm);
    const __m512d coeff = _mm512_set1_pd(electrostatic_coeff);
    const __m512d minimum_distance = _mm512_set1_pd(kDebyeMinimumDistanceNm);
    const __m512d one = _mm512_set1_pd(1.0);

    alignas(64) std::array<double, 8> fx_lane{};
    alignas(64) std::array<double, 8> fy_lane{};
    alignas(64) std::array<double, 8> fz_lane{};
    alignas(64) std::array<double, 8> energy_lane{};
    alignas(64) std::array<double, 8> force_norm_lane{};
    alignas(64) std::array<double, 8> distance_lane{};

    const std::size_t particle_count = model.particle_count();
    const std::size_t tile_width = hpcmd::core::kAvx512DoubleLaneCount;
    const std::size_t base_i = static_cast<std::size_t>(tile_pair.tile_i) * tile_width;
    const std::size_t base_j = static_cast<std::size_t>(tile_pair.tile_j) * tile_width;
    const __m512d xj = _mm512_loadu_pd(state.x.data() + base_j);
    const __m512d yj = _mm512_loadu_pd(state.y.data() + base_j);
    const __m512d zj = _mm512_loadu_pd(state.z.data() + base_j);
    const __m512d qj = _mm512_loadu_pd(model.particles.charge.data() + base_j);

    for (std::size_t lane_i = 0; lane_i < tile_width; ++lane_i) {
        const auto shift = static_cast<unsigned>(lane_i * tile_width);
        const std::uint64_t row_mask = (tile_pair.lane_mask >> shift) & 0xFFULL;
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
        const __m512d qi = _mm512_set1_pd(model.particles.charge[particle_i]);

        const __m512d dx = apply_minimum_image(_mm512_sub_pd(xj, xi), box.x);
        const __m512d dy = apply_minimum_image(_mm512_sub_pd(yj, yi), box.y);
        const __m512d dz = apply_minimum_image(_mm512_sub_pd(zj, zi), box.z);
        const __m512d r2 =
            _mm512_fmadd_pd(dx, dx, _mm512_fmadd_pd(dy, dy, _mm512_mul_pd(dz, dz)));
        const __m512d r = _mm512_sqrt_pd(r2);
        const __m512d safe_r = _mm512_max_pd(r, minimum_distance);
        const __m512d qiqj = _mm512_mul_pd(qi, qj);
        const __m512d exp_term = exp_pd_approx(_mm512_div_pd(_mm512_sub_pd(_mm512_setzero_pd(), safe_r), screening_length));
        const __m512d energy = _mm512_mul_pd(coeff, _mm512_mul_pd(qiqj, _mm512_div_pd(exp_term, safe_r)));
        const __m512d inverse_safe_r = _mm512_div_pd(one, safe_r);
        const __m512d inverse_screening_length = _mm512_div_pd(one, screening_length);
        const __m512d force_over_r = _mm512_mul_pd(
            _mm512_sub_pd(_mm512_setzero_pd(), _mm512_mul_pd(coeff, qiqj)),
            _mm512_mul_pd(
                exp_term,
                _mm512_mul_pd(
                    inverse_safe_r,
                    _mm512_add_pd(inverse_screening_length, inverse_safe_r))));
        const __m512d fx = _mm512_mul_pd(force_over_r, _mm512_mul_pd(dx, inverse_safe_r));
        const __m512d fy = _mm512_mul_pd(force_over_r, _mm512_mul_pd(dy, inverse_safe_r));
        const __m512d fz = _mm512_mul_pd(force_over_r, _mm512_mul_pd(dz, inverse_safe_r));
        const __m512d force_norm =
            _mm512_sqrt_pd(_mm512_fmadd_pd(fx, fx, _mm512_fmadd_pd(fy, fy, _mm512_mul_pd(fz, fz))));

        _mm512_storeu_pd(fx_lane.data(), fx);
        _mm512_storeu_pd(fy_lane.data(), fy);
        _mm512_storeu_pd(fz_lane.data(), fz);
        _mm512_storeu_pd(energy_lane.data(), energy);
        _mm512_storeu_pd(distance_lane.data(), r);
        _mm512_storeu_pd(force_norm_lane.data(), force_norm);

        double sum_fx_i = 0.0;
        double sum_fy_i = 0.0;
        double sum_fz_i = 0.0;

        for (std::size_t lane_j = 0; lane_j < tile_width; ++lane_j) {
            const std::uint64_t lane_bit = 1ULL << static_cast<unsigned>(lane_j);
            if ((row_mask & lane_bit) == 0U) {
                continue;
            }

            const std::size_t particle_j = base_j + lane_j;
            if (particle_j >= particle_count) {
                continue;
            }

            if (distance_lane[lane_j] > kDebyeCutoffNm) {
                continue;
            }

            sum_fx_i += fx_lane[lane_j];
            sum_fy_i += fy_lane[lane_j];
            sum_fz_i += fz_lane[lane_j];
            forces.fx[particle_j] -= fx_lane[lane_j];
            forces.fy[particle_j] -= fy_lane[lane_j];
            forces.fz[particle_j] -= fz_lane[lane_j];

            summary.potential_energy_kjmol += energy_lane[lane_j];
            summary.max_pair_force_norm =
                std::max(summary.max_pair_force_norm, force_norm_lane[lane_j]);
            ++summary.evaluated_pairs;
        }

        forces.fx[particle_i] += sum_fx_i;
        forces.fy[particle_i] += sum_fy_i;
        forces.fz[particle_i] += sum_fz_i;
    }
}

}  // namespace

DebyeForceSummary compute_debye_forces_avx512(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state) {
    PairTileEnumerator pair_enumerator(kDebyeCutoffNm, kDefaultNeighborSkinNm, hpcmd::core::kAvx512DoubleLaneCount);
    return compute_debye_forces_avx512(model, state, pair_enumerator.tile_pairs(model, state));
}

DebyeForceSummary compute_debye_forces_avx512(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    const TilePairList& tile_pairs) {
    return compute_debye_forces_avx512_range(
        model,
        state,
        ForceBufferView{state.fx.data(), state.fy.data(), state.fz.data()},
        tile_pairs,
        0,
        tile_pairs.size());
}

DebyeForceSummary compute_debye_forces_avx512_range(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    ForceBufferView forces,
    const TilePairList& tile_pairs,
    std::size_t begin,
    std::size_t end) {
    DebyeForceSummary summary;
    if (model.particle_count() < 2 || model.chain_offsets.size() < 2) {
        return summary;
    }
    if (forces.fx == nullptr || forces.fy == nullptr || forces.fz == nullptr) {
        return summary;
    }

    const BoxLengths box = extract_box_lengths(model.box);
    end = std::min(end, tile_pairs.size());
    for (std::size_t index = begin; index < end; ++index) {
        accumulate_tile_pair(model, state, forces, box, tile_pairs[index], summary);
    }

    return summary;
}

}  // namespace hpcmd::md

#endif
