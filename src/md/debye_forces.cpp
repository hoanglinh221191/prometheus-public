#include "hpcmd/md/debye_forces.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <immintrin.h>

namespace hpcmd::md {
namespace {

inline constexpr double kDebyeMinimumDistanceNm = 0.1;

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
    const __m256d scaled = _mm256_div_pd(delta, box);
    const __m256d nearest =
        _mm256_round_pd(scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return _mm256_fnmadd_pd(box, nearest, delta);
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
    const __m256d screening_length = _mm256_set1_pd(screening_length_nm);
    const __m256d coeff = _mm256_set1_pd(electrostatic_coeff);
    const __m256d minimum_distance = _mm256_set1_pd(kDebyeMinimumDistanceNm);

    alignas(32) std::array<double, 4> qiqj_lane{};
    alignas(32) std::array<double, 4> safe_r_lane{};
    alignas(32) std::array<double, 4> exp_lane{};
    alignas(32) std::array<double, 4> fx_lane{};
    alignas(32) std::array<double, 4> fy_lane{};
    alignas(32) std::array<double, 4> fz_lane{};
    alignas(32) std::array<double, 4> energy_lane{};
    alignas(32) std::array<double, 4> force_norm_lane{};
    alignas(32) std::array<double, 4> distance_lane{};

    const std::size_t particle_count = model.particle_count();
    const std::size_t base_i = static_cast<std::size_t>(tile_pair.tile_i) * kPairTileWidth;
    const std::size_t base_j = static_cast<std::size_t>(tile_pair.tile_j) * kPairTileWidth;
    const __m256d xj = _mm256_load_pd(state.x.data() + base_j);
    const __m256d yj = _mm256_load_pd(state.y.data() + base_j);
    const __m256d zj = _mm256_load_pd(state.z.data() + base_j);
    const __m256d qj = _mm256_load_pd(model.particles.charge.data() + base_j);

    for (std::size_t lane_i = 0; lane_i < kPairTileWidth; ++lane_i) {
        const auto shift = static_cast<unsigned>(lane_i * kPairTileWidth);
        const std::uint64_t row_mask = (tile_pair.lane_mask >> shift) & 0xFULL;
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
        const __m256d qi = _mm256_set1_pd(model.particles.charge[particle_i]);

        const __m256d dx = apply_minimum_image(_mm256_sub_pd(xj, xi), box.x);
        const __m256d dy = apply_minimum_image(_mm256_sub_pd(yj, yi), box.y);
        const __m256d dz = apply_minimum_image(_mm256_sub_pd(zj, zi), box.z);
        const __m256d r2 =
            _mm256_fmadd_pd(dx, dx, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dz, dz)));
        const __m256d r = _mm256_sqrt_pd(r2);
        const __m256d safe_r = _mm256_max_pd(r, minimum_distance);
        const __m256d qiqj = _mm256_mul_pd(qi, qj);

        _mm256_store_pd(qiqj_lane.data(), qiqj);
        _mm256_store_pd(safe_r_lane.data(), safe_r);
        for (std::size_t lane = 0; lane < 4; ++lane) {
            exp_lane[lane] = std::exp(-safe_r_lane[lane] / screening_length_nm);
        }

        const __m256d exp_term = _mm256_load_pd(exp_lane.data());
        const __m256d energy = _mm256_mul_pd(coeff, _mm256_mul_pd(qiqj, _mm256_div_pd(exp_term, safe_r)));
        const __m256d inverse_safe_r = _mm256_div_pd(_mm256_set1_pd(1.0), safe_r);
        const __m256d inverse_screening_length =
            _mm256_div_pd(_mm256_set1_pd(1.0), screening_length);
        const __m256d force_over_r = _mm256_mul_pd(
            _mm256_sub_pd(_mm256_setzero_pd(), _mm256_mul_pd(coeff, qiqj)),
            _mm256_mul_pd(
                exp_term,
                _mm256_mul_pd(
                    inverse_safe_r,
                    _mm256_add_pd(
                        inverse_screening_length,
                        inverse_safe_r))));

        _mm256_store_pd(fx_lane.data(), _mm256_mul_pd(force_over_r, _mm256_mul_pd(dx, inverse_safe_r)));
        _mm256_store_pd(fy_lane.data(), _mm256_mul_pd(force_over_r, _mm256_mul_pd(dy, inverse_safe_r)));
        _mm256_store_pd(fz_lane.data(), _mm256_mul_pd(force_over_r, _mm256_mul_pd(dz, inverse_safe_r)));
        _mm256_store_pd(energy_lane.data(), energy);
        _mm256_store_pd(distance_lane.data(), r);
        _mm256_store_pd(
            force_norm_lane.data(),
            _mm256_sqrt_pd(
                _mm256_fmadd_pd(
                    _mm256_load_pd(fx_lane.data()),
                    _mm256_load_pd(fx_lane.data()),
                    _mm256_fmadd_pd(
                        _mm256_load_pd(fy_lane.data()),
                        _mm256_load_pd(fy_lane.data()),
                        _mm256_mul_pd(
                            _mm256_load_pd(fz_lane.data()),
                            _mm256_load_pd(fz_lane.data()))))));

        double sum_fx_i = 0.0;
        double sum_fy_i = 0.0;
        double sum_fz_i = 0.0;

        for (std::size_t lane_j = 0; lane_j < kPairTileWidth; ++lane_j) {
            const auto lane_bit = 1ULL << static_cast<unsigned>(lane_j);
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

DebyeForceSummary compute_debye_forces_avx2(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state) {
    PairTileEnumerator pair_enumerator(kDebyeCutoffNm);
    return compute_debye_forces_avx2(model, state, pair_enumerator.tile_pairs(model, state));
}

DebyeForceSummary compute_debye_forces_avx2(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    const TilePairList& tile_pairs) {
    return compute_debye_forces_avx2_range(
        model,
        state,
        ForceBufferView{state.fx.data(), state.fy.data(), state.fz.data()},
        tile_pairs,
        0,
        tile_pairs.size());
}

DebyeForceSummary compute_debye_forces_avx2_range(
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
