#include "hpcmd/md/bond_forces.hpp"

#if HPCMD_ENABLE_AVX512_BACKEND

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <immintrin.h>

namespace hpcmd::md {
namespace {

inline constexpr double kGasConstantKjMolPerKelvin = 0.00831446261815324;
inline constexpr double kDistanceEpsilon = 1.0e-12;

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

[[nodiscard]] __m512d apply_minimum_image(
    __m512d delta,
    double box_length) noexcept {
    if (box_length <= 0.0) {
        return delta;
    }
    const __m512d box = _mm512_set1_pd(box_length);
    const __m512d inv_box = _mm512_set1_pd(1.0 / box_length);
    const __m512d nearest = _mm512_roundscale_pd(
        _mm512_mul_pd(delta, inv_box),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return _mm512_fnmadd_pd(box, nearest, delta);
}

}  // namespace

BondForceSummary compute_bond_forces_avx512_range(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    ForceBufferView forces,
    std::size_t begin,
    std::size_t end,
    bool collect_energy,
    bool collect_force_norm) {
    BondForceSummary summary;
    const auto& bonds = model.bonds;
    end = std::min(end, bonds.size());
    if (begin >= end || forces.fx == nullptr || forces.fy == nullptr ||
        forces.fz == nullptr) {
        return summary;
    }
    const __m512d epsilon = _mm512_set1_pd(kDistanceEpsilon);
    const __m512d half = _mm512_set1_pd(0.5);
    const __m512d one = _mm512_set1_pd(1.0);
    const BoxLengths box = extract_box_lengths(model.box);

    alignas(64) std::array<double, 8> fx_lane{};
    alignas(64) std::array<double, 8> fy_lane{};
    alignas(64) std::array<double, 8> fz_lane{};
    alignas(64) std::array<double, 8> energy_lane{};

    for (std::size_t base = begin; base < end; base += 8) {
        alignas(64) std::array<std::int64_t, 8> indices_i{};
        alignas(64) std::array<std::int64_t, 8> indices_j{};
        alignas(64) std::array<double, 8> force_constant{};
        alignas(64) std::array<double, 8> equilibrium_distance{};

        for (std::size_t lane = 0; lane < 8; ++lane) {
            const std::size_t bond_index = std::min(base + lane, end - 1U);
            const bool active_lane = (base + lane) < end;
            const auto& bond = bonds[bond_index];
            indices_i[lane] = static_cast<std::int64_t>(bond.i);
            indices_j[lane] = static_cast<std::int64_t>(bond.j);
            force_constant[lane] = active_lane ? bond.force_constant : 0.0;
            equilibrium_distance[lane] = active_lane ? bond.equilibrium_distance : 0.0;
        }

        const __m512i idx_i = _mm512_loadu_si512(indices_i.data());
        const __m512i idx_j = _mm512_loadu_si512(indices_j.data());
        const __m512d k = _mm512_loadu_pd(force_constant.data());
        const __m512d r0 = _mm512_loadu_pd(equilibrium_distance.data());

        const __m512d xi = _mm512_i64gather_pd(idx_i, state.x.data(), 8);
        const __m512d yi = _mm512_i64gather_pd(idx_i, state.y.data(), 8);
        const __m512d zi = _mm512_i64gather_pd(idx_i, state.z.data(), 8);
        const __m512d xj = _mm512_i64gather_pd(idx_j, state.x.data(), 8);
        const __m512d yj = _mm512_i64gather_pd(idx_j, state.y.data(), 8);
        const __m512d zj = _mm512_i64gather_pd(idx_j, state.z.data(), 8);

        const __m512d dx = apply_minimum_image(_mm512_sub_pd(xj, xi), box.x);
        const __m512d dy = apply_minimum_image(_mm512_sub_pd(yj, yi), box.y);
        const __m512d dz = apply_minimum_image(_mm512_sub_pd(zj, zi), box.z);

        const __m512d r2 = _mm512_fmadd_pd(dx, dx, _mm512_fmadd_pd(dy, dy, _mm512_mul_pd(dz, dz)));
        const __m512d r = _mm512_sqrt_pd(r2);
        const __m512d safe_r = _mm512_max_pd(r, epsilon);
        const __m512d delta = _mm512_sub_pd(r, r0);
        const __m512d inv_r = _mm512_div_pd(one, safe_r);
        const __m512d f_over_r = _mm512_mul_pd(k, _mm512_mul_pd(delta, inv_r));

        const __m512d fx = _mm512_mul_pd(f_over_r, dx);
        const __m512d fy = _mm512_mul_pd(f_over_r, dy);
        const __m512d fz = _mm512_mul_pd(f_over_r, dz);

        _mm512_storeu_pd(fx_lane.data(), fx);
        _mm512_storeu_pd(fy_lane.data(), fy);
        _mm512_storeu_pd(fz_lane.data(), fz);
        if (collect_energy) {
            const __m512d energy =
                _mm512_mul_pd(half, _mm512_mul_pd(k, _mm512_mul_pd(delta, delta)));
            _mm512_storeu_pd(energy_lane.data(), energy);
        }

        for (std::size_t lane = 0; lane < 8 && (base + lane) < end; ++lane) {
            const auto& bond = bonds[base + lane];
            forces.fx[bond.i] += fx_lane[lane];
            forces.fy[bond.i] += fy_lane[lane];
            forces.fz[bond.i] += fz_lane[lane];

            forces.fx[bond.j] -= fx_lane[lane];
            forces.fy[bond.j] -= fy_lane[lane];
            forces.fz[bond.j] -= fz_lane[lane];

            if (collect_energy) {
                summary.bond_potential_kjmol += energy_lane[lane];
                summary.potential_energy_kjmol += energy_lane[lane];
            }
        }
        if (collect_force_norm) {
            const __m512d force_magnitude =
                _mm512_abs_pd(_mm512_mul_pd(k, delta));
            summary.max_force_norm = std::max(
                summary.max_force_norm,
                _mm512_reduce_max_pd(force_magnitude));
        }
    }

    return summary;
}

BondForceSummary compute_bond_forces_avx512(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state) {
    if (!model.angles.empty() || !model.dihedrals.empty()) {
        return compute_bond_forces_avx2(model, state);
    }
    state.zero_forces();
    return compute_bond_forces_avx512_range(
        model,
        state,
        ForceBufferView{state.fx.data(), state.fy.data(), state.fz.data()},
        0,
        model.bonds.size(),
        true,
        true);
}

double compute_kinetic_energy_kjmol_avx512(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state) {
    const std::size_t padded = state.padded_count;
    const __m512d half = _mm512_set1_pd(0.5);
    __m512d sum = _mm512_setzero_pd();

    for (std::size_t i = 0; i < padded; i += 8) {
        const __m512d mass = _mm512_loadu_pd(model.particles.mass.data() + i);
        const __m512d vx = _mm512_loadu_pd(state.vx.data() + i);
        const __m512d vy = _mm512_loadu_pd(state.vy.data() + i);
        const __m512d vz = _mm512_loadu_pd(state.vz.data() + i);
        const __m512d v2 = _mm512_fmadd_pd(vx, vx, _mm512_fmadd_pd(vy, vy, _mm512_mul_pd(vz, vz)));
        sum = _mm512_add_pd(sum, _mm512_mul_pd(half, _mm512_mul_pd(mass, v2)));
    }

    alignas(64) std::array<double, 8> lanes{};
    _mm512_storeu_pd(lanes.data(), sum);
    double total = 0.0;
    for (double lane : lanes) {
        total += lane;
    }
    return total;
}

double estimate_temperature_kelvin_avx512(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state) {
    const std::size_t dof = std::max<std::size_t>(1, 3 * model.particle_count());
    const double kinetic = compute_kinetic_energy_kjmol_avx512(model, state);
    return (2.0 * kinetic) / (static_cast<double>(dof) * kGasConstantKjMolPerKelvin);
}

double compute_max_force_norm_avx512(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state) {
    const std::size_t particle_count = model.particle_count();
    const std::size_t vector_end = particle_count - (particle_count % 8);
    double max_force = 0.0;

    alignas(64) std::array<double, 8> lanes{};
    for (std::size_t i = 0; i < vector_end; i += 8) {
        const __m512d fx = _mm512_loadu_pd(state.fx.data() + i);
        const __m512d fy = _mm512_loadu_pd(state.fy.data() + i);
        const __m512d fz = _mm512_loadu_pd(state.fz.data() + i);
        const __m512d norm =
            _mm512_sqrt_pd(_mm512_fmadd_pd(fx, fx, _mm512_fmadd_pd(fy, fy, _mm512_mul_pd(fz, fz))));
        _mm512_storeu_pd(lanes.data(), norm);
        for (double lane : lanes) {
            max_force = std::max(max_force, lane);
        }
    }

    for (std::size_t i = vector_end; i < particle_count; ++i) {
        const double norm = std::sqrt(
            state.fx[i] * state.fx[i] +
            state.fy[i] * state.fy[i] +
            state.fz[i] * state.fz[i]);
        max_force = std::max(max_force, norm);
    }

    return max_force;
}

}  // namespace hpcmd::md

#endif
