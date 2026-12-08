#include "hpcmd/md/bond_forces.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <immintrin.h>

namespace hpcmd::md {
namespace {

inline constexpr double kGasConstantKjMolPerKelvin = 0.00831446261815324;
inline constexpr double kDistanceEpsilon = 1.0e-12;
inline constexpr double kAngleSinEpsilon = 1.0e-8;
inline constexpr double kDihedralFiniteDifferenceNm = 1.0e-6;

struct Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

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

[[nodiscard]] double minimum_image(double delta, double box_length) noexcept {
    if (box_length <= 0.0) {
        return delta;
    }
    return delta - box_length * std::nearbyint(delta / box_length);
}

[[nodiscard]] __m256d apply_minimum_image(
    __m256d delta,
    double box_length) noexcept {
    if (box_length <= 0.0) {
        return delta;
    }
    const __m256d box = _mm256_set1_pd(box_length);
    const __m256d inv_box = _mm256_set1_pd(1.0 / box_length);
    const __m256d nearest = _mm256_round_pd(
        _mm256_mul_pd(delta, inv_box),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return _mm256_fnmadd_pd(box, nearest, delta);
}

[[nodiscard]] Vec3 operator+(const Vec3& lhs, const Vec3& rhs) noexcept {
    return Vec3{lhs.x + rhs.x, lhs.y + rhs.y, lhs.z + rhs.z};
}

[[nodiscard]] Vec3 operator-(const Vec3& lhs, const Vec3& rhs) noexcept {
    return Vec3{lhs.x - rhs.x, lhs.y - rhs.y, lhs.z - rhs.z};
}

[[nodiscard]] Vec3 operator*(double scale, const Vec3& value) noexcept {
    return Vec3{scale * value.x, scale * value.y, scale * value.z};
}

[[nodiscard]] Vec3 minimum_image_displacement(
    const Vec3& from,
    const Vec3& to,
    const BoxLengths& box) noexcept {
    return Vec3{
        minimum_image(to.x - from.x, box.x),
        minimum_image(to.y - from.y, box.y),
        minimum_image(to.z - from.z, box.z),
    };
}

[[nodiscard]] std::array<Vec3, 4> unwrap_dihedral_positions(
    const std::array<Vec3, 4>& wrapped,
    const BoxLengths& box) noexcept {
    std::array<Vec3, 4> unwrapped{};
    unwrapped[0] = wrapped[0];
    for (std::size_t atom = 1; atom < unwrapped.size(); ++atom) {
        unwrapped[atom] =
            unwrapped[atom - 1] +
            minimum_image_displacement(wrapped[atom - 1], wrapped[atom], box);
    }
    return unwrapped;
}

[[nodiscard]] double dot(const Vec3& lhs, const Vec3& rhs) noexcept {
    return lhs.x * rhs.x + lhs.y * rhs.y + lhs.z * rhs.z;
}

[[nodiscard]] Vec3 cross(const Vec3& lhs, const Vec3& rhs) noexcept {
    return Vec3{
        lhs.y * rhs.z - lhs.z * rhs.y,
        lhs.z * rhs.x - lhs.x * rhs.z,
        lhs.x * rhs.y - lhs.y * rhs.x,
    };
}

[[nodiscard]] double norm(const Vec3& value) noexcept {
    return std::sqrt(dot(value, value));
}

[[nodiscard]] Vec3 normalized(const Vec3& value) noexcept {
    const double length = norm(value);
    if (length <= kDistanceEpsilon) {
        return {};
    }
    return (1.0 / length) * value;
}

[[nodiscard]] __m256d horizontal_max4(__m256d values) noexcept {
    const __m128d hi = _mm256_extractf128_pd(values, 1);
    const __m128d lo = _mm256_castpd256_pd128(values);
    __m128d max2 = _mm_max_pd(lo, hi);
    const __m128d shuffled = _mm_shuffle_pd(max2, max2, 0x1);
    max2 = _mm_max_sd(max2, shuffled);
    return _mm256_broadcastsd_pd(max2);
}

void accumulate_angle_forces(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    BondForceSummary& summary) {
    const BoxLengths box = extract_box_lengths(model.box);
    for (const auto& angle : model.angles) {
        if (angle.i >= model.particle_count() ||
            angle.j >= model.particle_count() ||
            angle.k >= model.particle_count()) {
            continue;
        }
        const Vec3 ri{state.x[angle.i], state.y[angle.i], state.z[angle.i]};
        const Vec3 rj{state.x[angle.j], state.y[angle.j], state.z[angle.j]};
        const Vec3 rk{state.x[angle.k], state.y[angle.k], state.z[angle.k]};
        const Vec3 a = minimum_image_displacement(rj, ri, box);
        const Vec3 b = minimum_image_displacement(rj, rk, box);
        const double ra = norm(a);
        const double rb = norm(b);
        if (ra <= kDistanceEpsilon || rb <= kDistanceEpsilon) {
            continue;
        }
        const double cos_theta = std::clamp(dot(a, b) / (ra * rb), -1.0, 1.0);
        const double theta = std::acos(cos_theta);
        const double sin_theta = std::max(kAngleSinEpsilon, std::sqrt(std::max(0.0, 1.0 - cos_theta * cos_theta)));
        const double delta = theta - angle.equilibrium_angle_rad;
        const double d_u_d_theta = angle.force_constant * delta;
        const double factor = d_u_d_theta / sin_theta;

        const Vec3 fi = factor * ((1.0 / (ra * rb)) * b - (cos_theta / (ra * ra)) * a);
        const Vec3 fk = factor * ((1.0 / (ra * rb)) * a - (cos_theta / (rb * rb)) * b);
        const Vec3 fj = (-1.0) * (fi + fk);

        state.fx[angle.i] += fi.x;
        state.fy[angle.i] += fi.y;
        state.fz[angle.i] += fi.z;
        state.fx[angle.j] += fj.x;
        state.fy[angle.j] += fj.y;
        state.fz[angle.j] += fj.z;
        state.fx[angle.k] += fk.x;
        state.fy[angle.k] += fk.y;
        state.fz[angle.k] += fk.z;

        const double energy = 0.5 * angle.force_constant * delta * delta;
        summary.angle_potential_kjmol += energy;
        summary.potential_energy_kjmol += energy;
        summary.max_force_norm = std::max(
            summary.max_force_norm,
            std::max(norm(fi), std::max(norm(fj), norm(fk))));
    }
}

[[nodiscard]] double dihedral_angle_rad(const std::array<Vec3, 4>& r) noexcept {
    const Vec3 b1 = r[1] - r[0];
    const Vec3 b2 = r[2] - r[1];
    const Vec3 b3 = r[3] - r[2];
    const Vec3 n1 = cross(b1, b2);
    const Vec3 n2 = cross(b2, b3);
    const Vec3 b2_unit = normalized(b2);
    const Vec3 m1 = cross(n1, b2_unit);
    return std::atan2(dot(m1, n2), dot(n1, n2));
}

[[nodiscard]] double dihedral_energy_kjmol(
    const hpcmd::core::Dihedral& dihedral,
    const std::array<Vec3, 4>& r) noexcept {
    const double periodicity = dihedral.periodicity == 0.0 ? 1.0 : dihedral.periodicity;
    const double phi = dihedral_angle_rad(r);
    return dihedral.force_constant * (1.0 + std::cos(periodicity * phi - dihedral.phase_rad));
}

void accumulate_dihedral_forces(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    BondForceSummary& summary) {
    const BoxLengths box = extract_box_lengths(model.box);
    for (const auto& dihedral : model.dihedrals) {
        if (dihedral.i >= model.particle_count() ||
            dihedral.j >= model.particle_count() ||
            dihedral.k >= model.particle_count() ||
            dihedral.l >= model.particle_count()) {
            continue;
        }
        std::array<std::size_t, 4> indices{dihedral.i, dihedral.j, dihedral.k, dihedral.l};
        const std::array<Vec3, 4> wrapped{
            Vec3{state.x[dihedral.i], state.y[dihedral.i], state.z[dihedral.i]},
            Vec3{state.x[dihedral.j], state.y[dihedral.j], state.z[dihedral.j]},
            Vec3{state.x[dihedral.k], state.y[dihedral.k], state.z[dihedral.k]},
            Vec3{state.x[dihedral.l], state.y[dihedral.l], state.z[dihedral.l]},
        };
        const std::array<Vec3, 4> r = unwrap_dihedral_positions(wrapped, box);
        const double energy = dihedral_energy_kjmol(dihedral, r);
        summary.dihedral_potential_kjmol += energy;
        summary.potential_energy_kjmol += energy;

        std::array<Vec3, 4> force{};
        for (std::size_t atom = 0; atom < 4; ++atom) {
            for (std::size_t axis = 0; axis < 3; ++axis) {
                auto plus = r;
                auto minus = r;
                double* plus_component =
                    axis == 0 ? &plus[atom].x : (axis == 1 ? &plus[atom].y : &plus[atom].z);
                double* minus_component =
                    axis == 0 ? &minus[atom].x : (axis == 1 ? &minus[atom].y : &minus[atom].z);
                *plus_component += kDihedralFiniteDifferenceNm;
                *minus_component -= kDihedralFiniteDifferenceNm;
                const double derivative =
                    (dihedral_energy_kjmol(dihedral, plus) - dihedral_energy_kjmol(dihedral, minus)) /
                    (2.0 * kDihedralFiniteDifferenceNm);
                double* force_component =
                    axis == 0 ? &force[atom].x : (axis == 1 ? &force[atom].y : &force[atom].z);
                *force_component = -derivative;
            }
        }

        for (std::size_t atom = 0; atom < 4; ++atom) {
            const std::size_t particle = indices[atom];
            state.fx[particle] += force[atom].x;
            state.fy[particle] += force[atom].y;
            state.fz[particle] += force[atom].z;
            summary.max_force_norm = std::max(summary.max_force_norm, norm(force[atom]));
        }
    }
}

}  // namespace

BondForceSummary compute_bond_forces_avx2_range(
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
    const __m256d epsilon = _mm256_set1_pd(kDistanceEpsilon);
    const __m256d half = _mm256_set1_pd(0.5);
    const BoxLengths box = extract_box_lengths(model.box);

    alignas(32) std::array<double, 4> fx_lane{};
    alignas(32) std::array<double, 4> fy_lane{};
    alignas(32) std::array<double, 4> fz_lane{};
    alignas(32) std::array<double, 4> energy_lane{};

    for (std::size_t base = begin; base < end; base += 4) {
        alignas(32) std::array<std::int64_t, 4> indices_i{};
        alignas(32) std::array<std::int64_t, 4> indices_j{};
        alignas(32) std::array<double, 4> force_constant{};
        alignas(32) std::array<double, 4> equilibrium_distance{};

        for (std::size_t lane = 0; lane < 4; ++lane) {
            const std::size_t bond_index = std::min(base + lane, end - 1U);
            const bool active_lane = (base + lane) < end;
            const auto& bond = bonds[bond_index];
            indices_i[lane] = static_cast<std::int64_t>(bond.i);
            indices_j[lane] = static_cast<std::int64_t>(bond.j);
            force_constant[lane] = active_lane ? bond.force_constant : 0.0;
            equilibrium_distance[lane] = active_lane ? bond.equilibrium_distance : 0.0;
        }

        const __m256i idx_i = _mm256_load_si256(reinterpret_cast<const __m256i*>(indices_i.data()));
        const __m256i idx_j = _mm256_load_si256(reinterpret_cast<const __m256i*>(indices_j.data()));
        const __m256d k = _mm256_load_pd(force_constant.data());
        const __m256d r0 = _mm256_load_pd(equilibrium_distance.data());

        const __m256d xi = _mm256_i64gather_pd(state.x.data(), idx_i, 8);
        const __m256d yi = _mm256_i64gather_pd(state.y.data(), idx_i, 8);
        const __m256d zi = _mm256_i64gather_pd(state.z.data(), idx_i, 8);
        const __m256d xj = _mm256_i64gather_pd(state.x.data(), idx_j, 8);
        const __m256d yj = _mm256_i64gather_pd(state.y.data(), idx_j, 8);
        const __m256d zj = _mm256_i64gather_pd(state.z.data(), idx_j, 8);

        const __m256d dx = apply_minimum_image(_mm256_sub_pd(xj, xi), box.x);
        const __m256d dy = apply_minimum_image(_mm256_sub_pd(yj, yi), box.y);
        const __m256d dz = apply_minimum_image(_mm256_sub_pd(zj, zi), box.z);

        const __m256d r2 = _mm256_fmadd_pd(dx, dx, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dz, dz)));
        const __m256d r = _mm256_sqrt_pd(r2);
        const __m256d safe_r = _mm256_max_pd(r, epsilon);
        const __m256d delta = _mm256_sub_pd(r, r0);
        const __m256d inv_r = _mm256_div_pd(_mm256_set1_pd(1.0), safe_r);
        const __m256d f_over_r = _mm256_mul_pd(k, _mm256_mul_pd(delta, inv_r));

        const __m256d fx = _mm256_mul_pd(f_over_r, dx);
        const __m256d fy = _mm256_mul_pd(f_over_r, dy);
        const __m256d fz = _mm256_mul_pd(f_over_r, dz);

        _mm256_store_pd(fx_lane.data(), fx);
        _mm256_store_pd(fy_lane.data(), fy);
        _mm256_store_pd(fz_lane.data(), fz);
        if (collect_energy) {
            const __m256d energy =
                _mm256_mul_pd(half, _mm256_mul_pd(k, _mm256_mul_pd(delta, delta)));
            _mm256_store_pd(energy_lane.data(), energy);
        }

        for (std::size_t lane = 0; lane < 4 && (base + lane) < end; ++lane) {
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
            const __m256d force_magnitude =
                _mm256_andnot_pd(_mm256_set1_pd(-0.0), _mm256_mul_pd(k, delta));
            const __m256d lane_max = horizontal_max4(force_magnitude);
            alignas(32) std::array<double, 4> lane_max_store{};
            _mm256_store_pd(lane_max_store.data(), lane_max);
            summary.max_force_norm = std::max(summary.max_force_norm, lane_max_store[0]);
        }
    }

    return summary;
}

BondForceSummary compute_bond_forces_avx2(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state) {
    state.zero_forces();
    BondForceSummary summary = compute_bond_forces_avx2_range(
        model,
        state,
        ForceBufferView{state.fx.data(), state.fy.data(), state.fz.data()},
        0,
        model.bonds.size(),
        true,
        true);
    accumulate_angle_forces(model, state, summary);
    accumulate_dihedral_forces(model, state, summary);
    return summary;
}

BondForceSummary compute_bond_energy_only(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state) {
    BondForceSummary summary;
    const BoxLengths box = extract_box_lengths(model.box);
    for (const auto& bond : model.bonds) {
        if (bond.i >= model.particle_count() || bond.j >= model.particle_count()) {
            continue;
        }
        const double dx = minimum_image(state.x[bond.j] - state.x[bond.i], box.x);
        const double dy = minimum_image(state.y[bond.j] - state.y[bond.i], box.y);
        const double dz = minimum_image(state.z[bond.j] - state.z[bond.i], box.z);
        const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
        const double delta = r - bond.equilibrium_distance;
        const double energy = 0.5 * bond.force_constant * delta * delta;
        summary.bond_potential_kjmol += energy;
        summary.potential_energy_kjmol += energy;
    }

    for (const auto& angle : model.angles) {
        if (angle.i >= model.particle_count() ||
            angle.j >= model.particle_count() ||
            angle.k >= model.particle_count()) {
            continue;
        }
        const Vec3 ri{state.x[angle.i], state.y[angle.i], state.z[angle.i]};
        const Vec3 rj{state.x[angle.j], state.y[angle.j], state.z[angle.j]};
        const Vec3 rk{state.x[angle.k], state.y[angle.k], state.z[angle.k]};
        const Vec3 a = minimum_image_displacement(rj, ri, box);
        const Vec3 b = minimum_image_displacement(rj, rk, box);
        const double ra = norm(a);
        const double rb = norm(b);
        if (ra <= kDistanceEpsilon || rb <= kDistanceEpsilon) {
            continue;
        }
        const double cos_theta = std::clamp(dot(a, b) / (ra * rb), -1.0, 1.0);
        const double theta = std::acos(cos_theta);
        const double delta = theta - angle.equilibrium_angle_rad;
        const double energy = 0.5 * angle.force_constant * delta * delta;
        summary.angle_potential_kjmol += energy;
        summary.potential_energy_kjmol += energy;
    }

    for (const auto& dihedral : model.dihedrals) {
        if (dihedral.i >= model.particle_count() ||
            dihedral.j >= model.particle_count() ||
            dihedral.k >= model.particle_count() ||
            dihedral.l >= model.particle_count()) {
            continue;
        }
        const std::array<Vec3, 4> wrapped{
            Vec3{state.x[dihedral.i], state.y[dihedral.i], state.z[dihedral.i]},
            Vec3{state.x[dihedral.j], state.y[dihedral.j], state.z[dihedral.j]},
            Vec3{state.x[dihedral.k], state.y[dihedral.k], state.z[dihedral.k]},
            Vec3{state.x[dihedral.l], state.y[dihedral.l], state.z[dihedral.l]},
        };
        const std::array<Vec3, 4> r = unwrap_dihedral_positions(wrapped, box);
        const double energy = dihedral_energy_kjmol(dihedral, r);
        summary.dihedral_potential_kjmol += energy;
        summary.potential_energy_kjmol += energy;
    }
    return summary;
}

double compute_kinetic_energy_kjmol(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state) {
    const std::size_t padded = state.padded_count;
    const __m256d half = _mm256_set1_pd(0.5);
    __m256d sum = _mm256_setzero_pd();

    for (std::size_t i = 0; i < padded; i += 4) {
        const __m256d mass = _mm256_load_pd(model.particles.mass.data() + i);
        const __m256d vx = _mm256_load_pd(state.vx.data() + i);
        const __m256d vy = _mm256_load_pd(state.vy.data() + i);
        const __m256d vz = _mm256_load_pd(state.vz.data() + i);
        const __m256d v2 = _mm256_fmadd_pd(vx, vx, _mm256_fmadd_pd(vy, vy, _mm256_mul_pd(vz, vz)));
        sum = _mm256_add_pd(sum, _mm256_mul_pd(half, _mm256_mul_pd(mass, v2)));
    }

    alignas(32) std::array<double, 4> lanes{};
    _mm256_store_pd(lanes.data(), sum);
    return lanes[0] + lanes[1] + lanes[2] + lanes[3];
}

double estimate_temperature_kelvin(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state) {
    const std::size_t dof = std::max<std::size_t>(1, 3 * model.particle_count());
    const double kinetic = compute_kinetic_energy_kjmol(model, state);
    return (2.0 * kinetic) / (static_cast<double>(dof) * kGasConstantKjMolPerKelvin);
}

double compute_max_force_norm(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state) {
    double max_force = 0.0;
    for (std::size_t i = 0; i < model.particle_count(); ++i) {
        const double norm = std::sqrt(
            state.fx[i] * state.fx[i] +
            state.fy[i] * state.fy[i] +
            state.fz[i] * state.fz[i]);
        max_force = std::max(max_force, norm);
    }
    return max_force;
}

}  // namespace hpcmd::md
