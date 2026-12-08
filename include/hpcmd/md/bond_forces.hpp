#pragma once

#include "hpcmd/core/simd.hpp"
#include "hpcmd/core/model.hpp"
#include "hpcmd/md/force_buffer.hpp"

namespace hpcmd::md {

struct BondForceSummary {
    double potential_energy_kjmol = 0.0;
    double bond_potential_kjmol = 0.0;
    double angle_potential_kjmol = 0.0;
    double dihedral_potential_kjmol = 0.0;
    double max_force_norm = 0.0;
};

[[nodiscard]] BondForceSummary compute_bond_forces_avx2(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state);

[[nodiscard]] BondForceSummary compute_bond_forces_avx2_range(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    ForceBufferView forces,
    std::size_t begin,
    std::size_t end,
    bool collect_energy = true,
    bool collect_force_norm = true);

[[nodiscard]] BondForceSummary compute_bond_forces_avx512(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state);

[[nodiscard]] BondForceSummary compute_bond_forces_avx512_range(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    ForceBufferView forces,
    std::size_t begin,
    std::size_t end,
    bool collect_energy = true,
    bool collect_force_norm = true);

[[nodiscard]] BondForceSummary compute_bond_energy_only(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state);

[[nodiscard]] double compute_kinetic_energy_kjmol(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state);

[[nodiscard]] double compute_kinetic_energy_kjmol_avx512(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state);

[[nodiscard]] double estimate_temperature_kelvin(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state);

[[nodiscard]] double estimate_temperature_kelvin_avx512(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state);

[[nodiscard]] double compute_max_force_norm(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state);

[[nodiscard]] double compute_max_force_norm_avx512(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state);

}  // namespace hpcmd::md
