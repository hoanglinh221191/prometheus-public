#pragma once

#include <cstddef>

#include "hpcmd/core/model.hpp"
#include "hpcmd/md/force_buffer.hpp"
#include "hpcmd/md/pair_enumerator.hpp"

namespace hpcmd::md {

struct DebyeForceSummary {
    double potential_energy_kjmol = 0.0;
    double max_pair_force_norm = 0.0;
    std::size_t evaluated_pairs = 0;
};

[[nodiscard]] DebyeForceSummary compute_debye_forces_avx2(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state);

[[nodiscard]] DebyeForceSummary compute_debye_forces_avx2(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    const TilePairList& tile_pairs);

[[nodiscard]] DebyeForceSummary compute_debye_forces_avx2_range(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    ForceBufferView forces,
    const TilePairList& tile_pairs,
    std::size_t begin,
    std::size_t end);

[[nodiscard]] DebyeForceSummary compute_debye_forces_avx512(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state);

[[nodiscard]] DebyeForceSummary compute_debye_forces_avx512(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    const TilePairList& tile_pairs);

[[nodiscard]] DebyeForceSummary compute_debye_forces_avx512_range(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    ForceBufferView forces,
    const TilePairList& tile_pairs,
    std::size_t begin,
    std::size_t end);

}  // namespace hpcmd::md
