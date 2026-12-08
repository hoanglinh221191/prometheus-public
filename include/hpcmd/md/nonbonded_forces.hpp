#pragma once

#include <cstddef>
#include <cstdint>

#include "hpcmd/core/model.hpp"
#include "hpcmd/md/force_buffer.hpp"
#include "hpcmd/md/pair_enumerator.hpp"

namespace hpcmd::md {

struct CgNonbondedContext;

struct CgNonbondedForceSummary {
    double hps_potential_kjmol = 0.0;
    double debye_potential_kjmol = 0.0;
    double potential_energy_kjmol = 0.0;
    double max_pair_force_norm = 0.0;
    std::size_t hps_pairs = 0;
    std::size_t debye_pairs = 0;
    std::size_t debye_lanes = 0;
    std::size_t charged_debye_lanes = 0;
    std::size_t debye_table_bins = 0;
    std::uint8_t debye_table_mode_kind = 0;
};

[[nodiscard]] CgNonbondedForceSummary compute_cg_nonbonded_forces(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    const TilePairList& tile_pairs,
    std::size_t tile_width);

[[nodiscard]] CgNonbondedForceSummary compute_cg_nonbonded_forces_range(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    ForceBufferView forces,
    const TilePairList& tile_pairs,
    std::size_t begin,
    std::size_t end,
    std::size_t tile_width);

// Same as above with a context built once per force evaluation
// (make_cg_nonbonded_context); the overload without it builds one per call.
[[nodiscard]] CgNonbondedForceSummary compute_cg_nonbonded_forces_range(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    ForceBufferView forces,
    const TilePairList& tile_pairs,
    std::size_t begin,
    std::size_t end,
    std::size_t tile_width,
    const CgNonbondedContext& context);

[[nodiscard]] CgNonbondedForceSummary compute_cg_nonbonded_energy_only(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    const TilePairList& tile_pairs,
    std::size_t tile_width);

[[nodiscard]] CgNonbondedForceSummary compute_cg_nonbonded_energy_only_range(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    const TilePairList& tile_pairs,
    std::size_t begin,
    std::size_t end,
    std::size_t tile_width);

[[nodiscard]] CgNonbondedForceSummary compute_cg_nonbonded_energy_only_range(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    const TilePairList& tile_pairs,
    std::size_t begin,
    std::size_t end,
    std::size_t tile_width,
    const CgNonbondedContext& context);

}  // namespace hpcmd::md
