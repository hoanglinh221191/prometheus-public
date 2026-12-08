#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "hpcmd/core/model.hpp"
#include "hpcmd/md/force_buffer.hpp"
#include "hpcmd/md/pair_enumerator.hpp"

namespace hpcmd::md {

struct CgNonbondedContext;

// Particles whose environment interactions are alchemically scaled.
struct AlchemicalTaggedSelection {
    std::size_t begin = 0;
    std::size_t end = 0;
    std::size_t count = 0;
    std::vector<std::uint8_t> explicit_mask{};

    [[nodiscard]] bool contains(std::size_t particle) const noexcept {
        if (!explicit_mask.empty()) {
            return particle < explicit_mask.size() && explicit_mask[particle] != 0U;
        }
        return particle >= begin && particle < end;
    }
};

[[nodiscard]] AlchemicalTaggedSelection make_alchemical_tagged_selection(
    const hpcmd::core::Model& model);

struct AlchemicalForceSummary {
    double hps_potential_kjmol = 0.0;
    double debye_potential_kjmol = 0.0;
    double restraint_potential_kjmol = 0.0;
    double potential_energy_kjmol = 0.0;
    double dhdl_elec_kjmol = 0.0;
    double dhdl_nb_kjmol = 0.0;
    double max_pair_force_norm = 0.0;
    std::size_t hps_pairs = 0;
    std::size_t debye_pairs = 0;
    std::size_t tagged_particles = 0;
};

[[nodiscard]] AlchemicalForceSummary compute_alchemical_forces(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    const TilePairList& tile_pairs,
    std::size_t tile_width);

[[nodiscard]] AlchemicalForceSummary compute_alchemical_forces_range(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    ForceBufferView forces,
    const TilePairList& tile_pairs,
    std::size_t begin,
    std::size_t end,
    std::size_t tile_width);

// Same as above with the pair context and tagged selection built once per force
// evaluation instead of once per tile chunk.
[[nodiscard]] AlchemicalForceSummary compute_alchemical_forces_range(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    ForceBufferView forces,
    const TilePairList& tile_pairs,
    std::size_t begin,
    std::size_t end,
    std::size_t tile_width,
    const CgNonbondedContext& context,
    const AlchemicalTaggedSelection& tagged);

[[nodiscard]] AlchemicalForceSummary compute_alchemical_energy_only(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    const TilePairList& tile_pairs,
    std::size_t tile_width);

[[nodiscard]] AlchemicalForceSummary compute_alchemical_energy_only_range(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    const TilePairList& tile_pairs,
    std::size_t begin,
    std::size_t end,
    std::size_t tile_width);

[[nodiscard]] AlchemicalForceSummary compute_alchemical_energy_only_range(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    const TilePairList& tile_pairs,
    std::size_t begin,
    std::size_t end,
    std::size_t tile_width,
    const CgNonbondedContext& context,
    const AlchemicalTaggedSelection& tagged);

}  // namespace hpcmd::md
