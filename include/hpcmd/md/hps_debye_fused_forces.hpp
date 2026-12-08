#pragma once

#include <cstddef>
#include <string>

#include "hpcmd/core/model.hpp"
#include "hpcmd/md/force_buffer.hpp"
#include "hpcmd/md/nonbonded_forces.hpp"
#include "hpcmd/md/pair_enumerator.hpp"

namespace hpcmd::md {

// Terms evaluated by the fused Ashbaugh-Hatch (hps_kr, hps_urry, calvados or ashbaugh_hatch)
// + Debye-Huckel kernel.
struct FusedHpsDebyeTerms {
    double hps_nm = kHpsCutoffNm;
    double debye_nm = kDebyeCutoffNm;
    // hps_kr clamps lambda_ij to [0, 1]; the other kinds do not (CALVADOS Trp has
    // lambda > 1, HPS-Urry Glu has lambda < 0).
    bool clamp_lambda = true;
    // ashbaugh_hatch cuts (and shifts) each pair at 4 * sigma_ij instead of hps_nm.
    bool hps_cutoff_4sigma = false;
    // Shifted terms subtract their value at the cutoff from the energy; forces are unchanged.
    bool hps_shifted = false;
    double debye_energy_shift = 0.0;  // exp(-rc / D) / rc for a shifted Debye term
};

[[nodiscard]] FusedHpsDebyeTerms fused_hps_debye_terms(
    const hpcmd::core::Model& model) noexcept;

[[nodiscard]] bool can_use_fused_hps_debye(
    const hpcmd::core::Model& model) noexcept;

[[nodiscard]] std::string fused_hps_debye_eligibility_reason(
    const hpcmd::core::Model& model);

[[nodiscard]] CgNonbondedForceSummary compute_hps_debye_fused_forces_avx2_range(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    ForceBufferView forces,
    const TilePairList& tile_pairs,
    std::size_t begin,
    std::size_t end,
    bool collect_energy = true);

[[nodiscard]] CgNonbondedForceSummary compute_hps_debye_fused_forces_avx512_range(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    ForceBufferView forces,
    const TilePairList& tile_pairs,
    std::size_t begin,
    std::size_t end,
    bool collect_energy = true);

}  // namespace hpcmd::md
