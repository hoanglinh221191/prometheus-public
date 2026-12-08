#pragma once

#include <cstddef>

namespace hpcmd::md {

// Per-step HPS energy bookkeeping. The standalone (1 - lambda) * LJ tile kernels
// that used to live here were removed; HPS pairs run through the fused HPS-KR
// kernel or the generic nonbonded path.
struct HpsForceSummary {
    double potential_energy_kjmol = 0.0;
    double max_pair_force_norm = 0.0;
    std::size_t evaluated_pairs = 0;
};

}  // namespace hpcmd::md
