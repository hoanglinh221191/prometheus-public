#pragma once

#include <cstddef>

#include "hpcmd/core/simd.hpp"
#include "hpcmd/core/model.hpp"
#include "hpcmd/md/bond_forces.hpp"
#include "hpcmd/md/debye_forces.hpp"
#include "hpcmd/md/force_buffer.hpp"
#include "hpcmd/md/hps_forces.hpp"
#include "hpcmd/md/hps_debye_fused_forces.hpp"
#include "hpcmd/md/pair_enumerator.hpp"

namespace hpcmd::md {

struct KernelDispatch {
    using BondForcesFn = BondForceSummary (*)(
        const hpcmd::core::Model&,
        hpcmd::core::SoAState&);
    using BondForcesRangeFn = BondForceSummary (*)(
        const hpcmd::core::Model&,
        const hpcmd::core::SoAState&,
        ForceBufferView,
        std::size_t,
        std::size_t,
        bool,
        bool);
    using DebyeForcesFn = DebyeForceSummary (*)(
        const hpcmd::core::Model&,
        hpcmd::core::SoAState&,
        const TilePairList&);
    using DebyeForcesRangeFn = DebyeForceSummary (*)(
        const hpcmd::core::Model&,
        const hpcmd::core::SoAState&,
        ForceBufferView,
        const TilePairList&,
        std::size_t,
        std::size_t);
    using FusedHpsDebyeForcesRangeFn = CgNonbondedForceSummary (*)(
        const hpcmd::core::Model&,
        const hpcmd::core::SoAState&,
        ForceBufferView,
        const TilePairList&,
        std::size_t,
        std::size_t,
        bool);
    using ReductionFn = double (*)(
        const hpcmd::core::Model&,
        const hpcmd::core::SoAState&);

    hpcmd::core::ResolvedSimdBackend backend = hpcmd::core::ResolvedSimdBackend::kAvx2;
    std::size_t tile_width = hpcmd::core::kAvx2DoubleLaneCount;
    BondForcesFn compute_bond_forces = nullptr;
    BondForcesRangeFn compute_bond_forces_range = nullptr;
    DebyeForcesFn compute_debye_forces = nullptr;
    DebyeForcesRangeFn compute_debye_forces_range = nullptr;
    FusedHpsDebyeForcesRangeFn compute_hps_debye_fused_forces_range = nullptr;
    ReductionFn compute_kinetic_energy = nullptr;
    ReductionFn compute_temperature = nullptr;
    ReductionFn compute_max_force_norm = nullptr;
};

[[nodiscard]] const KernelDispatch& resolve_kernel_dispatch(
    hpcmd::core::ResolvedSimdBackend backend) noexcept;
[[nodiscard]] const KernelDispatch& host_preferred_kernel_dispatch() noexcept;

}  // namespace hpcmd::md
