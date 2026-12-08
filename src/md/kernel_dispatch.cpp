#include "hpcmd/md/kernel_dispatch.hpp"

#include "hpcmd/core/cpu_features.hpp"

namespace hpcmd::md {
namespace {

const KernelDispatch kAvx2Dispatch{
    hpcmd::core::ResolvedSimdBackend::kAvx2,
    hpcmd::core::kAvx2DoubleLaneCount,
    &compute_bond_forces_avx2,
    &compute_bond_forces_avx2_range,
    &compute_debye_forces_avx2,
    &compute_debye_forces_avx2_range,
    &compute_hps_debye_fused_forces_avx2_range,
    &compute_kinetic_energy_kjmol,
    &estimate_temperature_kelvin,
    &compute_max_force_norm,
};

#if HPCMD_ENABLE_AVX512_BACKEND
const KernelDispatch kAvx512Dispatch{
    hpcmd::core::ResolvedSimdBackend::kAvx512,
    hpcmd::core::kAvx512DoubleLaneCount,
    &compute_bond_forces_avx512,
    &compute_bond_forces_avx512_range,
    &compute_debye_forces_avx512,
    &compute_debye_forces_avx512_range,
    &compute_hps_debye_fused_forces_avx512_range,
    &compute_kinetic_energy_kjmol_avx512,
    &estimate_temperature_kelvin_avx512,
    &compute_max_force_norm_avx512,
};
#endif

}  // namespace

const KernelDispatch& resolve_kernel_dispatch(
    hpcmd::core::ResolvedSimdBackend backend) noexcept {
#if HPCMD_ENABLE_AVX512_BACKEND
    if (backend == hpcmd::core::ResolvedSimdBackend::kAvx512) {
        return kAvx512Dispatch;
    }
#else
    (void)backend;
#endif
    return kAvx2Dispatch;
}

const KernelDispatch& host_preferred_kernel_dispatch() noexcept {
    const auto features = hpcmd::core::query_cpu_features();
    return resolve_kernel_dispatch(hpcmd::core::resolve_simd_backend(
        features,
        hpcmd::core::SimdBackendPreference::kPreferAvx512));
}

}  // namespace hpcmd::md
