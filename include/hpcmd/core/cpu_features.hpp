#pragma once

#include <string>
#include <string_view>

#include "hpcmd/core/run_config.hpp"

namespace hpcmd::core {

struct CpuFeatures {
    std::string vendor_id{};
    bool vendor_amd = false;
    bool avx = false;
    bool avx2 = false;
    bool fma = false;
    bool avx512f = false;
    bool avx512dq = false;
    bool avx512vl = false;

    [[nodiscard]] std::string describe() const;
};

[[nodiscard]] CpuFeatures query_cpu_features();
[[nodiscard]] bool runtime_supports_core();
void require_avx2_runtime(std::string_view command_name);
[[nodiscard]] bool supports_avx512_runtime(const CpuFeatures& features) noexcept;
[[nodiscard]] ResolvedSimdBackend resolve_simd_backend(
    const CpuFeatures& features,
    SimdBackendPreference preference) noexcept;
void resolve_runtime_simd_backend(
    RuntimeConfig& runtime,
    std::string_view command_name);

}  // namespace hpcmd::core
