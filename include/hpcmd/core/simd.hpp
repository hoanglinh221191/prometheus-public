#pragma once

#include <string_view>

namespace hpcmd::core {

enum class SimdBackendPreference {
    kAvx2,
    kPreferAvx512,
};

enum class ResolvedSimdBackend {
    kAvx2,
    kAvx512,
};

[[nodiscard]] std::string_view simd_backend_name(SimdBackendPreference preference) noexcept;
[[nodiscard]] std::string_view simd_backend_name(ResolvedSimdBackend backend) noexcept;

}  // namespace hpcmd::core
