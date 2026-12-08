#pragma once

#include "hpcmd/core/version.hpp"

namespace hpcmd::simd {

inline constexpr bool kCompiledWithAvx2 =
#if defined(__AVX2__) || defined(_M_AVX2)
    true;
#else
    false;
#endif

inline constexpr std::size_t kAlignmentBytes = hpcmd::core::kAlignmentBytes;
inline constexpr std::size_t kDoubleLaneCount = hpcmd::core::kAvx2DoubleLaneCount;

}  // namespace hpcmd::simd
