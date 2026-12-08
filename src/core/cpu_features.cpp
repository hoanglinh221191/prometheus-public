#include "hpcmd/core/cpu_features.hpp"

#include <cstring>
#include <sstream>
#include <stdexcept>

#if defined(_MSC_VER)
#include <immintrin.h>
#include <intrin.h>
#elif defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif

namespace hpcmd::core {
namespace {

struct CpuidLeaf {
    unsigned int eax = 0;
    unsigned int ebx = 0;
    unsigned int ecx = 0;
    unsigned int edx = 0;
};

[[nodiscard]] bool read_cpuid(unsigned int leaf, unsigned int subleaf, CpuidLeaf& out) noexcept {
#if defined(_MSC_VER)
    int regs[4] = {0, 0, 0, 0};
    __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
    out.eax = static_cast<unsigned int>(regs[0]);
    out.ebx = static_cast<unsigned int>(regs[1]);
    out.ecx = static_cast<unsigned int>(regs[2]);
    out.edx = static_cast<unsigned int>(regs[3]);
    return true;
#elif defined(__GNUC__) || defined(__clang__)
    return __get_cpuid_count(leaf, subleaf, &out.eax, &out.ebx, &out.ecx, &out.edx) != 0;
#else
    (void)leaf;
    (void)subleaf;
    (void)out;
    return false;
#endif
}

[[nodiscard]] bool os_supports_avx_state() noexcept {
#if defined(_MSC_VER)
    const unsigned long long xcr0 = _xgetbv(0);
    return (xcr0 & 0x6ULL) == 0x6ULL;
#elif defined(__GNUC__) || defined(__clang__)
    unsigned int eax = 0;
    unsigned int edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    const unsigned long long xcr0 =
        (static_cast<unsigned long long>(edx) << 32U) | static_cast<unsigned long long>(eax);
    return (xcr0 & 0x6ULL) == 0x6ULL;
#else
    return false;
#endif
}

[[nodiscard]] bool os_supports_avx512_state() noexcept {
#if defined(_MSC_VER)
    const unsigned long long xcr0 = _xgetbv(0);
    return (xcr0 & 0xE6ULL) == 0xE6ULL;
#elif defined(__GNUC__) || defined(__clang__)
    unsigned int eax = 0;
    unsigned int edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    const unsigned long long xcr0 =
        (static_cast<unsigned long long>(edx) << 32U) | static_cast<unsigned long long>(eax);
    return (xcr0 & 0xE6ULL) == 0xE6ULL;
#else
    return false;
#endif
}

}  // namespace

std::string_view simd_backend_name(SimdBackendPreference preference) noexcept {
    switch (preference) {
        case SimdBackendPreference::kPreferAvx512:
            return "prefer_avx512";
        case SimdBackendPreference::kAvx2:
        default:
            return "avx2";
    }
}

std::string_view simd_backend_name(ResolvedSimdBackend backend) noexcept {
    switch (backend) {
        case ResolvedSimdBackend::kAvx512:
            return "avx512";
        case ResolvedSimdBackend::kAvx2:
        default:
            return "avx2";
    }
}

std::string CpuFeatures::describe() const {
    std::ostringstream stream;
    stream << "vendor=" << (vendor_id.empty() ? "unknown" : vendor_id)
           << " avx=" << (avx ? "yes" : "no")
           << " avx2=" << (avx2 ? "yes" : "no")
           << " fma=" << (fma ? "yes" : "no")
           << " avx512f=" << (avx512f ? "yes" : "no")
           << " avx512dq=" << (avx512dq ? "yes" : "no")
           << " avx512vl=" << (avx512vl ? "yes" : "no");
    return stream.str();
}

CpuFeatures query_cpu_features() {
    CpuFeatures features;

    CpuidLeaf vendor;
    if (read_cpuid(0U, 0U, vendor)) {
        char vendor_chars[13]{};
        std::memcpy(vendor_chars + 0, &vendor.ebx, sizeof(vendor.ebx));
        std::memcpy(vendor_chars + 4, &vendor.edx, sizeof(vendor.edx));
        std::memcpy(vendor_chars + 8, &vendor.ecx, sizeof(vendor.ecx));
        features.vendor_id = vendor_chars;
        features.vendor_amd = features.vendor_id == "AuthenticAMD";
    }

    CpuidLeaf base;
    if (!read_cpuid(1U, 0U, base)) {
        return features;
    }

    const bool osxsave = (base.ecx & (1U << 27U)) != 0U;
    const bool hw_avx = (base.ecx & (1U << 28U)) != 0U;
    features.fma = (base.ecx & (1U << 12U)) != 0U;

    if (osxsave && hw_avx && os_supports_avx_state()) {
        features.avx = true;
    }

    CpuidLeaf ext;
    if (read_cpuid(7U, 0U, ext) && features.avx) {
        features.avx2 = (ext.ebx & (1U << 5U)) != 0U;
        if (os_supports_avx512_state()) {
            features.avx512f = (ext.ebx & (1U << 16U)) != 0U;
            features.avx512dq = (ext.ebx & (1U << 17U)) != 0U;
            features.avx512vl = (ext.ebx & (1U << 31U)) != 0U;
        }
    }

    return features;
}

bool runtime_supports_core() {
    return query_cpu_features().avx2;
}

bool supports_avx512_runtime(const CpuFeatures& features) noexcept {
    return features.avx512f && features.avx512dq && features.avx512vl;
}

ResolvedSimdBackend resolve_simd_backend(
    const CpuFeatures& features,
    SimdBackendPreference preference) noexcept {
#if HPCMD_ENABLE_AVX512_BACKEND
    if (preference == SimdBackendPreference::kPreferAvx512 &&
        supports_avx512_runtime(features)) {
        return ResolvedSimdBackend::kAvx512;
    }
#else
    (void)features;
    (void)preference;
#endif
    return ResolvedSimdBackend::kAvx2;
}

void require_avx2_runtime(std::string_view command_name) {
    const CpuFeatures features = query_cpu_features();
    if (features.avx2) {
        return;
    }

    std::ostringstream stream;
    stream << "Command '" << command_name
           << "' requires AVX2 support for the runtime core. Detected CPU features: "
           << features.describe();
    throw std::runtime_error(stream.str());
}

void resolve_runtime_simd_backend(
    RuntimeConfig& runtime,
    std::string_view command_name) {
    const CpuFeatures features = query_cpu_features();
    if (runtime.require_avx2 && !features.avx2) {
        std::ostringstream stream;
        stream << "Command '" << command_name
               << "' requires AVX2 support for the runtime core. Detected CPU features: "
               << features.describe();
        throw std::runtime_error(stream.str());
    }

    runtime.resolved_simd_backend = resolve_simd_backend(features, runtime.simd_backend);
}

}  // namespace hpcmd::core
