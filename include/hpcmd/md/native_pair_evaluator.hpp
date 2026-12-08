#pragma once

#include <string_view>

#include "hpcmd/core/model.hpp"
#include "hpcmd/md/force_registry.hpp"

namespace hpcmd::md {

struct NativePairEval {
    double energy = 0.0;
    double force_over_r = 0.0;
    double dhdl = 0.0;
};

[[nodiscard]] NativePairEval evaluate_native_pair_term(
    NativePairKind kind,
    const hpcmd::core::ForcefieldTermDescriptor& term,
    const PairParameters& pair_params,
    double particle_lambda,
    double r) noexcept;

[[nodiscard]] NativePairEval evaluate_native_pair_term(
    std::string_view kind,
    const hpcmd::core::ForcefieldTermDescriptor& term,
    const PairParameters& pair_params,
    double particle_lambda,
    double r) noexcept;

// Kinds evaluate_native_pair_term handles; debye_huckel is handled by callers.
[[nodiscard]] bool native_pair_kind_supported(std::string_view kind) noexcept;

[[nodiscard]] NativePairEval evaluate_softcore_native_pair_term(
    NativePairKind kind,
    const hpcmd::core::ForcefieldTermDescriptor& term,
    const PairParameters& pair_params,
    double particle_lambda,
    double r,
    double lambda_nb,
    const hpcmd::core::AlchemicalSoftcoreConfig& softcore) noexcept;

[[nodiscard]] NativePairEval evaluate_softcore_native_pair_term(
    std::string_view kind,
    const hpcmd::core::ForcefieldTermDescriptor& term,
    const PairParameters& pair_params,
    double particle_lambda,
    double r,
    double lambda_nb,
    const hpcmd::core::AlchemicalSoftcoreConfig& softcore) noexcept;

}  // namespace hpcmd::md
