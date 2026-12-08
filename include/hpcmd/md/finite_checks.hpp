#pragma once

#include <string>

#include "hpcmd/core/model.hpp"

namespace hpcmd::md {

struct FiniteCheckResult {
    bool ok = true;
    std::string message{};
};

[[nodiscard]] FiniteCheckResult check_state_finite(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state);

}  // namespace hpcmd::md
