#pragma once

#include <cstddef>

#include "hpcmd/core/model.hpp"
#include "hpcmd/core/run_config.hpp"
#include "hpcmd/md/kernel_dispatch.hpp"

namespace hpcmd::md {

struct MinimizerResult {
    std::size_t steps_completed = 0;
    double initial_potential_kjmol = 0.0;
    double final_potential_kjmol = 0.0;
    double initial_max_force_norm = 0.0;
    double final_max_force_norm = 0.0;
    bool converged = false;
};

[[nodiscard]] MinimizerResult run_steepest_descent_minimizer(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    const hpcmd::core::MdConfig& md_config);

[[nodiscard]] MinimizerResult run_steepest_descent_minimizer(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    const hpcmd::core::MdConfig& md_config,
    const KernelDispatch& dispatch,
    std::size_t team_threads);

[[nodiscard]] MinimizerResult run_fire_minimizer(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    const hpcmd::core::MdConfig& md_config,
    const KernelDispatch& dispatch,
    std::size_t team_threads);

[[nodiscard]] MinimizerResult run_energy_minimizer(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    const hpcmd::core::MdConfig& md_config,
    const KernelDispatch& dispatch,
    std::size_t team_threads);

}  // namespace hpcmd::md
