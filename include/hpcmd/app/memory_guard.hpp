#pragma once

#include <cstddef>
#include <cstdint>

#include "hpcmd/core/model.hpp"
#include "hpcmd/core/run_config.hpp"

namespace hpcmd::app {

struct SystemMemoryInfo {
    bool known = false;
    std::uint64_t total_physical_bytes = 0;
    std::uint64_t available_physical_bytes = 0;
};

struct MemoryRequirementEstimate {
    std::size_t replicas = 0;
    std::uint64_t shared_bytes = 0;
    std::uint64_t auxiliary_bytes = 0;
    std::uint64_t per_replica_bytes = 0;
    std::uint64_t thread_overhead_bytes = 0;
    std::uint64_t estimated_peak_bytes = 0;
};

struct MemoryPreflight {
    SystemMemoryInfo system{};
    MemoryRequirementEstimate estimate{};
    std::uint64_t reserve_bytes = 0;
    std::uint64_t available_budget_bytes = 0;
    bool can_run = true;
};

[[nodiscard]] SystemMemoryInfo query_system_memory_info();

[[nodiscard]] MemoryRequirementEstimate estimate_md_memory_requirements(
    const hpcmd::core::Model& model,
    const hpcmd::core::RunConfig& run_config,
    std::size_t replicas);

[[nodiscard]] MemoryPreflight evaluate_memory_preflight(
    const MemoryRequirementEstimate& estimate,
    const SystemMemoryInfo& system);

[[nodiscard]] MemoryPreflight evaluate_md_memory_preflight(
    const hpcmd::core::Model& model,
    const hpcmd::core::RunConfig& run_config,
    std::size_t replicas);

}  // namespace hpcmd::app
