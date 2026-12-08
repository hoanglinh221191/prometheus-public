#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "hpcmd/core/run_config.hpp"

namespace hpcmd::exec {

struct PlacementHint {
    std::size_t replica_index = 0;
    std::size_t team_index = 0;
    std::size_t worker_index = 0;
};

struct PlacementSummary {
    bool numa_supported = false;
    bool affinity_supported = false;
    std::size_t numa_domains = 1;
    std::size_t logical_cores = 1;
    std::size_t physical_cores = 1;
    std::size_t packages = 1;
    bool topology_detected = false;
    // CPU ids in the inherited affinity mask (taskset, Slurm), ascending; empty where
    // the platform does not report one.
    std::vector<std::size_t> allowed_cpus{};
};

[[nodiscard]] PlacementSummary detect_placement_summary() noexcept;
// CPU id for a worker: its slot among the allowed CPUs, mapped to that CPU's id.
[[nodiscard]] std::size_t preferred_logical_core(
    const hpcmd::core::RuntimeConfig& runtime,
    const PlacementSummary& summary,
    const PlacementHint& hint) noexcept;
[[nodiscard]] bool bind_current_thread(
    const hpcmd::core::RuntimeConfig& runtime,
    const PlacementHint& hint,
    std::string* error_message = nullptr) noexcept;

}  // namespace hpcmd::exec
