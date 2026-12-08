#pragma once

#include <cstddef>

#include "hpcmd/core/run_config.hpp"
#include "hpcmd/exec/executor.hpp"

namespace hpcmd::exec {

struct ReplicaExecutionPlan {
    std::size_t total_replicas = 0;
    std::size_t worker_threads = 1;
    std::size_t requested_threads_per_replica = 1;
    std::size_t team_threads = 1;
    std::size_t active_replicas = 1;
    std::size_t waves = 1;
    std::size_t idle_worker_threads_per_wave = 0;
    bool batched = false;
};

// Largest team size up to `requested` that leaves each worker at least
// `min_particles_per_thread` particles (at least 1); 0 disables the cap.
[[nodiscard]] std::size_t particle_capped_team_threads(
    std::size_t requested,
    std::size_t particle_count,
    std::size_t min_particles_per_thread) noexcept;

[[nodiscard]] ReplicaExecutionPlan build_replica_execution_plan(
    const hpcmd::core::RuntimeConfig& runtime,
    const hpcmd::core::RemdConfig& remd) noexcept;

[[nodiscard]] IndexRange replica_range_for_wave(
    const ReplicaExecutionPlan& plan,
    std::size_t wave_index) noexcept;

}  // namespace hpcmd::exec
