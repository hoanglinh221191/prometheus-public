#include "hpcmd/exec/replica_plan.hpp"

#include <algorithm>

namespace hpcmd::exec {

std::size_t particle_capped_team_threads(
    std::size_t requested,
    std::size_t particle_count,
    std::size_t min_particles_per_thread) noexcept {
    requested = std::max<std::size_t>(1, requested);
    if (min_particles_per_thread == 0) {
        return requested;
    }
    return std::min(requested, std::max<std::size_t>(1, particle_count / min_particles_per_thread));
}

ReplicaExecutionPlan build_replica_execution_plan(
    const hpcmd::core::RuntimeConfig& runtime,
    const hpcmd::core::RemdConfig& remd) noexcept {
    ReplicaExecutionPlan plan;
    plan.total_replicas = std::max<std::size_t>(1, remd.replicas);
    plan.worker_threads = std::max<std::size_t>(1, runtime.worker_threads);
    plan.requested_threads_per_replica = std::max<std::size_t>(1, runtime.threads_per_replica);
    plan.team_threads = std::min(plan.requested_threads_per_replica, plan.worker_threads);

    const std::size_t max_active_from_threads =
        std::max<std::size_t>(1, plan.worker_threads / plan.team_threads);
    const std::size_t active_cap = runtime.max_active_replicas == 0
        ? plan.total_replicas
        : std::max<std::size_t>(1, runtime.max_active_replicas);

    plan.active_replicas = std::min(plan.total_replicas, std::min(active_cap, max_active_from_threads));
    plan.waves = (plan.total_replicas + plan.active_replicas - 1) / plan.active_replicas;
    plan.idle_worker_threads_per_wave = plan.worker_threads - (plan.active_replicas * plan.team_threads);
    plan.batched = plan.active_replicas < plan.total_replicas;
    return plan;
}

IndexRange replica_range_for_wave(
    const ReplicaExecutionPlan& plan,
    std::size_t wave_index) noexcept {
    if (plan.active_replicas == 0) {
        return {};
    }

    const std::size_t begin = wave_index * plan.active_replicas;
    const std::size_t end = std::min(plan.total_replicas, begin + plan.active_replicas);
    if (begin >= end) {
        return {};
    }
    return IndexRange{begin, end};
}

}  // namespace hpcmd::exec
