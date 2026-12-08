#include "hpcmd/app/memory_guard.hpp"

#include <algorithm>
#include <limits>
#include <string>

#include "hpcmd/md/pair_enumerator.hpp"

#if defined(_WIN32)
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace hpcmd::app {
namespace {

inline constexpr std::uint64_t kPerWorkerOverheadBytes = 2ULL * 1024ULL * 1024ULL;
inline constexpr std::uint64_t kFixedRuntimeFudgeBytes = 64ULL * 1024ULL * 1024ULL;
inline constexpr std::uint64_t kMinimumReserveBytes = 1024ULL * 1024ULL * 1024ULL;

[[nodiscard]] std::uint64_t saturating_add(std::uint64_t lhs, std::uint64_t rhs) noexcept {
    if (rhs > std::numeric_limits<std::uint64_t>::max() - lhs) {
        return std::numeric_limits<std::uint64_t>::max();
    }
    return lhs + rhs;
}

[[nodiscard]] std::uint64_t saturating_mul(std::uint64_t lhs, std::uint64_t rhs) noexcept {
    if (lhs == 0 || rhs == 0) {
        return 0;
    }
    if (lhs > std::numeric_limits<std::uint64_t>::max() / rhs) {
        return std::numeric_limits<std::uint64_t>::max();
    }
    return lhs * rhs;
}

[[nodiscard]] std::uint64_t padded_count_u64(const hpcmd::core::Model& model) noexcept {
    return static_cast<std::uint64_t>(model.initial_state.padded_count);
}

[[nodiscard]] std::uint64_t particle_count_u64(const hpcmd::core::Model& model) noexcept {
    return static_cast<std::uint64_t>(model.particle_count());
}

[[nodiscard]] std::uint64_t state_bytes(const hpcmd::core::Model& model) noexcept {
    return saturating_mul(9ULL, saturating_mul(padded_count_u64(model), sizeof(double)));
}

[[nodiscard]] std::uint64_t particle_table_bytes(const hpcmd::core::Model& model) noexcept {
    return saturating_mul(4ULL, saturating_mul(padded_count_u64(model), sizeof(double)));
}

[[nodiscard]] std::uint64_t species_metadata_bytes(const hpcmd::core::Model& model) noexcept {
    std::uint64_t total = 0;
    for (const auto& species : model.species) {
        total = saturating_add(total, static_cast<std::uint64_t>(species.name.size()));
        total = saturating_add(total, static_cast<std::uint64_t>(species.sequence.size()));
    }
    return total;
}

[[nodiscard]] std::uint64_t shared_model_bytes(const hpcmd::core::Model& model) noexcept {
    std::uint64_t total = 0;
    total = saturating_add(total, state_bytes(model));
    total = saturating_add(total, particle_table_bytes(model));
    total = saturating_add(
        total,
        saturating_mul(static_cast<std::uint64_t>(model.bonds.size()), sizeof(hpcmd::core::Bond)));
    total = saturating_add(
        total,
        saturating_mul(static_cast<std::uint64_t>(model.chain_offsets.size()), sizeof(std::size_t)));
    total = saturating_add(
        total,
        saturating_mul(static_cast<std::uint64_t>(model.chain_species.size()), sizeof(std::size_t)));
    total = saturating_add(
        total,
        saturating_mul(static_cast<std::uint64_t>(model.chain_assembly_ids.size()), sizeof(std::size_t)));
    total = saturating_add(total, species_metadata_bytes(model));
    return total;
}

[[nodiscard]] std::uint64_t pair_enumerator_bytes(const hpcmd::core::Model& model) noexcept {
    const std::uint64_t particle_count = particle_count_u64(model);
    const std::uint64_t tile_width = static_cast<std::uint64_t>(hpcmd::md::kPairTileWidth);
    const std::uint64_t tile_count =
        tile_width == 0 ? 0 : (padded_count_u64(model) + tile_width - 1ULL) / tile_width;
    const std::uint64_t max_tile_pairs = saturating_mul(tile_count, tile_count);

    std::uint64_t total = 0;
    total = saturating_add(total, saturating_mul(3ULL, saturating_mul(particle_count, sizeof(double))));
    total = saturating_add(total, saturating_mul(particle_count, sizeof(std::uint32_t)));
    total = saturating_add(total, saturating_mul(max_tile_pairs, sizeof(hpcmd::md::TilePair)));
    return total;
}

[[nodiscard]] std::uint64_t reserve_bytes_for_system(const SystemMemoryInfo& system) noexcept {
    if (!system.known || system.total_physical_bytes == 0) {
        return 0;
    }
    const std::uint64_t fractional = system.total_physical_bytes / 8ULL;
    return std::max(kMinimumReserveBytes, fractional);
}

}  // namespace

SystemMemoryInfo query_system_memory_info() {
    SystemMemoryInfo info;

#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status) != 0) {
        info.known = true;
        info.total_physical_bytes = static_cast<std::uint64_t>(status.ullTotalPhys);
        info.available_physical_bytes = static_cast<std::uint64_t>(status.ullAvailPhys);
    }
#else
    const long page_size = sysconf(_SC_PAGESIZE);
    const long total_pages = sysconf(_SC_PHYS_PAGES);
    const long available_pages = sysconf(_SC_AVPHYS_PAGES);
    if (page_size > 0 && total_pages > 0 && available_pages > 0) {
        info.known = true;
        info.total_physical_bytes = saturating_mul(
            static_cast<std::uint64_t>(total_pages),
            static_cast<std::uint64_t>(page_size));
        info.available_physical_bytes = saturating_mul(
            static_cast<std::uint64_t>(available_pages),
            static_cast<std::uint64_t>(page_size));
    }
#endif

    return info;
}

MemoryRequirementEstimate estimate_md_memory_requirements(
    const hpcmd::core::Model& model,
    const hpcmd::core::RunConfig& run_config,
    std::size_t replicas) {
    MemoryRequirementEstimate estimate;
    estimate.replicas = std::max<std::size_t>(1, replicas);
    estimate.shared_bytes = shared_model_bytes(model);
    estimate.auxiliary_bytes = saturating_add(state_bytes(model), kFixedRuntimeFudgeBytes);
    estimate.per_replica_bytes = saturating_add(state_bytes(model), pair_enumerator_bytes(model));
    estimate.per_replica_bytes = saturating_add(estimate.per_replica_bytes, 1024ULL * 1024ULL);
    estimate.thread_overhead_bytes = saturating_mul(
        static_cast<std::uint64_t>(std::max<std::size_t>(1, run_config.runtime.worker_threads)),
        kPerWorkerOverheadBytes);
    estimate.estimated_peak_bytes = estimate.shared_bytes;
    estimate.estimated_peak_bytes = saturating_add(estimate.estimated_peak_bytes, estimate.auxiliary_bytes);
    estimate.estimated_peak_bytes = saturating_add(
        estimate.estimated_peak_bytes,
        saturating_mul(static_cast<std::uint64_t>(estimate.replicas), estimate.per_replica_bytes));
    estimate.estimated_peak_bytes = saturating_add(
        estimate.estimated_peak_bytes,
        estimate.thread_overhead_bytes);
    return estimate;
}

MemoryPreflight evaluate_memory_preflight(
    const MemoryRequirementEstimate& estimate,
    const SystemMemoryInfo& system) {
    MemoryPreflight preflight;
    preflight.system = system;
    preflight.estimate = estimate;
    if (!system.known) {
        preflight.can_run = true;
        return preflight;
    }

    preflight.reserve_bytes = reserve_bytes_for_system(system);
    if (system.available_physical_bytes > preflight.reserve_bytes) {
        preflight.available_budget_bytes = system.available_physical_bytes - preflight.reserve_bytes;
    } else {
        preflight.available_budget_bytes = 0;
    }
    preflight.can_run = estimate.estimated_peak_bytes <= preflight.available_budget_bytes;
    return preflight;
}

MemoryPreflight evaluate_md_memory_preflight(
    const hpcmd::core::Model& model,
    const hpcmd::core::RunConfig& run_config,
    std::size_t replicas) {
    return evaluate_memory_preflight(
        estimate_md_memory_requirements(model, run_config, replicas),
        query_system_memory_info());
}

}  // namespace hpcmd::app
