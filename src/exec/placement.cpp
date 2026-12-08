#include "hpcmd/exec/placement.hpp"

#include <charconv>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace hpcmd::exec {
namespace {

#if defined(__linux__)
[[nodiscard]] bool parse_size_t(std::string_view text, std::size_t* value) noexcept {
    if (value == nullptr) {
        return false;
    }
    std::size_t parsed = 0;
    const auto* begin = text.data();
    const auto* end = begin + text.size();
    const auto result = std::from_chars(begin, end, parsed);
    if (result.ec != std::errc()) {
        return false;
    }
    *value = parsed;
    return true;
}
[[nodiscard]] bool read_size_t_file(
    const std::filesystem::path& path,
    std::size_t* value) noexcept {
    std::ifstream input(path);
    if (!input.is_open()) {
        return false;
    }
    std::string line;
    if (!std::getline(input, line)) {
        return false;
    }
    return parse_size_t(line, value);
}
#endif

}  // namespace

PlacementSummary detect_placement_summary() noexcept {
    PlacementSummary summary;
    std::size_t logical = std::thread::hardware_concurrency();
    if (logical == 0) {
        logical = 1;
    }
    summary.logical_cores = logical;

#if defined(__linux__)
    summary.affinity_supported = true;
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
        summary.logical_cores = static_cast<std::size_t>(CPU_COUNT(&allowed));
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (CPU_ISSET(cpu, &allowed)) {
                summary.allowed_cpus.push_back(static_cast<std::size_t>(cpu));
            }
        }
    }

    std::size_t nodes = 0;
    const std::filesystem::path node_root("/sys/devices/system/node");
    if (std::filesystem::exists(node_root)) {
        for (const auto& entry : std::filesystem::directory_iterator(node_root)) {
            if (!entry.is_directory()) {
                continue;
            }
            const std::string name = entry.path().filename().string();
            if (name.rfind("node", 0) == 0) {
                ++nodes;
            }
        }
    }
    summary.numa_domains = nodes == 0 ? 1 : nodes;
    summary.numa_supported = summary.numa_domains > 1;

    const std::filesystem::path cpu_root("/sys/devices/system/cpu");
    std::set<std::pair<std::size_t, std::size_t>> unique_cores;
    std::set<std::size_t> unique_packages;
    if (std::filesystem::exists(cpu_root)) {
        for (const auto& entry : std::filesystem::directory_iterator(cpu_root)) {
            if (!entry.is_directory()) {
                continue;
            }
            const std::string name = entry.path().filename().string();
            if (name.rfind("cpu", 0) != 0 || name.size() <= 3) {
                continue;
            }
            std::size_t cpu_index = 0;
            if (!parse_size_t(std::string_view(name).substr(3), &cpu_index)) {
                continue;
            }
            if (!CPU_ISSET(static_cast<int>(cpu_index), &allowed)) {
                continue;
            }

            std::size_t package_id = 0;
            std::size_t core_id = 0;
            const bool has_package = read_size_t_file(entry.path() / "topology" / "physical_package_id", &package_id);
            const bool has_core = read_size_t_file(entry.path() / "topology" / "core_id", &core_id);
            if (has_package && has_core) {
                unique_packages.insert(package_id);
                unique_cores.emplace(package_id, core_id);
                summary.topology_detected = true;
            }
        }
    }
    summary.packages = unique_packages.empty() ? 1 : unique_packages.size();
    summary.physical_cores = unique_cores.empty() ? summary.logical_cores : unique_cores.size();
#else
    summary.affinity_supported = false;
    summary.numa_supported = false;
    summary.numa_domains = 1;
    summary.physical_cores = summary.logical_cores;
    summary.packages = 1;
    summary.topology_detected = false;
#endif

    return summary;
}

std::size_t preferred_logical_core(
    const hpcmd::core::RuntimeConfig& runtime,
    const PlacementSummary& summary,
    const PlacementHint& hint) noexcept {
    const std::size_t cpu_count =
        summary.allowed_cpus.empty() ? summary.logical_cores : summary.allowed_cpus.size();
    if (cpu_count == 0) {
        return 0;
    }

    std::size_t slot = hint.worker_index % cpu_count;
    if (runtime.thread_placement == hpcmd::core::ThreadPlacementPolicy::kNumaLocalReplicaTeams &&
        summary.numa_domains > 1) {
        const std::size_t domains = summary.numa_domains;
        const std::size_t cores_per_domain = std::max<std::size_t>(1, cpu_count / domains);
        const std::size_t domain = hint.team_index % domains;
        const std::size_t intra_domain = hint.worker_index % cores_per_domain;
        slot = std::min(cpu_count - 1, domain * cores_per_domain + intra_domain);
    }
    return summary.allowed_cpus.empty() ? slot : summary.allowed_cpus[slot];
}

bool bind_current_thread(
    const hpcmd::core::RuntimeConfig& runtime,
    const PlacementHint& hint,
    std::string* error_message) noexcept {
    if (!runtime.pin_threads) {
        return true;
    }

    const PlacementSummary summary = detect_placement_summary();
    if (!summary.affinity_supported || summary.logical_cores == 0) {
        if (error_message != nullptr) {
            *error_message = "Affinity is not supported on this platform.";
        }
        return false;
    }

#if defined(__linux__)
    cpu_set_t cpu_set;
    CPU_ZERO(&cpu_set);
    const std::size_t core = preferred_logical_core(runtime, summary, hint);
    CPU_SET(static_cast<int>(core), &cpu_set);
    const int rc = pthread_setaffinity_np(pthread_self(), sizeof(cpu_set), &cpu_set);
    if (rc != 0) {
        if (error_message != nullptr) {
            *error_message = "pthread_setaffinity_np failed for CPU " + std::to_string(core);
        }
        return false;
    }
    return true;
#else
    (void)hint;
    if (error_message != nullptr) {
        *error_message = "Affinity is not implemented on this platform.";
    }
    return false;
#endif
}

}  // namespace hpcmd::exec
