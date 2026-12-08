#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

#include "hpcmd/core/model.hpp"
#include "hpcmd/core/simd.hpp"

namespace hpcmd::app {

struct ResourceReportContext {
    std::string command{"run"};
    std::string model_source{};
    std::string output_directory{"."};
    std::size_t particle_count = 0;
    std::size_t chain_count = 0;
    std::size_t bond_count = 0;
    std::size_t replicas = 0;
    std::size_t iterations = 0;
    std::size_t warmup_steps = 0;
    std::size_t minimize_steps = 0;
    std::size_t worker_threads = 0;
    std::size_t threads_per_replica = 0;
    std::size_t team_threads = 0;
    std::size_t active_replicas = 0;
    std::size_t waves = 0;
    std::size_t logical_cores = 0;
    std::size_t physical_cores = 0;
    std::size_t packages = 0;
    std::size_t numa_domains = 0;
    bool numa_supported = false;
    bool affinity_supported = false;
    bool topology_detected = false;
    std::string simd_requested{};
    std::string simd_resolved{};
};

struct ResourceReport {
    std::string started_at{};
    std::string finished_at{};
    std::string command{};
    std::string status{};
    int exit_code = 0;
    std::string model_source{};
    std::string output_directory{};
    std::string note{};
    std::uint64_t process_id = 0;
    std::size_t particle_count = 0;
    std::size_t chain_count = 0;
    std::size_t bond_count = 0;
    std::size_t replicas = 0;
    std::size_t iterations = 0;
    std::size_t warmup_steps = 0;
    std::size_t minimize_steps = 0;
    std::size_t worker_threads = 0;
    std::size_t threads_per_replica = 0;
    std::size_t team_threads = 0;
    std::size_t active_replicas = 0;
    std::size_t waves = 0;
    std::size_t logical_cores = 0;
    std::size_t physical_cores = 0;
    std::size_t packages = 0;
    std::size_t numa_domains = 0;
    bool numa_supported = false;
    bool affinity_supported = false;
    bool topology_detected = false;
    std::string simd_requested{};
    std::string simd_resolved{};
    double wall_seconds = 0.0;
    double cpu_seconds = 0.0;
    double average_cpu_cores = 0.0;
    double rss_start_mb = 0.0;
    double rss_end_mb = 0.0;
    double rss_peak_mb = 0.0;
    double simulated_ns = 0.0;
    double ns_per_day = 0.0;
    double force_total_seconds = 0.0;
    double force_core_seconds = 0.0;
    double pairlist_seconds = 0.0;
    double pairlist_window_seconds = 0.0;
    double pairlist_max_seconds = 0.0;
    std::size_t pairlist_rebuilds = 0;
    double pairlist_check_seconds = 0.0;
    double pairlist_rebuild_seconds = 0.0;
    double pairlist_cell_seconds = 0.0;
    double pairlist_scan_seconds = 0.0;
    double pairlist_finalize_seconds = 0.0;
    double pairlist_sort_seconds = 0.0;
    double pairlist_max_displacement_nm = 0.0;
    double pairlist_skin_nm = 0.0;
    double bond_force_seconds = 0.0;
    double nonbonded_force_seconds = 0.0;
    double hps_force_seconds = 0.0;
    double debye_force_seconds = 0.0;
    double force_reduce_seconds = 0.0;
    double integrator_seconds = 0.0;
    double thermostat_seconds = 0.0;
    double force_prepare_seconds = 0.0;
    double bond_prepare_seconds = 0.0;
    double pairlist_prepare_seconds = 0.0;
    double local_force_clear_seconds = 0.0;
    double prepare_wait_seconds = 0.0;
    double kernel_context_seconds = 0.0;
    double force_zero_seconds = 0.0;
    double hps_kernel_seconds = 0.0;
    double debye_kernel_seconds = 0.0;
    double barrier_seconds = 0.0;
    double finite_check_seconds = 0.0;
    double energy_refresh_seconds = 0.0;
    double avg_touch_fraction = 0.0;
    double max_touch_fraction = 0.0;
    std::size_t max_touched_particles = 0;
    std::size_t direct_tiles = 0;
    std::size_t local_tiles = 0;
    std::size_t colored_waves = 0;
    std::size_t reduction_bytes = 0;
    std::size_t zero_bytes = 0;
    double remote_numa_estimate = 0.0;
    double tile_wait_seconds = 0.0;
    double pairs_per_second = 0.0;
    double avg_pair_task_imbalance_ratio = 1.0;
    double max_pair_task_imbalance_ratio = 1.0;
    double max_dense_pair_fraction = 0.0;
    double local_force_buffer_mb = 0.0;
    std::size_t force_samples = 0;
    std::size_t evaluated_pairs = 0;
    std::string debye_table_mode{};
    std::size_t debye_table_bins = 0;
    std::size_t debye_lanes = 0;
    std::size_t charged_debye_lanes = 0;
    double charged_lane_fraction = 0.0;
    double remd_segment_wall_seconds = 0.0;
    double remd_replica_work_seconds = 0.0;
    double remd_wave_idle_seconds = 0.0;
    double remd_wave_idle_fraction = 0.0;
    double remd_exchange_wall_seconds = 0.0;
    double remd_exchange_energy_only_seconds = 0.0;
    double remd_matrix_wall_seconds = 0.0;
    double remd_matrix_energy_only_seconds = 0.0;
    std::size_t remd_exchange_energy_evaluations = 0;
    std::size_t remd_matrix_energy_evaluations = 0;
    std::size_t remd_matrix_blocks = 0;
};

class ResourceTracker {
public:
    ResourceTracker(std::filesystem::path output_path, ResourceReportContext context);

    void set_model_stats(const hpcmd::core::Model& model);

    [[nodiscard]] ResourceReport finish_success(int exit_code = 0);
    [[nodiscard]] ResourceReport finish_failure(std::string_view note, int exit_code = 1);

    [[nodiscard]] const std::filesystem::path& output_path() const noexcept;
    [[nodiscard]] static double current_rss_mb();
    [[nodiscard]] static double current_peak_rss_mb();

    ~ResourceTracker();

private:
    struct Snapshot {
        std::uint64_t process_id = 0;
        double cpu_seconds = 0.0;
        std::uint64_t rss_bytes = 0;
        std::uint64_t peak_rss_bytes = 0;
    };

    [[nodiscard]] ResourceReport finalize(std::string_view status, int exit_code, std::string_view note);
    [[nodiscard]] static Snapshot capture_snapshot();

    std::filesystem::path output_path_{};
    ResourceReportContext context_{};
    std::chrono::system_clock::time_point start_system_time_{};
    std::chrono::steady_clock::time_point start_steady_time_{};
    Snapshot start_snapshot_{};
    bool finalized_ = false;
};

}  // namespace hpcmd::app
