#include "hpcmd/app/resource_tracker.hpp"

#include <chrono>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>

#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace hpcmd::app {
namespace {

[[nodiscard]] double bytes_to_mb(std::uint64_t bytes) noexcept {
    return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

[[nodiscard]] std::string csv_escape(std::string_view text) {
    std::string output;
    output.reserve(text.size() + 2);
    output.push_back('"');
    for (const char ch : text) {
        if (ch == '"') {
            output.push_back('"');
        }
        output.push_back(ch);
    }
    output.push_back('"');
    return output;
}

[[nodiscard]] std::string format_timestamp(std::chrono::system_clock::time_point time_point) {
    const std::time_t clock = std::chrono::system_clock::to_time_t(time_point);
    std::tm tm_value{};
#if defined(_WIN32)
    localtime_s(&tm_value, &clock);
#else
    localtime_r(&clock, &tm_value);
#endif
    std::ostringstream stream;
    stream << std::put_time(&tm_value, "%Y-%m-%d %H:%M:%S");
    return stream.str();
}

[[nodiscard]] std::string csv_header() {
    return
        "started_at,finished_at,command,status,exit_code,process_id,model_source,output_directory,"
        "particles,chains,bonds,replicas,iterations,warmup_steps,minimize_steps,worker_threads,"
        "threads_per_replica,team_threads,active_replicas,waves,logical_cores,physical_cores,"
        "packages,numa_domains,numa_supported,affinity_supported,topology_detected,"
        "simd_requested,simd_resolved,wall_seconds,cpu_seconds,average_cpu_cores,"
        "rss_start_mb,rss_end_mb,rss_peak_mb,simulated_ns,ns_per_day,force_total_seconds,"
        "force_core_seconds,pairlist_seconds,pairlist_window_seconds,pairlist_max_seconds,"
        "pairlist_rebuilds,pairlist_check_seconds,pairlist_rebuild_seconds,pairlist_cell_seconds,"
        "pairlist_scan_seconds,pairlist_finalize_seconds,pairlist_sort_seconds,"
        "pairlist_max_displacement_nm,pairlist_skin_nm,bond_force_seconds,nonbonded_force_seconds,hps_force_seconds,"
        "debye_force_seconds,force_reduce_seconds,integrator_seconds,thermostat_seconds,"
        "force_prepare_seconds,bond_prepare_seconds,pairlist_prepare_seconds,"
        "local_force_clear_seconds,prepare_wait_seconds,kernel_context_seconds,"
        "force_zero_seconds,hps_kernel_seconds,debye_kernel_seconds,barrier_seconds,finite_check_seconds,"
        "energy_refresh_seconds,avg_touch_fraction,max_touch_fraction,max_touched_particles,"
        "direct_tiles,local_tiles,colored_waves,reduction_bytes,zero_bytes,"
        "remote_numa_estimate,tile_wait_seconds,pairs_per_second,avg_pair_task_imbalance_ratio,"
        "max_pair_task_imbalance_ratio,max_dense_pair_fraction,local_force_buffer_mb,force_samples,"
        "evaluated_pairs,debye_table_mode,debye_table_bins,debye_lanes,charged_debye_lanes,"
        "charged_lane_fraction,remd_segment_wall_seconds,remd_replica_work_seconds,remd_wave_idle_seconds,"
        "remd_wave_idle_fraction,remd_exchange_wall_seconds,remd_exchange_energy_only_seconds,"
        "remd_matrix_wall_seconds,remd_matrix_energy_only_seconds,remd_exchange_energy_evaluations,"
        "remd_matrix_energy_evaluations,remd_matrix_blocks,note";
}

void append_csv_row(const std::filesystem::path& path, const ResourceReport& report) {
    const auto parent = path.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent);
    }

    const bool write_header =
        !std::filesystem::exists(path) ||
        (std::filesystem::is_regular_file(path) && std::filesystem::file_size(path) == 0);

    std::ofstream output(path, std::ios::out | std::ios::app);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open resource log file: " + path.string());
    }

    if (write_header) {
        output << csv_header() << '\n';
    }

    output
        << csv_escape(report.started_at) << ','
        << csv_escape(report.finished_at) << ','
        << csv_escape(report.command) << ','
        << csv_escape(report.status) << ','
        << report.exit_code << ','
        << report.process_id << ','
        << csv_escape(report.model_source) << ','
        << csv_escape(report.output_directory) << ','
        << report.particle_count << ','
        << report.chain_count << ','
        << report.bond_count << ','
        << report.replicas << ','
        << report.iterations << ','
        << report.warmup_steps << ','
        << report.minimize_steps << ','
        << report.worker_threads << ','
        << report.threads_per_replica << ','
        << report.team_threads << ','
        << report.active_replicas << ','
        << report.waves << ','
        << report.logical_cores << ','
        << report.physical_cores << ','
        << report.packages << ','
        << report.numa_domains << ','
        << (report.numa_supported ? 1 : 0) << ','
        << (report.affinity_supported ? 1 : 0) << ','
        << (report.topology_detected ? 1 : 0) << ','
        << csv_escape(report.simd_requested) << ','
        << csv_escape(report.simd_resolved) << ','
        << report.wall_seconds << ','
        << report.cpu_seconds << ','
        << report.average_cpu_cores << ','
        << report.rss_start_mb << ','
        << report.rss_end_mb << ','
        << report.rss_peak_mb << ','
        << report.simulated_ns << ','
        << report.ns_per_day << ','
        << report.force_total_seconds << ','
        << report.force_core_seconds << ','
        << report.pairlist_seconds << ','
        << report.pairlist_window_seconds << ','
        << report.pairlist_max_seconds << ','
        << report.pairlist_rebuilds << ','
        << report.pairlist_check_seconds << ','
        << report.pairlist_rebuild_seconds << ','
        << report.pairlist_cell_seconds << ','
        << report.pairlist_scan_seconds << ','
        << report.pairlist_finalize_seconds << ','
        << report.pairlist_sort_seconds << ','
        << report.pairlist_max_displacement_nm << ','
        << report.pairlist_skin_nm << ','
        << report.bond_force_seconds << ','
        << report.nonbonded_force_seconds << ','
        << report.hps_force_seconds << ','
        << report.debye_force_seconds << ','
        << report.force_reduce_seconds << ','
        << report.integrator_seconds << ','
        << report.thermostat_seconds << ','
        << report.force_prepare_seconds << ','
        << report.bond_prepare_seconds << ','
        << report.pairlist_prepare_seconds << ','
        << report.local_force_clear_seconds << ','
        << report.prepare_wait_seconds << ','
        << report.kernel_context_seconds << ','
        << report.force_zero_seconds << ','
        << report.hps_kernel_seconds << ','
        << report.debye_kernel_seconds << ','
        << report.barrier_seconds << ','
        << report.finite_check_seconds << ','
        << report.energy_refresh_seconds << ','
        << report.avg_touch_fraction << ','
        << report.max_touch_fraction << ','
        << report.max_touched_particles << ','
        << report.direct_tiles << ','
        << report.local_tiles << ','
        << report.colored_waves << ','
        << report.reduction_bytes << ','
        << report.zero_bytes << ','
        << report.remote_numa_estimate << ','
        << report.tile_wait_seconds << ','
        << report.pairs_per_second << ','
        << report.avg_pair_task_imbalance_ratio << ','
        << report.max_pair_task_imbalance_ratio << ','
        << report.max_dense_pair_fraction << ','
        << report.local_force_buffer_mb << ','
        << report.force_samples << ','
        << report.evaluated_pairs << ','
        << csv_escape(report.debye_table_mode) << ','
        << report.debye_table_bins << ','
        << report.debye_lanes << ','
        << report.charged_debye_lanes << ','
        << report.charged_lane_fraction << ','
        << report.remd_segment_wall_seconds << ','
        << report.remd_replica_work_seconds << ','
        << report.remd_wave_idle_seconds << ','
        << report.remd_wave_idle_fraction << ','
        << report.remd_exchange_wall_seconds << ','
        << report.remd_exchange_energy_only_seconds << ','
        << report.remd_matrix_wall_seconds << ','
        << report.remd_matrix_energy_only_seconds << ','
        << report.remd_exchange_energy_evaluations << ','
        << report.remd_matrix_energy_evaluations << ','
        << report.remd_matrix_blocks << ','
        << csv_escape(report.note) << '\n';
}

}  // namespace

ResourceTracker::ResourceTracker(
    std::filesystem::path output_path,
    ResourceReportContext context)
    : output_path_(std::move(output_path)),
      context_(std::move(context)),
      start_system_time_(std::chrono::system_clock::now()),
      start_steady_time_(std::chrono::steady_clock::now()),
      start_snapshot_(capture_snapshot()) {
        context_.command = context_.command.empty() ? "run" : context_.command;
}

void ResourceTracker::set_model_stats(const hpcmd::core::Model& model) {
    context_.particle_count = model.particle_count();
    context_.chain_count = model.chain_count;
    context_.bond_count = model.bonds.size();
}

ResourceReport ResourceTracker::finish_success(int exit_code) {
    return finalize("success", exit_code, "");
}

ResourceReport ResourceTracker::finish_failure(std::string_view note, int exit_code) {
    return finalize("failure", exit_code, note);
}

const std::filesystem::path& ResourceTracker::output_path() const noexcept {
    return output_path_;
}

double ResourceTracker::current_rss_mb() {
    return bytes_to_mb(capture_snapshot().rss_bytes);
}

double ResourceTracker::current_peak_rss_mb() {
    return bytes_to_mb(capture_snapshot().peak_rss_bytes);
}

ResourceTracker::~ResourceTracker() {
    if (finalized_) {
        return;
    }
    try {
        (void)finalize("aborted", -1, "");
    } catch (...) {
    }
}

ResourceReport ResourceTracker::finalize(
    std::string_view status,
    int exit_code,
    std::string_view note) {
    if (finalized_) {
        ResourceReport report;
        report.status = "already_finalized";
        return report;
    }
    finalized_ = true;

    const Snapshot end_snapshot = capture_snapshot();
    const auto finished_system_time = std::chrono::system_clock::now();
    const auto finished_steady_time = std::chrono::steady_clock::now();

    ResourceReport report;
    report.started_at = format_timestamp(start_system_time_);
    report.finished_at = format_timestamp(finished_system_time);
    report.command = context_.command;
    report.status = std::string(status);
    report.exit_code = exit_code;
    report.process_id = end_snapshot.process_id;
    report.model_source = context_.model_source;
    report.output_directory = context_.output_directory;
    report.note = std::string(note);
    report.particle_count = context_.particle_count;
    report.chain_count = context_.chain_count;
    report.bond_count = context_.bond_count;
    report.replicas = context_.replicas;
    report.iterations = context_.iterations;
    report.warmup_steps = context_.warmup_steps;
    report.minimize_steps = context_.minimize_steps;
    report.worker_threads = context_.worker_threads;
    report.threads_per_replica = context_.threads_per_replica;
    report.team_threads = context_.team_threads;
    report.active_replicas = context_.active_replicas;
    report.waves = context_.waves;
    report.logical_cores = context_.logical_cores;
    report.physical_cores = context_.physical_cores;
    report.packages = context_.packages;
    report.numa_domains = context_.numa_domains;
    report.numa_supported = context_.numa_supported;
    report.affinity_supported = context_.affinity_supported;
    report.topology_detected = context_.topology_detected;
    report.simd_requested = context_.simd_requested;
    report.simd_resolved = context_.simd_resolved;

    const double cpu_seconds = std::max(0.0, end_snapshot.cpu_seconds - start_snapshot_.cpu_seconds);
    report.cpu_seconds = cpu_seconds;
    report.rss_start_mb = bytes_to_mb(start_snapshot_.rss_bytes);
    report.rss_end_mb = bytes_to_mb(end_snapshot.rss_bytes);
    report.rss_peak_mb = bytes_to_mb(end_snapshot.peak_rss_bytes);
    report.wall_seconds =
        std::chrono::duration<double>(finished_steady_time - start_steady_time_).count();
    if (report.wall_seconds > 0.0) {
        report.average_cpu_cores = report.cpu_seconds / report.wall_seconds;
    }

    if (!output_path_.empty()) {
        append_csv_row(output_path_, report);
    }

    return report;
}

ResourceTracker::Snapshot ResourceTracker::capture_snapshot() {
    Snapshot snapshot;

#if defined(_WIN32)
    snapshot.process_id = static_cast<std::uint64_t>(GetCurrentProcessId());

    PROCESS_MEMORY_COUNTERS counters{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)) != 0) {
        snapshot.rss_bytes = static_cast<std::uint64_t>(counters.WorkingSetSize);
        snapshot.peak_rss_bytes = static_cast<std::uint64_t>(counters.PeakWorkingSetSize);
    }

    FILETIME creation_time{};
    FILETIME exit_time{};
    FILETIME kernel_time{};
    FILETIME user_time{};
    if (GetProcessTimes(
            GetCurrentProcess(),
            &creation_time,
            &exit_time,
            &kernel_time,
            &user_time) != 0) {
        ULARGE_INTEGER kernel_value{};
        kernel_value.LowPart = kernel_time.dwLowDateTime;
        kernel_value.HighPart = kernel_time.dwHighDateTime;

        ULARGE_INTEGER user_value{};
        user_value.LowPart = user_time.dwLowDateTime;
        user_value.HighPart = user_time.dwHighDateTime;

        snapshot.cpu_seconds =
            static_cast<double>(kernel_value.QuadPart + user_value.QuadPart) * 1.0e-7;
    }
#else
    snapshot.process_id = static_cast<std::uint64_t>(getpid());

    struct rusage usage {};
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
        snapshot.cpu_seconds =
            static_cast<double>(usage.ru_utime.tv_sec) +
            static_cast<double>(usage.ru_utime.tv_usec) * 1.0e-6 +
            static_cast<double>(usage.ru_stime.tv_sec) +
            static_cast<double>(usage.ru_stime.tv_usec) * 1.0e-6;
        snapshot.peak_rss_bytes = static_cast<std::uint64_t>(usage.ru_maxrss) * 1024ULL;
    }

    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        auto parse_kb_value = [&](std::string_view prefix, std::uint64_t* out_value) {
            if (line.rfind(prefix, 0) != 0 || out_value == nullptr) {
                return;
            }
            std::istringstream stream(line.substr(prefix.size()));
            std::uint64_t value_kb = 0;
            stream >> value_kb;
            *out_value = value_kb * 1024ULL;
        };

        parse_kb_value("VmRSS:", &snapshot.rss_bytes);
        parse_kb_value("VmHWM:", &snapshot.peak_rss_bytes);
    }
#endif

    return snapshot;
}

}  // namespace hpcmd::app
