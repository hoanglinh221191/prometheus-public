#include "hpcmd/app/cli.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <system_error>
#include <vector>

#include "hpcmd/app/prometheus_ui.hpp"
#include "hpcmd/app/memory_guard.hpp"
#include "hpcmd/app/resource_tracker.hpp"
#include "hpcmd/analysis/analyze.hpp"
#include "hpcmd/core/cpu_features.hpp"
#include "hpcmd/core/run_config.hpp"
#include "hpcmd/core/sha256.hpp"
#include "hpcmd/core/soa_state.hpp"
#include "hpcmd/core/version.hpp"
#include "hpcmd/exec/jthread_executor.hpp"
#include "hpcmd/exec/placement.hpp"
#include "hpcmd/exec/replica_plan.hpp"
#include "hpcmd/fe/alchemical.hpp"
#include "hpcmd/init/model_init.hpp"
#include "hpcmd/interop/openmm_bridge.hpp"
#include "hpcmd/interop/trajectory_export.hpp"
#include "hpcmd/io/atomic_file.hpp"
#include "hpcmd/io/model_io.hpp"
#include "hpcmd/io/pstat.hpp"
#include "hpcmd/io/ptraj.hpp"
#include "hpcmd/io/restart_io.hpp"
#include "hpcmd/md/minimizer.hpp"
#include "hpcmd/md/pair_enumerator.hpp"
#include "hpcmd/md/preview_runner.hpp"
#include "hpcmd/md/cv.hpp"
#include "hpcmd/md/debye_exp_lut.hpp"
#include "hpcmd/md/hps_debye_fused_forces.hpp"
#include "hpcmd/md/scaffold_forces.hpp"
#include "hpcmd/remd/exchange.hpp"
#include "hpcmd/remd/remd_manifest.hpp"
#include "hpcmd/remd/remd_runner.hpp"
#include "hpcmd/rng/pcg32.hpp"

namespace hpcmd::app {
namespace {

[[nodiscard]] std::string file_sha256_provenance(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::in | std::ios::binary);
    if (!input.is_open()) {
        throw std::runtime_error("Unable to open provenance input: " + path.string());
    }
    std::ostringstream bytes;
    bytes << input.rdbuf();
    if (!input.good() && !input.eof()) {
        throw std::runtime_error("Unable to read provenance input: " + path.string());
    }
    return "sha256:" + hpcmd::core::sha256_hex(bytes.str());
}

void validate_solution_temperature_contract(
    const hpcmd::core::Model& model,
    const hpcmd::core::RunConfig& run_config) {
    if (model.forcefield.ionic_strength_mM <= 0.0 ||
        model.forcefield.electrostatic_temperature_K <= 0.0) {
        return;
    }
    constexpr double kTemperatureToleranceK = 0.5;
    if (run_config.remd.replicas > 1U &&
        std::abs(run_config.remd.t_max_k - run_config.remd.t_min_k) >
            kTemperatureToleranceK) {
        throw std::runtime_error(
            "Temperature REMD is disabled for solution-conditioned CALVADOS3 models until "
            "dielectric and Debye parameters are updated independently per temperature slot.");
    }
    if (std::abs(
            run_config.remd.t_min_k -
            model.forcefield.electrostatic_temperature_K) > kTemperatureToleranceK) {
        throw std::runtime_error(
            "Runtime temperature does not match the electrostatic_temperature_K stored in the model.");
    }
}

[[nodiscard]] std::string platform_policy_name(
    hpcmd::core::RuntimePlatformPolicy policy);

void log_scaffold_status(const Arguments& arguments, PrometheusLogger& logger) {
    const hpcmd::core::CpuFeatures features = hpcmd::core::query_cpu_features();
    hpcmd::core::SoAState state;
    state.resize(8);
    const hpcmd::exec::PlacementSummary placement = hpcmd::exec::detect_placement_summary();
    hpcmd::rng::Pcg32 rng(42U, 54U);
    const auto gaussians = rng.next_normal_pair();

    hpcmd::exec::JThreadExecutor executor(arguments.runtime.worker_threads);

    logger.section("Environment");
    logger.key_value_string("Project", std::string(hpcmd::core::kProjectName));
    logger.key_value_string(
        "Version", std::string(hpcmd::core::kProjectVersion));
    logger.key_value_string("CPU features", features.describe());
    logger.key_value("State particles", state.particle_count);
    logger.key_value("State padded", state.padded_count);
    logger.key_value_string("State aligned", state.is_fully_aligned() ? "yes" : "no");
    logger.key_value_string("NUMA supported", placement.numa_supported ? "yes" : "no");
    logger.key_value_string(
        "Affinity supported", placement.affinity_supported ? "yes" : "no");
    logger.key_value("NUMA domains", placement.numa_domains);
    logger.key_value("Logical cores", placement.logical_cores);
    logger.key_value("Executor workers", executor.worker_count());

    std::ostringstream rng_stream;
    rng_stream << "(" << gaussians.first << ", " << gaussians.second << ")";
    logger.key_value_string("RNG sample", rng_stream.str());
    logger.info(
        "Phase 1c runtime is available for single-replica MD with bond+HPS+Debye, minimization, "
        "native .ptraj trajectory, native .pstat statistics, restart output, and resume from restart.bin. "
        "Phase 2 REMD is available with temperature-slot REMD, odd/even exchange, "
        "per-slot .ptraj/stat.pstat/restart output, remd_global.pstat, remd_manifest.json resume, and team-parallel "
        "force/integrator stages via threads_per_replica.");
}

void log_model_summary(const hpcmd::core::Model& model, PrometheusLogger& logger) {
    logger.section("Model");
    logger.key_value_string("Name", model.name);
    logger.key_value("Particles", model.particle_count());
    logger.key_value("Chains", model.chain_count);
    logger.key_value("Bonds", model.bonds.size());
    logger.key_value("Chain offsets", model.chain_offsets.size());

    std::ostringstream box_stream;
    box_stream << "a=(" << model.box.a.x << "," << model.box.a.y << "," << model.box.a.z << ") "
               << "b=(" << model.box.b.x << "," << model.box.b.y << "," << model.box.b.z << ") "
               << "c=(" << model.box.c.x << "," << model.box.c.y << "," << model.box.c.z << ")";
    logger.key_value_string("Box", box_stream.str());
}

void log_execution_plan(
    const hpcmd::core::RunConfig& run_config,
    PrometheusLogger& logger) {
    const auto plan = hpcmd::exec::build_replica_execution_plan(run_config.runtime, run_config.remd);
    logger.section("Execution Plan");
    logger.key_value("Replicas total", plan.total_replicas);
    logger.key_value("Workers total", plan.worker_threads);
    logger.key_value("Requested threads/replica", plan.requested_threads_per_replica);
    logger.key_value("Team threads", plan.team_threads);
    logger.key_value("Active replicas/wave", plan.active_replicas);
    logger.key_value("Replica waves", plan.waves);
    logger.key_value("Idle workers/wave", plan.idle_worker_threads_per_wave);
    logger.key_value_string("Batched execution", plan.batched ? "yes" : "no");
    logger.key_value_string(
        "SIMD requested",
        std::string(hpcmd::core::simd_backend_name(run_config.runtime.simd_backend)));
    logger.key_value_string(
        "SIMD resolved",
        std::string(hpcmd::core::simd_backend_name(run_config.runtime.resolved_simd_backend)));
    logger.key_value_string("Platform policy", platform_policy_name(run_config.runtime.platform_policy));
}

[[nodiscard]] std::string platform_policy_name(
    hpcmd::core::RuntimePlatformPolicy policy) {
    switch (policy) {
        case hpcmd::core::RuntimePlatformPolicy::kGeneric:
            return "generic";
        case hpcmd::core::RuntimePlatformPolicy::kAmdEpyc:
            return "amd-epyc";
        case hpcmd::core::RuntimePlatformPolicy::kAuto:
        default:
            return "auto";
    }
}

[[nodiscard]] const char* md_fast_mode_name(hpcmd::core::MdFastMode mode) noexcept {
    switch (mode) {
        case hpcmd::core::MdFastMode::kOff:
            return "off";
        case hpcmd::core::MdFastMode::kAggressive:
            return "aggressive";
        case hpcmd::core::MdFastMode::kAuto:
        default:
            return "auto";
    }
}

[[nodiscard]] const char* pstat_format_name(hpcmd::core::PstatFormatPreference format) noexcept {
    switch (format) {
        case hpcmd::core::PstatFormatPreference::kV1:
            return "v1";
        case hpcmd::core::PstatFormatPreference::kV2:
        default:
            return "v2";
    }
}

[[nodiscard]] const char* pstat_compression_name(hpcmd::core::PstatCompressionCodec codec) noexcept {
    switch (codec) {
        case hpcmd::core::PstatCompressionCodec::kOff:
            return "off";
        case hpcmd::core::PstatCompressionCodec::kLz4:
            return "lz4";
        case hpcmd::core::PstatCompressionCodec::kAuto:
        default:
            return "auto";
    }
}

void apply_platform_auto_policy(
    hpcmd::core::RunConfig& run_config,
    const hpcmd::exec::PlacementSummary& placement,
    PrometheusLogger& logger) {
    auto& runtime = run_config.runtime;
    if (runtime.platform_policy == hpcmd::core::RuntimePlatformPolicy::kGeneric) {
        return;
    }

    const hpcmd::core::CpuFeatures features = hpcmd::core::query_cpu_features();
    const bool forced_epyc =
        runtime.platform_policy == hpcmd::core::RuntimePlatformPolicy::kAmdEpyc;
    const bool looks_like_epyc =
        features.vendor_amd &&
        (placement.numa_domains > 1 || placement.physical_cores >= 64 || placement.logical_cores >= 64);
    if (!forced_epyc && !looks_like_epyc) {
        return;
    }
    if (forced_epyc && !features.vendor_amd) {
        logger.warning(
            "AMD EPYC platform policy was requested, but CPU vendor is " +
            (features.vendor_id.empty() ? std::string("unknown") : features.vendor_id) +
            "; applying topology policy conservatively.");
    }

    if (runtime.worker_threads != 1 ||
        runtime.threads_per_replica != 1 ||
        runtime.max_active_replicas != 0) {
        if (placement.numa_supported &&
            runtime.thread_placement == hpcmd::core::ThreadPlacementPolicy::kCompact) {
            runtime.thread_placement = hpcmd::core::ThreadPlacementPolicy::kNumaLocalReplicaTeams;
        }
        const auto explicit_plan =
            hpcmd::exec::build_replica_execution_plan(runtime, run_config.remd);
        if (run_config.remd.replicas >= 32 &&
            explicit_plan.waves > 1 &&
            explicit_plan.team_threads >= 8) {
            logger.warning(
                "AMD EPYC topology warning: explicit REMD plan uses " +
                std::to_string(explicit_plan.active_replicas) + " active replicas x " +
                std::to_string(explicit_plan.team_threads) +
                " threads with " + std::to_string(explicit_plan.waves) +
                " waves. Recent dense 48-replica LLPS telemetry favors full occupancy "
                "48 active replicas x 4 threads/replica.");
        }
        return;
    }

    runtime.worker_threads = std::max<std::size_t>(1, placement.physical_cores);
    const std::size_t replicas = std::max<std::size_t>(1, run_config.remd.replicas);
    const std::size_t available_per_replica =
        std::max<std::size_t>(1, runtime.worker_threads / replicas);
    std::size_t target_team_threads = 1;
    if (replicas >= 32) {
        target_team_threads = std::min<std::size_t>(4, available_per_replica);
    } else if (replicas <= 24) {
        target_team_threads = std::min<std::size_t>(8, available_per_replica);
    } else {
        target_team_threads = std::min<std::size_t>(8, available_per_replica);
    }
    target_team_threads = std::max<std::size_t>(1, target_team_threads);
    runtime.threads_per_replica = target_team_threads;
    runtime.max_active_replicas =
        std::min<std::size_t>(run_config.remd.replicas, runtime.worker_threads / runtime.threads_per_replica);
    if (placement.affinity_supported) {
        runtime.pin_threads = true;
    }
    if (placement.numa_supported &&
        runtime.thread_placement == hpcmd::core::ThreadPlacementPolicy::kCompact) {
        runtime.thread_placement = hpcmd::core::ThreadPlacementPolicy::kNumaLocalReplicaTeams;
    }
    logger.info(
        "AMD EPYC platform policy: workers=" + std::to_string(runtime.worker_threads) +
        ", threads_per_replica=" + std::to_string(runtime.threads_per_replica) +
        ", active_replicas=" + std::to_string(runtime.max_active_replicas) +
        ", placement=" +
        (runtime.thread_placement == hpcmd::core::ThreadPlacementPolicy::kNumaLocalReplicaTeams
             ? std::string("numa_local_replica_teams")
             : std::string("compact")));
}

// Applies runtime.min_particles_per_thread to threads_per_replica for this model,
// before the replica plan is built.
void apply_particle_thread_cap(
    hpcmd::core::RunConfig& run_config,
    std::size_t particle_count,
    PrometheusLogger& logger) {
    auto& runtime = run_config.runtime;
    const std::size_t capped = hpcmd::exec::particle_capped_team_threads(
        runtime.threads_per_replica, particle_count, runtime.min_particles_per_thread);
    if (capped >= runtime.threads_per_replica) {
        return;
    }
    logger.warning(
        "Threads/replica capped from " + std::to_string(runtime.threads_per_replica) + " to " +
        std::to_string(capped) + ": " + std::to_string(particle_count) +
        " particles at -min-particles-per-thread=" + std::to_string(runtime.min_particles_per_thread) +
        ". Pass -min-particles-per-thread=0 to keep the requested team size.");
    runtime.threads_per_replica = capped;
}

void log_minimization_result(
    const hpcmd::md::MinimizerResult& minimization,
    PrometheusLogger& logger) {
    logger.section("Minimizer");
    logger.key_value("Steps completed", minimization.steps_completed);
    logger.key_value("Initial potential (kJ/mol)", minimization.initial_potential_kjmol);
    logger.key_value("Final potential (kJ/mol)", minimization.final_potential_kjmol);
    logger.key_value("Initial max force", minimization.initial_max_force_norm);
    logger.key_value("Final max force", minimization.final_max_force_norm);
    logger.key_value_string("Converged", minimization.converged ? "yes" : "no");
}

void log_resource_report(
    const ResourceReport& report,
    PrometheusLogger& logger) {
    logger.section("Resources");
    logger.key_value("Process ID", report.process_id);
    logger.key_value("Wall seconds", report.wall_seconds);
    logger.key_value("CPU seconds", report.cpu_seconds);
    logger.key_value("Average CPU cores", report.average_cpu_cores);
    logger.key_value("RSS start (MB)", report.rss_start_mb);
    logger.key_value("RSS end (MB)", report.rss_end_mb);
    logger.key_value("RSS peak (MB)", report.rss_peak_mb);
    logger.key_value("Logical cores", report.logical_cores);
    logger.key_value("Physical cores", report.physical_cores);
    logger.key_value("Packages", report.packages);
    logger.key_value("NUMA domains", report.numa_domains);
    logger.key_value("Simulated ns", report.simulated_ns);
    logger.key_value("ns/day", report.ns_per_day);
    logger.key_value("Force seconds", report.force_total_seconds);
    logger.key_value("Force core seconds", report.force_core_seconds);
    logger.key_value("Pairlist seconds", report.pairlist_seconds);
    logger.key_value("Pairlist max seconds", report.pairlist_max_seconds);
    logger.key_value("Pairlist rebuilds", report.pairlist_rebuilds);
    logger.key_value("Pairlist skin nm", report.pairlist_skin_nm);
    logger.key_value("Integrator seconds", report.integrator_seconds);
    logger.key_value("Thermostat seconds", report.thermostat_seconds);
    logger.key_value("Force prepare seconds", report.force_prepare_seconds);
    logger.key_value("Bond prepare seconds", report.bond_prepare_seconds);
    logger.key_value("Pairlist prepare seconds", report.pairlist_prepare_seconds);
    logger.key_value("Local force clear seconds", report.local_force_clear_seconds);
    logger.key_value("Prepare wait seconds", report.prepare_wait_seconds);
    logger.key_value("Kernel context seconds", report.kernel_context_seconds);
    logger.key_value("Force zero seconds", report.force_zero_seconds);
    logger.key_value("HPS kernel seconds", report.hps_kernel_seconds);
    logger.key_value("Debye kernel seconds", report.debye_kernel_seconds);
    logger.key_value("Barrier seconds", report.barrier_seconds);
    logger.key_value("Finite check seconds", report.finite_check_seconds);
    logger.key_value("Energy refresh seconds", report.energy_refresh_seconds);
    logger.key_value("Avg touch fraction", report.avg_touch_fraction);
    logger.key_value("Max touch fraction", report.max_touch_fraction);
    logger.key_value("Max touched particles", report.max_touched_particles);
    logger.key_value("Direct tiles", report.direct_tiles);
    logger.key_value("Local tiles", report.local_tiles);
    logger.key_value("Colored waves", report.colored_waves);
    logger.key_value("Reduction bytes", report.reduction_bytes);
    logger.key_value("Zero bytes", report.zero_bytes);
    logger.key_value("Remote NUMA estimate", report.remote_numa_estimate);
    logger.key_value("Tile wait seconds", report.tile_wait_seconds);
    logger.key_value("Pairs/s", report.pairs_per_second);
    logger.key_value("Max pair imbalance", report.max_pair_task_imbalance_ratio);
    logger.key_value("REMD segment wall seconds", report.remd_segment_wall_seconds);
    logger.key_value("REMD wave idle fraction", report.remd_wave_idle_fraction);
    logger.key_value("REMD exchange wall seconds", report.remd_exchange_wall_seconds);
    logger.key_value("REMD exchange energy-only seconds", report.remd_exchange_energy_only_seconds);
    logger.key_value("REMD matrix wall seconds", report.remd_matrix_wall_seconds);
    logger.key_value("REMD matrix energy-only seconds", report.remd_matrix_energy_only_seconds);
    logger.key_value("REMD exchange energy evals", report.remd_exchange_energy_evaluations);
    logger.key_value("REMD matrix energy evals", report.remd_matrix_energy_evaluations);
    logger.key_value("REMD matrix blocks", report.remd_matrix_blocks);
    logger.key_value_string("Topology detected", report.topology_detected ? "yes" : "no");
    logger.key_value_string("SIMD requested", report.simd_requested);
    logger.key_value_string("SIMD resolved", report.simd_resolved);
    logger.key_value_string("Status", report.status);
}

void log_openmm_reference_terms(
    const std::string& prefix,
    const hpcmd::interop::OpenMmReferenceEnergy& energy,
    PrometheusLogger& logger) {
    if (energy.has_bond) {
        logger.key_value(prefix + " bond (kJ/mol)", energy.bond_kjmol);
    }
    if (energy.has_hps) {
        logger.key_value(prefix + " HPS (kJ/mol)", energy.hps_kjmol);
    }
    if (energy.has_debye) {
        logger.key_value(prefix + " Debye (kJ/mol)", energy.debye_kjmol);
    }
    if (energy.has_potential) {
        logger.key_value(prefix + " potential (kJ/mol)", energy.potential_kjmol);
    }
}

void log_openmm_convert_result(
    const hpcmd::interop::OpenMmConvertResult& result,
    PrometheusLogger& logger) {
    logger.section("OpenMM Convert");
    logger.key_value_string("Output model", result.output_model_path.string());
    logger.key_value_string("Output JSON", result.output_json_path.string());
    logger.key_value_string(
        "Reference path",
        result.reference_path.empty() ? "-" : result.reference_path.string());
    logger.key_value("Particles", result.particles);
    logger.key_value("Chains", result.chains);
    logger.key_value("Bonds", result.bonds);
    logger.key_value_string("Reference written", result.reference_written ? "yes" : "no");
}

void log_ptraj_to_pdb_result(
    const hpcmd::interop::PtrajToPdbResult& result,
    PrometheusLogger& logger) {
    logger.section("Trajectory Convert");
    logger.key_value_string("Output PDB", result.output_path.string());
    logger.key_value("Frames scanned", result.scanned_frames);
    logger.key_value("Frames written", result.written_frames);
    logger.key_value("Atoms/model", result.atoms_per_model);
}

void log_openmm_validation_result(
    const hpcmd::interop::OpenMmValidationResult& result,
    PrometheusLogger& logger) {
    logger.section("Reference Validation");
    logger.key_value_string("Status", result.ok ? "pass" : "fail");
    logger.key_value("Tolerance (kJ/mol)", result.tolerance_kjmol);
    logger.key_value("Max abs diff (kJ/mol)", result.max_abs_diff_kjmol);
    log_openmm_reference_terms("Reference", result.reference, logger);
    log_openmm_reference_terms("PROMETHEUS", result.computed, logger);
}

void log_single_replica_result(
    const hpcmd::md::SingleReplicaRunResult& run,
    PrometheusLogger& logger) {
    log_minimization_result(run.minimization, logger);
    logger.section("Single-Replica MD");
    logger.key_value("Warmup steps", run.warmup_steps_completed);
    logger.key_value("Production steps", run.production_steps_completed);
    logger.key_value("Iterations", run.iterations_completed);
    logger.key_value("Thermo sample interval", run.thermo_sample_interval);
    logger.key_value("Trajectory stride", run.trajectory_stride);
    logger.key_value("Trajectory frames", run.trajectory_frames_written);
    logger.key_value("Post-warmup potential (kJ/mol)", run.post_warmup.potential_energy_kjmol);
    logger.key_value("Final bond potential (kJ/mol)", run.final.bond_potential_kjmol);
    logger.key_value("Final HPS potential (kJ/mol)", run.final.hps_potential_kjmol);
    logger.key_value("Final Debye potential (kJ/mol)", run.final.debye_potential_kjmol);
    logger.key_value("Final total potential (kJ/mol)", run.final.potential_energy_kjmol);
    logger.key_value("Final kinetic (kJ/mol)", run.final.kinetic_energy_kjmol);
    logger.key_value("Final total (kJ/mol)", run.final.total_energy_kjmol);
    logger.key_value("Final temperature (K)", run.final.temperature_k);
    logger.key_value("Final max force", run.final.max_force_norm);
    logger.key_value("Neighbor tile pairs", run.final.neighbor_tile_pairs);
    logger.key_value("Neighbor particle pairs", run.final.neighbor_particle_pairs);
}

std::string thermo_phase_name(hpcmd::md::ThermoPhase phase) {
    switch (phase) {
        case hpcmd::md::ThermoPhase::kWarmup:
            return "warmup";
        case hpcmd::md::ThermoPhase::kProduction:
            return "production";
        case hpcmd::md::ThermoPhase::kInitial:
        default:
            return "initial";
    }
}

[[nodiscard]] const char* force_accumulation_name(std::uint8_t kind) noexcept {
    switch (static_cast<hpcmd::core::ForceAccumulationMode>(kind)) {
    case hpcmd::core::ForceAccumulationMode::kAuto:
        return "auto";
    case hpcmd::core::ForceAccumulationMode::kLocalFull:
        return "local-full";
    case hpcmd::core::ForceAccumulationMode::kTouched:
        return "touched";
    case hpcmd::core::ForceAccumulationMode::kColoredDirect:
        return "colored-direct";
    }
    return "unknown";
}

[[nodiscard]] const char* reduction_policy_name(std::uint8_t kind) noexcept {
    switch (static_cast<hpcmd::core::ForceReductionPolicy>(kind)) {
    case hpcmd::core::ForceReductionPolicy::kAuto:
        return "auto";
    case hpcmd::core::ForceReductionPolicy::kFull:
        return "full";
    case hpcmd::core::ForceReductionPolicy::kTouched:
        return "touched";
    case hpcmd::core::ForceReductionPolicy::kHierarchical:
        return "hierarchical";
    }
    return "unknown";
}

[[nodiscard]] std::string frame_phase_name(
    std::size_t global_step,
    std::size_t warmup_steps) {
    return global_step < warmup_steps ? "warmup" : "production";
}

[[nodiscard]] const char* pairlist_build_kind_name(std::uint8_t kind) noexcept {
    return hpcmd::md::pairlist_build_kind_name(
        static_cast<hpcmd::md::PairlistBuildKind>(kind));
}

struct RuntimePerformanceAccumulator {
    double pairlist_seconds = 0.0;
    double force_core_seconds = 0.0;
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
    double force_total_seconds = 0.0;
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
    double touch_fraction_sum = 0.0;
    double max_touch_fraction = 0.0;
    std::size_t max_touched_particles = 0;
    std::size_t direct_tiles = 0;
    std::size_t local_tiles = 0;
    std::size_t colored_waves = 0;
    std::size_t reduction_bytes = 0;
    std::size_t zero_bytes = 0;
    double remote_numa_estimate = 0.0;
    double tile_wait_seconds = 0.0;
    double imbalance_sum = 0.0;
    double max_pair_task_imbalance_ratio = 1.0;
    double max_dense_pair_fraction = 0.0;
    std::size_t force_samples = 0;
    std::size_t evaluated_pairs = 0;
    std::size_t max_local_force_buffer_bytes = 0;
    std::array<std::size_t, 3> debye_table_mode_counts{};
    std::size_t debye_table_bins = 0;
    std::size_t debye_lanes = 0;
    std::size_t charged_debye_lanes = 0;

    void observe(const hpcmd::md::ThermoSample& sample) noexcept {
        ++force_samples;
        pairlist_seconds += sample.pairlist_seconds;
        force_core_seconds += sample.force_core_seconds;
        pairlist_window_seconds +=
            sample.pairlist_window_seconds > 0.0 ? sample.pairlist_window_seconds : sample.pairlist_seconds;
        pairlist_max_seconds = std::max(pairlist_max_seconds, sample.pairlist_max_seconds);
        pairlist_rebuilds += sample.pairlist_rebuilds;
        pairlist_check_seconds += sample.pairlist_check_seconds;
        pairlist_rebuild_seconds += sample.pairlist_rebuild_seconds;
        pairlist_cell_seconds += sample.pairlist_cell_seconds;
        pairlist_scan_seconds += sample.pairlist_scan_seconds;
        pairlist_finalize_seconds += sample.pairlist_finalize_seconds;
        pairlist_sort_seconds += sample.pairlist_sort_seconds;
        pairlist_max_displacement_nm =
            std::max(pairlist_max_displacement_nm, sample.pairlist_max_displacement_nm);
        pairlist_skin_nm = std::max(pairlist_skin_nm, sample.pairlist_skin_nm);
        bond_force_seconds += sample.bond_force_seconds;
        nonbonded_force_seconds += sample.nonbonded_force_seconds;
        hps_force_seconds += sample.hps_force_seconds;
        debye_force_seconds += sample.debye_force_seconds;
        force_reduce_seconds += sample.force_reduce_seconds;
        force_total_seconds += sample.force_total_seconds;
        integrator_seconds += sample.integrator_seconds;
        thermostat_seconds += sample.thermostat_seconds;
        force_prepare_seconds += sample.force_prepare_seconds;
        bond_prepare_seconds +=
            sample.bond_prepare_seconds > 0.0
                ? sample.bond_prepare_seconds
                : sample.bond_force_seconds;
        pairlist_prepare_seconds +=
            sample.pairlist_prepare_seconds > 0.0
                ? sample.pairlist_prepare_seconds
                : sample.pairlist_seconds;
        local_force_clear_seconds +=
            sample.local_force_clear_seconds > 0.0
                ? sample.local_force_clear_seconds
                : sample.force_zero_seconds;
        prepare_wait_seconds += sample.prepare_wait_seconds;
        kernel_context_seconds += sample.kernel_context_seconds;
        force_zero_seconds += sample.force_zero_seconds;
        hps_kernel_seconds += sample.hps_force_seconds;
        debye_kernel_seconds += sample.debye_force_seconds;
        barrier_seconds += sample.barrier_seconds;
        finite_check_seconds += sample.finite_check_seconds;
        energy_refresh_seconds += sample.energy_refresh_seconds;
        touch_fraction_sum += sample.touch_fraction;
        max_touch_fraction = std::max(max_touch_fraction, sample.touch_fraction);
        max_touched_particles = std::max(max_touched_particles, sample.touched_particles);
        direct_tiles += sample.direct_tiles;
        local_tiles += sample.local_tiles;
        colored_waves += sample.colored_waves;
        reduction_bytes += sample.reduction_bytes;
        zero_bytes += sample.zero_bytes;
        remote_numa_estimate = std::max(remote_numa_estimate, sample.remote_numa_estimate);
        tile_wait_seconds += sample.tile_wait_seconds;
        imbalance_sum += sample.pair_task_imbalance_ratio;
        max_pair_task_imbalance_ratio =
            std::max(max_pair_task_imbalance_ratio, sample.pair_task_imbalance_ratio);
        max_dense_pair_fraction = std::max(max_dense_pair_fraction, sample.dense_pair_fraction);
        max_local_force_buffer_bytes =
            std::max(max_local_force_buffer_bytes, sample.local_force_buffer_bytes);
        evaluated_pairs += sample.hps_pairs + sample.debye_pairs;
        debye_table_bins = std::max(debye_table_bins, sample.debye_table_bins);
        debye_lanes += sample.debye_lanes;
        charged_debye_lanes += sample.charged_debye_lanes;
        const auto debye_table_mode_index =
            static_cast<std::size_t>(sample.debye_table_mode_kind);
        if (debye_table_mode_index < debye_table_mode_counts.size()) {
            ++debye_table_mode_counts[debye_table_mode_index];
        }
    }

    void apply_to_report(
        ResourceReport& report,
        double simulated_time_ps,
        double remd_segment_wall_seconds = 0.0,
        double remd_replica_work_seconds = 0.0,
        double remd_wave_idle_seconds = 0.0,
        double remd_wave_idle_fraction = 0.0) const noexcept {
        report.simulated_ns = simulated_time_ps * 1.0e-3;
        if (report.wall_seconds > 0.0) {
            report.ns_per_day = report.simulated_ns * 86400.0 / report.wall_seconds;
        }
        report.force_total_seconds = force_total_seconds;
        report.force_core_seconds = force_core_seconds;
        report.pairlist_seconds = pairlist_seconds;
        report.pairlist_window_seconds = pairlist_window_seconds;
        report.pairlist_max_seconds = pairlist_max_seconds;
        report.pairlist_rebuilds = pairlist_rebuilds;
        report.pairlist_check_seconds = pairlist_check_seconds;
        report.pairlist_rebuild_seconds = pairlist_rebuild_seconds;
        report.pairlist_cell_seconds = pairlist_cell_seconds;
        report.pairlist_scan_seconds = pairlist_scan_seconds;
        report.pairlist_finalize_seconds = pairlist_finalize_seconds;
        report.pairlist_sort_seconds = pairlist_sort_seconds;
        report.pairlist_max_displacement_nm = pairlist_max_displacement_nm;
        report.pairlist_skin_nm = pairlist_skin_nm;
        report.bond_force_seconds = bond_force_seconds;
        report.nonbonded_force_seconds = nonbonded_force_seconds;
        report.hps_force_seconds = hps_force_seconds;
        report.debye_force_seconds = debye_force_seconds;
        report.force_reduce_seconds = force_reduce_seconds;
        report.integrator_seconds = integrator_seconds;
        report.thermostat_seconds = thermostat_seconds;
        report.force_prepare_seconds = force_prepare_seconds;
        report.bond_prepare_seconds = bond_prepare_seconds;
        report.pairlist_prepare_seconds = pairlist_prepare_seconds;
        report.local_force_clear_seconds = local_force_clear_seconds;
        report.prepare_wait_seconds = prepare_wait_seconds;
        report.kernel_context_seconds = kernel_context_seconds;
        report.force_zero_seconds = force_zero_seconds;
        report.hps_kernel_seconds = hps_kernel_seconds;
        report.debye_kernel_seconds = debye_kernel_seconds;
        report.barrier_seconds = barrier_seconds;
        report.finite_check_seconds = finite_check_seconds;
        report.energy_refresh_seconds = energy_refresh_seconds;
        report.avg_touch_fraction =
            force_samples > 0 ? touch_fraction_sum / static_cast<double>(force_samples) : 0.0;
        report.max_touch_fraction = max_touch_fraction;
        report.max_touched_particles = max_touched_particles;
        report.direct_tiles = direct_tiles;
        report.local_tiles = local_tiles;
        report.colored_waves = colored_waves;
        report.reduction_bytes = reduction_bytes;
        report.zero_bytes = zero_bytes;
        report.remote_numa_estimate = remote_numa_estimate;
        report.tile_wait_seconds = tile_wait_seconds;
        report.pairs_per_second =
            nonbonded_force_seconds > 0.0
                ? static_cast<double>(evaluated_pairs) / nonbonded_force_seconds
                : 0.0;
        report.avg_pair_task_imbalance_ratio =
            force_samples > 0 ? imbalance_sum / static_cast<double>(force_samples) : 1.0;
        report.max_pair_task_imbalance_ratio = max_pair_task_imbalance_ratio;
        report.max_dense_pair_fraction = max_dense_pair_fraction;
        report.local_force_buffer_mb =
            static_cast<double>(max_local_force_buffer_bytes) / (1024.0 * 1024.0);
        report.force_samples = force_samples;
        report.evaluated_pairs = evaluated_pairs;
        std::size_t dominant_debye_table_mode = 0;
        for (std::size_t index = 1; index < debye_table_mode_counts.size(); ++index) {
            if (debye_table_mode_counts[index] >
                debye_table_mode_counts[dominant_debye_table_mode]) {
                dominant_debye_table_mode = index;
            }
        }
        report.debye_table_mode =
            (debye_table_bins > 0U || debye_lanes > 0U)
                ? hpcmd::md::debye_exp_mode_name(
                      static_cast<hpcmd::core::DebyeExpMode>(dominant_debye_table_mode))
                : std::string{};
        report.debye_table_bins = debye_table_bins;
        report.debye_lanes = debye_lanes;
        report.charged_debye_lanes = charged_debye_lanes;
        report.charged_lane_fraction =
            debye_lanes == 0U
                ? 0.0
                : static_cast<double>(charged_debye_lanes) / static_cast<double>(debye_lanes);
        report.remd_segment_wall_seconds = remd_segment_wall_seconds;
        report.remd_replica_work_seconds = remd_replica_work_seconds;
        report.remd_wave_idle_seconds = remd_wave_idle_seconds;
        report.remd_wave_idle_fraction = remd_wave_idle_fraction;
    }
};

[[nodiscard]] bool use_ptraj_trajectory(const std::string& trajectory_name) {
    return hpcmd::io::is_ptraj_path(std::filesystem::path(trajectory_name));
}

[[nodiscard]] bool use_pstat_statistics(const std::string& statistics_name) {
    return hpcmd::io::is_pstat_path(std::filesystem::path(statistics_name));
}

[[nodiscard]] hpcmd::io::PstatStorageOptions pstat_storage_options(
    const hpcmd::core::RunConfig& run_config) {
    hpcmd::io::PstatStorageOptions options;
    options.format = run_config.output.pstat_format;
    options.compression = run_config.output.pstat_format == hpcmd::core::PstatFormatPreference::kV1
        ? hpcmd::core::PstatCompressionCodec::kOff
        : run_config.output.pstat_compression;
    options.abf_window_id = run_config.abf.window_id;
    options.abf_window_count = run_config.abf.window_count == 0U ? 1U : run_config.abf.window_count;
    options.abf_window_label = run_config.abf.window_label;
    return options;
}

[[nodiscard]] std::size_t choose_thermo_sample_interval(std::size_t total_steps) noexcept {
    if (total_steps <= 20U) {
        return 1U;
    }
    return std::max<std::size_t>(1U, std::min<std::size_t>(1000U, total_steps / 20U));
}

[[nodiscard]] std::size_t resolved_trajectory_interval_steps(
    const hpcmd::core::RunConfig& run_config) noexcept {
    if (run_config.output.trajectory_interval_steps > 0) {
        return run_config.output.trajectory_interval_steps;
    }
    return std::max<std::size_t>(1, run_config.md.steps_per_iteration);
}

[[nodiscard]] std::size_t resolved_single_statistics_interval_steps(
    const hpcmd::core::RunConfig& run_config) noexcept {
    if (run_config.output.statistics_interval_steps > 0) {
        return run_config.output.statistics_interval_steps;
    }
    return choose_thermo_sample_interval(std::max<std::size_t>(1, run_config.md.warmup_steps));
}

[[nodiscard]] std::size_t resolved_remd_statistics_interval_steps(
    const hpcmd::core::RunConfig& run_config) noexcept {
    if (run_config.output.statistics_interval_steps > 0) {
        return run_config.output.statistics_interval_steps;
    }
    return std::max<std::size_t>(1, run_config.md.steps_per_iteration);
}

[[nodiscard]] std::size_t resolved_status_log_interval_steps(
    const hpcmd::core::RunConfig& run_config,
    std::size_t statistics_interval_steps) noexcept {
    if (run_config.output.status_log_interval_steps > 0) {
        return run_config.output.status_log_interval_steps;
    }
    return std::max<std::size_t>(1, statistics_interval_steps);
}

[[nodiscard]] std::size_t resolved_cv_stride_steps(
    const hpcmd::core::RunConfig& run_config,
    std::size_t statistics_interval_steps) noexcept {
    if (run_config.cv.stride_steps > 0) {
        return run_config.cv.stride_steps;
    }
    return std::max<std::size_t>(1, statistics_interval_steps);
}

[[nodiscard]] bool should_emit_periodic_record(
    std::size_t step,
    std::size_t interval_steps,
    std::size_t final_step) noexcept {
    const std::size_t resolved = std::max<std::size_t>(1, interval_steps);
    return step == final_step || (step % resolved) == 0;
}

// A resume starts by emitting the frame and sample of its restart step. The recovered
// file already holds them when the matched COMMIT was written after them (final_close,
// or REMD's iteration-end checkpoint); writing them again would duplicate that step.
[[nodiscard]] bool already_recovered(
    const std::optional<std::size_t>& last_recovered_step,
    std::size_t step) noexcept {
    return last_recovered_step.has_value() && step <= *last_recovered_step;
}

void warn_if_output_lock_unsupported(const hpcmd::io::OutputDirectoryLock& lock, PrometheusLogger& logger) {
    if (!lock.locked()) {
        logger.warning(
            "The filesystem does not support locking " + lock.path().string() + " (" + lock.unsupported_reason() +
            "); a second process writing this output directory would not be detected.");
    }
}

// Production thermo samples exist only at iteration ends (global step warmup + k * steps);
// a stat record is written when that step is a multiple of the stat interval, plus the
// final step. Warns when this leaves fewer production records than the interval asks for.
void warn_if_statistics_interval_misaligned(
    const hpcmd::core::RunConfig& run_config,
    std::size_t statistics_interval_steps,
    PrometheusLogger& logger) {
    const std::size_t warmup = run_config.md.warmup_steps;
    const std::size_t steps = std::max<std::size_t>(1, run_config.md.steps_per_iteration);
    const std::size_t iterations = std::max<std::size_t>(1, run_config.remd.iterations);
    const std::size_t interval = std::max<std::size_t>(1, statistics_interval_steps);
    const std::size_t requested = iterations * steps / std::max(interval, steps);
    // (warmup + k * steps) % interval == 0 is solvable only when gcd(steps, interval)
    // divides warmup; the solutions k then repeat every interval / gcd iterations.
    const std::size_t divisor = std::gcd(steps, interval);
    std::size_t written = 0;
    if (warmup % divisor == 0) {
        const std::size_t period = interval / divisor;
        for (std::size_t k = 1; k <= std::min(period, iterations); ++k) {
            if ((warmup + k * steps) % interval == 0) {
                written = 1 + (iterations - k) / period;
                break;
            }
        }
    }
    if (written >= requested) {
        return;
    }
    logger.warning(
        "Stat interval " + std::to_string(interval) + " steps does not align with warmup " +
        std::to_string(warmup) + " + k * " + std::to_string(steps) + " steps: only " +
        std::to_string(written) + " of " + std::to_string(requested) +
        " production stat records will be written, plus the final step. Records land on iteration "
        "ends whose global step is a multiple of the interval. Use an interval that is a multiple "
        "(or divisor) of -steps and a warmup that is a multiple of the interval.");
}

void finalize_cv_bias_config_for_model(
    hpcmd::core::RunConfig& run_config,
    const hpcmd::core::Model& model,
    std::size_t default_stride_steps) {
    if (run_config.cv.kind == hpcmd::core::RuntimeCvKind::kOff) {
        if (run_config.bias.kind != hpcmd::core::BiasKind::kOff) {
            throw std::runtime_error("Bias requires an active CV; set -cv before using -bias.");
        }
        return;
    }

    if (!run_config.cv.chain_user_set) {
        if (!run_config.alchemical.enabled) {
            throw std::runtime_error(
                "CV sampling requires -cv-chain N unless -fe-spec provides alchemical tagged_chain.");
        }
        run_config.cv.chain = run_config.alchemical.tagged_chain;
        run_config.cv.chain_user_set = true;
    }
    if (run_config.cv.chain >= model.chain_count) {
        throw std::runtime_error(
            "CV chain index " + std::to_string(run_config.cv.chain) +
            " is outside the model chain count " + std::to_string(model.chain_count) + ".");
    }
    if (run_config.cv.axis != 'x' && run_config.cv.axis != 'y' && run_config.cv.axis != 'z') {
        throw std::runtime_error("Invalid CV axis; use x, y, or z.");
    }
    if (run_config.cv.kind == hpcmd::core::RuntimeCvKind::kChainDistanceClusterCom) {
        throw std::runtime_error(
            "chain-distance-cluster-com CV is reserved for a later runtime clustering slice.");
    }
    if (run_config.cv.stride_steps == 0U) {
        run_config.cv.stride_steps = std::max<std::size_t>(1U, default_stride_steps);
    }
    if (run_config.bias.kind != hpcmd::core::BiasKind::kOff &&
        !hpcmd::md::cv_kind_supports_static_bias(run_config.cv.kind)) {
        throw std::runtime_error("Bias forces currently support chain-com-axis and chain-distance-slab-center CVs only.");
    }
    if (run_config.bias.kind == hpcmd::core::BiasKind::kAbf) {
        if (!run_config.abf.min_set || !run_config.abf.max_set) {
            throw std::runtime_error("ABF requires an explicit range from -abf-min-nm and -abf-max-nm.");
        }
        if (!std::isfinite(run_config.abf.min_nm) || !std::isfinite(run_config.abf.max_nm) ||
            !std::isfinite(run_config.abf.bin_width_nm) || !std::isfinite(run_config.abf.force_cap_kjmol_nm)) {
            throw std::runtime_error("ABF range, bin width, and force cap must be finite.");
        }
        if (run_config.abf.max_nm <= run_config.abf.min_nm) {
            throw std::runtime_error("ABF max must be greater than ABF min.");
        }
        if (run_config.abf.bin_width_nm <= 0.0) {
            throw std::runtime_error("ABF bin width must be positive.");
        }
        if (run_config.abf.min_samples == 0U) {
            throw std::runtime_error("ABF min samples must be positive.");
        }
        if (run_config.abf.force_cap_kjmol_nm < 0.0) {
            throw std::runtime_error("ABF force cap must be non-negative.");
        }
        if (run_config.abf.state_stride_steps == 0U) {
            run_config.abf.state_stride_steps = std::max<std::size_t>(1U, default_stride_steps);
        }
    }
    if (run_config.bias.k_kjmol_nm2 < 0.0) {
        throw std::runtime_error("Bias force constant must be non-negative.");
    }
    if (run_config.bias.half_width_nm < 0.0) {
        throw std::runtime_error("Bias half-width must be non-negative.");
    }
}

struct RestoredAbfState {
    std::vector<hpcmd::md::AbfBinSnapshot> bins{};
    std::size_t total_samples = 0;
    std::size_t out_of_range_samples = 0;
};

[[nodiscard]] RestoredAbfState load_restored_abf_state(
    const std::filesystem::path& statistics_path) {
    RestoredAbfState restored;
    if (statistics_path.empty() || !std::filesystem::exists(statistics_path)) {
        return restored;
    }
    std::map<std::size_t, hpcmd::io::PstatAbfBinState> latest_by_bin;
    hpcmd::io::for_each_pstat_abf_bin_state(
        statistics_path,
        [&](const hpcmd::io::PstatAbfBinState& state) {
            latest_by_bin[state.bin_index] = state;
        });
    restored.bins.reserve(latest_by_bin.size());
    for (const auto& [bin_index, state] : latest_by_bin) {
        (void)bin_index;
        restored.bins.push_back(
            hpcmd::md::AbfBinSnapshot{
                state.bin_index,
                state.bin_center_nm,
                state.bin_min_nm,
                state.bin_max_nm,
                state.bin_samples,
                state.mean_force_kjmol_per_nm,
                state.force_m2,
            });
        restored.total_samples = std::max(restored.total_samples, state.total_samples);
        restored.out_of_range_samples =
            std::max(restored.out_of_range_samples, state.out_of_range_samples);
    }
    return restored;
}

[[nodiscard]] std::filesystem::path effective_resume_output_directory(
    const std::filesystem::path& restart_input) {
    return restart_input.parent_path().empty() ? std::filesystem::path(".") : restart_input.parent_path();
}

void validate_ptraj_header_compatibility(
    const hpcmd::io::PtrajHeader& actual,
    const hpcmd::io::PtrajHeader& expected,
    const std::filesystem::path& path) {
    if (actual.model_fingerprint_u64 != expected.model_fingerprint_u64 ||
        actual.particle_count != expected.particle_count ||
        actual.chain_count != expected.chain_count ||
        actual.trajectory_role != expected.trajectory_role ||
        actual.slot_index != expected.slot_index ||
        std::abs(actual.timestep_fs - expected.timestep_fs) > 1.0e-9 ||
        actual.save_interval_steps != expected.save_interval_steps) {
        throw std::runtime_error("Existing PTRAJ header is incompatible with current resume context: " + path.string());
    }
}

void validate_pstat_header_compatibility(
    const hpcmd::io::PstatHeader& actual,
    const hpcmd::io::PstatHeader& expected,
    const std::filesystem::path& path) {
    if (actual.model_fingerprint_u64 != expected.model_fingerprint_u64 ||
        actual.role != expected.role ||
        actual.slot_index != expected.slot_index ||
        std::abs(actual.timestep_fs - expected.timestep_fs) > 1.0e-9 ||
        actual.checkpoint_interval_steps != expected.checkpoint_interval_steps ||
        actual.thermo_sample_interval != expected.thermo_sample_interval ||
        actual.replicas != expected.replicas ||
        actual.temperatures_k.size() != expected.temperatures_k.size() ||
        actual.storage.abf_window_id != expected.storage.abf_window_id ||
        actual.storage.abf_window_count != expected.storage.abf_window_count ||
        (!actual.storage.abf_window_label.empty() &&
         actual.storage.abf_window_label != expected.storage.abf_window_label)) {
        throw std::runtime_error("Existing PSTAT header is incompatible with current resume context: " + path.string());
    }
    for (std::size_t i = 0; i < actual.temperatures_k.size(); ++i) {
        if (std::abs(actual.temperatures_k[i] - expected.temperatures_k[i]) > 1.0e-9) {
            throw std::runtime_error("Existing PSTAT header ladder is incompatible with current resume context: " + path.string());
        }
    }
}

std::filesystem::path replica_output_directory_name(std::size_t replica_index) {
    std::ostringstream stream;
    stream << "replica_" << std::setw(3) << std::setfill('0') << replica_index;
    return std::filesystem::path(stream.str());
}

// A REMD checkpoint writes every replica's restart under a step-tagged name and switches the
// manifest to the new set last, so a kill at any point leaves the previous checkpoint whole:
// replica_000/restart.bin -> replica_000/restart.step1200000.bin.
[[nodiscard]] std::filesystem::path restart_generation_path(
    const std::filesystem::path& base_relative,
    std::size_t global_step) {
    std::filesystem::path generation = base_relative;
    generation.replace_filename(
        base_relative.stem().string() + ".step" + std::to_string(global_step) +
        base_relative.extension().string());
    return generation;
}

// Deletes the restart generations the manifest no longer references, including the untagged
// name written by older builds. Called only after the new manifest is in place.
void remove_stale_restart_generations(
    const std::filesystem::path& output_dir,
    const std::vector<std::filesystem::path>& base_relative_paths,
    const std::vector<std::filesystem::path>& current_relative_paths) {
    for (std::size_t index = 0; index < base_relative_paths.size(); ++index) {
        const std::filesystem::path directory = output_dir / base_relative_paths[index].parent_path();
        const std::string stem = base_relative_paths[index].stem().string();
        const std::string extension = base_relative_paths[index].extension().string();
        const std::string current = current_relative_paths.at(index).filename().string();
        std::error_code error;
        for (const auto& entry : std::filesystem::directory_iterator(directory, error)) {
            const std::string name = entry.path().filename().string();
            const bool untagged = name == stem + extension;
            const bool tagged = name.starts_with(stem + ".step") && name.ends_with(extension);
            if ((untagged || tagged) && name != current) {
                std::error_code remove_error;
                std::filesystem::remove(entry.path(), remove_error);
            }
        }
    }
}

// Test hook: the REMD checkpoint at this global step stops after its first restart file,
// before the manifest, the way a kill inside the checkpoint would.
[[nodiscard]] std::optional<std::size_t> checkpoint_abort_step_for_tests() {
    const char* value = std::getenv("HPCMD_TEST_ABORT_CHECKPOINT_STEP");
    if (value == nullptr || *value == '\0') {
        return std::nullopt;
    }
    return static_cast<std::size_t>(std::stoull(value));
}

bool is_remd_manifest_input(const std::filesystem::path& path) {
    const std::string filename = path.filename().string();
    return filename == hpcmd::remd::kDefaultRemdManifestName || path.extension() == ".json";
}

bool nearly_equal(double lhs, double rhs) {
    constexpr double kTolerance = 1.0e-9;
    return std::abs(lhs - rhs) <= kTolerance;
}

[[nodiscard]] std::string json_escape(const std::string& value) {
    std::string escaped;
    escaped.reserve(value.size());
    for (const char ch : value) {
        switch (ch) {
            case '\\':
                escaped += "\\\\";
                break;
            case '"':
                escaped += "\\\"";
                break;
            case '\n':
                escaped += "\\n";
                break;
            case '\r':
                escaped += "\\r";
                break;
            case '\t':
                escaped += "\\t";
                break;
            default:
                escaped += ch;
                break;
        }
    }
    return escaped;
}

[[nodiscard]] std::filesystem::path run_config_snapshot_path(const std::filesystem::path& output_dir) {
    return output_dir / "run_config.json";
}

void write_run_config_snapshot(
    const std::filesystem::path& path,
    const Arguments& arguments,
    const hpcmd::core::RunConfig& run_config,
    const hpcmd::core::ForcefieldMetadata& forcefield) {
    const auto parent = path.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent);
    }

    const std::filesystem::path temp_path = hpcmd::io::make_atomic_temp_path(path);
    std::ofstream output(temp_path, std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open run config snapshot: " + temp_path.string());
    }
    std::optional<hpcmd::remd::ReplicaExchangePlan> alchemical_plan;
    if (hpcmd::fe::is_alchemical_ensemble(run_config.remd.ensemble)) {
        alchemical_plan = hpcmd::remd::make_replica_exchange_plan(run_config.remd);
    }
    const auto softcore_scheme_name = [](hpcmd::core::AlchemicalSoftcoreScheme scheme) {
        return scheme == hpcmd::core::AlchemicalSoftcoreScheme::kBeutlerR6
                   ? "beutler_r6"
                   : "legacy_r2";
    };

    output << "{\n";
    output << "  \"format\": \"PROMETHEUS_RUN_CONFIG\",\n";
    output << "  \"version\": 1,\n";
    output << "  \"command\": \"" << arguments.command_name() << "\",\n";
    output << "  \"build\": \"" << json_escape(arguments.build) << "\",\n";
    output << "  \"model_source\": \"" << json_escape(arguments.interop.model_dir) << "\",\n";
    output << "  \"restart_input\": \""
           << json_escape(arguments.interop.restart_path.empty() ? "-" : arguments.interop.restart_path) << "\",\n";
    output << "  \"forcefield\": {\n";
    output << "    \"id\": \"" << json_escape(forcefield.id) << "\",\n";
    output << "    \"hash\": \"" << json_escape(forcefield.hash) << "\",\n";
    output << "    \"source_path\": \"" << json_escape(forcefield.source_path) << "\",\n";
    output << "    \"model\": \"" << json_escape(forcefield.model) << "\",\n";
    output << "    \"parameter_set\": \"" << json_escape(forcefield.parameter_set) << "\",\n";
    output << "    \"representation\": \"" << json_escape(forcefield.representation) << "\",\n";
    output << "    \"residue_table_hash\": \"" << json_escape(forcefield.residue_table_hash) << "\",\n";
    output << "    \"parameter_source\": \"" << json_escape(forcefield.parameter_source) << "\",\n";
    output << "    \"parameter_source_file\": \"" << json_escape(forcefield.parameter_source_file) << "\",\n";
    output << "    \"parameter_source_hash\": \"" << json_escape(forcefield.parameter_source_hash) << "\",\n";
    output << "    \"parameter_source_date\": \"" << json_escape(forcefield.parameter_source_date) << "\",\n";
    output << "    \"charge_policy\": \"" << json_escape(forcefield.charge_policy) << "\",\n";
    output << "    \"ionic_strength_mM\": " << std::setprecision(17)
           << forcefield.ionic_strength_mM << ",\n";
    output << "    \"electrostatic_temperature_K\": " << std::setprecision(17)
           << forcefield.electrostatic_temperature_K << ",\n";
    output << "    \"relative_permittivity\": " << std::setprecision(17)
           << forcefield.relative_permittivity << ",\n";
    output << "    \"solution_pH\": " << std::setprecision(17)
           << forcefield.solution_pH << ",\n";
    output << "    \"charge_termini\": \""
           << json_escape(forcefield.charge_termini) << "\",\n";
    output << "    \"has_elastic_network\": " << (forcefield.has_elastic_network ? "true" : "false") << ",\n";
    output << "    \"pair_table_hash\": \"" << json_escape(forcefield.pair_table_hash) << "\",\n";
    output << "    \"exclusion_policy\": \""
           << (forcefield.nonbonded_exclusion_policy ==
                       hpcmd::core::NonbondedExclusionPolicy::kExclude12Only
                   ? "exclude_12_only"
                   : "exclude_12_13")
           << "\",\n";
    output << "    \"chain_bond_k_kjmol_nm2\": " << std::setprecision(17)
           << forcefield.chain_bond_k_kjmol_nm2 << ",\n";
    output << "    \"chain_bond_r0_nm\": " << std::setprecision(17)
           << forcefield.chain_bond_r0_nm << ",\n";
    output << "    \"alchemical_softcore_scheme\": \""
           << softcore_scheme_name(forcefield.alchemical_softcore.scheme) << "\",\n";
    output << "    \"alchemical_softcore_alpha\": " << std::setprecision(17)
           << forcefield.alchemical_softcore.alpha << ",\n";
    output << "    \"alchemical_softcore_radial_power\": "
           << forcefield.alchemical_softcore.radial_power << ",\n";
    output << "    \"alchemical_softcore_lambda_power\": "
           << forcefield.alchemical_softcore.lambda_power << "\n";
    output << "  },\n";
    output << "  \"runtime\": {\n";
    output << "    \"worker_threads\": " << run_config.runtime.worker_threads << ",\n";
    output << "    \"threads_per_replica\": " << run_config.runtime.threads_per_replica << ",\n";
    output << "    \"max_active_replicas\": " << run_config.runtime.max_active_replicas << ",\n";
    output << "    \"pin_threads\": " << (run_config.runtime.pin_threads ? "true" : "false") << ",\n";
    output << "    \"first_touch_initialize\": "
           << (run_config.runtime.first_touch_initialize ? "true" : "false") << ",\n";
    const char* thread_placement = "compact";
    switch (run_config.runtime.thread_placement) {
        case hpcmd::core::ThreadPlacementPolicy::kNone:
            thread_placement = "none";
            break;
        case hpcmd::core::ThreadPlacementPolicy::kNumaLocalReplicaTeams:
            thread_placement = "numa_local_replica_teams";
            break;
        case hpcmd::core::ThreadPlacementPolicy::kCompact:
        default:
            thread_placement = "compact";
            break;
    }
    output << "    \"thread_placement\": \"" << thread_placement << "\",\n";
    output << "    \"platform_policy\": \""
           << json_escape(platform_policy_name(run_config.runtime.platform_policy)) << "\",\n";
    output << "    \"simd_requested\": \""
           << json_escape(std::string(hpcmd::core::simd_backend_name(run_config.runtime.simd_backend)))
           << "\",\n";
    output << "    \"simd_resolved\": \""
           << json_escape(std::string(hpcmd::core::simd_backend_name(run_config.runtime.resolved_simd_backend)))
           << "\",\n";
    output << "    \"seed\": " << run_config.runtime.seed << "\n";
    output << "  },\n";
    output << "  \"md\": {\n";
    output << "    \"integrator\": \""
           << (run_config.md.integrator == hpcmd::core::IntegratorKind::kLangevin ? "langevin" :
               (run_config.md.integrator == hpcmd::core::IntegratorKind::kVelocityVerletNve ?
                   "velocity-verlet" : "deterministic-nvt"))
           << "\",\n";
    output << "    \"initial_velocities\": \""
           << (run_config.md.initial_velocities == hpcmd::core::InitialVelocityKind::kMaxwellBoltzmann ?
               "maxwell-boltzmann" : "zero")
           << "\",\n";
    output << "    \"minimizer\": \""
           << (run_config.md.minimizer == hpcmd::core::MinimizerKind::kSteepestDescent ?
               "steepest-descent" : "fire")
           << "\",\n";
    output << "    \"timestep_fs\": " << std::setprecision(17) << run_config.md.timestep_fs << ",\n";
    output << "    \"collision_rate_ps\": " << std::setprecision(17) << run_config.md.collision_rate_ps << ",\n";
    output << "    \"warmup_collision_rate_ps\": " << std::setprecision(17)
           << hpcmd::core::warmup_collision_rate_ps(run_config.md) << ",\n";
    output << "    \"md_fast_mode\": \"" << md_fast_mode_name(run_config.md.fast_mode) << "\",\n";
    output << "    \"force_accumulation\": \""
           << force_accumulation_name(static_cast<std::uint8_t>(run_config.md.force_accumulation)) << "\",\n";
    output << "    \"reduction_policy\": \""
           << reduction_policy_name(static_cast<std::uint8_t>(run_config.md.reduction_policy)) << "\",\n";
    output << "    \"force_buffer_touch_threshold\": "
           << std::setprecision(17) << run_config.md.force_buffer_touch_threshold << ",\n";
    output << "    \"pairlist_mode\": \""
           << (run_config.md.pairlist_mode == hpcmd::core::PairlistMode::kLegacy ? "legacy" : "auto")
           << "\",\n";
    output << "    \"pairlist_skin_nm\": "
           << std::setprecision(17) << run_config.md.pairlist_skin_nm << ",\n";
    output << "    \"debye_exp_mode\": \""
           << hpcmd::md::debye_exp_mode_name(run_config.md.debye_exp_mode) << "\",\n";
    output << "    \"finite_check_interval_steps\": " << run_config.md.finite_check_interval_steps << ",\n";
    output << "    \"warmup_steps\": " << run_config.md.warmup_steps << ",\n";
    output << "    \"steps_per_iteration\": " << run_config.md.steps_per_iteration << ",\n";
    output << "    \"checkpoint_interval_steps\": " << run_config.md.checkpoint_interval_steps << ",\n";
    output << "    \"minimize_steps\": " << run_config.md.minimize_steps << ",\n";
    output << "    \"minimize_max_displacement_nm\": " << std::setprecision(17)
           << run_config.md.minimize_max_displacement_nm << ",\n";
    output << "    \"minimize_force_tolerance\": " << std::setprecision(17)
           << run_config.md.minimize_force_tolerance << "\n";
    output << "  },\n";
    output << "  \"remd\": {\n";
    output << "    \"ensemble\": \""
           << (run_config.remd.ensemble == hpcmd::core::EnsembleKind::kSingle ? "single" :
               (run_config.remd.ensemble == hpcmd::core::EnsembleKind::kTemperatureRemd ? "temperature-remd" :
               (run_config.remd.ensemble == hpcmd::core::EnsembleKind::kHamiltonianRemd ? "hrex" :
               (run_config.remd.ensemble == hpcmd::core::EnsembleKind::kRest2 ? "rest2" :
               (run_config.remd.ensemble == hpcmd::core::EnsembleKind::kTemperatureLambdaRemd ? "t-lambda-remd" :
               (run_config.remd.ensemble == hpcmd::core::EnsembleKind::kAlchemicalHrex ? "alchemical-hrex" :
               (run_config.remd.ensemble == hpcmd::core::EnsembleKind::kExpandedAlchemy ? "expanded-alchemy" : "t-lambda-alchemy")))))))
           << "\",\n";
    output << "    \"exchange_mode\": \""
           << (run_config.remd.exchange_mode == hpcmd::core::ExchangeMode::kTemperature ? "temperature" :
               (run_config.remd.exchange_mode == hpcmd::core::ExchangeMode::kHamiltonian ? "hamiltonian" : "mixed"))
           << "\",\n";
    output << "    \"lambda_schedule_path\": \"" << json_escape(run_config.remd.lambda_schedule_path) << "\",\n";
    output << "    \"lambda_schedule_preset\": \""
           << json_escape(alchemical_plan.has_value()
                              ? alchemical_plan->lambda_schedule_preset
                              : run_config.remd.lambda_schedule_preset)
           << "\",\n";
    output << "    \"lambda_schedule_hash\": \""
           << json_escape(alchemical_plan.has_value()
                              ? alchemical_plan->lambda_schedule_hash
                              : run_config.remd.lambda_schedule_hash)
           << "\",\n";
    output << "    \"resolved_lambda_states\": [";
    if (alchemical_plan.has_value()) {
        for (std::size_t index = 0; index < alchemical_plan->resolved_lambda_states.size(); ++index) {
            const auto& state = alchemical_plan->resolved_lambda_states[index];
            output << (index == 0U ? "\n" : ",\n")
                   << "      {\"id\": " << state.id
                   << ", \"progress_lambda\": " << std::setprecision(17) << state.progress_lambda
                   << ", \"lambda_elec\": " << std::setprecision(17) << state.lambda_elec
                   << ", \"lambda_nb\": " << std::setprecision(17) << state.lambda_nb << "}";
        }
    }
    output << (alchemical_plan.has_value() && !alchemical_plan->resolved_lambda_states.empty()
                   ? "\n    ],\n"
                   : "],\n");
    output << "    \"replicas\": " << run_config.remd.replicas << ",\n";
    output << "    \"iterations\": " << run_config.remd.iterations << ",\n";
    output << "    \"t_min_k\": " << std::setprecision(17) << run_config.remd.t_min_k << ",\n";
    output << "    \"t_max_k\": " << std::setprecision(17) << run_config.remd.t_max_k << "\n";
    output << "  },\n";
    output << "  \"alchemical\": {\n";
    output << "    \"enabled\": " << (run_config.alchemical.enabled ? "true" : "false") << ",\n";
    output << "    \"fe_spec_path\": \"" << json_escape(run_config.alchemical.fe_spec_path) << "\",\n";
    output << "    \"reference_mode\": \"" << json_escape(run_config.alchemical.reference_mode) << "\",\n";
    output << "    \"tagged_chain\": " << run_config.alchemical.tagged_chain << ",\n";
    output << "    \"standard_state_molar\": " << std::setprecision(17) << run_config.alchemical.standard_state_molar << ",\n";
    output << "    \"phase_axis\": \"" << run_config.alchemical.phase_axis << "\",\n";
    output << "    \"restraint_k_kjmol_nm2\": " << std::setprecision(17) << run_config.alchemical.restraint_k_kjmol_nm2 << ",\n";
    output << "    \"dense_center_nm\": " << std::setprecision(17) << run_config.alchemical.dense_center_nm << ",\n";
    output << "    \"dilute_center_nm\": " << std::setprecision(17) << run_config.alchemical.dilute_center_nm << ",\n";
    output << "    \"active_center_nm\": " << std::setprecision(17) << run_config.alchemical.active_center_nm << ",\n";
    output << "    \"restraint_half_width_nm\": " << std::setprecision(17) << run_config.alchemical.restraint_half_width_nm << ",\n";
    output << "    \"softcore_scheme\": \""
           << softcore_scheme_name(forcefield.alchemical_softcore.scheme) << "\",\n";
    output << "    \"softcore_alpha\": " << std::setprecision(17) << run_config.alchemical.softcore_alpha << ",\n";
    output << "    \"softcore_radial_power\": " << forcefield.alchemical_softcore.radial_power << ",\n";
    output << "    \"softcore_lambda_power\": " << forcefield.alchemical_softcore.lambda_power << "\n";
    output << "  },\n";
    output << "  \"cv\": {\n";
    output << "    \"kind\": \"" << hpcmd::md::runtime_cv_kind_name(run_config.cv.kind) << "\",\n";
    output << "    \"chain\": " << run_config.cv.chain << ",\n";
    output << "    \"chain_user_set\": " << (run_config.cv.chain_user_set ? "true" : "false") << ",\n";
    output << "    \"axis\": \"" << run_config.cv.axis << "\",\n";
    output << "    \"center_nm\": " << std::setprecision(17) << run_config.cv.center_nm << ",\n";
    output << "    \"stride_steps\": " << run_config.cv.stride_steps << "\n";
    output << "  },\n";
    output << "  \"bias\": {\n";
    output << "    \"kind\": \"" << hpcmd::md::bias_kind_name(run_config.bias.kind) << "\",\n";
    output << "    \"k_kjmol_nm2\": " << std::setprecision(17) << run_config.bias.k_kjmol_nm2 << ",\n";
    output << "    \"center_nm\": " << std::setprecision(17) << run_config.bias.center_nm << ",\n";
    output << "    \"half_width_nm\": " << std::setprecision(17) << run_config.bias.half_width_nm << "\n";
    output << "  },\n";
    output << "  \"abf\": {\n";
    output << "    \"min_nm\": " << std::setprecision(17) << run_config.abf.min_nm << ",\n";
    output << "    \"max_nm\": " << std::setprecision(17) << run_config.abf.max_nm << ",\n";
    output << "    \"bin_width_nm\": " << std::setprecision(17) << run_config.abf.bin_width_nm << ",\n";
    output << "    \"min_samples\": " << run_config.abf.min_samples << ",\n";
    output << "    \"force_cap_kjmol_nm\": " << std::setprecision(17)
           << run_config.abf.force_cap_kjmol_nm << ",\n";
    output << "    \"state_stride_steps\": " << run_config.abf.state_stride_steps << ",\n";
    output << "    \"window_id\": " << run_config.abf.window_id << ",\n";
    output << "    \"window_count\": " << run_config.abf.window_count << ",\n";
    output << "    \"window_label\": \"" << json_escape(run_config.abf.window_label) << "\",\n";
    output << "    \"min_set\": " << (run_config.abf.min_set ? "true" : "false") << ",\n";
    output << "    \"max_set\": " << (run_config.abf.max_set ? "true" : "false") << "\n";
    output << "  },\n";
    output << "  \"output\": {\n";
    output << "    \"directory\": \"" << json_escape(run_config.output.directory) << "\",\n";
    output << "    \"trajectory_name\": \"" << json_escape(run_config.output.trajectory_name) << "\",\n";
    output << "    \"trajectory_interval_steps\": " << run_config.output.trajectory_interval_steps << ",\n";
    output << "    \"trajectory_velocities\": " << (run_config.output.trajectory_velocities ? "true" : "false") << ",\n";
    output << "    \"frame_index_name\": \"" << json_escape(run_config.output.frame_index_name) << "\",\n";
    output << "    \"restart_name\": \"" << json_escape(run_config.output.restart_name) << "\",\n";
    output << "    \"statistics_name\": \"" << json_escape(run_config.output.statistics_name) << "\",\n";
    output << "    \"statistics_interval_steps\": " << run_config.output.statistics_interval_steps << ",\n";
    output << "    \"global_statistics_name\": \"" << json_escape(run_config.output.global_statistics_name) << "\",\n";
    output << "    \"pstat_format\": \"" << pstat_format_name(run_config.output.pstat_format) << "\",\n";
    output << "    \"pstat_compression\": \""
           << pstat_compression_name(run_config.output.pstat_compression) << "\",\n";
    output << "    \"log_path\": \""
           << json_escape(std::filesystem::absolute(arguments.default_log_path()).lexically_normal().string())
           << "\",\n";
    output << "    \"status_log_interval_steps\": " << run_config.output.status_log_interval_steps << ",\n";
    output << "    \"terminal_progress\": " << (run_config.output.terminal_progress ? "true" : "false") << ",\n";
    output << "    \"terminal_progress_interval_percent\": "
           << std::setprecision(17) << run_config.output.terminal_progress_interval_percent << "\n";
    output << "  }\n";
    output << "}\n";

    if (!output) {
        throw std::runtime_error("Failed while writing run config snapshot: " + path.string());
    }
    output.flush();
    output.close();
    hpcmd::io::replace_file_atomically(temp_path, path);
}

[[nodiscard]] double safe_divide(double numerator, double denominator) noexcept {
    return denominator > 0.0 ? numerator / denominator : 0.0;
}

[[nodiscard]] double finite_or_zero(double value) noexcept {
    return std::isfinite(value) ? value : 0.0;
}

[[nodiscard]] std::string performance_diagnostics_text(
    const ResourceReport& report,
    const hpcmd::remd::RemdRunResult& run_result) {
    std::vector<std::string> diagnostics;
    const double wall = report.wall_seconds > 0.0 ? report.wall_seconds : run_result.segment_wall_seconds;
    const double force_fraction = safe_divide(report.force_total_seconds, wall);
    const double pairlist_fraction = safe_divide(report.pairlist_seconds, wall);
    const double exchange_fraction = safe_divide(run_result.exchange_wall_seconds, wall);
    const double matrix_fraction = safe_divide(run_result.matrix_wall_seconds, wall);

    if (run_result.wave_idle_fraction > 0.10) {
        diagnostics.push_back(
            "REMD wave idle >10%; check active replica waves, NUMA placement, and per-replica team balance.");
    }
    if (report.max_pair_task_imbalance_ratio > 1.50) {
        diagnostics.push_back(
            "Pair-task imbalance >1.5; LLPS density is likely creating long-tail tiles.");
    }
    if (pairlist_fraction > 0.20) {
        diagnostics.push_back(
            "Pairlist rebuilds exceed 20% wall time; tune rebuild cadence/skin and preserve cached lists.");
    }
    if (exchange_fraction > 0.05) {
        diagnostics.push_back(
            "Exchange overhead exceeds 5%; batch cross-evaluations and avoid force recompute.");
    }
    if (matrix_fraction > 0.10) {
        diagnostics.push_back(
            "Reduced-potential matrix exceeds 10%; lower matrix cadence or emit block batches.");
    }
    if (force_fraction > 0.70 && report.max_pair_task_imbalance_ratio <= 1.50) {
        diagnostics.push_back(
            "Force path dominates with tolerable imbalance; kernel SIMD/locality is the next target.");
    }
    if (diagnostics.empty()) {
        diagnostics.push_back("No single telemetry bucket dominates; compare against microbenchmarks by term.");
    }

    std::ostringstream text;
    for (std::size_t i = 0; i < diagnostics.size(); ++i) {
        if (i > 0U) {
            text << " ";
        }
        text << diagnostics[i];
    }
    return text.str();
}

void write_remd_performance_review(
    const std::filesystem::path& output_dir,
    const hpcmd::core::Model& model,
    const hpcmd::core::RunConfig& run_config,
    const hpcmd::remd::RemdRunResult& run_result,
    const ResourceReport& report) {
    std::filesystem::create_directories(output_dir);
    const double wall = report.wall_seconds > 0.0 ? report.wall_seconds : run_result.segment_wall_seconds;
    const double production_steps = static_cast<double>(run_result.production_steps_completed);
    const double replicas = static_cast<double>(std::max<std::size_t>(1U, run_result.replicas));
    const double slot_ms_per_step = safe_divide(wall * 1000.0, production_steps);
    const double replica_ms_per_step = safe_divide(wall * 1000.0, production_steps * replicas);
    const double slot_steps_per_day = safe_divide(production_steps * 86400.0, wall);
    const double replica_steps_per_day = slot_steps_per_day * replicas;
    const double slot_ns_per_day = safe_divide(run_result.final_time_ps * 1.0e-3 * 86400.0, wall);
    const double replica_ns_per_day = slot_ns_per_day * replicas;
    const double force_fraction = safe_divide(report.force_total_seconds, wall);
    const double nonbonded_fraction = safe_divide(report.nonbonded_force_seconds, wall);
    const double pairlist_fraction = safe_divide(report.pairlist_seconds, wall);
    const double force_reduce_fraction = safe_divide(report.force_reduce_seconds, wall);
    const double integrator_fraction = safe_divide(report.integrator_seconds, wall);
    const double thermostat_fraction = safe_divide(report.thermostat_seconds, wall);
    const double force_prepare_fraction = safe_divide(report.force_prepare_seconds, wall);
    const double force_zero_fraction = safe_divide(report.force_zero_seconds, wall);
    const double barrier_fraction = safe_divide(report.barrier_seconds, wall);
    const double finite_check_fraction = safe_divide(report.finite_check_seconds, wall);
    const double energy_refresh_fraction = safe_divide(report.energy_refresh_seconds, wall);
    const double exchange_fraction = safe_divide(run_result.exchange_wall_seconds, wall);
    const double matrix_fraction = safe_divide(run_result.matrix_wall_seconds, wall);
    const double exchange_ms_per_attempt =
        safe_divide(run_result.exchange_wall_seconds * 1000.0,
                    static_cast<double>(run_result.exchange_attempts));
    const double exchange_energy_us_per_eval =
        safe_divide(run_result.exchange_energy_only_seconds * 1.0e6,
                    static_cast<double>(run_result.exchange_energy_evaluations));
    const double matrix_energy_us_per_eval =
        safe_divide(run_result.matrix_energy_only_seconds * 1.0e6,
                    static_cast<double>(run_result.matrix_energy_evaluations));
    const bool fused_eligible = hpcmd::md::can_use_fused_hps_debye(model);
    const std::string fused_reason = hpcmd::md::fused_hps_debye_eligibility_reason(model);
    const std::string nonbonded_kernel =
        model.alchemical.enabled
            ? "alchemical"
            : (fused_eligible ? "fused_hps_debye" : "generic_cg");
    const hpcmd::core::DebyeExpMode resolved_debye_exp_mode =
        run_config.md.debye_exp_mode == hpcmd::core::DebyeExpMode::kAuto
            ? hpcmd::core::DebyeExpMode::kLut
            : run_config.md.debye_exp_mode;
    const std::string diagnostics = performance_diagnostics_text(report, run_result);

    const std::filesystem::path json_path = output_dir / "remd_performance_review.json";
    const std::filesystem::path json_temp = hpcmd::io::make_atomic_temp_path(json_path);
    {
        std::ofstream output(json_temp, std::ios::out | std::ios::trunc);
        if (!output.is_open()) {
            throw std::runtime_error("Unable to open REMD performance review: " + json_temp.string());
        }
        output << "{\n";
        output << "  \"format\": \"PROMETHEUS_REMD_PERFORMANCE_REVIEW\",\n";
        output << "  \"version\": 1,\n";
        output << "  \"system\": {\n";
        output << "    \"particles\": " << model.particle_count() << ",\n";
        output << "    \"chains\": " << model.chain_count << ",\n";
        output << "    \"replicas\": " << run_result.replicas << ",\n";
        output << "    \"threads\": " << run_config.runtime.worker_threads << ",\n";
        output << "    \"threads_per_replica\": " << run_config.runtime.threads_per_replica << "\n";
        output << "  },\n";
        output << "  \"runtime\": {\n";
        output << "    \"wall_seconds\": " << std::setprecision(17) << wall << ",\n";
        output << "    \"cpu_seconds\": " << std::setprecision(17) << report.cpu_seconds << ",\n";
        output << "    \"average_cpu_cores\": " << std::setprecision(17)
               << report.average_cpu_cores << ",\n";
        output << "    \"simd_requested\": \"" << json_escape(report.simd_requested) << "\",\n";
        output << "    \"simd_resolved\": \"" << json_escape(report.simd_resolved) << "\",\n";
        output << "    \"nonbonded_kernel\": \"" << json_escape(nonbonded_kernel) << "\",\n";
        output << "    \"debye_exp_mode\": \""
               << json_escape(hpcmd::md::debye_exp_mode_name(run_config.md.debye_exp_mode))
               << "\",\n";
        output << "    \"debye_exp_resolved\": \""
               << json_escape(hpcmd::md::debye_exp_mode_name(
                      resolved_debye_exp_mode))
               << "\",\n";
        output << "    \"debye_table_mode\": \""
               << json_escape(
                      report.debye_table_mode.empty()
                          ? hpcmd::md::debye_exp_mode_name(resolved_debye_exp_mode)
                          : report.debye_table_mode)
               << "\",\n";
        output << "    \"debye_table_bins\": "
               << (report.debye_table_bins > 0U
                       ? report.debye_table_bins
                       : (resolved_debye_exp_mode == hpcmd::core::DebyeExpMode::kLut
                              ? hpcmd::md::DebyeR2ForceTable::bins()
                              : 0U))
               << ",\n";
        output << "    \"force_accumulation_requested\": \""
               << json_escape(force_accumulation_name(
                      static_cast<std::uint8_t>(run_config.md.force_accumulation))) << "\",\n";
        output << "    \"reduction_policy_requested\": \""
               << json_escape(reduction_policy_name(
                      static_cast<std::uint8_t>(run_config.md.reduction_policy))) << "\",\n";
        output << "    \"force_buffer_touch_threshold\": " << std::setprecision(17)
               << run_config.md.force_buffer_touch_threshold << ",\n";
        output << "    \"pairlist_mode_requested\": \""
               << (run_config.md.pairlist_mode == hpcmd::core::PairlistMode::kLegacy ? "legacy" : "auto")
               << "\",\n";
        output << "    \"pairlist_skin_nm\": " << std::setprecision(17)
               << run_config.md.pairlist_skin_nm << ",\n";
        output << "    \"fused_hps_debye_eligible\": "
               << (fused_eligible ? "true" : "false") << ",\n";
        output << "    \"fused_hps_debye_reason\": \"" << json_escape(fused_reason) << "\"\n";
        output << "  },\n";
        output << "  \"throughput\": {\n";
        output << "    \"slot_ms_per_step\": " << std::setprecision(17)
               << finite_or_zero(slot_ms_per_step) << ",\n";
        output << "    \"replica_ms_per_step\": " << std::setprecision(17)
               << finite_or_zero(replica_ms_per_step) << ",\n";
        output << "    \"slot_steps_per_day\": " << std::setprecision(17)
               << finite_or_zero(slot_steps_per_day) << ",\n";
        output << "    \"replica_steps_per_day\": " << std::setprecision(17)
               << finite_or_zero(replica_steps_per_day) << ",\n";
        output << "    \"slot_ns_per_day\": " << std::setprecision(17)
               << finite_or_zero(slot_ns_per_day) << ",\n";
        output << "    \"replica_ns_per_day\": " << std::setprecision(17)
               << finite_or_zero(replica_ns_per_day) << "\n";
        output << "  },\n";
        output << "  \"breakdown\": {\n";
        output << "    \"force_seconds\": " << std::setprecision(17)
               << report.force_total_seconds << ",\n";
        output << "    \"force_core_seconds\": " << std::setprecision(17)
               << report.force_core_seconds << ",\n";
        output << "    \"nonbonded_seconds\": " << std::setprecision(17)
               << report.nonbonded_force_seconds << ",\n";
        output << "    \"pairlist_seconds\": " << std::setprecision(17)
               << report.pairlist_seconds << ",\n";
        output << "    \"pairlist_window_seconds\": " << std::setprecision(17)
               << report.pairlist_window_seconds << ",\n";
        output << "    \"pairlist_max_seconds\": " << std::setprecision(17)
               << report.pairlist_max_seconds << ",\n";
        output << "    \"pairlist_rebuilds\": " << report.pairlist_rebuilds << ",\n";
        output << "    \"pairlist_check_seconds\": " << std::setprecision(17)
               << report.pairlist_check_seconds << ",\n";
        output << "    \"pairlist_rebuild_seconds\": " << std::setprecision(17)
               << report.pairlist_rebuild_seconds << ",\n";
        output << "    \"pairlist_cell_seconds\": " << std::setprecision(17)
               << report.pairlist_cell_seconds << ",\n";
        output << "    \"pairlist_scan_seconds\": " << std::setprecision(17)
               << report.pairlist_scan_seconds << ",\n";
        output << "    \"pairlist_finalize_seconds\": " << std::setprecision(17)
               << report.pairlist_finalize_seconds << ",\n";
        output << "    \"pairlist_sort_seconds\": " << std::setprecision(17)
               << report.pairlist_sort_seconds << ",\n";
        output << "    \"pairlist_max_displacement_nm\": " << std::setprecision(17)
               << report.pairlist_max_displacement_nm << ",\n";
        output << "    \"pairlist_skin_nm\": " << std::setprecision(17)
               << report.pairlist_skin_nm << ",\n";
        output << "    \"force_reduce_seconds\": " << std::setprecision(17)
               << report.force_reduce_seconds << ",\n";
        output << "    \"integrator_seconds\": " << std::setprecision(17)
               << report.integrator_seconds << ",\n";
        output << "    \"thermostat_seconds\": " << std::setprecision(17)
               << report.thermostat_seconds << ",\n";
        output << "    \"force_prepare_seconds\": " << std::setprecision(17)
               << report.force_prepare_seconds << ",\n";
        output << "    \"bond_prepare_seconds\": " << std::setprecision(17)
               << report.bond_prepare_seconds << ",\n";
        output << "    \"pairlist_prepare_seconds\": " << std::setprecision(17)
               << report.pairlist_prepare_seconds << ",\n";
        output << "    \"local_force_clear_seconds\": " << std::setprecision(17)
               << report.local_force_clear_seconds << ",\n";
        output << "    \"prepare_wait_seconds\": " << std::setprecision(17)
               << report.prepare_wait_seconds << ",\n";
        output << "    \"kernel_context_seconds\": " << std::setprecision(17)
               << report.kernel_context_seconds << ",\n";
        output << "    \"force_zero_seconds\": " << std::setprecision(17)
               << report.force_zero_seconds << ",\n";
        output << "    \"hps_kernel_seconds\": " << std::setprecision(17)
               << report.hps_kernel_seconds << ",\n";
        output << "    \"debye_kernel_seconds\": " << std::setprecision(17)
               << report.debye_kernel_seconds << ",\n";
        output << "    \"debye_lanes\": " << report.debye_lanes << ",\n";
        output << "    \"charged_debye_lanes\": " << report.charged_debye_lanes << ",\n";
        output << "    \"charged_lane_fraction\": " << std::setprecision(17)
               << report.charged_lane_fraction << ",\n";
        output << "    \"barrier_seconds\": " << std::setprecision(17)
               << report.barrier_seconds << ",\n";
        output << "    \"finite_check_seconds\": " << std::setprecision(17)
               << report.finite_check_seconds << ",\n";
        output << "    \"energy_refresh_seconds\": " << std::setprecision(17)
               << report.energy_refresh_seconds << ",\n";
        output << "    \"avg_touch_fraction\": " << std::setprecision(17)
               << report.avg_touch_fraction << ",\n";
        output << "    \"max_touch_fraction\": " << std::setprecision(17)
               << report.max_touch_fraction << ",\n";
        output << "    \"max_touched_particles\": " << report.max_touched_particles << ",\n";
        output << "    \"direct_tiles\": " << report.direct_tiles << ",\n";
        output << "    \"local_tiles\": " << report.local_tiles << ",\n";
        output << "    \"colored_waves\": " << report.colored_waves << ",\n";
        output << "    \"reduction_bytes\": " << report.reduction_bytes << ",\n";
        output << "    \"zero_bytes\": " << report.zero_bytes << ",\n";
        output << "    \"remote_numa_estimate\": " << std::setprecision(17)
               << report.remote_numa_estimate << ",\n";
        output << "    \"tile_wait_seconds\": " << std::setprecision(17)
               << report.tile_wait_seconds << ",\n";
        output << "    \"exchange_wall_seconds\": " << std::setprecision(17)
               << run_result.exchange_wall_seconds << ",\n";
        output << "    \"matrix_wall_seconds\": " << std::setprecision(17)
               << run_result.matrix_wall_seconds << ",\n";
        output << "    \"force_fraction\": " << std::setprecision(17)
               << finite_or_zero(force_fraction) << ",\n";
        output << "    \"nonbonded_fraction\": " << std::setprecision(17)
               << finite_or_zero(nonbonded_fraction) << ",\n";
        output << "    \"pairlist_fraction\": " << std::setprecision(17)
               << finite_or_zero(pairlist_fraction) << ",\n";
        output << "    \"force_reduce_fraction\": " << std::setprecision(17)
               << finite_or_zero(force_reduce_fraction) << ",\n";
        output << "    \"integrator_fraction\": " << std::setprecision(17)
               << finite_or_zero(integrator_fraction) << ",\n";
        output << "    \"thermostat_fraction\": " << std::setprecision(17)
               << finite_or_zero(thermostat_fraction) << ",\n";
        output << "    \"force_prepare_fraction\": " << std::setprecision(17)
               << finite_or_zero(force_prepare_fraction) << ",\n";
        output << "    \"force_zero_fraction\": " << std::setprecision(17)
               << finite_or_zero(force_zero_fraction) << ",\n";
        output << "    \"barrier_fraction\": " << std::setprecision(17)
               << finite_or_zero(barrier_fraction) << ",\n";
        output << "    \"finite_check_fraction\": " << std::setprecision(17)
               << finite_or_zero(finite_check_fraction) << ",\n";
        output << "    \"energy_refresh_fraction\": " << std::setprecision(17)
               << finite_or_zero(energy_refresh_fraction) << ",\n";
        output << "    \"exchange_fraction\": " << std::setprecision(17)
               << finite_or_zero(exchange_fraction) << ",\n";
        output << "    \"matrix_fraction\": " << std::setprecision(17)
               << finite_or_zero(matrix_fraction) << "\n";
        output << "  },\n";
        output << "  \"exchange\": {\n";
        output << "    \"attempts\": " << run_result.exchange_attempts << ",\n";
        output << "    \"accepted\": " << run_result.accepted_exchanges << ",\n";
        output << "    \"acceptance\": " << std::setprecision(17)
               << safe_divide(static_cast<double>(run_result.accepted_exchanges),
                              static_cast<double>(run_result.exchange_attempts)) << ",\n";
        output << "    \"wall_ms_per_attempt\": " << std::setprecision(17)
               << finite_or_zero(exchange_ms_per_attempt) << ",\n";
        output << "    \"energy_only_seconds\": " << std::setprecision(17)
               << run_result.exchange_energy_only_seconds << ",\n";
        output << "    \"energy_evaluations\": " << run_result.exchange_energy_evaluations << ",\n";
        output << "    \"energy_only_us_per_eval\": " << std::setprecision(17)
               << finite_or_zero(exchange_energy_us_per_eval) << "\n";
        output << "  },\n";
        output << "  \"reduced_potential_matrix\": {\n";
        output << "    \"blocks_written\": " << run_result.matrix_blocks_written << ",\n";
        output << "    \"wall_seconds\": " << std::setprecision(17)
               << run_result.matrix_wall_seconds << ",\n";
        output << "    \"energy_only_seconds\": " << std::setprecision(17)
               << run_result.matrix_energy_only_seconds << ",\n";
        output << "    \"energy_evaluations\": " << run_result.matrix_energy_evaluations << ",\n";
        output << "    \"energy_only_us_per_eval\": " << std::setprecision(17)
               << finite_or_zero(matrix_energy_us_per_eval) << "\n";
        output << "  },\n";
        output << "  \"diagnostics\": {\n";
        output << "    \"wave_idle_fraction\": " << std::setprecision(17)
               << run_result.wave_idle_fraction << ",\n";
        output << "    \"max_pair_task_imbalance_ratio\": " << std::setprecision(17)
               << report.max_pair_task_imbalance_ratio << ",\n";
        output << "    \"max_dense_pair_fraction\": " << std::setprecision(17)
               << report.max_dense_pair_fraction << ",\n";
        output << "    \"note\": \"" << json_escape(diagnostics) << "\"\n";
        output << "  }\n";
        output << "}\n";
        if (!output) {
            throw std::runtime_error("Failed while writing REMD performance review.");
        }
    }
    hpcmd::io::replace_file_atomically(json_temp, json_path, hpcmd::io::AtomicReplaceDurability::kFast);

    const std::filesystem::path md_path = output_dir / "remd_performance_review.md";
    const std::filesystem::path md_temp = hpcmd::io::make_atomic_temp_path(md_path);
    {
        std::ofstream output(md_temp, std::ios::out | std::ios::trunc);
        if (!output.is_open()) {
            throw std::runtime_error("Unable to open REMD performance report: " + md_temp.string());
        }
        output << "# PROMETHEUS REMD Performance Review\n\n";
        output << "- Slot throughput: " << std::setprecision(6) << finite_or_zero(slot_ms_per_step)
               << " ms/step, " << finite_or_zero(slot_ns_per_day) << " ns/day/slot\n";
        output << "- Aggregate throughput: " << finite_or_zero(replica_steps_per_day)
               << " replica-steps/day, " << finite_or_zero(replica_ns_per_day)
               << " replica-ns/day\n";
        output << "- Force/pairlist fractions: " << std::setprecision(4)
               << finite_or_zero(force_fraction) << " / " << finite_or_zero(pairlist_fraction)
               << "\n";
        const double pairlist_avg_ms =
            report.force_samples > 0
                ? (report.pairlist_window_seconds / static_cast<double>(report.force_samples)) * 1000.0
                : 0.0;
        output << "- Pairlist: rebuilds=" << report.pairlist_rebuilds
               << ", avg=" << std::setprecision(6) << pairlist_avg_ms
               << " ms, max=" << report.pairlist_max_seconds * 1000.0
               << " ms, skin=" << report.pairlist_skin_nm << " nm\n";
        output << "- Nonbonded/reduction fractions: " << finite_or_zero(nonbonded_fraction)
               << " / " << finite_or_zero(force_reduce_fraction) << "\n";
        output << "- Integrator/thermostat/barrier fractions: "
               << finite_or_zero(integrator_fraction) << " / "
               << finite_or_zero(thermostat_fraction) << " / "
               << finite_or_zero(barrier_fraction) << "\n";
        output << "- Prepare/zero/finite/energy-refresh fractions: "
               << finite_or_zero(force_prepare_fraction) << " / "
               << finite_or_zero(force_zero_fraction) << " / "
               << finite_or_zero(finite_check_fraction) << " / "
               << finite_or_zero(energy_refresh_fraction) << "\n";
        output << "- Memory/reduction: touch_fraction_avg=" << report.avg_touch_fraction
               << ", max=" << report.max_touch_fraction
               << ", touched_particles_max=" << report.max_touched_particles
               << ", reduction_bytes=" << report.reduction_bytes
               << ", zero_bytes=" << report.zero_bytes << "\n";
        output << "- Nonbonded kernel: " << nonbonded_kernel << " (" << fused_reason << ")\n";
        output << "- Debye exp mode: "
               << hpcmd::md::debye_exp_mode_name(run_config.md.debye_exp_mode)
               << " (resolved "
               << hpcmd::md::debye_exp_mode_name(
                      run_config.md.debye_exp_mode == hpcmd::core::DebyeExpMode::kAuto
                          ? hpcmd::core::DebyeExpMode::kLut
                          : run_config.md.debye_exp_mode)
               << ")\n";
        output << "- Exchange/matrix fractions: " << finite_or_zero(exchange_fraction) << " / "
               << finite_or_zero(matrix_fraction) << "\n";
        output << "- Imbalance: avg=" << report.avg_pair_task_imbalance_ratio
               << ", max=" << report.max_pair_task_imbalance_ratio
               << ", dense_pair_fraction=" << report.max_dense_pair_fraction << "\n\n";
        output << "## Diagnostics\n\n" << diagnostics << "\n";
        if (!output) {
            throw std::runtime_error("Failed while writing REMD performance report.");
        }
    }
    hpcmd::io::replace_file_atomically(md_temp, md_path, hpcmd::io::AtomicReplaceDurability::kFast);
}

void write_remd_performance_probe(
    const std::filesystem::path& output_dir,
    const hpcmd::core::Model& model,
    const hpcmd::core::RunConfig& run_config,
    std::size_t target_total_steps) {
    std::filesystem::create_directories(output_dir);
    const bool fused_eligible = hpcmd::md::can_use_fused_hps_debye(model);
    const std::string fused_reason = hpcmd::md::fused_hps_debye_eligibility_reason(model);
    const std::string nonbonded_kernel =
        model.alchemical.enabled
            ? "alchemical"
            : (fused_eligible ? "fused_hps_debye" : "generic_cg");
    const hpcmd::core::DebyeExpMode resolved_debye_exp_mode =
        run_config.md.debye_exp_mode == hpcmd::core::DebyeExpMode::kAuto
            ? hpcmd::core::DebyeExpMode::kLut
            : run_config.md.debye_exp_mode;

    const std::filesystem::path json_path = output_dir / "remd_performance_review.json";
    const std::filesystem::path json_temp = hpcmd::io::make_atomic_temp_path(json_path);
    {
        std::ofstream output(json_temp, std::ios::out | std::ios::trunc);
        if (!output.is_open()) {
            throw std::runtime_error("Unable to open REMD performance probe: " + json_temp.string());
        }
        output << "{\n";
        output << "  \"format\": \"PROMETHEUS_REMD_PERFORMANCE_REVIEW\",\n";
        output << "  \"version\": 1,\n";
        output << "  \"status\": \"running\",\n";
        output << "  \"note\": \"Provisional file written at REMD startup; final metrics overwrite it after clean completion.\",\n";
        output << "  \"system\": {\n";
        output << "    \"particles\": " << model.particle_count() << ",\n";
        output << "    \"chains\": " << model.chain_count << ",\n";
        output << "    \"replicas\": " << run_config.remd.replicas << ",\n";
        output << "    \"threads\": " << run_config.runtime.worker_threads << ",\n";
        output << "    \"threads_per_replica\": " << run_config.runtime.threads_per_replica << ",\n";
        output << "    \"target_total_steps\": " << target_total_steps << "\n";
        output << "  },\n";
        output << "  \"runtime\": {\n";
        output << "    \"simd_requested\": \""
               << json_escape(std::string(hpcmd::core::simd_backend_name(run_config.runtime.simd_backend)))
               << "\",\n";
        output << "    \"simd_resolved\": \""
               << json_escape(std::string(hpcmd::core::simd_backend_name(run_config.runtime.resolved_simd_backend)))
               << "\",\n";
        output << "    \"nonbonded_kernel\": \"" << json_escape(nonbonded_kernel) << "\",\n";
        output << "    \"debye_exp_mode\": \""
               << json_escape(hpcmd::md::debye_exp_mode_name(run_config.md.debye_exp_mode))
               << "\",\n";
        output << "    \"debye_exp_resolved\": \""
               << json_escape(hpcmd::md::debye_exp_mode_name(
                      resolved_debye_exp_mode))
               << "\",\n";
        output << "    \"debye_table_mode\": \""
               << json_escape(hpcmd::md::debye_exp_mode_name(resolved_debye_exp_mode))
               << "\",\n";
        output << "    \"debye_table_bins\": "
               << (resolved_debye_exp_mode == hpcmd::core::DebyeExpMode::kLut
                       ? hpcmd::md::DebyeR2ForceTable::bins()
                       : 0U)
               << ",\n";
        output << "    \"pairlist_mode_requested\": \""
               << (run_config.md.pairlist_mode == hpcmd::core::PairlistMode::kLegacy ? "legacy" : "auto")
               << "\",\n";
        output << "    \"pairlist_skin_nm\": " << std::setprecision(17)
               << run_config.md.pairlist_skin_nm << ",\n";
        output << "    \"fused_hps_debye_eligible\": "
               << (fused_eligible ? "true" : "false") << ",\n";
        output << "    \"fused_hps_debye_reason\": \"" << json_escape(fused_reason) << "\"\n";
        output << "  }\n";
        output << "}\n";
        if (!output) {
            throw std::runtime_error("Failed while writing REMD performance probe.");
        }
    }
    hpcmd::io::replace_file_atomically(json_temp, json_path, hpcmd::io::AtomicReplaceDurability::kFast);
}

[[nodiscard]] hpcmd::io::RestartMetadata make_restart_metadata(
    std::size_t warmup_steps_completed,
    std::size_t production_steps_completed,
    std::size_t iterations_completed,
    std::size_t target_warmup_steps,
    std::size_t steps_per_iteration,
    double time_ps,
    double temperature_k,
    double target_temperature_k,
    std::uint64_t rng_state,
    std::uint64_t rng_stream) {
    hpcmd::io::RestartMetadata metadata;
    metadata.warmup_steps_completed = warmup_steps_completed;
    metadata.production_steps_completed = production_steps_completed;
    metadata.iterations_completed = iterations_completed;
    metadata.target_warmup_steps = target_warmup_steps;
    metadata.steps_per_iteration = steps_per_iteration;
    metadata.time_ps = time_ps;
    metadata.temperature_k = temperature_k;
    metadata.target_temperature_k = target_temperature_k;
    metadata.rng_state = rng_state;
    metadata.rng_stream = rng_stream;
    return metadata;
}

[[nodiscard]] hpcmd::analysis::AnalysisOptions make_analysis_options(const Arguments& arguments) {
    hpcmd::analysis::AnalysisOptions options;
    options.suite = arguments.analysis.suite;
    options.observables = arguments.analysis.observables;
    options.distance_probes = arguments.analysis.distance_probes;
    options.density_bins = arguments.analysis.density_bins;
    options.diffusion_max_lag_frames = arguments.analysis.diffusion_max_lag_frames;
    options.cv_blocks = arguments.analysis.cv_blocks;
    options.cv_energy_source =
        arguments.analysis.cv_energy_source == "potential"
            ? hpcmd::analysis::CvEnergySource::kPotential
            : hpcmd::analysis::CvEnergySource::kTotal;
    options.mbar.target_points = arguments.analysis.mbar_target_points;
    options.mbar.bootstraps = arguments.analysis.mbar_bootstraps;
    options.mbar.stride = arguments.analysis.mbar_stride;
    options.mbar.max_iterations = arguments.analysis.mbar_max_iterations;
    options.mbar.tolerance = arguments.analysis.mbar_tolerance;
    options.mbar.acceleration_depth = arguments.analysis.mbar_acceleration_depth;
    options.mbar.start_time_ps = arguments.analysis.mbar_start_ps;
    options.mbar.end_time_ps = arguments.analysis.mbar_end_ps;
    options.pbc_mode = arguments.analysis.pbc_mode;
    options.begin_time_ps = arguments.analysis.begin_ps;
    options.end_time_ps = arguments.analysis.end_ps;
    options.dt_ps = arguments.analysis.dt_ps;
    options.worker_threads = arguments.runtime.worker_threads;
    options.thermo_only = arguments.analysis.thermo_only;
    options.statistics_path = arguments.interop.analyze_statistics_path;
    options.abf_window_manifest_path = arguments.analysis.abf_window_manifest_path;
    options.dilute_manifest_path = arguments.interop.dilute_manifest_path;
    options.fe_spec_path = arguments.interop.fe_spec_path;
    options.phase_mode = arguments.analysis.phase_mode;
    return options;
}

[[nodiscard]] hpcmd::remd::RemdRunResult build_checkpoint_manifest_result(
    const hpcmd::core::RunConfig& run_config,
    const hpcmd::remd::RemdCheckpointView& checkpoint) {
    hpcmd::remd::RemdRunResult result;
    result.replicas = run_config.remd.replicas;
    result.warmup_steps_completed = checkpoint.warmup_steps_completed;
    result.production_steps_completed = checkpoint.production_steps_completed;
    result.iterations_completed = checkpoint.iterations_completed;
    result.final_time_ps = checkpoint.time_ps;
    result.exchange_rng_state = checkpoint.exchange_rng_state;
    result.exchange_rng_stream = checkpoint.exchange_rng_stream;
    result.ladder = hpcmd::remd::make_replica_exchange_plan(run_config.remd).ladder;
    result.walker_assignment.restore(
        checkpoint.slot_to_walker,
        checkpoint.walker_to_slot);
    result.replica_results.reserve(checkpoint.replicas.size());
    for (const auto& replica : checkpoint.replicas) {
        hpcmd::remd::RemdReplicaResult replica_result;
        replica_result.replica_index = replica.replica_index;
        replica_result.temperature_index = replica.temperature_index;
        replica_result.walker_id = replica.walker_id;
        replica_result.target_temperature_k = replica.target_temperature_k;
        replica_result.final_rng_state = replica.rng_state;
        replica_result.final_rng_stream = replica.rng_stream;
        replica_result.final.potential_energy_kjmol = replica.potential_energy_kjmol;
        replica_result.final.temperature_k = replica.temperature_k;
        result.replica_results.push_back(std::move(replica_result));
    }
    return result;
}

ResourceReportContext make_resource_context(
    const Arguments& arguments,
    const hpcmd::core::RunConfig& run_config,
    const hpcmd::exec::ReplicaExecutionPlan& execution_plan,
    const hpcmd::exec::PlacementSummary& placement) {
    ResourceReportContext resource_context;
    resource_context.command = arguments.command_name();
    resource_context.model_source = arguments.interop.model_dir;
    resource_context.output_directory = arguments.output.directory;
    resource_context.replicas = run_config.remd.replicas;
    resource_context.iterations = run_config.remd.iterations;
    resource_context.warmup_steps = run_config.md.warmup_steps;
    resource_context.minimize_steps = run_config.md.minimize_steps;
    resource_context.worker_threads = run_config.runtime.worker_threads;
    resource_context.threads_per_replica = run_config.runtime.threads_per_replica;
    resource_context.team_threads = execution_plan.team_threads;
    resource_context.active_replicas = execution_plan.active_replicas;
    resource_context.waves = execution_plan.waves;
    resource_context.logical_cores = placement.logical_cores;
    resource_context.physical_cores = placement.physical_cores;
    resource_context.packages = placement.packages;
    resource_context.numa_domains = placement.numa_domains;
    resource_context.numa_supported = placement.numa_supported;
    resource_context.affinity_supported = placement.affinity_supported;
    resource_context.topology_detected = placement.topology_detected;
    resource_context.simd_requested =
        std::string(hpcmd::core::simd_backend_name(run_config.runtime.simd_backend));
    resource_context.simd_resolved =
        std::string(hpcmd::core::simd_backend_name(run_config.runtime.resolved_simd_backend));
    return resource_context;
}

struct ReplicaProgressRecord {
    bool seen = false;
    std::size_t replica_index = 0;
    std::size_t temperature_index = 0;
    std::size_t walker_id = 0;
    double target_temperature_k = 0.0;
    hpcmd::md::ThermoSample sample{};
};

struct ProgressSnapshot {
    std::string label;
    std::size_t initial_step = 0;
    std::size_t completed_step = 0;
    std::size_t total_step = 0;
    double percent = 0.0;
    double elapsed_seconds = 0.0;
    double eta_seconds = -1.0;
    std::vector<ReplicaProgressRecord> replicas{};
};

[[nodiscard]] std::string format_duration(double seconds) {
    if (!std::isfinite(seconds) || seconds < 0.0) {
        return "--:--";
    }

    const auto whole_seconds = static_cast<std::uint64_t>(seconds + 0.5);
    const std::uint64_t hours = whole_seconds / 3600U;
    const std::uint64_t minutes = (whole_seconds % 3600U) / 60U;
    const std::uint64_t secs = whole_seconds % 60U;

    std::ostringstream stream;
    if (hours > 0U) {
        stream << hours << ':'
               << std::setw(2) << std::setfill('0') << minutes << ':'
               << std::setw(2) << std::setfill('0') << secs;
    } else {
        stream << std::setw(2) << std::setfill('0') << minutes << ':'
               << std::setw(2) << std::setfill('0') << secs;
    }
    return stream.str();
}

[[nodiscard]] std::string format_bytes_human(std::uint64_t bytes) {
    static constexpr const char* kUnits[] = {"B", "KiB", "MiB", "GiB", "TiB"};
    double value = static_cast<double>(bytes);
    std::size_t unit_index = 0;
    while (value >= 1024.0 && unit_index + 1 < (sizeof(kUnits) / sizeof(kUnits[0]))) {
        value /= 1024.0;
        ++unit_index;
    }
    std::ostringstream stream;
    stream << std::fixed << std::setprecision(unit_index == 0 ? 0 : 2) << value << ' ' << kUnits[unit_index];
    return stream.str();
}

void log_memory_preflight(
    const hpcmd::app::MemoryPreflight& preflight,
    PrometheusLogger& logger) {
    logger.section("Memory Preflight");
    logger.key_value("Estimated peak bytes", preflight.estimate.estimated_peak_bytes);
    logger.key_value_string("Estimated peak", format_bytes_human(preflight.estimate.estimated_peak_bytes));
    logger.key_value_string("Shared model", format_bytes_human(preflight.estimate.shared_bytes));
    logger.key_value_string("Auxiliary", format_bytes_human(preflight.estimate.auxiliary_bytes));
    logger.key_value_string("Per replica", format_bytes_human(preflight.estimate.per_replica_bytes));
    logger.key_value_string("Thread overhead", format_bytes_human(preflight.estimate.thread_overhead_bytes));
    if (preflight.system.known) {
        logger.key_value_string("Physical RAM total", format_bytes_human(preflight.system.total_physical_bytes));
        logger.key_value_string(
            "Physical RAM available",
            format_bytes_human(preflight.system.available_physical_bytes));
        logger.key_value_string("Reserved headroom", format_bytes_human(preflight.reserve_bytes));
        logger.key_value_string("Available budget", format_bytes_human(preflight.available_budget_bytes));
    } else {
        logger.key_value_string("Physical RAM", "unknown");
    }
    logger.key_value_string("Memory guard", preflight.can_run ? "pass" : "block");
}

void require_memory_preflight(
    const hpcmd::core::Model& model,
    const hpcmd::core::RunConfig& run_config,
    std::size_t replicas,
    PrometheusLogger& logger) {
    const auto preflight = hpcmd::app::evaluate_md_memory_preflight(model, run_config, replicas);
    log_memory_preflight(preflight, logger);
    if (preflight.can_run || !preflight.system.known) {
        return;
    }

    throw std::runtime_error(
        "Estimated peak memory " + format_bytes_human(preflight.estimate.estimated_peak_bytes) +
        " exceeds safe available RAM budget " + format_bytes_human(preflight.available_budget_bytes) +
        " (available " + format_bytes_human(preflight.system.available_physical_bytes) +
        ", reserved headroom " + format_bytes_human(preflight.reserve_bytes) +
        "). Reduce replicas, threads-per-replica, or model size before running.");
}

[[nodiscard]] std::string thermo_phase_label(hpcmd::md::ThermoPhase phase) {
    switch (phase) {
        case hpcmd::md::ThermoPhase::kWarmup:
            return "warmup";
        case hpcmd::md::ThermoPhase::kProduction:
            return "production";
        case hpcmd::md::ThermoPhase::kInitial:
        default:
            return "initial";
    }
}

class TerminalProgressReporter {
public:
    TerminalProgressReporter(
        std::string label,
        std::size_t total_step,
        std::size_t initial_step,
        std::size_t replica_count,
        bool enabled,
        double progress_interval_percent)
        : label_(std::move(label)),
          total_step_(std::max<std::size_t>(1, total_step)),
          initial_step_(std::min(initial_step, total_step_)),
          started_at_(clock::now()),
          replicas_(std::max<std::size_t>(1, replica_count)),
          enabled_(enabled),
          progress_interval_percent_(std::max(0.000001, progress_interval_percent)) {
        completed_step_ = initial_step_;
        last_render_bucket_ = progress_bucket(initial_step_);
    }

    void observe_single(const hpcmd::md::ThermoSample& sample) {
        observe_replica(0, 0, 0, 0.0, sample, true);
    }

    void observe_remd(const hpcmd::remd::ReplicaThermoSample& sample) {
        observe_replica(
            sample.replica_index,
            sample.temperature_index,
            sample.walker_id,
            sample.target_temperature_k,
            sample.sample,
            sample.replica_index == 0);
    }

    void finish_success() {
        if (!active_) {
            return;
        }
        render(completed_step_, true);
        active_ = false;
    }

    [[nodiscard]] ProgressSnapshot snapshot() const {
        ProgressSnapshot snapshot;
        snapshot.label = label_;
        snapshot.initial_step = initial_step_;
        snapshot.completed_step = completed_step_;
        snapshot.total_step = total_step_;
        snapshot.percent =
            total_step_ == 0 ? 0.0 : 100.0 * static_cast<double>(completed_step_) / static_cast<double>(total_step_);
        snapshot.elapsed_seconds = elapsed_seconds();
        snapshot.eta_seconds = eta_seconds(completed_step_);
        snapshot.replicas = replicas_;
        return snapshot;
    }

private:
    using clock = std::chrono::steady_clock;

    void observe_replica(
        std::size_t replica_index,
        std::size_t temperature_index,
        std::size_t walker_id,
        double target_temperature_k,
        const hpcmd::md::ThermoSample& sample,
        bool render_progress) {
        if (replica_index >= replicas_.size()) {
            replicas_.resize(replica_index + 1);
        }
        ReplicaProgressRecord& record = replicas_[replica_index];
        record.seen = true;
        record.replica_index = replica_index;
        record.temperature_index = temperature_index;
        record.walker_id = walker_id;
        record.target_temperature_k = target_temperature_k;
        record.sample = sample;

        completed_step_ = std::max(completed_step_, std::min(sample.step, total_step_));
        if (replica_index == 0) {
            replica0_energy_kjmol_ = sample.potential_energy_kjmol;
        }
        if (render_progress) {
            render(completed_step_, completed_step_ >= total_step_);
        }
    }

    [[nodiscard]] double elapsed_seconds() const {
        const auto elapsed = clock::now() - started_at_;
        return std::chrono::duration<double>(elapsed).count();
    }

    [[nodiscard]] double eta_seconds(std::size_t completed_step) const {
        if (completed_step <= initial_step_ || completed_step >= total_step_) {
            return completed_step >= total_step_ ? 0.0 : -1.0;
        }
        const double elapsed = elapsed_seconds();
        if (elapsed <= 0.0) {
            return -1.0;
        }
        const double done_since_start = static_cast<double>(completed_step - initial_step_);
        const double remaining = static_cast<double>(total_step_ - completed_step);
        return remaining / (done_since_start / elapsed);
    }

    [[nodiscard]] std::size_t progress_bucket(std::size_t completed_step) const noexcept {
        const double clamped = static_cast<double>(std::min(completed_step, total_step_));
        const double percent = 100.0 * clamped / static_cast<double>(total_step_);
        return static_cast<std::size_t>(std::floor((percent + 1.0e-12) / progress_interval_percent_));
    }

    [[nodiscard]] bool should_render_terminal(std::size_t completed_step, bool force) const noexcept {
        if (force || completed_step >= total_step_) {
            return true;
        }
        if (completed_step <= initial_step_ || completed_step == last_render_step_) {
            return false;
        }
        return progress_bucket(completed_step) > last_render_bucket_;
    }

    void render(std::size_t completed_step, bool force) {
        if (!enabled_) {
            return;
        }
        if (!should_render_terminal(completed_step, force)) {
            return;
        }
        std::ostringstream status;
        status << "s " << completed_step << '/' << total_step_
               << " | E0 " << std::fixed << std::setprecision(1)
               << replica0_energy_kjmol_
               << " | ETA " << format_duration(eta_seconds(completed_step));
        hpcmd::app::PrometheusUI::show_progress_exact(
            label_,
            completed_step,
            total_step_,
            status.str(),
            true);
        last_render_bucket_ = progress_bucket(completed_step);
        last_render_step_ = completed_step;
        if (force && completed_step >= total_step_) {
            active_ = false;
        } else {
            active_ = true;
        }
    }

    std::string label_;
    std::size_t total_step_ = 1;
    std::size_t initial_step_ = 0;
    std::size_t completed_step_ = 0;
    double replica0_energy_kjmol_ = 0.0;
    clock::time_point started_at_{};
    std::vector<ReplicaProgressRecord> replicas_{};
    bool active_ = false;
    bool enabled_ = true;
    double progress_interval_percent_ = 0.1;
    std::size_t last_render_bucket_ = 0;
    std::size_t last_render_step_ = 0;
};

struct RunStatusMetrics {
    std::string status{"running"};
    std::string phase{"initial"};
    std::string error{};
    std::size_t step = 0;
    std::size_t iteration = 0;
    std::size_t total_step = 0;
    double percent = 0.0;
    double sim_ns = 0.0;
    double slot_ns_per_day = 0.0;
    double replica_ns_per_day = 0.0;
    double slot_steps_per_day = 0.0;
    double replica_steps_per_day = 0.0;
    double ms_per_step_slot = 0.0;
    double elapsed_seconds = 0.0;
    double eta_seconds = -1.0;
    double e0_kjmol = 0.0;
    double e_min_kjmol = 0.0;
    double e_mean_kjmol = 0.0;
    double e_max_kjmol = 0.0;
    double kinetic0_kjmol = 0.0;
    double total0_kjmol = 0.0;
    double temperature0_k = 0.0;
    double force_ms_mean = 0.0;
    double force_core_ms_mean = 0.0;
    double nonbonded_ms_mean = 0.0;
    double reduce_ms_mean = 0.0;
    double pairlist_ms_mean = 0.0;
    bool pairlist_rebuilt = false;
    double pairlist_window_ms_mean = 0.0;
    double pairlist_max_ms = 0.0;
    std::size_t pairlist_rebuilds = 0;
    double pairlist_check_ms_mean = 0.0;
    double pairlist_rebuild_ms_mean = 0.0;
    double pairlist_cell_ms_mean = 0.0;
    double pairlist_scan_ms_mean = 0.0;
    double pairlist_finalize_ms_mean = 0.0;
    double pairlist_sort_ms_mean = 0.0;
    double pairlist_max_disp_nm = 0.0;
    double pairlist_skin_nm = 0.0;
    std::string pairlist_mode{"optimized"};
    double integrator_ms_mean = 0.0;
    double thermostat_ms_mean = 0.0;
    double force_prepare_ms_mean = 0.0;
    double bond_ms_mean = 0.0;
    double pairlist_prepare_ms_mean = 0.0;
    double local_force_clear_ms_mean = 0.0;
    double prepare_wait_ms_mean = 0.0;
    double kernel_context_ms_mean = 0.0;
    double force_zero_ms_mean = 0.0;
    double hps_ms_mean = 0.0;
    double debye_ms_mean = 0.0;
    double barrier_ms_mean = 0.0;
    double finite_check_ms_mean = 0.0;
    double energy_refresh_ms_mean = 0.0;
    double touch_fraction_mean = 0.0;
    double touch_fraction_max = 0.0;
    std::size_t touched_particles_max = 0;
    std::string force_accumulation{"local-full"};
    std::string reduction_policy{"full"};
    std::size_t direct_tiles = 0;
    std::size_t local_tiles = 0;
    std::size_t colored_waves = 0;
    std::size_t reduction_bytes = 0;
    std::size_t zero_bytes = 0;
    double remote_numa_estimate = 0.0;
    double tile_wait_ms_mean = 0.0;
    double pairs_per_second_mean = 0.0;
    double imbalance_max = 1.0;
    std::string nonbonded_kernel{"none"};
    std::string debye_exp_mode{"auto"};
    std::string debye_exp_resolved{"lut"};
    std::string debye_table_mode{"std"};
    std::size_t debye_table_bins = 0;
    std::size_t debye_lanes = 0;
    std::size_t charged_debye_lanes = 0;
    double charged_lane_fraction = 0.0;
    double rss_mb = 0.0;
    std::size_t exchange_attempts = 0;
    std::size_t accepted_exchanges = 0;
    double exchange_acceptance = 0.0;
    std::size_t cold_walker = 0;
    std::size_t cold_temperature_index = 0;
    std::size_t seen_replicas = 0;
};

class RuntimeStatusReporter {
public:
    RuntimeStatusReporter(
        PrometheusLogger& logger,
        std::filesystem::path status_path,
        std::string label,
        std::size_t total_step,
        std::size_t initial_step,
        std::size_t interval_steps,
        std::size_t replica_count,
        double timestep_fs,
        std::string debye_exp_mode,
        std::string debye_exp_resolved)
        : logger_(logger),
          status_path_(std::move(status_path)),
          label_(std::move(label)),
          total_step_(std::max<std::size_t>(1, total_step)),
          initial_step_(std::min(initial_step, total_step_)),
          interval_steps_(std::max<std::size_t>(1, interval_steps)),
          replica_count_(std::max<std::size_t>(1, replica_count)),
          timestep_fs_(timestep_fs),
          debye_exp_mode_(std::move(debye_exp_mode)),
          debye_exp_resolved_(std::move(debye_exp_resolved)),
          started_at_(clock::now()),
          replicas_(replica_count_),
          seen_for_step_(replica_count_, false) {
        logger_.status(
            "STATUS start label=" + label_ +
            " total_step=" + std::to_string(total_step_) +
            " interval_steps=" + std::to_string(interval_steps_) +
            " run_status=" + status_path_.string());
        write_snapshot(make_metrics("starting", ""));
    }

    void observe_single(const hpcmd::md::ThermoSample& sample) {
        ReplicaProgressRecord record;
        record.seen = true;
        record.replica_index = 0;
        record.temperature_index = 0;
        record.walker_id = 0;
        record.target_temperature_k = 0.0;
        record.sample = sample;
        replicas_.front() = record;
        maybe_emit(sample.step, false);
    }

    void observe_remd(const hpcmd::remd::ReplicaThermoSample& sample) {
        if (sample.sample.step != current_step_) {
            current_step_ = sample.sample.step;
            seen_for_step_.assign(replica_count_, false);
            seen_count_for_step_ = 0;
        }
        if (sample.replica_index >= replicas_.size()) {
            replicas_.resize(sample.replica_index + 1);
            seen_for_step_.resize(sample.replica_index + 1, false);
        }
        ReplicaProgressRecord& record = replicas_[sample.replica_index];
        record.seen = true;
        record.replica_index = sample.replica_index;
        record.temperature_index = sample.temperature_index;
        record.walker_id = sample.walker_id;
        record.target_temperature_k = sample.target_temperature_k;
        record.sample = sample.sample;
        if (!seen_for_step_[sample.replica_index]) {
            seen_for_step_[sample.replica_index] = true;
            ++seen_count_for_step_;
        }
        if (seen_count_for_step_ >= replica_count_) {
            maybe_emit(sample.sample.step, false);
        }
    }

    void observe_exchange(const hpcmd::remd::ExchangeAttempt& attempt) noexcept {
        ++exchange_attempts_;
        if (attempt.decision.accepted) {
            ++accepted_exchanges_;
        }
    }

    void finish_success() {
        if (finished_) {
            return;
        }
        maybe_emit(latest_step(), true, "final", "");
        finished_ = true;
    }

    void finish_failure(std::string_view error_message) {
        if (finished_) {
            return;
        }
        maybe_emit(latest_step(), true, "failure", std::string(error_message));
        logger_.status(
            "STATUS recovery_hint last_status_step=" + std::to_string(latest_step()) +
            " native_outputs_are_recoverable_from_last_COMMIT_if_dirty_tail_exists");
        finished_ = true;
    }

private:
    using clock = std::chrono::steady_clock;

    [[nodiscard]] double elapsed_seconds() const {
        return std::chrono::duration<double>(clock::now() - started_at_).count();
    }

    [[nodiscard]] double eta_seconds(std::size_t step) const {
        if (step <= initial_step_ || step >= total_step_) {
            return step >= total_step_ ? 0.0 : -1.0;
        }
        const double elapsed = elapsed_seconds();
        const double done = static_cast<double>(step - initial_step_);
        if (elapsed <= 0.0 || done <= 0.0) {
            return -1.0;
        }
        const double remaining = static_cast<double>(total_step_ - step);
        return remaining / (done / elapsed);
    }

    [[nodiscard]] std::size_t latest_step() const noexcept {
        std::size_t step = initial_step_;
        for (const auto& replica : replicas_) {
            if (replica.seen) {
                step = std::max(step, replica.sample.step);
            }
        }
        return step;
    }

    [[nodiscard]] bool should_emit(std::size_t step, bool force) const noexcept {
        if (force) {
            return true;
        }
        if (step <= initial_step_ || step == last_logged_step_) {
            return false;
        }
        return step >= total_step_ || (step % interval_steps_) == 0;
    }

    void maybe_emit(
        std::size_t step,
        bool force,
        std::string status = "running",
        std::string error = "") {
        if (!should_emit(step, force)) {
            return;
        }
        RunStatusMetrics metrics = make_metrics(std::move(status), std::move(error));
        metrics.step = std::min(step, total_step_);
        emit(metrics);
        last_logged_step_ = metrics.step;
    }

    [[nodiscard]] RunStatusMetrics make_metrics(
        std::string status,
        std::string error) const {
        RunStatusMetrics metrics;
        metrics.status = std::move(status);
        metrics.error = std::move(error);
        metrics.total_step = total_step_;
        metrics.step = latest_step();
        metrics.debye_exp_mode = debye_exp_mode_;
        metrics.debye_exp_resolved = debye_exp_resolved_;
        metrics.percent =
            total_step_ == 0 ? 0.0 : 100.0 * static_cast<double>(metrics.step) / static_cast<double>(total_step_);
        metrics.elapsed_seconds = elapsed_seconds();
        metrics.eta_seconds = eta_seconds(metrics.step);
        const double delta_steps =
            metrics.step > initial_step_ ? static_cast<double>(metrics.step - initial_step_) : 0.0;
        const double delta_ns = delta_steps * timestep_fs_ * 1.0e-6;
        metrics.sim_ns = static_cast<double>(metrics.step) * timestep_fs_ * 1.0e-6;
        if (metrics.elapsed_seconds > 0.0 && delta_steps > 0.0) {
            metrics.slot_ns_per_day = delta_ns * 86400.0 / metrics.elapsed_seconds;
            metrics.replica_ns_per_day = metrics.slot_ns_per_day * static_cast<double>(replica_count_);
            metrics.slot_steps_per_day = delta_steps * 86400.0 / metrics.elapsed_seconds;
            metrics.replica_steps_per_day =
                metrics.slot_steps_per_day * static_cast<double>(replica_count_);
            metrics.ms_per_step_slot = 1000.0 * metrics.elapsed_seconds / delta_steps;
        }
        metrics.rss_mb = ResourceTracker::current_rss_mb();
        metrics.exchange_attempts = exchange_attempts_;
        metrics.accepted_exchanges = accepted_exchanges_;
        metrics.exchange_acceptance =
            exchange_attempts_ == 0
                ? 0.0
                : static_cast<double>(accepted_exchanges_) / static_cast<double>(exchange_attempts_);

        double energy_sum = 0.0;
        double force_ms_sum = 0.0;
        double force_core_ms_sum = 0.0;
        double nonbonded_ms_sum = 0.0;
        double reduce_ms_sum = 0.0;
        double pairlist_ms_sum = 0.0;
        double pairlist_window_ms_sum = 0.0;
        double pairlist_check_ms_sum = 0.0;
        double pairlist_rebuild_ms_sum = 0.0;
        double pairlist_cell_ms_sum = 0.0;
        double pairlist_scan_ms_sum = 0.0;
        double pairlist_finalize_ms_sum = 0.0;
        double pairlist_sort_ms_sum = 0.0;
        double integrator_ms_sum = 0.0;
        double thermostat_ms_sum = 0.0;
        double force_prepare_ms_sum = 0.0;
        double bond_ms_sum = 0.0;
        double pairlist_prepare_ms_sum = 0.0;
        double local_force_clear_ms_sum = 0.0;
        double prepare_wait_ms_sum = 0.0;
        double kernel_context_ms_sum = 0.0;
        double force_zero_ms_sum = 0.0;
        double hps_ms_sum = 0.0;
        double debye_ms_sum = 0.0;
        double barrier_ms_sum = 0.0;
        double finite_check_ms_sum = 0.0;
        double energy_refresh_ms_sum = 0.0;
        double touch_fraction_sum = 0.0;
        double tile_wait_ms_sum = 0.0;
        double pairs_per_second_sum = 0.0;
        std::array<std::size_t, 4> kernel_counts{};
        std::array<std::size_t, 4> accumulation_counts{};
        std::array<std::size_t, 4> reduction_counts{};
        std::array<std::size_t, 4> pairlist_mode_counts{};
        std::array<std::size_t, 3> debye_table_mode_counts{};
        metrics.e_min_kjmol = std::numeric_limits<double>::infinity();
        metrics.e_max_kjmol = -std::numeric_limits<double>::infinity();
        for (const auto& replica : replicas_) {
            if (!replica.seen) {
                continue;
            }
            ++metrics.seen_replicas;
            const auto& sample = replica.sample;
            metrics.iteration = std::max(metrics.iteration, sample.iteration);
            metrics.phase = thermo_phase_label(sample.phase);
            energy_sum += sample.potential_energy_kjmol;
            metrics.e_min_kjmol = std::min(metrics.e_min_kjmol, sample.potential_energy_kjmol);
            metrics.e_max_kjmol = std::max(metrics.e_max_kjmol, sample.potential_energy_kjmol);
            force_ms_sum += sample.force_total_seconds * 1000.0;
            force_core_ms_sum += sample.force_core_seconds * 1000.0;
            nonbonded_ms_sum += sample.nonbonded_force_seconds * 1000.0;
            reduce_ms_sum += sample.force_reduce_seconds * 1000.0;
            pairlist_ms_sum += sample.pairlist_seconds * 1000.0;
            pairlist_window_ms_sum +=
                (sample.pairlist_window_seconds > 0.0 ? sample.pairlist_window_seconds : sample.pairlist_seconds) *
                1000.0;
            metrics.pairlist_max_ms =
                std::max(metrics.pairlist_max_ms, sample.pairlist_max_seconds * 1000.0);
            metrics.pairlist_rebuilds += sample.pairlist_rebuilds;
            metrics.pairlist_rebuilt = metrics.pairlist_rebuilt || sample.pairlist_rebuilds > 0;
            pairlist_check_ms_sum += sample.pairlist_check_seconds * 1000.0;
            pairlist_rebuild_ms_sum += sample.pairlist_rebuild_seconds * 1000.0;
            pairlist_cell_ms_sum += sample.pairlist_cell_seconds * 1000.0;
            pairlist_scan_ms_sum += sample.pairlist_scan_seconds * 1000.0;
            pairlist_finalize_ms_sum += sample.pairlist_finalize_seconds * 1000.0;
            pairlist_sort_ms_sum += sample.pairlist_sort_seconds * 1000.0;
            metrics.pairlist_max_disp_nm =
                std::max(metrics.pairlist_max_disp_nm, sample.pairlist_max_displacement_nm);
            metrics.pairlist_skin_nm = std::max(metrics.pairlist_skin_nm, sample.pairlist_skin_nm);
            integrator_ms_sum += sample.integrator_seconds * 1000.0;
            thermostat_ms_sum += sample.thermostat_seconds * 1000.0;
            force_prepare_ms_sum += sample.force_prepare_seconds * 1000.0;
            bond_ms_sum +=
                (sample.bond_prepare_seconds > 0.0
                     ? sample.bond_prepare_seconds
                     : sample.bond_force_seconds) *
                1000.0;
            pairlist_prepare_ms_sum +=
                (sample.pairlist_prepare_seconds > 0.0
                     ? sample.pairlist_prepare_seconds
                     : sample.pairlist_seconds) *
                1000.0;
            local_force_clear_ms_sum +=
                (sample.local_force_clear_seconds > 0.0
                     ? sample.local_force_clear_seconds
                     : sample.force_zero_seconds) *
                1000.0;
            prepare_wait_ms_sum += sample.prepare_wait_seconds * 1000.0;
            kernel_context_ms_sum += sample.kernel_context_seconds * 1000.0;
            force_zero_ms_sum += sample.force_zero_seconds * 1000.0;
            hps_ms_sum += sample.hps_force_seconds * 1000.0;
            debye_ms_sum += sample.debye_force_seconds * 1000.0;
            barrier_ms_sum += sample.barrier_seconds * 1000.0;
            finite_check_ms_sum += sample.finite_check_seconds * 1000.0;
            energy_refresh_ms_sum += sample.energy_refresh_seconds * 1000.0;
            touch_fraction_sum += sample.touch_fraction;
            metrics.touch_fraction_max =
                std::max(metrics.touch_fraction_max, sample.touch_fraction);
            metrics.touched_particles_max =
                std::max(metrics.touched_particles_max, sample.touched_particles);
            metrics.direct_tiles += sample.direct_tiles;
            metrics.local_tiles += sample.local_tiles;
            metrics.colored_waves += sample.colored_waves;
            metrics.reduction_bytes += sample.reduction_bytes;
            metrics.zero_bytes += sample.zero_bytes;
            metrics.remote_numa_estimate =
                std::max(metrics.remote_numa_estimate, sample.remote_numa_estimate);
            tile_wait_ms_sum += sample.tile_wait_seconds * 1000.0;
            pairs_per_second_sum += sample.pairs_per_second;
            metrics.debye_table_bins =
                std::max(metrics.debye_table_bins, sample.debye_table_bins);
            metrics.debye_lanes += sample.debye_lanes;
            metrics.charged_debye_lanes += sample.charged_debye_lanes;
            const auto debye_table_mode_index =
                static_cast<std::size_t>(sample.debye_table_mode_kind);
            if (debye_table_mode_index < debye_table_mode_counts.size()) {
                ++debye_table_mode_counts[debye_table_mode_index];
            }
            const auto kernel_index = static_cast<std::size_t>(sample.nonbonded_kernel_kind);
            if (kernel_index < kernel_counts.size()) {
                ++kernel_counts[kernel_index];
            }
            const auto accumulation_index = static_cast<std::size_t>(sample.force_accumulation_kind);
            if (accumulation_index < accumulation_counts.size()) {
                ++accumulation_counts[accumulation_index];
            }
            const auto reduction_index = static_cast<std::size_t>(sample.reduction_policy_kind);
            if (reduction_index < reduction_counts.size()) {
                ++reduction_counts[reduction_index];
            }
            const auto pairlist_mode_index = static_cast<std::size_t>(sample.pairlist_build_kind);
            if (pairlist_mode_index < pairlist_mode_counts.size()) {
                ++pairlist_mode_counts[pairlist_mode_index];
            }
            metrics.imbalance_max =
                std::max(metrics.imbalance_max, sample.pair_task_imbalance_ratio);
        }
        if (metrics.seen_replicas > 0) {
            metrics.e_mean_kjmol = energy_sum / static_cast<double>(metrics.seen_replicas);
            metrics.force_ms_mean = force_ms_sum / static_cast<double>(metrics.seen_replicas);
            metrics.force_core_ms_mean =
                force_core_ms_sum / static_cast<double>(metrics.seen_replicas);
            metrics.nonbonded_ms_mean =
                nonbonded_ms_sum / static_cast<double>(metrics.seen_replicas);
            metrics.reduce_ms_mean =
                reduce_ms_sum / static_cast<double>(metrics.seen_replicas);
            metrics.pairlist_ms_mean = pairlist_ms_sum / static_cast<double>(metrics.seen_replicas);
            metrics.pairlist_window_ms_mean =
                pairlist_window_ms_sum / static_cast<double>(metrics.seen_replicas);
            metrics.pairlist_check_ms_mean =
                pairlist_check_ms_sum / static_cast<double>(metrics.seen_replicas);
            metrics.pairlist_rebuild_ms_mean =
                pairlist_rebuild_ms_sum / static_cast<double>(metrics.seen_replicas);
            metrics.pairlist_cell_ms_mean =
                pairlist_cell_ms_sum / static_cast<double>(metrics.seen_replicas);
            metrics.pairlist_scan_ms_mean =
                pairlist_scan_ms_sum / static_cast<double>(metrics.seen_replicas);
            metrics.pairlist_finalize_ms_mean =
                pairlist_finalize_ms_sum / static_cast<double>(metrics.seen_replicas);
            metrics.pairlist_sort_ms_mean =
                pairlist_sort_ms_sum / static_cast<double>(metrics.seen_replicas);
            metrics.integrator_ms_mean =
                integrator_ms_sum / static_cast<double>(metrics.seen_replicas);
            metrics.thermostat_ms_mean =
                thermostat_ms_sum / static_cast<double>(metrics.seen_replicas);
            metrics.force_prepare_ms_mean =
                force_prepare_ms_sum / static_cast<double>(metrics.seen_replicas);
            metrics.bond_ms_mean =
                bond_ms_sum / static_cast<double>(metrics.seen_replicas);
            metrics.pairlist_prepare_ms_mean =
                pairlist_prepare_ms_sum / static_cast<double>(metrics.seen_replicas);
            metrics.local_force_clear_ms_mean =
                local_force_clear_ms_sum / static_cast<double>(metrics.seen_replicas);
            metrics.prepare_wait_ms_mean =
                prepare_wait_ms_sum / static_cast<double>(metrics.seen_replicas);
            metrics.kernel_context_ms_mean =
                kernel_context_ms_sum / static_cast<double>(metrics.seen_replicas);
            metrics.force_zero_ms_mean =
                force_zero_ms_sum / static_cast<double>(metrics.seen_replicas);
            metrics.hps_ms_mean =
                hps_ms_sum / static_cast<double>(metrics.seen_replicas);
            metrics.debye_ms_mean =
                debye_ms_sum / static_cast<double>(metrics.seen_replicas);
            metrics.barrier_ms_mean =
                barrier_ms_sum / static_cast<double>(metrics.seen_replicas);
            metrics.finite_check_ms_mean =
                finite_check_ms_sum / static_cast<double>(metrics.seen_replicas);
            metrics.energy_refresh_ms_mean =
                energy_refresh_ms_sum / static_cast<double>(metrics.seen_replicas);
            metrics.touch_fraction_mean =
                touch_fraction_sum / static_cast<double>(metrics.seen_replicas);
            metrics.tile_wait_ms_mean =
                tile_wait_ms_sum / static_cast<double>(metrics.seen_replicas);
            metrics.pairs_per_second_mean =
                pairs_per_second_sum / static_cast<double>(metrics.seen_replicas);
            std::size_t dominant_kernel = 0;
            for (std::size_t index = 1; index < kernel_counts.size(); ++index) {
                if (kernel_counts[index] > kernel_counts[dominant_kernel]) {
                    dominant_kernel = index;
                }
            }
            metrics.nonbonded_kernel =
                hpcmd::md::nonbonded_kernel_name(
                    static_cast<hpcmd::md::NonbondedKernelKind>(dominant_kernel));
            std::size_t dominant_accumulation = 0;
            for (std::size_t index = 1; index < accumulation_counts.size(); ++index) {
                if (accumulation_counts[index] > accumulation_counts[dominant_accumulation]) {
                    dominant_accumulation = index;
                }
            }
            metrics.force_accumulation =
                force_accumulation_name(static_cast<std::uint8_t>(dominant_accumulation));
            std::size_t dominant_reduction = 0;
            for (std::size_t index = 1; index < reduction_counts.size(); ++index) {
                if (reduction_counts[index] > reduction_counts[dominant_reduction]) {
                    dominant_reduction = index;
                }
            }
            metrics.reduction_policy =
                reduction_policy_name(static_cast<std::uint8_t>(dominant_reduction));
            std::size_t dominant_pairlist_mode = 0;
            for (std::size_t index = 1; index < pairlist_mode_counts.size(); ++index) {
                if (pairlist_mode_counts[index] > pairlist_mode_counts[dominant_pairlist_mode]) {
                    dominant_pairlist_mode = index;
                }
            }
            metrics.pairlist_mode =
                pairlist_build_kind_name(static_cast<std::uint8_t>(dominant_pairlist_mode));
            std::size_t dominant_debye_table_mode = 0;
            for (std::size_t index = 1; index < debye_table_mode_counts.size(); ++index) {
                if (debye_table_mode_counts[index] >
                    debye_table_mode_counts[dominant_debye_table_mode]) {
                    dominant_debye_table_mode = index;
                }
            }
            metrics.debye_table_mode =
                hpcmd::md::debye_exp_mode_name(
                    static_cast<hpcmd::core::DebyeExpMode>(dominant_debye_table_mode));
            if (metrics.debye_table_bins == 0U && metrics.debye_lanes == 0U) {
                metrics.debye_table_mode = metrics.debye_exp_resolved;
            }
            metrics.charged_lane_fraction =
                metrics.debye_lanes == 0U
                    ? 0.0
                    : static_cast<double>(metrics.charged_debye_lanes) /
                        static_cast<double>(metrics.debye_lanes);
        } else {
            metrics.e_min_kjmol = 0.0;
            metrics.e_max_kjmol = 0.0;
        }
        if (!replicas_.empty() && replicas_.front().seen) {
            const auto& cold = replicas_.front();
            metrics.e0_kjmol = cold.sample.potential_energy_kjmol;
            metrics.kinetic0_kjmol = cold.sample.kinetic_energy_kjmol;
            metrics.total0_kjmol = cold.sample.total_energy_kjmol;
            metrics.temperature0_k = cold.sample.temperature_k;
            metrics.cold_walker = cold.walker_id;
            metrics.cold_temperature_index = cold.temperature_index;
        }
        return metrics;
    }

    void emit(const RunStatusMetrics& metrics) {
        std::ostringstream line;
        line << std::fixed << std::setprecision(3)
             << "STATUS " << metrics.status
             << " label=" << label_
             << " step=" << metrics.step << '/' << metrics.total_step
             << " iter=" << metrics.iteration
             << " phase=" << metrics.phase
             << " sim_ns=" << metrics.sim_ns
             << " ns/day(slot)=" << metrics.slot_ns_per_day
             << " replica-ns/day=" << metrics.replica_ns_per_day
             << " steps/day(slot)=" << metrics.slot_steps_per_day
             << " replica-steps/day=" << metrics.replica_steps_per_day
             << " ms/step(slot)=" << metrics.ms_per_step_slot
             << " E0=" << metrics.e0_kjmol
             << " Emin=" << metrics.e_min_kjmol
             << " Emean=" << metrics.e_mean_kjmol
             << " Emax=" << metrics.e_max_kjmol
             << " Ekin0=" << metrics.kinetic0_kjmol
             << " Etot0=" << metrics.total0_kjmol
             << " T0=" << metrics.temperature0_k
             << " ETA=" << format_duration(metrics.eta_seconds)
             << " exch=" << metrics.accepted_exchanges << '/' << metrics.exchange_attempts
             << " acc=" << metrics.exchange_acceptance
             << " nonbonded_kernel=" << metrics.nonbonded_kernel
             << " debye_exp_mode=" << metrics.debye_exp_mode
             << " debye_exp_resolved=" << metrics.debye_exp_resolved
             << " debye_table_mode=" << metrics.debye_table_mode
             << " debye_table_bins=" << metrics.debye_table_bins
             << " debye_lanes=" << metrics.debye_lanes
             << " charged_lane_fraction=" << metrics.charged_lane_fraction
             << " force_ms=" << metrics.force_ms_mean
             << " force_core_ms=" << metrics.force_core_ms_mean
             << " nonbonded_ms=" << metrics.nonbonded_ms_mean
             << " reduce_ms=" << metrics.reduce_ms_mean
             << " integrator_ms=" << metrics.integrator_ms_mean
             << " thermostat_ms=" << metrics.thermostat_ms_mean
             << " force_prepare_ms=" << metrics.force_prepare_ms_mean
             << " bond_ms=" << metrics.bond_ms_mean
             << " pairlist_prepare_ms=" << metrics.pairlist_prepare_ms_mean
             << " local_force_clear_ms=" << metrics.local_force_clear_ms_mean
             << " prepare_wait_ms=" << metrics.prepare_wait_ms_mean
             << " kernel_context_ms=" << metrics.kernel_context_ms_mean
             << " force_zero_ms=" << metrics.force_zero_ms_mean
             << " hps_ms=" << metrics.hps_ms_mean
             << " debye_ms=" << metrics.debye_ms_mean
             << " barrier_ms=" << metrics.barrier_ms_mean
             << " finite_check_ms=" << metrics.finite_check_ms_mean
             << " energy_refresh_ms=" << metrics.energy_refresh_ms_mean
             << " touch_fraction=" << metrics.touch_fraction_mean
             << " touched_particles=" << metrics.touched_particles_max
             << " force_accumulation=" << metrics.force_accumulation
             << " reduction_policy=" << metrics.reduction_policy
             << " direct_tiles=" << metrics.direct_tiles
             << " local_tiles=" << metrics.local_tiles
             << " colored_waves=" << metrics.colored_waves
             << " reduction_bytes=" << metrics.reduction_bytes
             << " zero_bytes=" << metrics.zero_bytes
             << " remote_numa_estimate=" << metrics.remote_numa_estimate
             << " tile_wait_ms=" << metrics.tile_wait_ms_mean
             << " pairlist_ms=" << metrics.pairlist_ms_mean
             << " pairlist_rebuilt=" << (metrics.pairlist_rebuilt ? 1 : 0)
             << " pairlist_window_ms=" << metrics.pairlist_window_ms_mean
             << " pairlist_max_ms=" << metrics.pairlist_max_ms
             << " pairlist_rebuilds=" << metrics.pairlist_rebuilds
             << " pairlist_check_ms=" << metrics.pairlist_check_ms_mean
             << " pairlist_rebuild_ms=" << metrics.pairlist_rebuild_ms_mean
             << " pairlist_cell_ms=" << metrics.pairlist_cell_ms_mean
             << " pairlist_scan_ms=" << metrics.pairlist_scan_ms_mean
             << " pairlist_finalize_ms=" << metrics.pairlist_finalize_ms_mean
             << " pairlist_sort_ms=" << metrics.pairlist_sort_ms_mean
             << " pairlist_max_disp_nm=" << metrics.pairlist_max_disp_nm
             << " pairlist_skin_nm=" << metrics.pairlist_skin_nm
             << " pairlist_mode=" << metrics.pairlist_mode
             << " pairs/s=" << metrics.pairs_per_second_mean
             << " imbalance=" << metrics.imbalance_max
             << " rss_mb=" << metrics.rss_mb
             << " cold_walker=" << metrics.cold_walker
             << " cold_temp_index=" << metrics.cold_temperature_index;
        if (!metrics.error.empty()) {
            line << " error=\"" << metrics.error << "\"";
        }
        logger_.status(line.str());
        write_snapshot(metrics);
    }

    void write_snapshot(const RunStatusMetrics& metrics) const {
        if (status_path_.empty()) {
            return;
        }
        try {
            const auto parent = status_path_.parent_path();
            if (!parent.empty()) {
                std::filesystem::create_directories(parent);
            }
            const std::filesystem::path temp_path = hpcmd::io::make_atomic_temp_path(status_path_);
            std::ofstream output(temp_path, std::ios::out | std::ios::trunc);
            if (!output.is_open()) {
                logger_.warning("Unable to open run status snapshot: " + temp_path.string());
                return;
            }
            output << "{\n";
            output << "  \"format\": \"PROMETHEUS_RUN_STATUS\",\n";
            output << "  \"version\": 1,\n";
            output << "  \"status\": \"" << json_escape(metrics.status) << "\",\n";
            output << "  \"label\": \"" << json_escape(label_) << "\",\n";
            output << "  \"phase\": \"" << json_escape(metrics.phase) << "\",\n";
            output << "  \"step\": " << metrics.step << ",\n";
            output << "  \"total_step\": " << metrics.total_step << ",\n";
            output << "  \"iteration\": " << metrics.iteration << ",\n";
            output << "  \"percent\": " << std::setprecision(17) << metrics.percent << ",\n";
            output << "  \"sim_ns\": " << std::setprecision(17) << metrics.sim_ns << ",\n";
            output << "  \"ns_per_day_slot\": " << std::setprecision(17) << metrics.slot_ns_per_day << ",\n";
            output << "  \"replica_ns_per_day\": " << std::setprecision(17) << metrics.replica_ns_per_day << ",\n";
            output << "  \"steps_per_day_slot\": " << std::setprecision(17) << metrics.slot_steps_per_day << ",\n";
            output << "  \"replica_steps_per_day\": " << std::setprecision(17) << metrics.replica_steps_per_day << ",\n";
            output << "  \"ms_per_step_slot\": " << std::setprecision(17) << metrics.ms_per_step_slot << ",\n";
            output << "  \"elapsed_seconds\": " << std::setprecision(17) << metrics.elapsed_seconds << ",\n";
            output << "  \"eta_seconds\": " << std::setprecision(17) << metrics.eta_seconds << ",\n";
            output << "  \"energies_kjmol\": {\n";
            output << "    \"cold_potential\": " << std::setprecision(17) << metrics.e0_kjmol << ",\n";
            output << "    \"min_potential\": " << std::setprecision(17) << metrics.e_min_kjmol << ",\n";
            output << "    \"mean_potential\": " << std::setprecision(17) << metrics.e_mean_kjmol << ",\n";
            output << "    \"max_potential\": " << std::setprecision(17) << metrics.e_max_kjmol << ",\n";
            output << "    \"cold_kinetic\": " << std::setprecision(17) << metrics.kinetic0_kjmol << ",\n";
            output << "    \"cold_total\": " << std::setprecision(17) << metrics.total0_kjmol << "\n";
            output << "  },\n";
            output << "  \"temperature0_k\": " << std::setprecision(17) << metrics.temperature0_k << ",\n";
            output << "  \"exchange\": {\n";
            output << "    \"attempts\": " << metrics.exchange_attempts << ",\n";
            output << "    \"accepted\": " << metrics.accepted_exchanges << ",\n";
            output << "    \"acceptance\": " << std::setprecision(17) << metrics.exchange_acceptance << "\n";
            output << "  },\n";
            output << "  \"performance\": {\n";
            output << "    \"steps_per_day_slot\": " << std::setprecision(17) << metrics.slot_steps_per_day << ",\n";
            output << "    \"replica_steps_per_day\": " << std::setprecision(17) << metrics.replica_steps_per_day << ",\n";
            output << "    \"ms_per_step_slot\": " << std::setprecision(17) << metrics.ms_per_step_slot << ",\n";
            output << "    \"nonbonded_kernel\": \"" << json_escape(metrics.nonbonded_kernel) << "\",\n";
            output << "    \"debye_exp_mode\": \"" << json_escape(metrics.debye_exp_mode) << "\",\n";
            output << "    \"debye_exp_resolved\": \"" << json_escape(metrics.debye_exp_resolved) << "\",\n";
            output << "    \"debye_table_mode\": \"" << json_escape(metrics.debye_table_mode) << "\",\n";
            output << "    \"debye_table_bins\": " << metrics.debye_table_bins << ",\n";
            output << "    \"debye_lanes\": " << metrics.debye_lanes << ",\n";
            output << "    \"charged_debye_lanes\": " << metrics.charged_debye_lanes << ",\n";
            output << "    \"charged_lane_fraction\": " << std::setprecision(17)
                   << metrics.charged_lane_fraction << ",\n";
            output << "    \"force_ms_mean\": " << std::setprecision(17) << metrics.force_ms_mean << ",\n";
            output << "    \"force_core_ms_mean\": " << std::setprecision(17) << metrics.force_core_ms_mean << ",\n";
            output << "    \"nonbonded_ms_mean\": " << std::setprecision(17) << metrics.nonbonded_ms_mean << ",\n";
            output << "    \"reduce_ms_mean\": " << std::setprecision(17) << metrics.reduce_ms_mean << ",\n";
            output << "    \"integrator_ms_mean\": " << std::setprecision(17) << metrics.integrator_ms_mean << ",\n";
            output << "    \"thermostat_ms_mean\": " << std::setprecision(17) << metrics.thermostat_ms_mean << ",\n";
            output << "    \"force_prepare_ms_mean\": " << std::setprecision(17) << metrics.force_prepare_ms_mean << ",\n";
            output << "    \"bond_ms_mean\": " << std::setprecision(17) << metrics.bond_ms_mean << ",\n";
            output << "    \"pairlist_prepare_ms_mean\": " << std::setprecision(17)
                   << metrics.pairlist_prepare_ms_mean << ",\n";
            output << "    \"local_force_clear_ms_mean\": " << std::setprecision(17)
                   << metrics.local_force_clear_ms_mean << ",\n";
            output << "    \"prepare_wait_ms_mean\": " << std::setprecision(17)
                   << metrics.prepare_wait_ms_mean << ",\n";
            output << "    \"kernel_context_ms_mean\": " << std::setprecision(17)
                   << metrics.kernel_context_ms_mean << ",\n";
            output << "    \"force_zero_ms_mean\": " << std::setprecision(17) << metrics.force_zero_ms_mean << ",\n";
            output << "    \"hps_ms_mean\": " << std::setprecision(17) << metrics.hps_ms_mean << ",\n";
            output << "    \"debye_ms_mean\": " << std::setprecision(17) << metrics.debye_ms_mean << ",\n";
            output << "    \"barrier_ms_mean\": " << std::setprecision(17) << metrics.barrier_ms_mean << ",\n";
            output << "    \"finite_check_ms_mean\": " << std::setprecision(17) << metrics.finite_check_ms_mean << ",\n";
            output << "    \"energy_refresh_ms_mean\": " << std::setprecision(17) << metrics.energy_refresh_ms_mean << ",\n";
            output << "    \"touch_fraction_mean\": " << std::setprecision(17) << metrics.touch_fraction_mean << ",\n";
            output << "    \"touch_fraction_max\": " << std::setprecision(17) << metrics.touch_fraction_max << ",\n";
            output << "    \"touched_particles_max\": " << metrics.touched_particles_max << ",\n";
            output << "    \"force_accumulation\": \"" << json_escape(metrics.force_accumulation) << "\",\n";
            output << "    \"reduction_policy\": \"" << json_escape(metrics.reduction_policy) << "\",\n";
            output << "    \"direct_tiles\": " << metrics.direct_tiles << ",\n";
            output << "    \"local_tiles\": " << metrics.local_tiles << ",\n";
            output << "    \"colored_waves\": " << metrics.colored_waves << ",\n";
            output << "    \"reduction_bytes\": " << metrics.reduction_bytes << ",\n";
            output << "    \"zero_bytes\": " << metrics.zero_bytes << ",\n";
            output << "    \"remote_numa_estimate\": " << std::setprecision(17) << metrics.remote_numa_estimate << ",\n";
            output << "    \"tile_wait_ms_mean\": " << std::setprecision(17) << metrics.tile_wait_ms_mean << ",\n";
            output << "    \"pairlist_ms_mean\": " << std::setprecision(17) << metrics.pairlist_ms_mean << ",\n";
            output << "    \"pairlist_rebuilt\": " << (metrics.pairlist_rebuilt ? "true" : "false") << ",\n";
            output << "    \"pairlist_window_ms_mean\": " << std::setprecision(17) << metrics.pairlist_window_ms_mean << ",\n";
            output << "    \"pairlist_max_ms\": " << std::setprecision(17) << metrics.pairlist_max_ms << ",\n";
            output << "    \"pairlist_rebuilds\": " << metrics.pairlist_rebuilds << ",\n";
            output << "    \"pairlist_check_ms_mean\": " << std::setprecision(17) << metrics.pairlist_check_ms_mean << ",\n";
            output << "    \"pairlist_rebuild_ms_mean\": " << std::setprecision(17) << metrics.pairlist_rebuild_ms_mean << ",\n";
            output << "    \"pairlist_cell_ms_mean\": " << std::setprecision(17) << metrics.pairlist_cell_ms_mean << ",\n";
            output << "    \"pairlist_scan_ms_mean\": " << std::setprecision(17) << metrics.pairlist_scan_ms_mean << ",\n";
            output << "    \"pairlist_finalize_ms_mean\": " << std::setprecision(17) << metrics.pairlist_finalize_ms_mean << ",\n";
            output << "    \"pairlist_sort_ms_mean\": " << std::setprecision(17) << metrics.pairlist_sort_ms_mean << ",\n";
            output << "    \"pairlist_max_disp_nm\": " << std::setprecision(17) << metrics.pairlist_max_disp_nm << ",\n";
            output << "    \"pairlist_skin_nm\": " << std::setprecision(17) << metrics.pairlist_skin_nm << ",\n";
            output << "    \"pairlist_mode\": \"" << json_escape(metrics.pairlist_mode) << "\",\n";
            output << "    \"pairs_per_second_mean\": " << std::setprecision(17) << metrics.pairs_per_second_mean << ",\n";
            output << "    \"imbalance_max\": " << std::setprecision(17) << metrics.imbalance_max << ",\n";
            output << "    \"rss_mb\": " << std::setprecision(17) << metrics.rss_mb << "\n";
            output << "  },\n";
            output << "  \"slot\": {\n";
            output << "    \"cold_walker\": " << metrics.cold_walker << ",\n";
            output << "    \"cold_temperature_index\": " << metrics.cold_temperature_index << ",\n";
            output << "    \"seen_replicas\": " << metrics.seen_replicas << "\n";
            output << "  }";
            if (!metrics.error.empty()) {
                output << ",\n  \"error\": \"" << json_escape(metrics.error) << "\"\n";
            } else {
                output << "\n";
            }
            output << "}\n";
            output.flush();
            output.close();
            hpcmd::io::replace_file_atomically(
                temp_path, status_path_, hpcmd::io::AtomicReplaceDurability::kFast);
        } catch (const std::exception& exception) {
            logger_.warning("Unable to update run status snapshot: " + std::string(exception.what()));
        }
    }

    PrometheusLogger& logger_;
    std::filesystem::path status_path_{};
    std::string label_{};
    std::size_t total_step_ = 1;
    std::size_t initial_step_ = 0;
    std::size_t interval_steps_ = 1;
    std::size_t replica_count_ = 1;
    double timestep_fs_ = 1.0;
    std::string debye_exp_mode_{"auto"};
    std::string debye_exp_resolved_{"lut"};
    clock::time_point started_at_{};
    std::vector<ReplicaProgressRecord> replicas_{};
    std::vector<bool> seen_for_step_{};
    std::size_t seen_count_for_step_ = 0;
    std::size_t current_step_ = 0;
    std::size_t last_logged_step_ = 0;
    std::size_t exchange_attempts_ = 0;
    std::size_t accepted_exchanges_ = 0;
    bool finished_ = false;
};

[[nodiscard]] std::optional<std::size_t> extract_replica_index_from_error(
    const std::string& message) {
    const std::string token = "replica ";
    const std::size_t pos = message.find(token);
    if (pos == std::string::npos) {
        return std::nullopt;
    }
    std::size_t cursor = pos + token.size();
    std::size_t value = 0;
    bool found_digit = false;
    while (cursor < message.size() && message[cursor] >= '0' && message[cursor] <= '9') {
        found_digit = true;
        value = value * 10U + static_cast<std::size_t>(message[cursor] - '0');
        ++cursor;
    }
    if (!found_digit) {
        return std::nullopt;
    }
    return value;
}

void write_sample_to_crash_dump(
    std::ofstream& output,
    const ReplicaProgressRecord& record) {
    if (!record.seen) {
        return;
    }
    const auto& sample = record.sample;
    output
        << "replica=" << record.replica_index
        << ", temperature_index=" << record.temperature_index
        << ", walker_id=" << record.walker_id
        << ", target_temperature_k=" << record.target_temperature_k
        << ", phase=" << thermo_phase_label(sample.phase)
        << ", step=" << sample.step
        << ", iteration=" << sample.iteration
        << ", time_ps=" << std::setprecision(17) << sample.time_ps
        << ", potential_kjmol=" << sample.potential_energy_kjmol
        << ", bond_kjmol=" << sample.bond_potential_kjmol
        << ", hps_kjmol=" << sample.hps_potential_kjmol
        << ", debye_kjmol=" << sample.debye_potential_kjmol
        << ", kinetic_kjmol=" << sample.kinetic_energy_kjmol
        << ", total_kjmol=" << sample.total_energy_kjmol
        << ", temperature_k=" << sample.temperature_k
        << ", max_force=" << sample.max_force_norm
        << ", neighbor_tile_pairs=" << sample.neighbor_tile_pairs
        << ", neighbor_particle_pairs=" << sample.neighbor_particle_pairs
        << ", neighbor_rebuilt=" << (sample.neighbor_list_rebuilt ? 1 : 0)
        << '\n';
}

void write_crash_dump(
    const std::filesystem::path& output_dir,
    const Arguments& arguments,
    const hpcmd::core::Model& model,
    const hpcmd::core::RunConfig& run_config,
    const ResourceReportContext& resource_context,
    const ProgressSnapshot& progress,
    const std::string& error_message) {
    std::filesystem::create_directories(output_dir);
    const std::filesystem::path crash_path = output_dir / "crash_dump.log";
    std::ofstream output(crash_path, std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        return;
    }

    const std::time_t now = std::time(nullptr);
    output << "PROMETHEUS crash dump\n";
    output << "timestamp=" << std::put_time(std::localtime(&now), "%Y-%m-%d %H:%M:%S") << '\n';
    output << "command=" << arguments.command_name() << '\n';
    output << "build=" << arguments.build << '\n';
    output << "error=" << error_message << '\n';
    if (const auto failed_replica = extract_replica_index_from_error(error_message)) {
        output << "failed_replica=" << *failed_replica << '\n';
    } else {
        output << "failed_replica=unknown\n";
    }

    output << "\n[model]\n";
    output << "name=" << model.name << '\n';
    output << "particles=" << model.particle_count() << '\n';
    output << "chains=" << model.chain_count << '\n';
    output << "bonds=" << model.bonds.size() << '\n';
    output << "model_source=" << arguments.interop.model_dir << '\n';
    output << "restart_input=" << (arguments.interop.restart_path.empty() ? "-" : arguments.interop.restart_path) << '\n';
    output << "output_directory=" << output_dir.string() << '\n';

    output << "\n[run_config]\n";
    output << "replicas=" << run_config.remd.replicas << '\n';
    output << "iterations=" << run_config.remd.iterations << '\n';
    output << "steps_per_iteration=" << run_config.md.steps_per_iteration << '\n';
    output << "checkpoint_interval_steps=" << run_config.md.checkpoint_interval_steps << '\n';
    output << "finite_check_interval_steps=" << run_config.md.finite_check_interval_steps << '\n';
    output << "md_fast_mode=" << md_fast_mode_name(run_config.md.fast_mode) << '\n';
    output << "force_accumulation="
           << force_accumulation_name(static_cast<std::uint8_t>(run_config.md.force_accumulation)) << '\n';
    output << "reduction_policy="
           << reduction_policy_name(static_cast<std::uint8_t>(run_config.md.reduction_policy)) << '\n';
    output << "force_buffer_touch_threshold="
           << std::setprecision(17) << run_config.md.force_buffer_touch_threshold << '\n';
    output << "debye_exp_mode=" << hpcmd::md::debye_exp_mode_name(run_config.md.debye_exp_mode) << '\n';
    output << "warmup_steps=" << run_config.md.warmup_steps << '\n';
    output << "timestep_fs=" << run_config.md.timestep_fs << '\n';
    output << "collision_rate_ps=" << run_config.md.collision_rate_ps << '\n';
    output << "t_min_k=" << run_config.remd.t_min_k << '\n';
    output << "t_max_k=" << run_config.remd.t_max_k << '\n';
    output << "worker_threads=" << run_config.runtime.worker_threads << '\n';
    output << "threads_per_replica=" << run_config.runtime.threads_per_replica << '\n';
    output << "team_threads=" << resource_context.team_threads << '\n';
    output << "active_replicas=" << resource_context.active_replicas << '\n';
    output << "waves=" << resource_context.waves << '\n';
    output << "seed=" << run_config.runtime.seed << '\n';

    output << "\n[progress]\n";
    output << "label=" << progress.label << '\n';
    output << "initial_step=" << progress.initial_step << '\n';
    output << "completed_step=" << progress.completed_step << '\n';
    output << "total_step=" << progress.total_step << '\n';
    output << "percent=" << progress.percent << '\n';
    output << "elapsed_seconds=" << progress.elapsed_seconds << '\n';
    output << "eta_seconds=" << progress.eta_seconds << '\n';

    output << "\n[last_samples]\n";
    for (const ReplicaProgressRecord& record : progress.replicas) {
        write_sample_to_crash_dump(output, record);
    }
}

void log_remd_result(
    const hpcmd::remd::RemdRunResult& run,
    PrometheusLogger& logger) {
    log_minimization_result(run.minimization, logger);
    logger.section("REMD");
    logger.key_value("Replicas", run.replicas);
    logger.key_value("Warmup steps", run.warmup_steps_completed);
    logger.key_value("Production steps", run.production_steps_completed);
    logger.key_value("Iterations", run.iterations_completed);
    logger.key_value("Exchange attempts", run.exchange_attempts);
    logger.key_value("Accepted exchanges", run.accepted_exchanges);
    const double acceptance = run.exchange_attempts == 0
        ? 0.0
        : static_cast<double>(run.accepted_exchanges) / static_cast<double>(run.exchange_attempts);
    logger.key_value("Exchange acceptance", acceptance);
    logger.key_value("Exchange wall seconds", run.exchange_wall_seconds);
    logger.key_value("Exchange energy-only seconds", run.exchange_energy_only_seconds);
    logger.key_value("Exchange energy evals", run.exchange_energy_evaluations);
    logger.key_value("Reduced-potential matrix wall seconds", run.matrix_wall_seconds);
    logger.key_value("Reduced-potential matrix energy-only seconds", run.matrix_energy_only_seconds);
    logger.key_value("Reduced-potential matrix energy evals", run.matrix_energy_evaluations);
    logger.key_value("Reduced-potential matrix blocks", run.matrix_blocks_written);
    logger.key_value("Trajectory frames total", run.trajectory_frames_written);
    logger.key_value(
        "Trajectory frames/replica",
        run.replicas == 0 ? 0 : run.trajectory_frames_written / run.replicas);
    if (!run.ladder.temperatures_k.empty()) {
        logger.key_value("T min (K)", run.ladder.temperatures_k.front());
        logger.key_value("T max (K)", run.ladder.temperatures_k.back());
    }
    if (!run.replica_results.empty()) {
        const auto& cold = run.replica_results.front();
        logger.key_value("Cold slot", cold.replica_index);
        logger.key_value("Cold walker", cold.walker_id);
        logger.key_value("Cold final potential (kJ/mol)", cold.final.potential_energy_kjmol);
        logger.key_value("Cold final temperature (K)", cold.final.temperature_k);
    }
}

int run_single_replica_command(
    const Arguments& arguments,
    const hpcmd::core::Model& model,
    const hpcmd::core::RunConfig& run_config,
    const ResourceReportContext& resource_context,
    PrometheusLogger& logger,
    const hpcmd::md::SingleReplicaContinuationState* continuation = nullptr) {
    hpcmd::md::set_debye_exp_mode(run_config.md.debye_exp_mode);
    ResourceTracker resource_tracker({}, resource_context);
    resource_tracker.set_model_stats(model);
    const std::size_t target_iterations = std::max<std::size_t>(1, run_config.remd.iterations);
    const std::size_t target_total_steps =
        run_config.md.warmup_steps +
        target_iterations * std::max<std::size_t>(1, run_config.md.steps_per_iteration);
    const std::size_t initial_progress_step =
        continuation == nullptr
            ? 0
            : continuation->warmup_steps_completed + continuation->production_steps_completed;
    TerminalProgressReporter progress(
        "MD progress",
        target_total_steps,
        initial_progress_step,
        1,
        run_config.output.terminal_progress,
        run_config.output.terminal_progress_interval_percent);
    RuntimeStatusReporter status_reporter(
        logger,
        std::filesystem::absolute(std::filesystem::path(arguments.output.directory) / "run_status.json").lexically_normal(),
        "MD",
        target_total_steps,
        initial_progress_step,
        resolved_status_log_interval_steps(
            run_config,
            resolved_single_statistics_interval_steps(run_config)),
        1,
        run_config.md.timestep_fs,
        hpcmd::md::debye_exp_mode_name(run_config.md.debye_exp_mode),
        hpcmd::md::debye_exp_mode_name(hpcmd::md::resolved_debye_exp_mode()));

    try {
        require_memory_preflight(model, run_config, 1, logger);
        if (!use_ptraj_trajectory(arguments.output.trajectory_name)) {
            throw std::runtime_error("run/resume only support native .ptraj trajectory output; DCD remains analyze-only.");
        }
        if (!use_pstat_statistics(arguments.output.statistics_name)) {
            throw std::runtime_error("run/resume only support native .pstat statistics output; CSV runtime logs were removed.");
        }

        const std::filesystem::path output_dir(arguments.output.directory);
        const hpcmd::io::OutputDirectoryLock output_lock(output_dir);
        warn_if_output_lock_unsupported(output_lock, logger);
        const std::filesystem::path trajectory_path = output_dir / arguments.output.trajectory_name;
        const std::filesystem::path restart_path = output_dir / arguments.output.restart_name;
        const std::filesystem::path stat_path = output_dir / arguments.output.statistics_name;
        const std::filesystem::path run_config_path = run_config_snapshot_path(output_dir);
        write_run_config_snapshot(run_config_path, arguments, run_config, model.forcefield);
        const std::size_t trajectory_interval_steps = resolved_trajectory_interval_steps(run_config);
        const std::size_t statistics_interval_steps = resolved_single_statistics_interval_steps(run_config);
        warn_if_statistics_interval_misaligned(run_config, statistics_interval_steps, logger);
        const std::size_t cv_stride_steps = resolved_cv_stride_steps(run_config, statistics_interval_steps);
        std::size_t written_trajectory_frames = 0;

        const hpcmd::io::PtrajHeader expected_header = hpcmd::io::make_ptraj_header(
            model,
            hpcmd::io::PtrajRole::kSingle,
            std::nullopt,
            run_config.md.timestep_fs,
            trajectory_interval_steps,
            arguments.build,
            run_config.output.trajectory_velocities);
        hpcmd::io::PtrajRecoveryAction trajectory_recovery{};
        if (continuation != nullptr) {
            trajectory_recovery = hpcmd::io::prepare_ptraj_for_resume(
                trajectory_path,
                hpcmd::io::PtrajResumeExpectation{
                    continuation->warmup_steps_completed,
                    continuation->production_steps_completed,
                    continuation->iterations_completed,
                    continuation->time_ps,
                    0,
                    0,
                    0,
                    run_config.remd.t_min_k,
                });
            if (trajectory_recovery.inspection.exists) {
                validate_ptraj_header_compatibility(
                    trajectory_recovery.inspection.header,
                    expected_header,
                    trajectory_path);
            }
        }

        const hpcmd::io::PstatHeader expected_stat_header = hpcmd::io::make_pstat_header(
            model,
            hpcmd::io::PstatRole::kSingle,
            std::nullopt,
            arguments.command_name(),
            run_config.md.timestep_fs,
            run_config.md.checkpoint_interval_steps,
            statistics_interval_steps,
            arguments.build,
            1,
            {run_config.remd.t_min_k},
            "",
            pstat_storage_options(run_config));
        hpcmd::io::PstatRecoveryAction stat_recovery{};
        if (continuation != nullptr) {
            stat_recovery = hpcmd::io::prepare_pstat_for_resume(
                stat_path,
                hpcmd::io::PstatResumeExpectation{
                    continuation->warmup_steps_completed,
                    continuation->production_steps_completed,
                    continuation->iterations_completed,
                    continuation->time_ps,
                    0,
                    0,
                    0,
                    run_config.remd.t_min_k,
                });
            if (stat_recovery.inspection.exists) {
                validate_pstat_header_compatibility(
                    stat_recovery.inspection.header,
                    expected_stat_header,
                    stat_path);
            }
        }

        hpcmd::io::PtrajWriter trajectory_writer(
            trajectory_path,
            trajectory_recovery.inspection.exists
                ? trajectory_recovery.inspection.header
                : expected_header,
            trajectory_recovery.inspection.exists,
            trajectory_recovery.next_frame_index,
            trajectory_recovery.next_commit_index,
            trajectory_recovery.previous_commit_offset);
        hpcmd::io::PstatWriter stat_writer(
            stat_path,
            stat_recovery.inspection.exists
                ? stat_recovery.inspection.header
                : expected_stat_header,
            stat_recovery.inspection.exists,
            stat_recovery.next_thermo_sample_index,
            stat_recovery.next_exchange_attempt_index,
            stat_recovery.next_resource_report_index,
            stat_recovery.next_commit_index,
            stat_recovery.previous_commit_offset,
            stat_recovery.next_reduced_potential_index,
            stat_recovery.next_force_term_sample_index,
            stat_recovery.next_alchemical_sample_index,
            stat_recovery.next_reduced_potential_matrix_block_index,
            stat_recovery.next_chunk_index,
            stat_recovery.next_chunk_uncompressed_bytes,
            stat_recovery.next_chunk_stored_bytes,
            stat_recovery.next_cv_sample_index,
            stat_recovery.next_bias_state_index,
            stat_recovery.next_abf_bin_state_index);

        const auto write_checkpoint = [&](const hpcmd::md::SingleReplicaCheckpointView& checkpoint) {
            trajectory_writer.write_commit(
                hpcmd::io::PtrajCommitMetadata{
                    0,
                    0,
                    checkpoint.warmup_steps_completed,
                    checkpoint.production_steps_completed,
                    checkpoint.iterations_completed,
                    checkpoint.time_ps,
                    0,
                    0,
                    0,
                    checkpoint.target_temperature_k,
                    trajectory_writer.previous_commit_offset(),
                    hpcmd::io::PtrajCommitKind::kPeriodic,
                },
                true);
            stat_writer.write_commit(
                hpcmd::io::PstatCommitMetadata{
                    0,
                    0,
                    0,
                    0,
                    checkpoint.warmup_steps_completed,
                    checkpoint.production_steps_completed,
                    checkpoint.iterations_completed,
                    checkpoint.time_ps,
                    0,
                    0,
                    0,
                    checkpoint.target_temperature_k,
                    stat_writer.previous_commit_offset(),
                    hpcmd::io::PstatCommitKind::kPeriodic,
                },
                true);
            hpcmd::io::write_restart_file(
                restart_path,
                model,
                run_config,
                *checkpoint.state,
                make_restart_metadata(
                    checkpoint.warmup_steps_completed,
                    checkpoint.production_steps_completed,
                    checkpoint.iterations_completed,
                    run_config.md.warmup_steps,
                    run_config.md.steps_per_iteration,
                    checkpoint.time_ps,
                    checkpoint.temperature_k,
                    checkpoint.target_temperature_k,
                    checkpoint.rng_state,
                    checkpoint.rng_stream));
        };

        RuntimePerformanceAccumulator performance;
        const auto emit_stat_sample = [&](const hpcmd::md::ThermoSample& sample) {
            const bool recovered = already_recovered(stat_recovery.last_sample_step, sample.step);
            if (!recovered &&
                should_emit_periodic_record(sample.step, statistics_interval_steps, target_total_steps)) {
                stat_writer.write_thermo_sample(
                    hpcmd::io::PstatThermoSample{
                        0,
                        0,
                        0,
                        run_config.remd.t_min_k,
                        sample,
                    });
                stat_writer.write_force_term_sample(
                    hpcmd::io::PstatForceTermSample{
                        0,
                        0,
                        0,
                        sample.step,
                        sample.iteration,
                        0,
                        sample.time_ps,
                        run_config.remd.t_min_k,
                        1.0,
                        sample.bond_potential_kjmol,
                        sample.angle_potential_kjmol,
                        sample.dihedral_potential_kjmol,
                        sample.hps_potential_kjmol,
                        sample.debye_potential_kjmol,
                        sample.potential_energy_kjmol,
                        sample.max_force_norm,
                        sample.pair_task_imbalance_ratio,
                        sample.dense_pair_fraction,
                        sample.hps_pairs,
                        sample.debye_pairs,
                        sample.neighbor_tile_pairs,
                        sample.neighbor_particle_pairs,
                        sample.pair_dynamic_chunks,
                        sample.pairlist_seconds,
                        sample.bond_force_seconds,
                        sample.nonbonded_force_seconds,
                        sample.hps_force_seconds,
                        sample.debye_force_seconds,
                        sample.force_reduce_seconds,
                        sample.force_total_seconds,
                        sample.pairs_per_second,
                        sample.local_force_buffer_bytes,
                        sample.phase,
                        sample.neighbor_list_rebuilt,
                    });
                if (sample.alchemical_enabled) {
                    stat_writer.write_alchemical_sample(
                        hpcmd::io::PstatAlchemicalSample{
                            0,
                            0,
                            0,
                            sample.step,
                            sample.iteration,
                            sample.alchemical_lambda_index,
                            sample.alchemical_lambda_index,
                            sample.time_ps,
                            run_config.remd.t_min_k,
                            sample.alchemical_lambda_elec,
                            sample.alchemical_lambda_nb,
                            sample.potential_energy_kjmol,
                            sample.hps_potential_kjmol,
                            sample.debye_potential_kjmol,
                            sample.alchemical_restraint_kjmol,
                            sample.alchemical_dhdl_elec_kjmol,
                            sample.alchemical_dhdl_nb_kjmol,
                            sample.alchemical_tagged_particles,
                            sample.phase,
                        });
                }
            }
            if (!recovered &&
                sample.cv_enabled &&
                should_emit_periodic_record(sample.step, cv_stride_steps, target_total_steps)) {
                stat_writer.write_cv_sample(
                    hpcmd::io::PstatCvSample{
                        0,
                        0,
                        0,
                        sample.step,
                        sample.iteration,
                        sample.alchemical_lambda_index,
                        sample.alchemical_lambda_index,
                        sample.time_ps,
                        run_config.remd.t_min_k,
                        sample.alchemical_enabled ? sample.alchemical_lambda_nb : 1.0,
                        sample.cv_kind,
                        sample.bias_kind,
                        sample.cv_chain,
                        sample.cv_axis,
                        sample.cv_center_nm,
                        sample.cv_value_nm,
                        sample.bias_center_nm,
                        sample.bias_half_width_nm,
                        sample.bias_k_kjmol_nm2,
                        sample.bias_energy_kjmol,
                        sample.bias_force_kjmol_per_nm,
                        sample.phase,
                    });
                if (sample.bias_enabled) {
                    const bool abf_enabled = sample.bias_kind == hpcmd::core::BiasKind::kAbf;
                    stat_writer.write_bias_state(
                        hpcmd::io::PstatBiasState{
                            0,
                            0,
                            0,
                            sample.step,
                            sample.iteration,
                            sample.alchemical_lambda_index,
                            sample.alchemical_lambda_index,
                            sample.time_ps,
                            run_config.remd.t_min_k,
                            sample.alchemical_enabled ? sample.alchemical_lambda_nb : 1.0,
                            sample.cv_kind,
                            sample.bias_kind,
                            sample.cv_chain,
                            sample.cv_axis,
                            sample.cv_center_nm,
                            sample.bias_center_nm,
                            sample.bias_half_width_nm,
                            sample.bias_k_kjmol_nm2,
                            sample.bias_energy_kjmol,
                            sample.bias_force_kjmol_per_nm,
                            abf_enabled ? sample.abf_histogram_bins : 0U,
                            abf_enabled ? sample.abf_total_samples : 0U,
                            abf_enabled ? sample.abf_range_min_nm : 0.0,
                            abf_enabled ? sample.abf_range_max_nm : 0.0,
                            sample.phase,
                        });
                    if (abf_enabled && sample.abf_in_range) {
                        const double bin_min =
                            sample.abf_range_min_nm +
                            static_cast<double>(sample.abf_bin_index) * sample.abf_bin_width_nm;
                        const double bin_max = std::min(sample.abf_range_max_nm, bin_min + sample.abf_bin_width_nm);
                        stat_writer.write_abf_bin_state(
                            hpcmd::io::PstatAbfBinState{
                                0,
                                0,
                                0,
                                sample.step,
                                sample.iteration,
                                sample.alchemical_lambda_index,
                                sample.alchemical_lambda_index,
                                sample.time_ps,
                                run_config.remd.t_min_k,
                                sample.alchemical_enabled ? sample.alchemical_lambda_nb : 1.0,
                                sample.cv_kind,
                                sample.bias_kind,
                                sample.cv_chain,
                                sample.cv_axis,
                                sample.abf_bin_index,
                                sample.abf_bin_samples,
                                sample.abf_total_samples,
                                sample.abf_out_of_range_samples,
                                sample.abf_histogram_bins,
                                run_config.abf.window_id,
                                run_config.abf.window_count,
                                sample.cv_center_nm,
                                sample.abf_range_min_nm,
                                sample.abf_range_max_nm,
                                sample.abf_bin_width_nm,
                                0.5 * (bin_min + bin_max),
                                bin_min,
                                bin_max,
                                sample.abf_mean_force_kjmol_per_nm,
                                sample.abf_force_m2,
                                sample.bias_force_kjmol_per_nm,
                                sample.phase,
                            });
                    }
                }
            }
            performance.observe(sample);
            progress.observe_single(sample);
            status_reporter.observe_single(sample);
        };

        auto run_result =
            continuation == nullptr
                ? hpcmd::md::run_single_replica_md(
                      model,
                      run_config,
                      emit_stat_sample,
                      [&](const hpcmd::core::SoAState& state, std::size_t step, std::size_t iteration) {
                          if (should_emit_periodic_record(step, trajectory_interval_steps, target_total_steps)) {
                              trajectory_writer.write_frame(
                                  state,
                                  hpcmd::io::PtrajFrameMetadata{
                                      0,
                                      frame_phase_name(step, run_config.md.warmup_steps),
                                      iteration,
                                      step,
                                      static_cast<double>(step) * run_config.md.timestep_fs * 1.0e-3,
                                      0,
                                      0,
                                      0,
                                      run_config.remd.t_min_k,
                                  });
                              ++written_trajectory_frames;
                          }
                      },
                      write_checkpoint)
                : hpcmd::md::resume_single_replica_md(
                      model,
                      run_config,
                      *continuation,
                      emit_stat_sample,
                      [&](const hpcmd::core::SoAState& state, std::size_t step, std::size_t iteration) {
                          if (!already_recovered(trajectory_recovery.last_frame_step, step) &&
                              should_emit_periodic_record(step, trajectory_interval_steps, target_total_steps)) {
                              trajectory_writer.write_frame(
                                  state,
                                  hpcmd::io::PtrajFrameMetadata{
                                      0,
                                      frame_phase_name(step, run_config.md.warmup_steps),
                                      iteration,
                                      step,
                                      static_cast<double>(step) * run_config.md.timestep_fs * 1.0e-3,
                                      0,
                                      0,
                                      0,
                                      run_config.remd.t_min_k,
                                  });
                              ++written_trajectory_frames;
                          }
                      },
                      write_checkpoint);
        run_result.trajectory_frames_written = written_trajectory_frames;
        progress.finish_success();
        status_reporter.finish_success();

        auto resource_report = resource_tracker.finish_success(0);
        performance.apply_to_report(resource_report, run_result.final_time_ps);
        stat_writer.write_resource_report(resource_report);
        trajectory_writer.write_commit(
            hpcmd::io::PtrajCommitMetadata{
                0,
                0,
                run_result.warmup_steps_completed,
                run_result.production_steps_completed,
                run_result.iterations_completed,
                run_result.final_time_ps,
                0,
                0,
                0,
                run_config.remd.t_min_k,
                trajectory_writer.previous_commit_offset(),
                hpcmd::io::PtrajCommitKind::kFinalClose,
            },
            true);
        trajectory_writer.close();
        stat_writer.write_commit(
            hpcmd::io::PstatCommitMetadata{
                0,
                0,
                0,
                0,
                run_result.warmup_steps_completed,
                run_result.production_steps_completed,
                run_result.iterations_completed,
                run_result.final_time_ps,
                0,
                0,
                0,
                run_config.remd.t_min_k,
                stat_writer.previous_commit_offset(),
                hpcmd::io::PstatCommitKind::kFinalClose,
            },
            true);
        stat_writer.close();
        hpcmd::io::write_restart_file(
            restart_path,
            model,
            run_config,
            run_result.final_state,
            make_restart_metadata(
                run_result.warmup_steps_completed,
                run_result.production_steps_completed,
                run_result.iterations_completed,
                run_config.md.warmup_steps,
                run_config.md.steps_per_iteration,
                run_result.final_time_ps,
                run_result.final.temperature_k,
                run_config.remd.t_min_k,
                run_result.final_rng_state,
                run_result.final_rng_stream));

        logger.info("Statistics: " + stat_path.string());
        logger.info("Trajectory: " + trajectory_path.string());
        logger.info("Restart: " + restart_path.string());
        logger.info("Run config: " + run_config_path.string());
        log_single_replica_result(run_result, logger);
        log_resource_report(resource_report, logger);
        return 0;
    } catch (const std::exception& exception) {
        progress.finish_success();
        status_reporter.finish_failure(exception.what());
        write_crash_dump(
            std::filesystem::path(arguments.output.directory),
            arguments,
            model,
            run_config,
            resource_context,
            progress.snapshot(),
            exception.what());
        logger.warning("Crash dump: " + (std::filesystem::path(arguments.output.directory) / "crash_dump.log").string());
        (void)resource_tracker.finish_failure(exception.what(), 1);
        throw;
    } catch (...) {
        progress.finish_success();
        status_reporter.finish_failure("Unknown failure");
        write_crash_dump(
            std::filesystem::path(arguments.output.directory),
            arguments,
            model,
            run_config,
            resource_context,
            progress.snapshot(),
            "Unknown failure");
        logger.warning("Crash dump: " + (std::filesystem::path(arguments.output.directory) / "crash_dump.log").string());
        (void)resource_tracker.finish_failure("Unknown failure", 1);
        throw;
    }
}

int run_remd_command(
    const Arguments& arguments,
    const hpcmd::core::Model& model,
    const hpcmd::core::RunConfig& run_config,
    const ResourceReportContext& resource_context,
    PrometheusLogger& logger,
    const hpcmd::remd::RemdContinuationState* continuation = nullptr) {
    hpcmd::md::set_debye_exp_mode(run_config.md.debye_exp_mode);
    ResourceTracker resource_tracker({}, resource_context);
    resource_tracker.set_model_stats(model);
    const std::size_t target_iterations = std::max<std::size_t>(1, run_config.remd.iterations);
    const std::size_t target_total_steps =
        run_config.md.warmup_steps +
        target_iterations * std::max<std::size_t>(1, run_config.md.steps_per_iteration);
    const std::size_t initial_progress_step =
        continuation == nullptr
            ? 0
            : continuation->warmup_steps_completed + continuation->production_steps_completed;
    TerminalProgressReporter progress(
        "REMD progress",
        target_total_steps,
        initial_progress_step,
        run_config.remd.replicas,
        run_config.output.terminal_progress,
        run_config.output.terminal_progress_interval_percent);
    RuntimeStatusReporter status_reporter(
        logger,
        std::filesystem::absolute(std::filesystem::path(arguments.output.directory) / "run_status.json").lexically_normal(),
        "REMD",
        target_total_steps,
        initial_progress_step,
        resolved_status_log_interval_steps(
            run_config,
            resolved_remd_statistics_interval_steps(run_config)),
        run_config.remd.replicas,
        run_config.md.timestep_fs,
        hpcmd::md::debye_exp_mode_name(run_config.md.debye_exp_mode),
        hpcmd::md::debye_exp_mode_name(hpcmd::md::resolved_debye_exp_mode()));

    try {
        require_memory_preflight(model, run_config, run_config.remd.replicas, logger);
        if (!use_ptraj_trajectory(arguments.output.trajectory_name)) {
            throw std::runtime_error("run/resume only support native .ptraj trajectory output; DCD remains analyze-only.");
        }
        if (!use_pstat_statistics(arguments.output.statistics_name) ||
            !use_pstat_statistics(arguments.output.global_statistics_name)) {
            throw std::runtime_error("run/resume only support native .pstat statistics output; CSV runtime logs were removed.");
        }

        const std::filesystem::path output_dir(arguments.output.directory);
        const hpcmd::io::OutputDirectoryLock output_lock(output_dir);
        warn_if_output_lock_unsupported(output_lock, logger);
        const std::filesystem::path global_stat_path = output_dir / arguments.output.global_statistics_name;
        const std::filesystem::path manifest_path =
            output_dir / hpcmd::remd::kDefaultRemdManifestName;
        const std::filesystem::path run_config_path = run_config_snapshot_path(output_dir);
        write_run_config_snapshot(run_config_path, arguments, run_config, model.forcefield);
        const std::size_t trajectory_interval_steps = resolved_trajectory_interval_steps(run_config);
        const std::size_t statistics_interval_steps = resolved_remd_statistics_interval_steps(run_config);
        warn_if_statistics_interval_misaligned(run_config, statistics_interval_steps, logger);
        const std::size_t cv_stride_steps = resolved_cv_stride_steps(run_config, statistics_interval_steps);
        std::size_t written_trajectory_frames = 0;

        const auto exchange_plan_shape = hpcmd::remd::make_replica_exchange_plan(run_config.remd);
        const auto& ladder = exchange_plan_shape.ladder;
        // In temperature-only REMD the per-attempt reduced potentials only repeat the two slot
        // potentials and betas of the exchange record, so they are not written.
        const bool write_attempt_reduced_potentials =
            !(run_config.remd.exchange_mode == hpcmd::core::ExchangeMode::kTemperature &&
              exchange_plan_shape.lambda_count == 1);
        std::vector<const hpcmd::remd::RemdReplicaContinuationState*> continuation_by_slot(
            run_config.remd.replicas,
            nullptr);
        if (continuation != nullptr) {
            for (const auto& replica : continuation->replicas) {
                if (replica.replica_index >= continuation_by_slot.size()) {
                    throw std::runtime_error("REMD continuation replica index is out of range.");
                }
                continuation_by_slot[replica.replica_index] = &replica;
            }
        }

        std::vector<std::filesystem::path> trajectory_relative_paths;
        std::vector<std::filesystem::path> restart_relative_paths;
        std::vector<std::filesystem::path> stat_relative_paths;
        std::vector<std::unique_ptr<hpcmd::io::PtrajWriter>> trajectory_writers;
        std::vector<std::unique_ptr<hpcmd::io::PstatWriter>> stat_writers;
        std::vector<std::optional<std::size_t>> recovered_frame_steps(run_config.remd.replicas);
        std::vector<std::optional<std::size_t>> recovered_sample_steps(run_config.remd.replicas);
        trajectory_relative_paths.reserve(run_config.remd.replicas);
        restart_relative_paths.reserve(run_config.remd.replicas);
        stat_relative_paths.reserve(run_config.remd.replicas);
        trajectory_writers.reserve(run_config.remd.replicas);
        stat_writers.reserve(run_config.remd.replicas);

        for (std::size_t replica_index = 0; replica_index < run_config.remd.replicas; ++replica_index) {
            const std::filesystem::path replica_dir = replica_output_directory_name(replica_index);
            const std::filesystem::path trajectory_relative =
                replica_dir / arguments.output.trajectory_name;
            const std::filesystem::path restart_relative =
                replica_dir / arguments.output.restart_name;
            const std::filesystem::path stat_relative =
                replica_dir / arguments.output.statistics_name;
            std::filesystem::create_directories(output_dir / replica_dir);
            trajectory_relative_paths.push_back(trajectory_relative);
            restart_relative_paths.push_back(restart_relative);
            stat_relative_paths.push_back(stat_relative);

            // A resumed trajectory keeps its own layout (with or without velocities): the writer
            // below reuses the existing header.
            const auto expected_traj_header = hpcmd::io::make_ptraj_header(
                model,
                hpcmd::io::PtrajRole::kRemdSlot,
                replica_index,
                run_config.md.timestep_fs,
                trajectory_interval_steps,
                arguments.build,
                run_config.output.trajectory_velocities);
            const auto expected_stat_header = hpcmd::io::make_pstat_header(
                model,
                hpcmd::io::PstatRole::kRemdSlot,
                replica_index,
                arguments.command_name(),
                run_config.md.timestep_fs,
                run_config.md.checkpoint_interval_steps,
                statistics_interval_steps,
                arguments.build,
                run_config.remd.replicas,
                ladder.temperatures_k,
                hpcmd::remd::kRemdExchangeModeStateSwapVelocityRescale,
                pstat_storage_options(run_config));

            hpcmd::io::PtrajRecoveryAction traj_recovery{};
            hpcmd::io::PstatRecoveryAction stat_recovery{};
            if (continuation != nullptr) {
                const auto* replica_continuation = continuation_by_slot.at(replica_index);
                if (replica_continuation == nullptr) {
                    throw std::runtime_error("REMD continuation is missing a temperature slot.");
                }
                traj_recovery = hpcmd::io::prepare_ptraj_for_resume(
                    output_dir / trajectory_relative,
                    hpcmd::io::PtrajResumeExpectation{
                        continuation->warmup_steps_completed,
                        continuation->production_steps_completed,
                        continuation->iterations_completed,
                        continuation->time_ps,
                        replica_index,
                        replica_index,
                        replica_continuation->walker_id,
                        replica_continuation->target_temperature_k,
                    });
                if (traj_recovery.inspection.exists) {
                    validate_ptraj_header_compatibility(
                        traj_recovery.inspection.header,
                        expected_traj_header,
                        output_dir / trajectory_relative);
                }

                stat_recovery = hpcmd::io::prepare_pstat_for_resume(
                    output_dir / stat_relative,
                    hpcmd::io::PstatResumeExpectation{
                        continuation->warmup_steps_completed,
                        continuation->production_steps_completed,
                        continuation->iterations_completed,
                        continuation->time_ps,
                        replica_index,
                        replica_index,
                        replica_continuation->walker_id,
                        replica_continuation->target_temperature_k,
                    });
                if (stat_recovery.inspection.exists) {
                    validate_pstat_header_compatibility(
                        stat_recovery.inspection.header,
                        expected_stat_header,
                        output_dir / stat_relative);
                }
                recovered_frame_steps[replica_index] = traj_recovery.last_frame_step;
                recovered_sample_steps[replica_index] = stat_recovery.last_sample_step;
            }

            trajectory_writers.push_back(std::make_unique<hpcmd::io::PtrajWriter>(
                output_dir / trajectory_relative,
                traj_recovery.inspection.exists ? traj_recovery.inspection.header : expected_traj_header,
                traj_recovery.inspection.exists,
                traj_recovery.next_frame_index,
                traj_recovery.next_commit_index,
                traj_recovery.previous_commit_offset));
            stat_writers.push_back(std::make_unique<hpcmd::io::PstatWriter>(
                output_dir / stat_relative,
                stat_recovery.inspection.exists ? stat_recovery.inspection.header : expected_stat_header,
                stat_recovery.inspection.exists,
                stat_recovery.next_thermo_sample_index,
                stat_recovery.next_exchange_attempt_index,
                stat_recovery.next_resource_report_index,
                stat_recovery.next_commit_index,
                stat_recovery.previous_commit_offset,
                stat_recovery.next_reduced_potential_index,
                stat_recovery.next_force_term_sample_index,
                stat_recovery.next_alchemical_sample_index,
                stat_recovery.next_reduced_potential_matrix_block_index,
                stat_recovery.next_chunk_index,
                stat_recovery.next_chunk_uncompressed_bytes,
                stat_recovery.next_chunk_stored_bytes,
                stat_recovery.next_cv_sample_index,
                stat_recovery.next_bias_state_index,
                stat_recovery.next_abf_bin_state_index));
        }

        const auto expected_global_stat_header = hpcmd::io::make_pstat_header(
            model,
            hpcmd::io::PstatRole::kRemdGlobal,
            std::nullopt,
            arguments.command_name(),
            run_config.md.timestep_fs,
            run_config.md.checkpoint_interval_steps,
            std::max<std::size_t>(1, run_config.md.steps_per_iteration),
            arguments.build,
            run_config.remd.replicas,
            ladder.temperatures_k,
            hpcmd::remd::kRemdExchangeModeStateSwapVelocityRescale,
            pstat_storage_options(run_config));
        hpcmd::io::PstatRecoveryAction global_stat_recovery{};
        if (continuation != nullptr) {
            const std::size_t cold_walker =
                continuation->slot_to_walker.empty() ? 0U : continuation->slot_to_walker.front();
            global_stat_recovery = hpcmd::io::prepare_pstat_for_resume(
                global_stat_path,
                hpcmd::io::PstatResumeExpectation{
                    continuation->warmup_steps_completed,
                    continuation->production_steps_completed,
                    continuation->iterations_completed,
                    continuation->time_ps,
                    0,
                    0,
                    cold_walker,
                    ladder.temperatures_k.empty() ? 0.0 : ladder.temperatures_k.front(),
                });
            if (global_stat_recovery.inspection.exists) {
                validate_pstat_header_compatibility(
                    global_stat_recovery.inspection.header,
                    expected_global_stat_header,
                    global_stat_path);
            }
        }
        hpcmd::io::PstatWriter global_stat_writer(
            global_stat_path,
            global_stat_recovery.inspection.exists
                ? global_stat_recovery.inspection.header
                : expected_global_stat_header,
            global_stat_recovery.inspection.exists,
            global_stat_recovery.next_thermo_sample_index,
            global_stat_recovery.next_exchange_attempt_index,
            global_stat_recovery.next_resource_report_index,
            global_stat_recovery.next_commit_index,
            global_stat_recovery.previous_commit_offset,
            global_stat_recovery.next_reduced_potential_index,
            global_stat_recovery.next_force_term_sample_index,
            global_stat_recovery.next_alchemical_sample_index,
            global_stat_recovery.next_reduced_potential_matrix_block_index,
            global_stat_recovery.next_chunk_index,
            global_stat_recovery.next_chunk_uncompressed_bytes,
            global_stat_recovery.next_chunk_stored_bytes,
            global_stat_recovery.next_cv_sample_index,
            global_stat_recovery.next_bias_state_index,
            global_stat_recovery.next_abf_bin_state_index);

        hpcmd::remd::RemdOutputFiles manifest_files;
        manifest_files.trajectory_format = "ptraj";
        manifest_files.statistics_format = "pstat";
        manifest_files.run_log = std::filesystem::absolute(arguments.default_log_path()).lexically_normal();
        manifest_files.run_status =
            std::filesystem::absolute(output_dir / "run_status.json").lexically_normal();
        manifest_files.global_statistics = arguments.output.global_statistics_name;
        manifest_files.replica_trajectories = trajectory_relative_paths;
        manifest_files.replica_restarts = restart_relative_paths;
        manifest_files.replica_statistics = stat_relative_paths;
        const std::optional<std::size_t> abort_checkpoint_step = checkpoint_abort_step_for_tests();

        std::vector<hpcmd::io::PtrajFrameMetadata> latest_frame_metadata(run_config.remd.replicas);
        for (std::size_t replica_index = 0; replica_index < run_config.remd.replicas; ++replica_index) {
            const auto* replica_continuation =
                continuation == nullptr ? nullptr : continuation_by_slot.at(replica_index);
            latest_frame_metadata[replica_index] = hpcmd::io::PtrajFrameMetadata{
                0,
                frame_phase_name(initial_progress_step, run_config.md.warmup_steps),
                continuation == nullptr ? 0 : continuation->iterations_completed,
                initial_progress_step,
                continuation == nullptr ? 0.0 : continuation->time_ps,
                replica_index,
                replica_index,
                replica_continuation == nullptr ? replica_index : replica_continuation->walker_id,
                replica_continuation == nullptr
                    ? ladder.temperatures_k.at(replica_index)
                    : replica_continuation->target_temperature_k,
            };
        }

        const auto write_checkpoint = [&](const hpcmd::remd::RemdCheckpointView& checkpoint) {
            for (const auto& replica : checkpoint.replicas) {
                trajectory_writers.at(replica.replica_index)->write_commit(
                    hpcmd::io::PtrajCommitMetadata{
                        0,
                        0,
                        checkpoint.warmup_steps_completed,
                        checkpoint.production_steps_completed,
                        checkpoint.iterations_completed,
                        checkpoint.time_ps,
                        replica.replica_index,
                        replica.temperature_index,
                        replica.walker_id,
                        replica.target_temperature_k,
                        trajectory_writers.at(replica.replica_index)->previous_commit_offset(),
                        hpcmd::io::PtrajCommitKind::kPeriodic,
                    },
                    true);
                stat_writers.at(replica.replica_index)->write_commit(
                    hpcmd::io::PstatCommitMetadata{
                        0,
                        0,
                        0,
                        0,
                        checkpoint.warmup_steps_completed,
                        checkpoint.production_steps_completed,
                        checkpoint.iterations_completed,
                        checkpoint.time_ps,
                        replica.replica_index,
                        replica.temperature_index,
                        replica.walker_id,
                        replica.target_temperature_k,
                        stat_writers.at(replica.replica_index)->previous_commit_offset(),
                        hpcmd::io::PstatCommitKind::kPeriodic,
                    },
                    true);
            }
            global_stat_writer.write_commit(
                hpcmd::io::PstatCommitMetadata{
                    0,
                    0,
                    0,
                    0,
                    checkpoint.warmup_steps_completed,
                    checkpoint.production_steps_completed,
                    checkpoint.iterations_completed,
                    checkpoint.time_ps,
                    0,
                    0,
                    checkpoint.slot_to_walker.empty() ? 0U : checkpoint.slot_to_walker.front(),
                    ladder.temperatures_k.empty() ? 0.0 : ladder.temperatures_k.front(),
                    global_stat_writer.previous_commit_offset(),
                    hpcmd::io::PstatCommitKind::kPeriodic,
                },
                true);
            const std::size_t checkpoint_step =
                checkpoint.warmup_steps_completed + checkpoint.production_steps_completed;
            std::vector<std::filesystem::path> generation_paths;
            generation_paths.reserve(restart_relative_paths.size());
            for (const auto& base : restart_relative_paths) {
                generation_paths.push_back(restart_generation_path(base, checkpoint_step));
            }
            std::size_t restarts_written = 0;
            for (const auto& replica : checkpoint.replicas) {
                hpcmd::io::write_restart_file(
                    output_dir / generation_paths.at(replica.replica_index),
                    model,
                    run_config,
                    *replica.state,
                    make_restart_metadata(
                        checkpoint.warmup_steps_completed,
                        checkpoint.production_steps_completed,
                        checkpoint.iterations_completed,
                        run_config.md.warmup_steps,
                        run_config.md.steps_per_iteration,
                        checkpoint.time_ps,
                        replica.temperature_k,
                        replica.target_temperature_k,
                        replica.rng_state,
                        replica.rng_stream));
                if (abort_checkpoint_step == checkpoint_step && ++restarts_written == 1U) {
                    throw std::runtime_error(
                        "Checkpoint at step " + std::to_string(checkpoint_step) +
                        " stopped after one restart file (HPCMD_TEST_ABORT_CHECKPOINT_STEP).");
                }
            }
            manifest_files.replica_restarts = generation_paths;
            hpcmd::remd::write_remd_manifest(
                manifest_path,
                model,
                run_config,
                build_checkpoint_manifest_result(run_config, checkpoint),
                manifest_files);
            remove_stale_restart_generations(output_dir, restart_relative_paths, generation_paths);
        };

        RuntimePerformanceAccumulator performance;
        const auto emit_remd_sample = [&](const hpcmd::remd::ReplicaThermoSample& sample) {
            const bool recovered =
                already_recovered(recovered_sample_steps.at(sample.replica_index), sample.sample.step);
            if (!recovered &&
                should_emit_periodic_record(sample.sample.step, statistics_interval_steps, target_total_steps)) {
                stat_writers.at(sample.replica_index)->write_thermo_sample(
                    hpcmd::io::PstatThermoSample{
                        sample.replica_index,
                        sample.temperature_index,
                        sample.walker_id,
                        sample.target_temperature_k,
                        sample.sample,
                        sample.lambda_index,
                        sample.hamiltonian_state_id,
                        sample.lambda,
                    });
                stat_writers.at(sample.replica_index)->write_force_term_sample(
                    hpcmd::io::PstatForceTermSample{
                        sample.replica_index,
                        sample.temperature_index,
                        sample.walker_id,
                        sample.sample.step,
                        sample.sample.iteration,
                        sample.hamiltonian_state_id,
                        sample.sample.time_ps,
                        sample.target_temperature_k,
                        sample.lambda,
                        sample.sample.bond_potential_kjmol,
                        sample.sample.angle_potential_kjmol,
                        sample.sample.dihedral_potential_kjmol,
                        sample.sample.hps_potential_kjmol,
                        sample.sample.debye_potential_kjmol,
                        sample.sample.potential_energy_kjmol,
                        sample.sample.max_force_norm,
                        sample.sample.pair_task_imbalance_ratio,
                        sample.sample.dense_pair_fraction,
                        sample.sample.hps_pairs,
                        sample.sample.debye_pairs,
                        sample.sample.neighbor_tile_pairs,
                        sample.sample.neighbor_particle_pairs,
                        sample.sample.pair_dynamic_chunks,
                        sample.sample.pairlist_seconds,
                        sample.sample.bond_force_seconds,
                        sample.sample.nonbonded_force_seconds,
                        sample.sample.hps_force_seconds,
                        sample.sample.debye_force_seconds,
                        sample.sample.force_reduce_seconds,
                        sample.sample.force_total_seconds,
                        sample.sample.pairs_per_second,
                        sample.sample.local_force_buffer_bytes,
                        sample.sample.phase,
                        sample.sample.neighbor_list_rebuilt,
                    });
                if (sample.sample.alchemical_enabled) {
                    stat_writers.at(sample.replica_index)->write_alchemical_sample(
                        hpcmd::io::PstatAlchemicalSample{
                            sample.replica_index,
                            sample.temperature_index,
                            sample.walker_id,
                            sample.sample.step,
                            sample.sample.iteration,
                            sample.lambda_index,
                            sample.hamiltonian_state_id,
                            sample.sample.time_ps,
                            sample.target_temperature_k,
                            sample.sample.alchemical_lambda_elec,
                            sample.sample.alchemical_lambda_nb,
                            sample.sample.potential_energy_kjmol,
                            sample.sample.hps_potential_kjmol,
                            sample.sample.debye_potential_kjmol,
                            sample.sample.alchemical_restraint_kjmol,
                            sample.sample.alchemical_dhdl_elec_kjmol,
                            sample.sample.alchemical_dhdl_nb_kjmol,
                            sample.sample.alchemical_tagged_particles,
                            sample.sample.phase,
                        });
                }
            }
            if (!recovered &&
                sample.sample.cv_enabled &&
                should_emit_periodic_record(sample.sample.step, cv_stride_steps, target_total_steps)) {
                stat_writers.at(sample.replica_index)->write_cv_sample(
                    hpcmd::io::PstatCvSample{
                        sample.replica_index,
                        sample.temperature_index,
                        sample.walker_id,
                        sample.sample.step,
                        sample.sample.iteration,
                        sample.lambda_index,
                        sample.hamiltonian_state_id,
                        sample.sample.time_ps,
                        sample.target_temperature_k,
                        sample.lambda,
                        sample.sample.cv_kind,
                        sample.sample.bias_kind,
                        sample.sample.cv_chain,
                        sample.sample.cv_axis,
                        sample.sample.cv_center_nm,
                        sample.sample.cv_value_nm,
                        sample.sample.bias_center_nm,
                        sample.sample.bias_half_width_nm,
                        sample.sample.bias_k_kjmol_nm2,
                        sample.sample.bias_energy_kjmol,
                        sample.sample.bias_force_kjmol_per_nm,
                        sample.sample.phase,
                    });
                if (sample.sample.bias_enabled) {
                    const bool abf_enabled =
                        sample.sample.bias_kind == hpcmd::core::BiasKind::kAbf;
                    stat_writers.at(sample.replica_index)->write_bias_state(
                        hpcmd::io::PstatBiasState{
                            sample.replica_index,
                            sample.temperature_index,
                            sample.walker_id,
                            sample.sample.step,
                            sample.sample.iteration,
                            sample.lambda_index,
                            sample.hamiltonian_state_id,
                            sample.sample.time_ps,
                            sample.target_temperature_k,
                            sample.lambda,
                            sample.sample.cv_kind,
                            sample.sample.bias_kind,
                            sample.sample.cv_chain,
                            sample.sample.cv_axis,
                            sample.sample.cv_center_nm,
                            sample.sample.bias_center_nm,
                            sample.sample.bias_half_width_nm,
                            sample.sample.bias_k_kjmol_nm2,
                            sample.sample.bias_energy_kjmol,
                            sample.sample.bias_force_kjmol_per_nm,
                            abf_enabled ? sample.sample.abf_histogram_bins : 0U,
                            abf_enabled ? sample.sample.abf_total_samples : 0U,
                            abf_enabled ? sample.sample.abf_range_min_nm : 0.0,
                            abf_enabled ? sample.sample.abf_range_max_nm : 0.0,
                            sample.sample.phase,
                        });
                    if (abf_enabled && sample.sample.abf_in_range) {
                        const double bin_min =
                            sample.sample.abf_range_min_nm +
                            static_cast<double>(sample.sample.abf_bin_index) *
                                sample.sample.abf_bin_width_nm;
                        const double bin_max =
                            std::min(sample.sample.abf_range_max_nm, bin_min + sample.sample.abf_bin_width_nm);
                        stat_writers.at(sample.replica_index)->write_abf_bin_state(
                            hpcmd::io::PstatAbfBinState{
                                sample.replica_index,
                                sample.temperature_index,
                                sample.walker_id,
                                sample.sample.step,
                                sample.sample.iteration,
                                sample.sample.alchemical_lambda_index,
                                sample.sample.alchemical_lambda_index,
                                sample.sample.time_ps,
                                sample.target_temperature_k,
                                sample.sample.alchemical_enabled ? sample.sample.alchemical_lambda_nb : 1.0,
                                sample.sample.cv_kind,
                                sample.sample.bias_kind,
                                sample.sample.cv_chain,
                                sample.sample.cv_axis,
                                sample.sample.abf_bin_index,
                                sample.sample.abf_bin_samples,
                                sample.sample.abf_total_samples,
                                sample.sample.abf_out_of_range_samples,
                                sample.sample.abf_histogram_bins,
                                run_config.abf.window_id,
                                run_config.abf.window_count,
                                sample.sample.cv_center_nm,
                                sample.sample.abf_range_min_nm,
                                sample.sample.abf_range_max_nm,
                                sample.sample.abf_bin_width_nm,
                                0.5 * (bin_min + bin_max),
                                bin_min,
                                bin_max,
                                sample.sample.abf_mean_force_kjmol_per_nm,
                                sample.sample.abf_force_m2,
                                sample.sample.bias_force_kjmol_per_nm,
                                sample.sample.phase,
                            });
                    }
                }
            }
            latest_frame_metadata.at(sample.replica_index) = hpcmd::io::PtrajFrameMetadata{
                0,
                thermo_phase_name(sample.sample.phase),
                sample.sample.iteration,
                sample.sample.step,
                sample.sample.time_ps,
                sample.replica_index,
                sample.temperature_index,
                sample.walker_id,
                sample.target_temperature_k,
            };
            performance.observe(sample.sample);
            progress.observe_remd(sample);
            status_reporter.observe_remd(sample);
        };

        const auto emit_reduced_potential_matrix =
            [&](const hpcmd::remd::ReducedPotentialMatrixBlockView& block) {
                if (!should_emit_periodic_record(block.step, statistics_interval_steps, target_total_steps)) {
                    return;
                }
                stat_writers.at(block.configuration_slot)->write_reduced_potential_matrix_block(
                    hpcmd::io::PstatReducedPotentialMatrixBlock{
                        block.step,
                        block.iteration,
                        block.sweep,
                        block.configuration_slot,
                        block.configuration_walker_id,
                        block.temperature_index,
                        block.lambda_index,
                        block.hamiltonian_state_id,
                        block.time_ps,
                        block.sampled_temperature_k,
                        block.sampled_lambda,
                        block.target_temperature_index,
                        block.target_lambda_index,
                        block.target_hamiltonian_state_id,
                        block.target_temperature_k,
                        block.target_lambda,
                        block.beta_mol_per_kj,
                        block.potential_kjmol,
                        block.reduced_potential,
                    });
            };

        write_remd_performance_probe(output_dir, model, run_config, target_total_steps);
        logger.info(
            "Performance review: " +
            (output_dir / "remd_performance_review.json").string() +
            " (running/provisional)");

        auto run_result =
            continuation == nullptr
                ? hpcmd::remd::run_remd(
                      model,
                      run_config,
                      emit_remd_sample,
                      [&](const hpcmd::remd::ExchangeAttempt& attempt) {
                          status_reporter.observe_exchange(attempt);
                          global_stat_writer.write_exchange_attempt(attempt);
                          if (write_attempt_reduced_potentials) {
                              global_stat_writer.write_reduced_potential_samples(attempt);
                          }
                      },
                      [&](const hpcmd::core::SoAState& state, std::size_t replica_index, std::size_t step, std::size_t iteration) {
                          if (should_emit_periodic_record(step, trajectory_interval_steps, target_total_steps)) {
                              auto metadata = latest_frame_metadata.at(replica_index);
                              metadata.phase = frame_phase_name(step, run_config.md.warmup_steps);
                              metadata.iteration = iteration;
                              metadata.step = step;
                              metadata.time_ps = static_cast<double>(step) * run_config.md.timestep_fs * 1.0e-3;
                              trajectory_writers.at(replica_index)->write_frame(state, metadata);
                              ++written_trajectory_frames;
                          }
                      },
                      write_checkpoint,
                      emit_reduced_potential_matrix)
                : hpcmd::remd::resume_remd(
                      model,
                      run_config,
                      *continuation,
                      emit_remd_sample,
                      [&](const hpcmd::remd::ExchangeAttempt& attempt) {
                          status_reporter.observe_exchange(attempt);
                          global_stat_writer.write_exchange_attempt(attempt);
                          if (write_attempt_reduced_potentials) {
                              global_stat_writer.write_reduced_potential_samples(attempt);
                          }
                      },
                      [&](const hpcmd::core::SoAState& state, std::size_t replica_index, std::size_t step, std::size_t iteration) {
                          if (!already_recovered(recovered_frame_steps.at(replica_index), step) &&
                              should_emit_periodic_record(step, trajectory_interval_steps, target_total_steps)) {
                              auto metadata = latest_frame_metadata.at(replica_index);
                              metadata.phase = frame_phase_name(step, run_config.md.warmup_steps);
                              metadata.iteration = iteration;
                              metadata.step = step;
                              metadata.time_ps = static_cast<double>(step) * run_config.md.timestep_fs * 1.0e-3;
                              trajectory_writers.at(replica_index)->write_frame(state, metadata);
                              ++written_trajectory_frames;
                          }
                      },
                      write_checkpoint,
                      emit_reduced_potential_matrix);
        run_result.trajectory_frames_written = written_trajectory_frames;
        progress.finish_success();
        status_reporter.finish_success();

        auto resource_report = resource_tracker.finish_success(0);
        performance.apply_to_report(
            resource_report,
            run_result.final_time_ps,
            run_result.segment_wall_seconds,
            run_result.replica_work_seconds,
            run_result.wave_idle_seconds,
            run_result.wave_idle_fraction);
        resource_report.remd_exchange_wall_seconds = run_result.exchange_wall_seconds;
        resource_report.remd_exchange_energy_only_seconds =
            run_result.exchange_energy_only_seconds;
        resource_report.remd_matrix_wall_seconds = run_result.matrix_wall_seconds;
        resource_report.remd_matrix_energy_only_seconds = run_result.matrix_energy_only_seconds;
        resource_report.remd_exchange_energy_evaluations = run_result.exchange_energy_evaluations;
        resource_report.remd_matrix_energy_evaluations = run_result.matrix_energy_evaluations;
        resource_report.remd_matrix_blocks = run_result.matrix_blocks_written;
        global_stat_writer.write_resource_report(resource_report);

        const std::size_t final_step = run_result.warmup_steps_completed + run_result.production_steps_completed;
        std::vector<std::filesystem::path> final_restart_paths;
        final_restart_paths.reserve(restart_relative_paths.size());
        for (const auto& base : restart_relative_paths) {
            final_restart_paths.push_back(restart_generation_path(base, final_step));
        }
        for (const auto& replica : run_result.replica_results) {
            trajectory_writers.at(replica.replica_index)->write_commit(
                hpcmd::io::PtrajCommitMetadata{
                    0,
                    0,
                    run_result.warmup_steps_completed,
                    run_result.production_steps_completed,
                    run_result.iterations_completed,
                    run_result.final_time_ps,
                    replica.replica_index,
                    replica.temperature_index,
                    replica.walker_id,
                    replica.target_temperature_k,
                    trajectory_writers.at(replica.replica_index)->previous_commit_offset(),
                    hpcmd::io::PtrajCommitKind::kFinalClose,
                },
                true);
            stat_writers.at(replica.replica_index)->write_commit(
                hpcmd::io::PstatCommitMetadata{
                    0,
                    0,
                    0,
                    0,
                    run_result.warmup_steps_completed,
                    run_result.production_steps_completed,
                    run_result.iterations_completed,
                    run_result.final_time_ps,
                    replica.replica_index,
                    replica.temperature_index,
                    replica.walker_id,
                    replica.target_temperature_k,
                    stat_writers.at(replica.replica_index)->previous_commit_offset(),
                    hpcmd::io::PstatCommitKind::kFinalClose,
                },
                true);
            hpcmd::io::write_restart_file(
                output_dir / final_restart_paths.at(replica.replica_index),
                model,
                run_config,
                replica.final_state,
                make_restart_metadata(
                    run_result.warmup_steps_completed,
                    run_result.production_steps_completed,
                    run_result.iterations_completed,
                    run_config.md.warmup_steps,
                    run_config.md.steps_per_iteration,
                    run_result.final_time_ps,
                    replica.final.temperature_k,
                    replica.target_temperature_k,
                    replica.final_rng_state,
                    replica.final_rng_stream));
        }
        for (auto& writer : trajectory_writers) {
            writer->close();
        }
        for (auto& writer : stat_writers) {
            writer->close();
        }
        const std::size_t cold_walker =
            run_result.walker_assignment.slot_to_walker().empty()
                ? 0U
                : run_result.walker_assignment.slot_to_walker().front();
        global_stat_writer.write_commit(
            hpcmd::io::PstatCommitMetadata{
                0,
                0,
                0,
                0,
                run_result.warmup_steps_completed,
                run_result.production_steps_completed,
                run_result.iterations_completed,
                run_result.final_time_ps,
                0,
                0,
                cold_walker,
                ladder.temperatures_k.empty() ? 0.0 : ladder.temperatures_k.front(),
                global_stat_writer.previous_commit_offset(),
                hpcmd::io::PstatCommitKind::kFinalClose,
            },
            true);
        global_stat_writer.close();

        manifest_files.replica_restarts = final_restart_paths;
        hpcmd::remd::write_remd_manifest(
            manifest_path,
            model,
            run_config,
            run_result,
            manifest_files);
        remove_stale_restart_generations(output_dir, restart_relative_paths, final_restart_paths);
        write_remd_performance_review(output_dir, model, run_config, run_result, resource_report);

        logger.info("Global statistics: " + global_stat_path.string());
        logger.info("Temperature-slot outputs: " + (output_dir / replica_output_directory_name(0)).string() + " ...");
        logger.info("Manifest: " + manifest_path.string());
        logger.info("Performance review: " + (output_dir / "remd_performance_review.json").string());
        logger.info("Run config: " + run_config_path.string());
        log_remd_result(run_result, logger);
        log_resource_report(resource_report, logger);
        return 0;
    } catch (const std::exception& exception) {
        progress.finish_success();
        status_reporter.finish_failure(exception.what());
        write_crash_dump(
            std::filesystem::path(arguments.output.directory),
            arguments,
            model,
            run_config,
            resource_context,
            progress.snapshot(),
            exception.what());
        logger.warning("Crash dump: " + (std::filesystem::path(arguments.output.directory) / "crash_dump.log").string());
        (void)resource_tracker.finish_failure(exception.what(), 1);
        throw;
    } catch (...) {
        progress.finish_success();
        status_reporter.finish_failure("Unknown failure");
        write_crash_dump(
            std::filesystem::path(arguments.output.directory),
            arguments,
            model,
            run_config,
            resource_context,
            progress.snapshot(),
            "Unknown failure");
        logger.warning("Crash dump: " + (std::filesystem::path(arguments.output.directory) / "crash_dump.log").string());
        (void)resource_tracker.finish_failure("Unknown failure", 1);
        throw;
    }
}

}  // namespace

std::string usage() {
    return Arguments{}.usage();
}

int run_cli(const Arguments& arguments, PrometheusLogger& logger) {
    Arguments session_arguments = arguments;
    if (session_arguments.command == CommandKind::kResume &&
        !session_arguments.interop.restart_path.empty()) {
        session_arguments.output.directory =
            effective_resume_output_directory(std::filesystem::path(session_arguments.interop.restart_path)).string();
    }
    PrometheusUI::print_logo();
    logger.begin_session(session_arguments.command_name(), session_arguments.build);
    session_arguments.log_summary(logger);
    log_scaffold_status(session_arguments, logger);

    auto run_config = arguments.make_run_config();
    if (!arguments.interop.fe_spec_path.empty()) {
        run_config.alchemical = hpcmd::fe::read_alchemical_spec(arguments.interop.fe_spec_path);
        if (run_config.remd.lambda_schedule_path.empty() &&
            run_config.alchemical.lambda_schedule_preset.starts_with("file:")) {
            run_config.remd.lambda_schedule_path =
                run_config.alchemical.lambda_schedule_preset.substr(std::string("file:").size());
        } else if (!run_config.alchemical.lambda_schedule_preset.starts_with("file:")) {
            run_config.remd.lambda_schedule_preset = run_config.alchemical.lambda_schedule_preset;
        }
    }
    if (hpcmd::fe::is_alchemical_ensemble(run_config.remd.ensemble) &&
        !run_config.alchemical.enabled) {
        throw std::runtime_error("Alchemical ensembles require -fe-spec transfer.pfespec.");
    }
    if (arguments.command == CommandKind::kInit) {
        if (arguments.interop.init_spec_path.empty()) {
            throw std::runtime_error("init requires -spec system.prom.");
        }
        if (arguments.interop.init_output_model_path.empty()) {
            throw std::runtime_error("init requires -out system.pmodel.");
        }
        auto spec = hpcmd::init::read_init_spec(arguments.interop.init_spec_path);
        if (!arguments.interop.forcefield_path.empty()) {
            spec.forcefield.param_file = arguments.interop.forcefield_path;
            if (spec.forcefield.name.empty()) {
                spec.forcefield.name = "custom_cg";
            }
        }
        const auto build_result =
            hpcmd::init::build_model_from_spec(spec, arguments.runtime.seed);
        if (!build_result.ok) {
            throw std::runtime_error(
                "Failed to build initial model from spec: " + build_result.report.message);
        }
        hpcmd::io::ModelJsonOptions json_options;
        json_options.source_spec_path = arguments.interop.init_spec_path;
        json_options.source_spec_hash =
            file_sha256_provenance(arguments.interop.init_spec_path);
        json_options.source_forcefield_path = spec.forcefield.param_file;
        json_options.init_report_json = hpcmd::init::init_report_json(build_result.report);
        hpcmd::io::write_model_bundle(
            arguments.interop.init_output_model_path,
            build_result.model,
            json_options);
        log_model_summary(build_result.model, logger);
        logger.section("Init");
        logger.key_value("Seed", build_result.report.seed);
        logger.key_value("Chain builder", build_result.report.chain_builder);
        logger.key_value("Placement mode", build_result.report.placement_mode);
        logger.key_value("Placement attempts", build_result.report.placement_attempts);
        if (build_result.report.placement_grid_side > 0) {
            logger.key_value("Placement grid side", build_result.report.placement_grid_side);
            logger.key_value("Placement spacing (nm)", build_result.report.placement_spacing_nm);
        }
        logger.key_value(
            "Init minimize steps",
            build_result.report.minimization_steps_completed);
        logger.key_value(
            "Init minimize converged",
            build_result.report.minimization_converged ? "yes" : "no");
        logger.key_value(
            "Initial potential (kJ/mol)",
            build_result.report.initial_potential_kjmol);
        logger.key_value(
            "Final potential (kJ/mol)",
            build_result.report.final_potential_kjmol);
        logger.key_value(
            "Final max force",
            build_result.report.final_max_force);
        logger.key_value("Final max overlap (nm)", build_result.report.final_max_overlap_nm);
        logger.info("Model: " + std::filesystem::path(arguments.interop.init_output_model_path).string());
        logger.info(
            "Model JSON: " +
            hpcmd::io::default_model_json_path(arguments.interop.init_output_model_path).string());
        return 0;
    }
    if (arguments.command == CommandKind::kRun) {
        const auto placement = hpcmd::exec::detect_placement_summary();
        apply_platform_auto_policy(run_config, placement, logger);
        hpcmd::core::resolve_runtime_simd_backend(run_config.runtime, "run");
        auto model =
            hpcmd::io::load_model_from_path(arguments.interop.model_dir, run_config.runtime);
        apply_particle_thread_cap(run_config, model.particle_count(), logger);
        log_execution_plan(run_config, logger);
        validate_solution_temperature_contract(model, run_config);
        if (run_config.alchemical.enabled) {
            hpcmd::fe::apply_alchemical_config_to_model(model, run_config.alchemical, false);
        }
        finalize_cv_bias_config_for_model(
            run_config,
            model,
            run_config.remd.replicas > 1U
                ? resolved_remd_statistics_interval_steps(run_config)
                : resolved_single_statistics_interval_steps(run_config));
        log_model_summary(model, logger);
        const auto execution_plan =
            hpcmd::exec::build_replica_execution_plan(run_config.runtime, run_config.remd);
        ResourceReportContext resource_context =
            make_resource_context(arguments, run_config, execution_plan, placement);
        if (run_config.remd.replicas > 1) {
            logger.info(
                "Running REMD: temperature-slot state-swap exchanges, "
                "per-slot .ptraj/stat.pstat/restart files, remd_global.pstat, remd_manifest.json, "
                "and team-parallel force/integrator stages are enabled.");
            return run_remd_command(
                arguments,
                model,
                run_config,
                resource_context,
                logger);
        }
        logger.warning(
            "Running single-replica MD at T_min because -replicas is 1.");
        return run_single_replica_command(
            arguments,
            model,
            run_config,
            resource_context,
            logger);
    }

    switch (arguments.command) {
        case CommandKind::kConvert:
            {
                if (arguments.interop.convert_input_source.empty()) {
                    throw std::runtime_error("convert requires -convert-in openmm_export or traj.ptraj.");
                }
                if (arguments.interop.convert_output_model_path.empty()) {
                    throw std::runtime_error("convert requires -convert-out output path.");
                }
                const std::filesystem::path convert_input(arguments.interop.convert_input_source);
                if (hpcmd::io::is_ptraj_path(convert_input)) {
                    if (arguments.interop.model_dir.empty()) {
                        throw std::runtime_error("convert ptraj->pdb requires -model system.pmodel.");
                    }
                    const auto model =
                        hpcmd::io::load_model_from_path(arguments.interop.model_dir, run_config.runtime);
                    log_model_summary(model, logger);
                    const auto result = hpcmd::interop::convert_ptraj_to_pdb(
                        model,
                        convert_input,
                        arguments.interop.convert_output_model_path,
                        hpcmd::interop::PtrajToPdbOptions{
                            arguments.interop.convert_begin_ps,
                            arguments.interop.convert_end_ps,
                            arguments.interop.convert_dt_ps,
                            arguments.analysis.pbc_mode,
                        });
                    logger.info("Converted PROMETHEUS .ptraj to multi-model PDB.");
                    log_ptraj_to_pdb_result(result, logger);
                    return 0;
                }
                hpcmd::interop::OpenMmConvertOptions convert_options;
                if (!arguments.interop.forcefield_path.empty()) {
                    convert_options.source_forcefield_path = arguments.interop.forcefield_path;
                }
                const auto result = hpcmd::interop::convert_openmm_export(
                    arguments.interop.convert_input_source,
                    arguments.interop.convert_output_model_path,
                    convert_options);
                logger.info("Converted OpenMM export to PROMETHEUS .pmodel bundle.");
                log_openmm_convert_result(result, logger);
                return 0;
            }
        case CommandKind::kAnalyze:
            {
                if (arguments.interop.model_dir.empty()) {
                    throw std::runtime_error("analyze requires -model system.pmodel.");
                }
                const bool has_abf_window_manifest =
                    !arguments.analysis.abf_window_manifest_path.empty();
                if (has_abf_window_manifest && arguments.analysis.suite != "abf-pmf") {
                    throw std::runtime_error("-abf-window-manifest requires -suite abf-pmf.");
                }
                if (arguments.interop.analyze_trajectory_path.empty() &&
                    arguments.interop.analyze_manifest_path.empty() &&
                    !has_abf_window_manifest) {
                    throw std::runtime_error(
                        "analyze requires -traj traj.ptraj, -manifest remd_manifest.json, or -abf-window-manifest abf_windows.csv.");
                }
                if (!arguments.interop.analyze_trajectory_path.empty() &&
                    !arguments.interop.analyze_manifest_path.empty()) {
                    throw std::runtime_error(
                        "analyze accepts either -traj or -manifest, not both together.");
                }
                auto model =
                    hpcmd::io::load_model_from_path(arguments.interop.model_dir, run_config.runtime);
                if (run_config.alchemical.enabled) {
                    hpcmd::fe::apply_alchemical_config_to_model(model, run_config.alchemical, false);
                }
                log_model_summary(model, logger);
                const auto options = make_analysis_options(arguments);
                const auto result =
                    has_abf_window_manifest &&
                            arguments.interop.analyze_manifest_path.empty() &&
                            arguments.interop.analyze_trajectory_path.empty()
                        ? hpcmd::analysis::analyze_single_trajectory(
                              model,
                              {},
                              arguments.output.directory,
                              options)
                        : !arguments.interop.analyze_manifest_path.empty()
                        ? hpcmd::analysis::analyze_remd_manifest(
                              model,
                              arguments.interop.analyze_manifest_path,
                              arguments.output.directory,
                              options)
                        : hpcmd::analysis::analyze_single_trajectory(
                              model,
                              arguments.interop.analyze_trajectory_path,
                              arguments.output.directory,
                              options);
                logger.section("Analyze");
                logger.key_value_string("Mode", result.remd ? "remd" : "single");
                logger.key_value("Frames", result.frames);
                logger.key_value("Replicas", result.replicas);
                logger.key_value_string("MBAR", result.wrote_mbar ? "written" : "skipped");
                logger.info("Analysis output: " + std::filesystem::path(arguments.output.directory).string());
                return 0;
            }
        case CommandKind::kTrajInfo:
            {
                if (arguments.interop.analyze_trajectory_path.empty()) {
                    throw std::runtime_error("traj-info requires -traj traj.ptraj.");
                }
                const std::filesystem::path trajectory_path(arguments.interop.analyze_trajectory_path);
                const auto inspection = hpcmd::io::inspect_ptraj(trajectory_path);
                if (!inspection.exists) {
                    throw std::runtime_error("PTRAJ file does not exist: " + trajectory_path.string());
                }

                logger.section("Trajectory");
                logger.key_value_string("Path", trajectory_path.string());
                logger.key_value_string("Format", "PROMETHEUS_TRAJECTORY");
                logger.key_value("Version", inspection.header.version);
                logger.key_value("Header region bytes", inspection.header.header_region_bytes);
                logger.key_value("Particle count", inspection.header.particle_count);
                logger.key_value("Plane stride floats", inspection.header.plane_stride_floats);
                logger.key_value("Plane stride bytes", inspection.header.plane_stride_bytes);
                logger.key_value("Frame payload bytes", inspection.header.frame_payload_bytes);
                logger.key_value("Frame record bytes", inspection.header.frame_record_total_bytes);
                logger.key_value_string(
                    "Role",
                    inspection.header.trajectory_role == hpcmd::io::PtrajRole::kRemdSlot ? "remd_slot" : "single");
                logger.key_value_string(
                    "Slot index",
                    inspection.header.slot_index.has_value()
                        ? std::to_string(*inspection.header.slot_index)
                        : "-");
                logger.key_value_string("Model", inspection.header.model_name);
                logger.key_value("Model fingerprint", inspection.header.model_fingerprint_u64);
                logger.key_value("Timestep (fs)", inspection.header.timestep_fs);
                logger.key_value("Save interval", inspection.header.save_interval_steps);
                logger.key_value_string("Build", inspection.header.build);
                logger.key_value_string("Created UTC", inspection.header.created_at_utc);

                logger.section("Integrity");
                logger.key_value("File size bytes", inspection.file_size_bytes);
                logger.key_value("Payload begin offset", inspection.payload_begin_offset);
                logger.key_value("Last valid record end", inspection.last_valid_record_end_offset);
                logger.key_value("Dirty tail bytes", inspection.dirty_tail_bytes);
                logger.key_value_string("Recoverable", inspection.recoverable ? "yes" : "no");
                logger.key_value_string("Clean close", inspection.clean_close ? "yes" : "no");

                if (inspection.last_commit.has_value()) {
                    logger.section("Last Commit");
                    logger.key_value("Commit index", inspection.last_commit->commit_index);
                    logger.key_value("Committed frame count", inspection.last_commit->committed_frame_count);
                    logger.key_value("Warmup completed", inspection.last_commit->warmup_steps_completed);
                    logger.key_value("Production completed", inspection.last_commit->production_steps_completed);
                    logger.key_value("Iterations completed", inspection.last_commit->iterations_completed);
                    logger.key_value("Time (ps)", inspection.last_commit->time_ps);
                    logger.key_value("Replica slot", inspection.last_commit->replica_slot);
                    logger.key_value("Temperature index", inspection.last_commit->temperature_index);
                    logger.key_value("Walker id", inspection.last_commit->walker_id);
                    logger.key_value("Target temperature (K)", inspection.last_commit->target_temperature_k);
                    logger.key_value_string(
                        "Commit kind",
                        inspection.last_commit->commit_kind == hpcmd::io::PtrajCommitKind::kFinalClose
                            ? "final_close"
                            : "periodic");
                }
                if (inspection.dirty_tail_bytes > 0 && inspection.recoverable) {
                    logger.warning("Dirty tail is recoverable by truncating to the last valid COMMIT.");
                }
                return 0;
            }
        case CommandKind::kStatInfo:
            {
                if (arguments.interop.analyze_statistics_path.empty()) {
                    throw std::runtime_error("stat-info requires -stat stat.pstat.");
                }
                const std::filesystem::path stat_path(arguments.interop.analyze_statistics_path);
                const auto inspection = hpcmd::io::inspect_pstat(stat_path);
                if (!inspection.exists) {
                    throw std::runtime_error("PSTAT file does not exist: " + stat_path.string());
                }

                logger.section("Statistics");
                logger.key_value_string("Path", stat_path.string());
                logger.key_value_string("Format", "PROMETHEUS_STATISTICS");
                logger.key_value("Version", inspection.header.version);
                logger.key_value_string(
                    "Format mode",
                    pstat_format_name(inspection.header.storage.format));
                logger.key_value_string(
                    "Compression mode",
                    pstat_compression_name(inspection.header.storage.compression));
                logger.key_value("Header region bytes", inspection.header.header_region_bytes);
                logger.key_value_string(
                    "Role",
                    inspection.header.role == hpcmd::io::PstatRole::kRemdSlot
                        ? "remd_slot"
                        : (inspection.header.role == hpcmd::io::PstatRole::kRemdGlobal
                               ? "remd_global"
                               : "single"));
                logger.key_value_string(
                    "Slot index",
                    inspection.header.slot_index.has_value()
                        ? std::to_string(*inspection.header.slot_index)
                        : "-");
                logger.key_value_string("Model", inspection.header.model_name);
                logger.key_value("Model fingerprint", inspection.header.model_fingerprint_u64);
                logger.key_value_string("Command", inspection.header.command);
                logger.key_value("Timestep (fs)", inspection.header.timestep_fs);
                logger.key_value("Checkpoint interval", inspection.header.checkpoint_interval_steps);
                logger.key_value("Thermo sample interval", inspection.header.thermo_sample_interval);
                logger.key_value("Replicas", inspection.header.replicas);
                logger.key_value_string("Build", inspection.header.build);
                logger.key_value_string("Created UTC", inspection.header.created_at_utc);

                logger.section("Integrity");
                logger.key_value("File size bytes", inspection.file_size_bytes);
                logger.key_value("Payload begin offset", inspection.payload_begin_offset);
                logger.key_value("Last valid record end", inspection.last_valid_record_end_offset);
                logger.key_value("Dirty tail bytes", inspection.dirty_tail_bytes);
                logger.key_value_string("Recoverable", inspection.recoverable ? "yes" : "no");
                logger.key_value_string("Clean close", inspection.clean_close ? "yes" : "no");
                logger.key_value("Chunk count", inspection.chunk_count);
                logger.key_value("Chunk compressed/stored bytes", inspection.chunk_stored_bytes);
                logger.key_value("Chunk uncompressed bytes", inspection.chunk_uncompressed_bytes);
                logger.key_value(
                    "Chunk compression ratio",
                    inspection.chunk_uncompressed_bytes == 0U
                        ? 1.0
                        : static_cast<double>(inspection.chunk_stored_bytes) /
                              static_cast<double>(inspection.chunk_uncompressed_bytes));

                if (inspection.last_commit.has_value()) {
                    logger.section("Last Commit");
                    logger.key_value("Commit index", inspection.last_commit->commit_index);
                    logger.key_value("Thermo samples", inspection.last_commit->thermo_samples_committed);
                    logger.key_value("Exchange attempts", inspection.last_commit->exchange_attempts_committed);
                    logger.key_value("Reduced potentials", inspection.last_commit->reduced_potentials_committed);
                    logger.key_value(
                        "Reduced-potential matrix blocks",
                        inspection.last_commit->reduced_potential_matrix_blocks_committed);
                    logger.key_value("Force term samples", inspection.last_commit->force_term_samples_committed);
                    logger.key_value("Alchemical samples", inspection.last_commit->alchemical_samples_committed);
                    logger.key_value("CV samples", inspection.last_commit->cv_samples_committed);
                    logger.key_value("Bias states", inspection.last_commit->bias_states_committed);
                    logger.key_value("ABF bin states", inspection.last_commit->abf_bin_states_committed);
                    logger.key_value("Chunks", inspection.last_commit->chunks_committed);
                    logger.key_value(
                        "Chunk uncompressed bytes",
                        inspection.last_commit->chunk_uncompressed_bytes_committed);
                    logger.key_value(
                        "Chunk compressed/stored bytes",
                        inspection.last_commit->chunk_stored_bytes_committed);
                    logger.key_value("Resource reports", inspection.last_commit->resource_reports_committed);
                    logger.key_value("Warmup completed", inspection.last_commit->warmup_steps_completed);
                    logger.key_value("Production completed", inspection.last_commit->production_steps_completed);
                    logger.key_value("Iterations completed", inspection.last_commit->iterations_completed);
                    logger.key_value("Time (ps)", inspection.last_commit->time_ps);
                    logger.key_value("Replica slot", inspection.last_commit->replica_slot);
                    logger.key_value("Temperature index", inspection.last_commit->temperature_index);
                    logger.key_value("Walker id", inspection.last_commit->walker_id);
                    logger.key_value("Target temperature (K)", inspection.last_commit->target_temperature_k);
                    logger.key_value_string(
                        "Commit kind",
                        inspection.last_commit->commit_kind == hpcmd::io::PstatCommitKind::kFinalClose
                            ? "final_close"
                            : "periodic");
                }
                if (inspection.dirty_tail_bytes > 0 && inspection.recoverable) {
                    logger.warning("Dirty tail is recoverable by truncating to the last valid COMMIT.");
                }
                return 0;
            }
        case CommandKind::kValidate:
            {
                if (arguments.interop.reference_path.empty()) {
                    throw std::runtime_error("validate requires -reference openmm_reference.csv or JSON reference.");
                }
                const auto model =
                    hpcmd::io::load_model_from_path(arguments.interop.model_dir, run_config.runtime);
                log_model_summary(model, logger);
                const auto validation = hpcmd::interop::validate_openmm_reference(
                    model,
                    arguments.interop.reference_path);
                log_openmm_validation_result(validation, logger);
                return validation.ok ? 0 : 2;
            }
        case CommandKind::kInit:
            return 0;
        case CommandKind::kRun:
            return 0;
        case CommandKind::kResume:
            hpcmd::core::resolve_runtime_simd_backend(run_config.runtime, "resume");
            {
                if (arguments.interop.restart_path.empty()) {
                    throw std::runtime_error("resume requires -restart restart.bin or -restart remd_manifest.json.");
                }

                auto model =
                    hpcmd::io::load_model_from_path(arguments.interop.model_dir, run_config.runtime);
                if (run_config.alchemical.enabled) {
                    hpcmd::fe::apply_alchemical_config_to_model(model, run_config.alchemical, false);
                }
                const std::filesystem::path restart_input(arguments.interop.restart_path);

                if (is_remd_manifest_input(restart_input)) {
                    const auto manifest =
                        hpcmd::remd::read_remd_manifest(restart_input, model);
                    Arguments effective_arguments = arguments;
                    effective_arguments.output.directory = manifest.base_directory.string();
                    if (std::filesystem::path(arguments.output.directory) != manifest.base_directory) {
                        logger.warning(
                            "Resume appends REMD output in place in the manifest directory; -out is ignored for native .ptraj/.pstat resume.");
                    } else {
                        logger.info("Resume will append REMD output in place in: " + manifest.base_directory.string());
                    }

                    hpcmd::core::RunConfig resume_run_config = run_config;
                    resume_run_config.remd.replicas = manifest.replicas;
                    resume_run_config.md.warmup_steps = manifest.target_warmup_steps;
                    resume_run_config.md.steps_per_iteration = manifest.steps_per_iteration;
                    resume_run_config.md.timestep_fs = manifest.timestep_fs;
                    resume_run_config.md.collision_rate_ps = manifest.collision_rate_ps;
                    resume_run_config.cv = manifest.cv;
                    resume_run_config.bias = manifest.bias;
                    resume_run_config.abf = manifest.abf;
                    resume_run_config.remd.lambda_schedule_path = manifest.lambda_schedule_path;
                    resume_run_config.remd.lambda_schedule_preset = manifest.lambda_schedule_preset;
                    resume_run_config.remd.lambda_schedule_hash = manifest.lambda_schedule_hash;
                    resume_run_config.remd.resolved_lambda_states = manifest.resolved_lambda_states;
                    if (!manifest.temperatures_k.empty()) {
                        resume_run_config.remd.t_min_k = manifest.temperatures_k.front();
                        resume_run_config.remd.t_max_k = manifest.temperatures_k.back();
                    }
                    logger.info(
                        "REMD manifest overrides resume config for replica count, ladder, timestep, "
                        "collision rate, warmup checkpoint, and steps/iteration.");

                    hpcmd::remd::RemdContinuationState continuation;
                    continuation.warmup_steps_completed = manifest.warmup_steps_completed;
                    continuation.production_steps_completed = manifest.production_steps_completed;
                    continuation.iterations_completed = manifest.iterations_completed;
                    continuation.time_ps = manifest.time_ps;
                    continuation.exchange_rng_state = manifest.exchange_rng_state;
                    continuation.exchange_rng_stream = manifest.exchange_rng_stream;
                    continuation.slot_to_walker = manifest.slot_to_walker;
                    continuation.walker_to_slot = manifest.walker_to_slot;
                    continuation.replicas.reserve(manifest.replica_records.size());

                    for (const auto& record : manifest.replica_records) {
                        const std::filesystem::path replica_restart =
                            record.restart.is_absolute()
                                ? record.restart
                                : manifest.base_directory / record.restart;
                        auto payload = hpcmd::io::read_restart_file(replica_restart, model);

                        if (!nearly_equal(payload.timestep_fs, manifest.timestep_fs)) {
                            throw std::runtime_error("Replica restart timestep does not match REMD manifest.");
                        }
                        if (!nearly_equal(payload.collision_rate_ps, manifest.collision_rate_ps)) {
                            throw std::runtime_error("Replica restart collision rate does not match REMD manifest.");
                        }
                        if (payload.metadata.warmup_steps_completed != manifest.warmup_steps_completed ||
                            payload.metadata.production_steps_completed != manifest.production_steps_completed ||
                            payload.metadata.iterations_completed != manifest.iterations_completed) {
                            throw std::runtime_error("Replica restart progress does not match REMD manifest.");
                        }
                        if (payload.metadata.rng_state != record.rng_state ||
                            payload.metadata.rng_stream != record.rng_stream) {
                            throw std::runtime_error("Replica restart RNG state does not match REMD manifest.");
                        }
                        if (payload.metadata.steps_per_iteration > 0 &&
                            payload.metadata.steps_per_iteration != manifest.steps_per_iteration) {
                            throw std::runtime_error("Replica restart steps/iteration does not match REMD manifest.");
                        }
                        if (payload.metadata.target_warmup_steps > 0 &&
                            payload.metadata.target_warmup_steps != manifest.target_warmup_steps) {
                            throw std::runtime_error("Replica restart target warmup does not match REMD manifest.");
                        }
                        if (payload.metadata.target_temperature_k > 0.0 &&
                            !nearly_equal(payload.metadata.target_temperature_k, record.target_temperature_k)) {
                            throw std::runtime_error("Replica restart target temperature does not match REMD manifest.");
                        }

                        hpcmd::remd::RemdReplicaContinuationState replica;
                        replica.replica_index = record.replica_index;
                        replica.temperature_index = record.temperature_index;
                        replica.walker_id = record.walker_id;
                        replica.target_temperature_k = record.target_temperature_k;
                        replica.state = std::move(payload.state);
                        replica.rng_state = record.rng_state;
                        replica.rng_stream = record.rng_stream;
                        if (resume_run_config.bias.kind == hpcmd::core::BiasKind::kAbf) {
                            const std::filesystem::path replica_statistics =
                                record.statistics.is_absolute()
                                    ? record.statistics
                                    : manifest.base_directory / record.statistics;
                            const auto restored_abf = load_restored_abf_state(replica_statistics);
                            replica.abf_bins = restored_abf.bins;
                            replica.abf_total_samples = restored_abf.total_samples;
                            replica.abf_out_of_range_samples = restored_abf.out_of_range_samples;
                        }
                        continuation.replicas.push_back(std::move(replica));
                    }

                    const auto placement = hpcmd::exec::detect_placement_summary();
                    apply_platform_auto_policy(resume_run_config, placement, logger);
                    apply_particle_thread_cap(resume_run_config, model.particle_count(), logger);
                    hpcmd::core::resolve_runtime_simd_backend(resume_run_config.runtime, "resume");
                    finalize_cv_bias_config_for_model(
                        resume_run_config,
                        model,
                        resolved_remd_statistics_interval_steps(resume_run_config));
                    const auto execution_plan =
                        hpcmd::exec::build_replica_execution_plan(
                            resume_run_config.runtime,
                            resume_run_config.remd);
                    log_execution_plan(resume_run_config, logger);
                    log_model_summary(model, logger);
                    ResourceReportContext resource_context =
                        make_resource_context(effective_arguments, resume_run_config, execution_plan, placement);

                    logger.info("REMD manifest input: " + restart_input.string());
                    logger.key_value("REMD restart replicas", continuation.replicas.size());
                    logger.key_value("REMD restart warmup done", continuation.warmup_steps_completed);
                    logger.key_value("REMD restart production done", continuation.production_steps_completed);
                    logger.key_value("REMD restart iterations done", continuation.iterations_completed);
                    logger.key_value("REMD restart time (ps)", continuation.time_ps);

                    return run_remd_command(
                        effective_arguments,
                        model,
                        resume_run_config,
                        resource_context,
                        logger,
                        &continuation);
                }

                Arguments effective_arguments = arguments;
                const std::filesystem::path resume_output_dir = effective_resume_output_directory(restart_input);
                effective_arguments.output.directory = resume_output_dir.string();
                if (std::filesystem::path(arguments.output.directory) != resume_output_dir) {
                    logger.warning(
                        "Resume appends single-replica output in place beside restart.bin; -out is ignored for native .ptraj/.pstat resume.");
                } else {
                    logger.info("Resume will append single-replica output in place in: " + resume_output_dir.string());
                }

                const auto placement = hpcmd::exec::detect_placement_summary();
                apply_platform_auto_policy(run_config, placement, logger);
                apply_particle_thread_cap(run_config, model.particle_count(), logger);
                hpcmd::core::resolve_runtime_simd_backend(run_config.runtime, "resume");
                finalize_cv_bias_config_for_model(
                    run_config,
                    model,
                    resolved_single_statistics_interval_steps(run_config));
                const auto execution_plan =
                    hpcmd::exec::build_replica_execution_plan(run_config.runtime, run_config.remd);
                log_execution_plan(run_config, logger);
                log_model_summary(model, logger);
                auto payload =
                    hpcmd::io::read_restart_file(restart_input, model);

                if (!nearly_equal(payload.timestep_fs, run_config.md.timestep_fs)) {
                    throw std::runtime_error("Restart timestep does not match the requested run config.");
                }
                if (!nearly_equal(payload.collision_rate_ps, run_config.md.collision_rate_ps)) {
                    throw std::runtime_error("Restart collision rate does not match the requested run config.");
                }
                if (payload.metadata.steps_per_iteration > 0 &&
                    payload.metadata.steps_per_iteration != run_config.md.steps_per_iteration) {
                    throw std::runtime_error("Restart steps/iteration does not match the requested run config.");
                }
                if (payload.metadata.target_warmup_steps > 0 &&
                    payload.metadata.target_warmup_steps != run_config.md.warmup_steps) {
                    throw std::runtime_error("Restart warmup target does not match the requested run config.");
                }
                if (payload.metadata.target_temperature_k > 0.0 &&
                    !nearly_equal(payload.metadata.target_temperature_k, run_config.remd.t_min_k)) {
                    throw std::runtime_error("Restart target temperature does not match the requested run config.");
                }

                hpcmd::md::SingleReplicaContinuationState continuation;
                continuation.state = std::move(payload.state);
                continuation.warmup_steps_completed = payload.metadata.warmup_steps_completed;
                continuation.production_steps_completed = payload.metadata.production_steps_completed;
                continuation.iterations_completed = payload.metadata.iterations_completed;
                continuation.time_ps = payload.metadata.time_ps;
                continuation.rng_state = payload.metadata.rng_state;
                continuation.rng_stream = payload.metadata.rng_stream;
                if (run_config.bias.kind == hpcmd::core::BiasKind::kAbf) {
                    const auto restored_abf =
                        load_restored_abf_state(resume_output_dir / run_config.output.statistics_name);
                    continuation.abf_bins = restored_abf.bins;
                    continuation.abf_total_samples = restored_abf.total_samples;
                    continuation.abf_out_of_range_samples = restored_abf.out_of_range_samples;
                }

                ResourceReportContext resource_context =
                    make_resource_context(effective_arguments, run_config, execution_plan, placement);

                logger.info("Restart input: " + arguments.interop.restart_path);
                logger.key_value("Restart warmup done", continuation.warmup_steps_completed);
                logger.key_value("Restart production done", continuation.production_steps_completed);
                logger.key_value("Restart iterations done", continuation.iterations_completed);
                logger.key_value("Restart time (ps)", continuation.time_ps);

                return run_single_replica_command(
                    effective_arguments,
                    model,
                    run_config,
                    resource_context,
                    logger,
                    &continuation);
            }
        case CommandKind::kUnknown:
        default:
            logger.warning("No command selected. Showing usage.");
            std::cout << usage();
            return 1;
    }
}

}  // namespace hpcmd::app
