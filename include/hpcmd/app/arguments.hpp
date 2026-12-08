#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

#include "hpcmd/core/pbc.hpp"
#include "hpcmd/core/run_config.hpp"
#include "hpcmd/core/version.hpp"

namespace hpcmd::app {

class PrometheusLogger;

enum class CommandKind {
    kUnknown,
    kInit,
    kConvert,
    kRun,
    kResume,
    kValidate,
    kAnalyze,
    kTrajInfo,
    kStatInfo,
};

struct MdArgs {
    double timestep_fs = 0.5;
    double collision_rate_ps = 5.0;
    double warmup_collision_rate_ps = 0.0;
    hpcmd::core::IntegratorKind integrator = hpcmd::core::IntegratorKind::kLangevin;
    hpcmd::core::InitialVelocityKind initial_velocities =
        hpcmd::core::InitialVelocityKind::kMaxwellBoltzmann;
    hpcmd::core::MinimizerKind minimizer = hpcmd::core::MinimizerKind::kSteepestDescent;
    hpcmd::core::MdFastMode fast_mode = hpcmd::core::MdFastMode::kAuto;
    hpcmd::core::ForceAccumulationMode force_accumulation =
        hpcmd::core::ForceAccumulationMode::kAuto;
    hpcmd::core::ForceReductionPolicy reduction_policy =
        hpcmd::core::ForceReductionPolicy::kAuto;
    double force_buffer_touch_threshold = 0.65;
    hpcmd::core::PairlistMode pairlist_mode = hpcmd::core::PairlistMode::kAuto;
    double pairlist_skin_nm = 0.30;
    hpcmd::core::DebyeExpMode debye_exp_mode = hpcmd::core::DebyeExpMode::kAuto;
    std::size_t finite_check_interval_steps = 1000;
    bool finite_check_interval_user_set = false;
    std::size_t warmup_steps = 100000;
    std::size_t steps_per_iteration = 2000;
    std::size_t checkpoint_interval_steps = 200000;
    std::size_t minimize_steps = 5000;
    double minimize_max_displacement_nm = 0.005;
    double minimize_force_tolerance = 10.0;
};

struct RemdArgs {
    std::size_t replicas = 24;
    std::size_t iterations = 125000;
    double t_min_k = 275.0;
    double t_max_k = 450.0;
    hpcmd::core::EnsembleKind ensemble = hpcmd::core::EnsembleKind::kTemperatureRemd;
    hpcmd::core::ExchangeMode exchange_mode = hpcmd::core::ExchangeMode::kTemperature;
};

struct OutputArgs {
    std::string directory = ".";
    std::string trajectory_name = "traj.ptraj";
    std::size_t trajectory_interval_steps = 0;
    bool trajectory_velocities = false;
    std::string frame_index_name = "frame_index.csv";
    std::string restart_name = "restart.bin";
    std::string statistics_name = "stat.pstat";
    std::size_t statistics_interval_steps = 0;
    std::string global_statistics_name = "remd_global.pstat";
    hpcmd::core::PstatFormatPreference pstat_format = hpcmd::core::PstatFormatPreference::kV2;
    hpcmd::core::PstatCompressionCodec pstat_compression = hpcmd::core::PstatCompressionCodec::kAuto;
    std::string exchange_log_name = "exchange_log.csv";
    std::string thermo_log_name = "thermo_log.csv";
    std::string resource_log_name = "resource_log.csv";
    std::string log_name = "prometheus.log";
    std::size_t status_log_interval_steps = 0;
    bool terminal_progress = true;
    double terminal_progress_interval_percent = 0.1;
};

struct CvArgs {
    hpcmd::core::RuntimeCvKind kind = hpcmd::core::RuntimeCvKind::kOff;
    std::size_t chain = 0;
    bool chain_user_set = false;
    char axis = 'z';
    double center_nm = 0.0;
    std::size_t stride_steps = 0;
    bool stride_user_set = false;
};

struct BiasArgs {
    hpcmd::core::BiasKind kind = hpcmd::core::BiasKind::kOff;
    double k_kjmol_nm2 = 0.0;
    double center_nm = 0.0;
    double half_width_nm = 0.0;
};

struct InteropArgs {
    std::string model_dir{"model.pmodel"};
    std::string init_spec_path{};
    std::string forcefield_path{};
    std::string init_output_model_path{"model.pmodel"};
    std::string config_path{};
    std::string restart_path{};
    std::string reference_path{};
    std::string analyze_trajectory_path{};
    std::string analyze_statistics_path{};
    std::string analyze_manifest_path{};
    std::string dilute_manifest_path{};
    std::string arg_file{"arg.in"};
    std::string convert_input_source{};
    std::string convert_output_model_path{"model.pmodel"};
    std::string lambda_schedule_path{};
    std::string fe_spec_path{};
    double convert_begin_ps = 0.0;
    double convert_end_ps = -1.0;
    double convert_dt_ps = 0.0;
};

struct AnalysisArgs {
    std::string suite{"default"};
    std::string observables{};
    std::string distance_probes{};
    std::string abf_window_manifest_path{};
    std::size_t density_bins = 64;
    std::size_t diffusion_max_lag_frames = 256;
    std::size_t cv_blocks = 10;
    std::size_t mbar_target_points = 200;
    std::size_t mbar_bootstraps = 0;
    std::size_t mbar_stride = 1;
    std::size_t mbar_max_iterations = 10000;
    std::size_t mbar_acceleration_depth = 5;
    double mbar_tolerance = 1.0e-8;
    double mbar_start_ps = 0.0;
    double mbar_end_ps = -1.0;
    std::string cv_energy_source{"total"};
    double begin_ps = 0.0;
    double end_ps = -1.0;
    double dt_ps = 0.0;
    bool thermo_only = false;
    std::string phase_mode{};
    hpcmd::core::PbcMode pbc_mode = hpcmd::core::PbcMode::kWholeWrap;
};

struct RuntimeArgs {
    std::size_t worker_threads = 1;
    std::size_t threads_per_replica = 1;
    std::size_t max_active_replicas = 0;
    std::size_t min_particles_per_thread = hpcmd::core::kDefaultMinParticlesPerThread;
    bool require_avx2 = true;
    bool pin_threads = false;
    bool first_touch_initialize = true;
    hpcmd::core::ThreadPlacementPolicy thread_placement =
        hpcmd::core::ThreadPlacementPolicy::kCompact;
    hpcmd::core::MemoryPlacementPolicy memory_placement =
        hpcmd::core::MemoryPlacementPolicy::kFirstTouchPerTeam;
    hpcmd::core::RuntimePlatformPolicy platform_policy =
        hpcmd::core::RuntimePlatformPolicy::kAuto;
    hpcmd::core::SimdBackendPreference simd_backend =
        hpcmd::core::SimdBackendPreference::kAvx2;
    std::uint64_t seed = 0xC0FFEEULL;
};

class Arguments {
public:
    CommandKind command = CommandKind::kUnknown;
    bool show_help = false;

    MdArgs md;
    RemdArgs remd;
    AnalysisArgs analysis;
    OutputArgs output;
    CvArgs cv;
    BiasArgs bias;
    hpcmd::core::AbfConfig abf;
    InteropArgs interop;
    RuntimeArgs runtime;
    std::string build{std::string(hpcmd::core::kProjectBuildNumber)};

    int parse_arguments(int argc, char** argv);
    int parse_arg_file(const std::string& path = {});
    int post_process();

    [[nodiscard]] std::string usage() const;
    [[nodiscard]] std::string command_name() const;
    [[nodiscard]] hpcmd::core::RunConfig make_run_config() const;
    [[nodiscard]] std::filesystem::path default_log_path() const;
    [[nodiscard]] std::filesystem::path default_resource_log_path() const;
    void log_summary(PrometheusLogger& logger) const;

private:
    enum class ParseSource {
        kCli,
        kArgFile,
    };

    int parse_arg_file_internal(const std::string& path, bool finalize);

    int apply_option(
        const std::string& option,
        const std::string* next_value,
        ParseSource source,
        bool may_consume_next,
        bool* consumed_next);

    static std::string trim(std::string text);
    static std::string lowercase(std::string text);
    static bool parse_bool_token(std::string_view text, bool default_value = true);
    static std::string placement_policy_name(hpcmd::core::ThreadPlacementPolicy policy);
    static std::string simd_backend_name(hpcmd::core::SimdBackendPreference preference);
    static std::string platform_policy_name(hpcmd::core::RuntimePlatformPolicy policy);
};

}  // namespace hpcmd::app
