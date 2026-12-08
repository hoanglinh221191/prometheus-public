#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "hpcmd/core/simd.hpp"

namespace hpcmd::core {

enum class ThreadPlacementPolicy {
    kNone,
    kCompact,
    kNumaLocalReplicaTeams,
};

enum class MemoryPlacementPolicy {
    kDefault,
    kFirstTouchPerTeam,
};

enum class RuntimePlatformPolicy {
    kAuto,
    kGeneric,
    kAmdEpyc,
};

enum class IntegratorKind {
    kLangevin,
    kVelocityVerletNve,
    kDeterministicNvt,
};

// Velocities at the start of a new run (never on resume).
enum class InitialVelocityKind {
    kMaxwellBoltzmann,  // seeded draw at each slot's target temperature
    kZero,              // start at 0 K and let the thermostat heat the system
};

enum class MinimizerKind {
    kSteepestDescent,
    kFire,
};

enum class MdFastMode {
    kAuto,
    kOff,
    kAggressive,
};

enum class ForceAccumulationMode {
    kAuto,
    kLocalFull,
    kTouched,
    kColoredDirect,
};

enum class ForceReductionPolicy {
    kAuto,
    kFull,
    kTouched,
    kHierarchical,
};

enum class PairlistMode {
    kAuto,
    kLegacy,
};

enum class DebyeExpMode {
    kAuto,
    kStd,
    kLut,
};

enum class PstatFormatPreference {
    kV1,
    kV2,
};

enum class PstatCompressionCodec {
    kOff,
    kAuto,
    kLz4,
};

enum class EnsembleKind {
    kSingle,
    kTemperatureRemd,
    kHamiltonianRemd,
    kRest2,
    kTemperatureLambdaRemd,
    kAlchemicalHrex,
    kExpandedAlchemy,
    kTemperatureLambdaAlchemy,
};

enum class ExchangeMode {
    kTemperature,
    kHamiltonian,
    kMixed,
};

enum class RuntimeCvKind : std::uint32_t {
    kOff = 0,
    kChainComAxis = 1,
    kChainDistanceSlabCenter = 2,
    kChainDistanceClusterCom = 3,
    kChainContacts = 4,
    kChainRg = 5,
};

enum class BiasKind : std::uint32_t {
    kOff = 0,
    kHarmonic = 1,
    kFlatBottom = 2,
    kAbf = 3,
};

// Below ~250 particles per worker, extra Langevin team workers cost more in
// barriers and force reduction than they save in pair work.
inline constexpr std::size_t kDefaultMinParticlesPerThread = 256;

struct RuntimeConfig {
    std::size_t worker_threads = 1;
    std::size_t threads_per_replica = 1;
    std::size_t max_active_replicas = 0;
    // Caps threads_per_replica at particle_count / this value; 0 disables the cap.
    std::size_t min_particles_per_thread = kDefaultMinParticlesPerThread;
    bool require_avx2 = true;
    bool pin_threads = false;
    bool first_touch_initialize = true;
    ThreadPlacementPolicy thread_placement = ThreadPlacementPolicy::kCompact;
    MemoryPlacementPolicy memory_placement = MemoryPlacementPolicy::kFirstTouchPerTeam;
    RuntimePlatformPolicy platform_policy = RuntimePlatformPolicy::kAuto;
    SimdBackendPreference simd_backend = SimdBackendPreference::kAvx2;
    ResolvedSimdBackend resolved_simd_backend = ResolvedSimdBackend::kAvx2;
    std::uint64_t seed = 0xC0FFEEULL;
};

struct MdConfig {
    double timestep_fs = 0.5;
    double collision_rate_ps = 5.0;
    // Langevin friction during warmup; <= 0 uses collision_rate_ps. A strong warmup
    // thermostat equilibrates the start before low-friction production dynamics.
    double warmup_collision_rate_ps = 0.0;
    IntegratorKind integrator = IntegratorKind::kLangevin;
    InitialVelocityKind initial_velocities = InitialVelocityKind::kMaxwellBoltzmann;
    MinimizerKind minimizer = MinimizerKind::kSteepestDescent;
    MdFastMode fast_mode = MdFastMode::kAuto;
    ForceAccumulationMode force_accumulation = ForceAccumulationMode::kAuto;
    ForceReductionPolicy reduction_policy = ForceReductionPolicy::kAuto;
    double force_buffer_touch_threshold = 0.65;
    PairlistMode pairlist_mode = PairlistMode::kAuto;
    double pairlist_skin_nm = 0.30;
    DebyeExpMode debye_exp_mode = DebyeExpMode::kAuto;
    std::size_t finite_check_interval_steps = 1000;
    std::size_t warmup_steps = 100000;
    std::size_t steps_per_iteration = 2000;
    // Every checkpoint fsyncs every output file and rewrites every restart, so it stays rare.
    std::size_t checkpoint_interval_steps = 200000;
    // init already minimizes to its spec tolerance (often 500), so the run-start
    // minimization needs a tighter one to remove residual overlap strain.
    std::size_t minimize_steps = 5000;
    double minimize_max_displacement_nm = 0.005;
    double minimize_force_tolerance = 10.0;
};

[[nodiscard]] inline double warmup_collision_rate_ps(const MdConfig& md) noexcept {
    return md.warmup_collision_rate_ps > 0.0 ? md.warmup_collision_rate_ps : md.collision_rate_ps;
}

struct AlchemicalLambdaState {
    std::size_t id = 0;
    double progress_lambda = 1.0;
    double lambda_elec = 1.0;
    double lambda_nb = 1.0;
};

struct RemdConfig {
    std::size_t replicas = 24;
    std::size_t iterations = 125000;
    double t_min_k = 275.0;
    double t_max_k = 450.0;
    EnsembleKind ensemble = EnsembleKind::kTemperatureRemd;
    ExchangeMode exchange_mode = ExchangeMode::kTemperature;
    std::string lambda_schedule_path{};
    std::string lambda_schedule_preset{"elec-then-nb"};
    std::string lambda_schedule_hash{};
    std::vector<AlchemicalLambdaState> resolved_lambda_states{};
};

struct AlchemicalConfig {
    bool enabled = false;
    std::string fe_spec_path{};
    std::string reference_mode{"same_slab"};
    std::size_t tagged_chain = 0;
    double standard_state_molar = 1.0;
    char phase_axis = 'z';
    double restraint_k_kjmol_nm2 = 0.0;
    double dense_center_nm = 0.0;
    double dilute_center_nm = 0.0;
    double active_center_nm = 0.0;
    double restraint_half_width_nm = 0.0;
    double softcore_alpha = 0.5;
    std::string dense_manifest_path{};
    std::string dilute_manifest_path{};
    std::string lambda_schedule_preset{"elec-then-nb"};
    bool has_tagged_chain = false;
    bool has_standard_state_molar = false;
    bool has_phase_axis = false;
    bool has_restraint_type = false;
    bool has_restraint_k = false;
    bool has_dense_center = false;
    bool has_dilute_center = false;
    bool has_active_center = false;
    bool has_restraint_half_width = false;
    bool has_dense_manifest = false;
    bool has_dilute_manifest = false;
};

struct CvConfig {
    RuntimeCvKind kind = RuntimeCvKind::kOff;
    std::size_t chain = 0;
    bool chain_user_set = false;
    char axis = 'z';
    double center_nm = 0.0;
    std::size_t stride_steps = 0;
};

struct BiasConfig {
    BiasKind kind = BiasKind::kOff;
    double k_kjmol_nm2 = 0.0;
    double center_nm = 0.0;
    double half_width_nm = 0.0;
};

struct AbfConfig {
    double min_nm = 0.0;
    double max_nm = 0.0;
    double bin_width_nm = 0.05;
    std::size_t min_samples = 200;
    double force_cap_kjmol_nm = 500.0;
    std::size_t state_stride_steps = 0;
    std::size_t window_id = 0;
    std::size_t window_count = 1;
    std::string window_label{};
    bool min_set = false;
    bool max_set = false;
    bool state_stride_user_set = false;
};

struct OutputConfig {
    std::string directory = ".";
    std::string trajectory_name = "traj.ptraj";
    std::size_t trajectory_interval_steps = 0;
    // Frames carry positions only unless asked; restarts always keep double velocities.
    bool trajectory_velocities = false;
    std::string frame_index_name = "frame_index.csv";
    std::string restart_name = "restart.bin";
    std::string statistics_name = "stat.pstat";
    std::size_t statistics_interval_steps = 0;
    std::string global_statistics_name = "remd_global.pstat";
    PstatFormatPreference pstat_format = PstatFormatPreference::kV2;
    PstatCompressionCodec pstat_compression = PstatCompressionCodec::kAuto;
    std::string exchange_log_name = "exchange_log.csv";
    std::string thermo_log_name = "thermo_log.csv";
    std::string resource_log_name = "resource_log.csv";
    std::string log_name = "prometheus.log";
    std::size_t status_log_interval_steps = 0;
    bool terminal_progress = true;
    double terminal_progress_interval_percent = 0.1;
};

struct RunConfig {
    RuntimeConfig runtime;
    MdConfig md;
    RemdConfig remd;
    AlchemicalConfig alchemical;
    CvConfig cv;
    BiasConfig bias;
    AbfConfig abf;
    OutputConfig output;
};

}  // namespace hpcmd::core
