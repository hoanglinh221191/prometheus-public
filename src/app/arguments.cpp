#include "hpcmd/app/arguments.hpp"

#include <algorithm>
#include <cmath>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "hpcmd/app/prometheus_logger.hpp"
#include "hpcmd/exec/replica_plan.hpp"

namespace hpcmd::app {
namespace {

using hpcmd::core::MemoryPlacementPolicy;
using hpcmd::core::DebyeExpMode;
using hpcmd::core::EnsembleKind;
using hpcmd::core::ExchangeMode;
using hpcmd::core::ForceAccumulationMode;
using hpcmd::core::ForceReductionPolicy;
using hpcmd::core::InitialVelocityKind;
using hpcmd::core::IntegratorKind;
using hpcmd::core::MdFastMode;
using hpcmd::core::MinimizerKind;
using hpcmd::core::PstatCompressionCodec;
using hpcmd::core::PstatFormatPreference;
using hpcmd::core::RuntimePlatformPolicy;
using hpcmd::core::PairlistMode;
using hpcmd::core::SimdBackendPreference;
using hpcmd::core::ThreadPlacementPolicy;
using hpcmd::core::RuntimeCvKind;
using hpcmd::core::BiasKind;

[[nodiscard]] bool starts_with_dash(std::string_view text) {
    return !text.empty() && text.front() == '-';
}

[[nodiscard]] std::string extract_key(std::string token) {
    const auto equal_pos = token.find('=');
    if (equal_pos != std::string::npos) {
        token.resize(equal_pos);
    }
    return token;
}

[[nodiscard]] std::string extract_inline_value(const std::string& token) {
    const auto equal_pos = token.find('=');
    if (equal_pos == std::string::npos || equal_pos + 1 >= token.size()) {
        return {};
    }
    return token.substr(equal_pos + 1);
}

[[nodiscard]] std::string lowercase_token(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return text;
}

[[nodiscard]] EnsembleKind parse_ensemble_kind(const std::string& value) {
    const std::string selected = lowercase_token(value);
    if (selected == "single") {
        return EnsembleKind::kSingle;
    }
    if (selected == "temperature-remd" || selected == "temperature_remd" || selected == "remd") {
        return EnsembleKind::kTemperatureRemd;
    }
    if (selected == "hrex" || selected == "hamiltonian-remd" || selected == "hamiltonian_remd") {
        return EnsembleKind::kHamiltonianRemd;
    }
    if (selected == "rest2") {
        return EnsembleKind::kRest2;
    }
    if (selected == "t-lambda-remd" || selected == "t_lambda_remd" || selected == "temperature-lambda-remd") {
        return EnsembleKind::kTemperatureLambdaRemd;
    }
    if (selected == "alchemical-hrex" || selected == "alchemy-hrex") {
        return EnsembleKind::kAlchemicalHrex;
    }
    if (selected == "expanded-alchemy" || selected == "expanded_alchemy") {
        return EnsembleKind::kExpandedAlchemy;
    }
    if (selected == "t-lambda-alchemy" || selected == "t_lambda_alchemy" || selected == "temperature-lambda-alchemy") {
        return EnsembleKind::kTemperatureLambdaAlchemy;
    }
    throw std::runtime_error("Unsupported -ensemble value: " + value);
}

[[nodiscard]] ExchangeMode parse_exchange_mode(const std::string& value) {
    const std::string selected = lowercase_token(value);
    if (selected == "temperature") {
        return ExchangeMode::kTemperature;
    }
    if (selected == "hamiltonian" || selected == "lambda") {
        return ExchangeMode::kHamiltonian;
    }
    if (selected == "mixed") {
        return ExchangeMode::kMixed;
    }
    throw std::runtime_error("Unsupported -exchange-mode value: " + value);
}

[[nodiscard]] IntegratorKind parse_integrator_kind(const std::string& value) {
    const std::string selected = lowercase_token(value);
    if (selected == "langevin") {
        return IntegratorKind::kLangevin;
    }
    if (selected == "velocity-verlet" || selected == "velocity_verlet" || selected == "nve") {
        return IntegratorKind::kVelocityVerletNve;
    }
    if (selected == "deterministic-nvt" || selected == "deterministic_nvt") {
        return IntegratorKind::kDeterministicNvt;
    }
    throw std::runtime_error("Unsupported -integrator value: " + value);
}

[[nodiscard]] InitialVelocityKind parse_initial_velocity_kind(const std::string& value) {
    const std::string selected = lowercase_token(value);
    if (selected == "maxwell-boltzmann" || selected == "maxwell_boltzmann" ||
        selected == "maxwell" || selected == "mb") {
        return InitialVelocityKind::kMaxwellBoltzmann;
    }
    if (selected == "zero" || selected == "none") {
        return InitialVelocityKind::kZero;
    }
    throw std::runtime_error("Unsupported -initial-velocities value: " + value);
}

[[nodiscard]] MinimizerKind parse_minimizer_kind(const std::string& value) {
    const std::string selected = lowercase_token(value);
    if (selected == "steepest-descent" || selected == "steepest_descent" || selected == "sd") {
        return MinimizerKind::kSteepestDescent;
    }
    if (selected == "fire") {
        return MinimizerKind::kFire;
    }
    throw std::runtime_error("Unsupported -minimizer value: " + value);
}

[[nodiscard]] MdFastMode parse_md_fast_mode(const std::string& value) {
    const std::string selected = lowercase_token(value);
    if (selected == "auto") {
        return MdFastMode::kAuto;
    }
    if (selected == "off" || selected == "conservative") {
        return MdFastMode::kOff;
    }
    if (selected == "aggressive") {
        return MdFastMode::kAggressive;
    }
    throw std::runtime_error("Unsupported -md-fast-mode value: " + value);
}

[[nodiscard]] ForceAccumulationMode parse_force_accumulation_mode(const std::string& value) {
    const std::string selected = lowercase_token(value);
    if (selected == "auto") {
        return ForceAccumulationMode::kAuto;
    }
    if (selected == "local-full" || selected == "local_full" || selected == "full") {
        return ForceAccumulationMode::kLocalFull;
    }
    if (selected == "touched") {
        return ForceAccumulationMode::kTouched;
    }
    if (selected == "colored-direct" || selected == "colored_direct" || selected == "direct") {
        return ForceAccumulationMode::kColoredDirect;
    }
    throw std::runtime_error("Unsupported -force-accumulation value: " + value);
}

[[nodiscard]] ForceReductionPolicy parse_force_reduction_policy(const std::string& value) {
    const std::string selected = lowercase_token(value);
    if (selected == "auto") {
        return ForceReductionPolicy::kAuto;
    }
    if (selected == "full") {
        return ForceReductionPolicy::kFull;
    }
    if (selected == "touched") {
        return ForceReductionPolicy::kTouched;
    }
    if (selected == "hierarchical") {
        return ForceReductionPolicy::kHierarchical;
    }
    throw std::runtime_error("Unsupported -reduction-policy value: " + value);
}

[[nodiscard]] PairlistMode parse_pairlist_mode(const std::string& value) {
    const std::string selected = lowercase_token(value);
    if (selected == "auto" || selected == "optimized") {
        return PairlistMode::kAuto;
    }
    if (selected == "legacy") {
        return PairlistMode::kLegacy;
    }
    throw std::runtime_error("Unsupported -pairlist-mode value: " + value);
}

[[nodiscard]] DebyeExpMode parse_debye_exp_mode(const std::string& value) {
    const std::string selected = lowercase_token(value);
    if (selected == "auto") {
        return DebyeExpMode::kAuto;
    }
    if (selected == "std" || selected == "reference" || selected == "exp") {
        return DebyeExpMode::kStd;
    }
    if (selected == "lut" || selected == "table") {
        return DebyeExpMode::kLut;
    }
    throw std::runtime_error("Unsupported -debye-exp value: " + value);
}

[[nodiscard]] PstatFormatPreference parse_pstat_format(const std::string& value) {
    const std::string selected = lowercase_token(value);
    if (selected == "v1" || selected == "1") {
        return PstatFormatPreference::kV1;
    }
    if (selected == "v2" || selected == "2") {
        return PstatFormatPreference::kV2;
    }
    throw std::runtime_error("Unsupported -pstat-format value: " + value);
}

[[nodiscard]] PstatCompressionCodec parse_pstat_compression(const std::string& value) {
    const std::string selected = lowercase_token(value);
    if (selected == "off" || selected == "none" || selected == "raw") {
        return PstatCompressionCodec::kOff;
    }
    if (selected == "auto") {
        return PstatCompressionCodec::kAuto;
    }
    if (selected == "lz4") {
        return PstatCompressionCodec::kLz4;
    }
    throw std::runtime_error("Unsupported -pstat-compression value: " + value);
}

[[nodiscard]] RuntimeCvKind parse_runtime_cv_kind(const std::string& value) {
    const std::string selected = lowercase_token(value);
    if (selected == "off" || selected == "none") {
        return RuntimeCvKind::kOff;
    }
    if (selected == "chain-com-axis" || selected == "chain_com_axis") {
        return RuntimeCvKind::kChainComAxis;
    }
    if (selected == "chain-distance-slab-center" || selected == "chain_distance_slab_center") {
        return RuntimeCvKind::kChainDistanceSlabCenter;
    }
    if (selected == "chain-distance-cluster-com" || selected == "chain_distance_cluster_com") {
        return RuntimeCvKind::kChainDistanceClusterCom;
    }
    if (selected == "chain-contacts" || selected == "chain_contacts") {
        return RuntimeCvKind::kChainContacts;
    }
    if (selected == "chain-rg" || selected == "chain_rg") {
        return RuntimeCvKind::kChainRg;
    }
    throw std::runtime_error("Unsupported -cv value: " + value);
}

[[nodiscard]] BiasKind parse_bias_kind(const std::string& value) {
    const std::string selected = lowercase_token(value);
    if (selected == "off" || selected == "none") {
        return BiasKind::kOff;
    }
    if (selected == "harmonic") {
        return BiasKind::kHarmonic;
    }
    if (selected == "flat-bottom" || selected == "flat_bottom") {
        return BiasKind::kFlatBottom;
    }
    if (selected == "abf") {
        return BiasKind::kAbf;
    }
    throw std::runtime_error("Unsupported -bias value: " + value);
}

[[nodiscard]] const char* md_fast_mode_name(MdFastMode mode) noexcept {
    switch (mode) {
    case MdFastMode::kOff:
        return "off";
    case MdFastMode::kAggressive:
        return "aggressive";
    case MdFastMode::kAuto:
    default:
        return "auto";
    }
}

[[nodiscard]] const char* force_accumulation_name(ForceAccumulationMode mode) noexcept {
    switch (mode) {
    case ForceAccumulationMode::kLocalFull:
        return "local-full";
    case ForceAccumulationMode::kTouched:
        return "touched";
    case ForceAccumulationMode::kColoredDirect:
        return "colored-direct";
    case ForceAccumulationMode::kAuto:
    default:
        return "auto";
    }
}

[[nodiscard]] const char* reduction_policy_name(ForceReductionPolicy policy) noexcept {
    switch (policy) {
    case ForceReductionPolicy::kFull:
        return "full";
    case ForceReductionPolicy::kTouched:
        return "touched";
    case ForceReductionPolicy::kHierarchical:
        return "hierarchical";
    case ForceReductionPolicy::kAuto:
    default:
        return "auto";
    }
}

[[nodiscard]] const char* pairlist_mode_name(PairlistMode mode) noexcept {
    switch (mode) {
    case PairlistMode::kLegacy:
        return "legacy";
    case PairlistMode::kAuto:
    default:
        return "auto";
    }
}

[[nodiscard]] const char* debye_exp_mode_name(DebyeExpMode mode) noexcept {
    switch (mode) {
    case DebyeExpMode::kStd:
        return "std";
    case DebyeExpMode::kLut:
        return "lut";
    case DebyeExpMode::kAuto:
    default:
        return "auto";
    }
}

[[nodiscard]] const char* pstat_format_name(PstatFormatPreference format) noexcept {
    switch (format) {
    case PstatFormatPreference::kV1:
        return "v1";
    case PstatFormatPreference::kV2:
    default:
        return "v2";
    }
}

[[nodiscard]] const char* pstat_compression_name(PstatCompressionCodec codec) noexcept {
    switch (codec) {
    case PstatCompressionCodec::kOff:
        return "off";
    case PstatCompressionCodec::kLz4:
        return "lz4";
    case PstatCompressionCodec::kAuto:
    default:
        return "auto";
    }
}

[[nodiscard]] const char* runtime_cv_kind_name(RuntimeCvKind kind) noexcept {
    switch (kind) {
    case RuntimeCvKind::kChainComAxis:
        return "chain-com-axis";
    case RuntimeCvKind::kChainDistanceSlabCenter:
        return "chain-distance-slab-center";
    case RuntimeCvKind::kChainDistanceClusterCom:
        return "chain-distance-cluster-com";
    case RuntimeCvKind::kChainContacts:
        return "chain-contacts";
    case RuntimeCvKind::kChainRg:
        return "chain-rg";
    case RuntimeCvKind::kOff:
    default:
        return "off";
    }
}

[[nodiscard]] const char* bias_kind_name(BiasKind kind) noexcept {
    switch (kind) {
    case BiasKind::kAbf:
        return "abf";
    case BiasKind::kHarmonic:
        return "harmonic";
    case BiasKind::kFlatBottom:
        return "flat-bottom";
    case BiasKind::kOff:
    default:
        return "off";
    }
}

}  // namespace

int Arguments::parse_arguments(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string token = argv[i];
        const std::string next_storage = (i + 1 < argc) ? std::string(argv[i + 1]) : std::string{};
        const std::string* next_value = (i + 1 < argc) ? &next_storage : nullptr;
        bool consumed_next = false;
        const int rc = apply_option(token, next_value, ParseSource::kCli, true, &consumed_next);
        if (rc != 0) {
            return rc;
        }
        if (consumed_next) {
            ++i;
        }
    }

    if (show_help) {
        return 2;
    }
    return post_process();
}

int Arguments::parse_arg_file(const std::string& path) {
    return parse_arg_file_internal(path.empty() ? interop.arg_file : path, true);
}

int Arguments::parse_arg_file_internal(const std::string& path, bool finalize) {
    const std::string selected = path.empty() ? interop.arg_file : path;
    std::ifstream input(selected);
    if (!input.is_open()) {
        return 1;
    }

    std::string line;
    while (std::getline(input, line)) {
        const auto comment_pos = line.find('#');
        if (comment_pos != std::string::npos) {
            line.resize(comment_pos);
        }
        line = trim(std::move(line));
        if (line.empty()) {
            continue;
        }

        bool consumed_next = false;
        const int rc = apply_option(line, nullptr, ParseSource::kArgFile, false, &consumed_next);
        if (rc != 0) {
            return rc;
        }
    }

    if (!finalize) {
        return 0;
    }
    if (show_help) {
        return 2;
    }
    return post_process();
}

int Arguments::post_process() {
    if (command == CommandKind::kUnknown) {
        command = interop.restart_path.empty() ? CommandKind::kRun : CommandKind::kResume;
    }

    if (runtime.worker_threads == 0) {
        runtime.worker_threads = 1;
    }
    if (runtime.threads_per_replica == 0) {
        runtime.threads_per_replica = 1;
    }
    if (remd.replicas == 0) {
        throw std::runtime_error("-replicas must be > 0.");
    }
    if (remd.t_min_k <= 0.0 || remd.t_max_k <= 0.0) {
        throw std::runtime_error("-tmin and -tmax must be > 0.");
    }
    if (remd.t_max_k < remd.t_min_k) {
        throw std::runtime_error("-tmax must be >= -tmin.");
    }
    if (md.steps_per_iteration == 0) {
        throw std::runtime_error("-steps must be > 0.");
    }
    if (md.timestep_fs <= 0.0) {
        throw std::runtime_error("-timestep-fs must be > 0.");
    }
    if (md.collision_rate_ps <= 0.0) {
        throw std::runtime_error("-collision-rate-ps must be > 0.");
    }
    if (md.warmup_collision_rate_ps < 0.0) {
        throw std::runtime_error("-warmup-collision-rate-ps must be >= 0 (0 uses -collision-rate-ps).");
    }
    if (md.minimize_max_displacement_nm <= 0.0) {
        throw std::runtime_error("-minimize-displacement must be > 0.");
    }
    if (md.minimize_force_tolerance < 0.0) {
        throw std::runtime_error("-minimize-force-tol must be >= 0.");
    }
    if (md.finite_check_interval_steps == 0) {
        throw std::runtime_error("-finite-check-interval-steps must be > 0.");
    }
    if (md.force_buffer_touch_threshold < 0.0 || md.force_buffer_touch_threshold > 1.0) {
        throw std::runtime_error("-force-buffer-touch-threshold must be in [0, 1].");
    }
    if (md.pairlist_skin_nm <= 0.0) {
        throw std::runtime_error("-pairlist-skin-nm must be > 0.");
    }
    if (analysis.density_bins == 0) {
        throw std::runtime_error("-density-bins must be > 0.");
    }
    if (analysis.diffusion_max_lag_frames == 0) {
        throw std::runtime_error("-diffusion-max-lag-frames must be > 0.");
    }
    if (analysis.cv_blocks == 0) {
        throw std::runtime_error("-cv-blocks must be > 0.");
    }
    if (analysis.mbar_target_points == 0) {
        throw std::runtime_error("-mbar-target-points must be > 0.");
    }
    if (analysis.mbar_stride == 0) {
        throw std::runtime_error("-mbar-stride must be > 0.");
    }
    if (analysis.mbar_max_iterations == 0) {
        throw std::runtime_error("-mbar-max-iter must be > 0.");
    }
    if (analysis.mbar_tolerance <= 0.0) {
        throw std::runtime_error("-mbar-tol must be > 0.");
    }
    analysis.cv_energy_source = lowercase_token(analysis.cv_energy_source);
    if (analysis.cv_energy_source != "total" &&
        analysis.cv_energy_source != "potential") {
        throw std::runtime_error("-cv-energy must be 'total' or 'potential'.");
    }
    if (analysis.dt_ps < 0.0) {
        throw std::runtime_error("-dt must be >= 0.");
    }
    if (analysis.end_ps >= 0.0 && analysis.end_ps < analysis.begin_ps) {
        throw std::runtime_error("-e must be >= -b.");
    }
    if (interop.convert_dt_ps < 0.0) {
        throw std::runtime_error("-dt must be >= 0.");
    }
    if (interop.convert_end_ps >= 0.0 && interop.convert_end_ps < interop.convert_begin_ps) {
        throw std::runtime_error("-e must be >= -b.");
    }
    if (runtime.pin_threads && runtime.thread_placement == ThreadPlacementPolicy::kNone) {
        runtime.thread_placement = ThreadPlacementPolicy::kCompact;
    }
    if (!runtime.first_touch_initialize) {
        runtime.memory_placement = MemoryPlacementPolicy::kDefault;
    }
    if (output.status_log_interval_steps == 0) {
        output.status_log_interval_steps = output.statistics_interval_steps;
    }
    cv.axis = static_cast<char>(std::tolower(static_cast<unsigned char>(cv.axis)));
    if (cv.axis != 'x' && cv.axis != 'y' && cv.axis != 'z') {
        throw std::runtime_error("-cv-axis must be x, y, or z.");
    }
    if (!cv.stride_user_set && output.statistics_interval_steps > 0U) {
        cv.stride_steps = output.statistics_interval_steps;
    }
    if (cv.kind == RuntimeCvKind::kChainDistanceClusterCom) {
        throw std::runtime_error(
            "-cv chain-distance-cluster-com is reserved for the cluster-COM follow-up; "
            "use chain-com-axis or chain-distance-slab-center in Phase 5C.");
    }
    if (bias.kind != BiasKind::kOff && cv.kind == RuntimeCvKind::kOff) {
        throw std::runtime_error("-bias requires an active -cv.");
    }
    if (bias.k_kjmol_nm2 < 0.0) {
        throw std::runtime_error("-bias-k-kjmol-nm2 must be >= 0.");
    }
    if (bias.half_width_nm < 0.0) {
        throw std::runtime_error("-bias-half-width-nm must be >= 0.");
    }
    if (bias.kind != BiasKind::kOff &&
        cv.kind != RuntimeCvKind::kChainComAxis &&
        cv.kind != RuntimeCvKind::kChainDistanceSlabCenter) {
        throw std::runtime_error(
            "Bias forces support chain-com-axis and chain-distance-slab-center CVs only in this phase.");
    }
    if (bias.kind == BiasKind::kAbf) {
        if (!abf.min_set || !abf.max_set) {
            throw std::runtime_error("-bias abf requires -abf-min-nm and -abf-max-nm.");
        }
        if (!std::isfinite(abf.min_nm) || !std::isfinite(abf.max_nm) ||
            !std::isfinite(abf.bin_width_nm) || !std::isfinite(abf.force_cap_kjmol_nm)) {
            throw std::runtime_error("ABF range, bin width, and force cap must be finite.");
        }
        if (abf.max_nm <= abf.min_nm) {
            throw std::runtime_error("-abf-max-nm must be greater than -abf-min-nm.");
        }
        if (abf.bin_width_nm <= 0.0) {
            throw std::runtime_error("-abf-bin-width-nm must be > 0.");
        }
        if (abf.min_samples == 0U) {
            throw std::runtime_error("-abf-min-samples must be > 0.");
        }
        if (abf.force_cap_kjmol_nm < 0.0) {
            throw std::runtime_error("-abf-force-cap-kjmol-nm must be >= 0.");
        }
        if (abf.window_count == 0U) {
            throw std::runtime_error("-abf-window-count must be > 0.");
        }
        if (abf.window_id >= abf.window_count) {
            throw std::runtime_error("-abf-window-id must be less than -abf-window-count.");
        }
        if (abf.window_label.empty()) {
            abf.window_label = "window_" + std::to_string(abf.window_id);
        }
        if (remd.ensemble != EnsembleKind::kTemperatureRemd) {
            throw std::runtime_error("-bias abf currently supports temperature/single-replica MD only.");
        }
        if (!abf.state_stride_user_set && output.statistics_interval_steps > 0U) {
            abf.state_stride_steps = output.statistics_interval_steps;
        }
    } else if (abf.min_set || abf.max_set) {
        throw std::runtime_error("ABF range options require -bias abf.");
    }
    if (abf.window_label.empty()) {
        abf.window_label = "window_" + std::to_string(abf.window_id);
    }
    if (!md.finite_check_interval_user_set) {
        const bool production_remd =
            (command == CommandKind::kRun || command == CommandKind::kResume) &&
            remd.replicas > 1;
        md.finite_check_interval_steps = production_remd ? 1000U : 1U;
    }
    return 0;
}

std::string Arguments::usage() const {
    return
        "PROMETHEUS usage:\n"
        "  prometheus init -spec system.prom -ff hps_kr -out system.pmodel -seed 1234\n"
        "  prometheus init -spec system.prom -ff hps_urry -out system.pmodel -seed 1234\n"
        "  prometheus init -spec system.prom -ff calvados3 -out system.pmodel -seed 1234\n"
        "  prometheus init -spec system.prom -ff params.pff -out system.pmodel -seed 1234\n"
        "  prometheus run -model system.pmodel -out out_dir -ensemble temperature-remd -replicas 24 -iterations 125000\n"
        "  prometheus run -model system.pmodel -out out_fe -ensemble alchemical-hrex -fe-spec transfer.pfespec\n"
        "  prometheus resume -model system.pmodel -restart restart.bin_or_remd_manifest.json\n"
        "  prometheus convert -convert-in openmm_export -convert-out system.pmodel\n"
        "  prometheus convert -model system.pmodel -convert-in traj.ptraj -convert-out out.pdb -b 0 -e 100 -dt 10 -pbc whole-wrap\n"
        "  prometheus validate -model system.pmodel -reference openmm_reference.csv\n"
        "  prometheus analyze -model system.pmodel -traj traj.ptraj -out analysis_dir\n"
        "  prometheus analyze -model system.pmodel -traj traj.ptraj -suite llps-idp -observables slab,diffusion,contacts\n"
        "  prometheus analyze -model system.pmodel -traj traj.ptraj -suite tau-ydj1 -distance-probes tau:244-322,tau:244-400\n"
        "  prometheus analyze -model system.pmodel -manifest remd_manifest.json -out analysis_dir\n"
        "  prometheus analyze -model system.pmodel -manifest remd_manifest.json -thermo-only -cv-energy potential -out cv_dir\n"
        "  prometheus analyze -model system.pmodel -manifest dense/remd_manifest.json -dilute-manifest dilute/remd_manifest.json -suite alchemical-fe\n"
        "  prometheus traj-info -traj traj.ptraj\n"
        "  prometheus stat-info -stat stat.pstat\n"
        "\n"
        "Titan-style arg.in is also supported:\n"
        "  -run\n"
        "  -model=system.pmodel\n"
        "  -out=out_fus_remd\n"
        "  -log=prometheus.log\n"
        "  -stat=stat.pstat\n"
        "  -global-stat=remd_global.pstat\n"
        "  -status-log-interval-steps=1000\n"
        "  -pbc=whole-wrap\n"
        "  -replicas=24\n"
        "  -iterations=125000\n"
        "  -steps=2000\n"
        "  -checkpoint-steps=200000\n"
        "  -finite-check-interval-steps=1000\n"
        "  -md-fast-mode=auto\n"
        "  -force-accumulation=auto\n"
        "  -reduction-policy=auto\n"
        "  -force-buffer-touch-threshold=0.65\n"
        "  -pairlist-mode=auto\n"
        "  -pairlist-skin-nm=0.30\n"
        "  -debye-exp=auto\n"
        "  -traj-interval-steps=2000\n"
        "  -traj-velocities=off   (on: frames also carry float velocities)\n"
        "  -stat-interval-steps=1000\n"
        "  -pstat-format=v2\n"
        "  -pstat-compression=auto\n"
        "  -cv=off\n"
        "  -cv-chain=0\n"
        "  -cv-axis=z\n"
        "  -cv-center-nm=0.0\n"
        "  -cv-stride-steps=1000\n"
        "  -bias=off\n"
        "  -bias-k-kjmol-nm2=0.0\n"
        "  -bias-center-nm=0.0\n"
        "  -bias-half-width-nm=0.0\n"
        "  -bias abf -abf-min-nm 0 -abf-max-nm 5 -abf-bin-width-nm 0.05 -abf-window-id 0 -abf-window-count 1\n"
        "  -initial-velocities=maxwell-boltzmann\n"
        "  -minimize-steps=5000\n"
        "  -minimize-displacement=0.005\n"
        "  -minimize-force-tol=10\n"
        "  -collision-rate-ps=1.0\n"
        "  -warmup-collision-rate-ps=1.0   (default: -collision-rate-ps)\n"
        "  -threads=192\n"
        "  -threads-per-replica=8\n"
        "  -min-particles-per-thread=256\n"
        "  -active-replicas=8\n"
        "  -pin-threads   (REMD replica workers, inside the inherited CPU mask)\n"
        "  -first-touch\n"
        "  -platform=auto\n"
        "  -no-terminal-progress\n"
        "  -terminal-progress-interval-percent=0.1\n"
        "  -fe-spec=transfer.pfespec\n"
        "  -dilute-manifest=dilute/remd_manifest.json\n"
        "  -phase-mode=same-slab\n"
        "  -simd=avx2\n";
}

hpcmd::core::RunConfig Arguments::make_run_config() const {
    hpcmd::core::RunConfig config;
    config.runtime.worker_threads = runtime.worker_threads;
    config.runtime.threads_per_replica = runtime.threads_per_replica;
    config.runtime.max_active_replicas = runtime.max_active_replicas;
    config.runtime.min_particles_per_thread = runtime.min_particles_per_thread;
    config.runtime.require_avx2 = runtime.require_avx2;
    config.runtime.pin_threads = runtime.pin_threads;
    config.runtime.first_touch_initialize = runtime.first_touch_initialize;
    config.runtime.thread_placement = runtime.thread_placement;
    config.runtime.memory_placement = runtime.memory_placement;
    config.runtime.platform_policy = runtime.platform_policy;
    config.runtime.simd_backend = runtime.simd_backend;
    config.runtime.seed = runtime.seed;

    config.md.timestep_fs = md.timestep_fs;
    config.md.collision_rate_ps = md.collision_rate_ps;
    config.md.warmup_collision_rate_ps = md.warmup_collision_rate_ps;
    config.md.integrator = md.integrator;
    config.md.initial_velocities = md.initial_velocities;
    config.md.minimizer = md.minimizer;
    config.md.fast_mode = md.fast_mode;
    config.md.force_accumulation = md.force_accumulation;
    config.md.reduction_policy = md.reduction_policy;
    config.md.force_buffer_touch_threshold = md.force_buffer_touch_threshold;
    config.md.pairlist_mode = md.pairlist_mode;
    config.md.pairlist_skin_nm = md.pairlist_skin_nm;
    config.md.debye_exp_mode = md.debye_exp_mode;
    config.md.finite_check_interval_steps = md.finite_check_interval_steps;
    config.md.warmup_steps = md.warmup_steps;
    config.md.steps_per_iteration = md.steps_per_iteration;
    config.md.checkpoint_interval_steps = md.checkpoint_interval_steps;
    config.md.minimize_steps = md.minimize_steps;
    config.md.minimize_max_displacement_nm = md.minimize_max_displacement_nm;
    config.md.minimize_force_tolerance = md.minimize_force_tolerance;

    config.remd.replicas = remd.replicas;
    config.remd.iterations = remd.iterations;
    config.remd.t_min_k = remd.t_min_k;
    config.remd.t_max_k = remd.t_max_k;
    config.remd.ensemble = remd.ensemble;
    config.remd.exchange_mode = remd.exchange_mode;
    config.remd.lambda_schedule_path = interop.lambda_schedule_path;
    config.alchemical.fe_spec_path = interop.fe_spec_path;

    config.cv.kind = cv.kind;
    config.cv.chain = cv.chain;
    config.cv.chain_user_set = cv.chain_user_set;
    config.cv.axis = cv.axis;
    config.cv.center_nm = cv.center_nm;
    config.cv.stride_steps = cv.stride_steps;

    config.bias.kind = bias.kind;
    config.bias.k_kjmol_nm2 = bias.k_kjmol_nm2;
    config.bias.center_nm = bias.center_nm;
    config.bias.half_width_nm = bias.half_width_nm;
    config.abf = abf;

    config.output.directory = output.directory;
    config.output.trajectory_name = output.trajectory_name;
    config.output.trajectory_interval_steps = output.trajectory_interval_steps;
    config.output.trajectory_velocities = output.trajectory_velocities;
    config.output.restart_name = output.restart_name;
    config.output.statistics_name = output.statistics_name;
    config.output.statistics_interval_steps = output.statistics_interval_steps;
    config.output.global_statistics_name = output.global_statistics_name;
    config.output.pstat_format = output.pstat_format;
    config.output.pstat_compression = output.pstat_compression;
    config.output.exchange_log_name = output.exchange_log_name;
    config.output.thermo_log_name = output.thermo_log_name;
    config.output.frame_index_name = output.frame_index_name;
    config.output.resource_log_name = output.resource_log_name;
    config.output.log_name = output.log_name;
    config.output.status_log_interval_steps = output.status_log_interval_steps;
    config.output.terminal_progress = output.terminal_progress;
    config.output.terminal_progress_interval_percent = output.terminal_progress_interval_percent;
    return config;
}

std::filesystem::path Arguments::default_log_path() const {
    const std::filesystem::path log_path(output.log_name);
    if (log_path.is_absolute()) {
        return log_path;
    }
    if (!output.directory.empty() && output.directory != ".") {
        return std::filesystem::path(output.directory) / log_path;
    }
    if (command == CommandKind::kInit && !interop.init_output_model_path.empty()) {
        const auto model_path = std::filesystem::path(interop.init_output_model_path);
        if (!model_path.parent_path().empty()) {
            return model_path.parent_path() / log_path;
        }
    }
    if (command == CommandKind::kConvert && !interop.convert_output_model_path.empty()) {
        const auto model_path = std::filesystem::path(interop.convert_output_model_path);
        if (!model_path.parent_path().empty()) {
            return model_path.parent_path() / log_path;
        }
    }
    return log_path;
}

std::filesystem::path Arguments::default_resource_log_path() const {
    if (!output.directory.empty() && output.directory != ".") {
        return std::filesystem::path(output.directory) / output.resource_log_name;
    }
    return std::filesystem::path(output.resource_log_name);
}

void Arguments::log_summary(PrometheusLogger& logger) const {
    logger.section("Command Summary");
    logger.key_value_string("Command", command_name());
    logger.key_value_string("Project", "PROMETHEUS");
    logger.key_value_string("Version", "0.1.0");
    logger.key_value_string("Build", build);

    logger.section("Interop");
    logger.key_value_string("Model source", interop.model_dir);
    logger.key_value_string(
        "Init spec", interop.init_spec_path.empty() ? "-" : interop.init_spec_path);
    logger.key_value_string(
        "Forcefield", interop.forcefield_path.empty() ? "-" : interop.forcefield_path);
    logger.key_value_string("Init output", interop.init_output_model_path);
    logger.key_value_string("Arg file", interop.arg_file);
    logger.key_value_string("Config path", interop.config_path.empty() ? "-" : interop.config_path);
    logger.key_value_string(
        "Restart input", interop.restart_path.empty() ? "-" : interop.restart_path);
    logger.key_value_string(
        "Reference input", interop.reference_path.empty() ? "-" : interop.reference_path);
    logger.key_value_string(
        command == CommandKind::kTrajInfo ? "Trajectory info" : "Analyze trajectory",
        interop.analyze_trajectory_path.empty() ? "-" : interop.analyze_trajectory_path);
    logger.key_value_string(
        command == CommandKind::kStatInfo ? "Statistics info" : "Analyze statistics",
        interop.analyze_statistics_path.empty() ? "-" : interop.analyze_statistics_path);
    logger.key_value_string(
        "Analyze manifest",
        interop.analyze_manifest_path.empty() ? "-" : interop.analyze_manifest_path);
    logger.key_value_string(
        "ABF window manifest",
        analysis.abf_window_manifest_path.empty() ? "-" : analysis.abf_window_manifest_path);
    logger.key_value_string(
        "Convert input",
        interop.convert_input_source.empty() ? "-" : interop.convert_input_source);
    logger.key_value_string("Convert output", interop.convert_output_model_path);
    logger.key_value("Convert begin (ps)", interop.convert_begin_ps);
    logger.key_value("Convert end (ps)", interop.convert_end_ps);
    logger.key_value("Convert dt (ps)", interop.convert_dt_ps);
    logger.key_value_string("PBC mode", hpcmd::core::pbc_mode_name(analysis.pbc_mode));
    logger.key_value("Analyze begin (ps)", analysis.begin_ps);
    logger.key_value("Analyze end (ps)", analysis.end_ps);
    logger.key_value("Analyze dt (ps)", analysis.dt_ps);
    logger.key_value_string("Analyze suite", analysis.suite);
    logger.key_value_string("Analyze observables", analysis.observables.empty() ? "-" : analysis.observables);
    logger.key_value_string("Distance probes", analysis.distance_probes.empty() ? "-" : analysis.distance_probes);
    logger.key_value("Diffusion max lag (frames)", analysis.diffusion_max_lag_frames);
    logger.key_value_string("Analyze thermo only", analysis.thermo_only ? "yes" : "no");
    logger.key_value("Analyze CV blocks", analysis.cv_blocks);
    logger.key_value_string("Analyze CV energy", analysis.cv_energy_source);

    logger.section("MD");
    logger.key_value_string(
        "Integrator",
        md.integrator == IntegratorKind::kLangevin ? "langevin" :
        (md.integrator == IntegratorKind::kVelocityVerletNve ? "velocity-verlet" : "deterministic-nvt"));
    logger.key_value_string(
        "Initial velocities",
        md.initial_velocities == InitialVelocityKind::kMaxwellBoltzmann ? "maxwell-boltzmann" : "zero");
    logger.key_value_string(
        "Minimizer",
        md.minimizer == MinimizerKind::kSteepestDescent ? "steepest-descent" : "fire");
    logger.key_value_string("MD fast mode", md_fast_mode_name(md.fast_mode));
    logger.key_value_string("Force accumulation", force_accumulation_name(md.force_accumulation));
    logger.key_value_string("Reduction policy", reduction_policy_name(md.reduction_policy));
    logger.key_value("Force touch threshold", md.force_buffer_touch_threshold);
    logger.key_value_string("Pairlist mode", pairlist_mode_name(md.pairlist_mode));
    logger.key_value("Pairlist skin (nm)", md.pairlist_skin_nm);
    logger.key_value_string("Debye exp mode", debye_exp_mode_name(md.debye_exp_mode));
    logger.key_value("Finite check interval (steps)", md.finite_check_interval_steps);
    logger.key_value("Timestep (fs)", md.timestep_fs);
    logger.key_value("Collision rate", md.collision_rate_ps);
    logger.key_value(
        "Warmup collision rate",
        md.warmup_collision_rate_ps > 0.0 ? md.warmup_collision_rate_ps : md.collision_rate_ps);
    logger.key_value("Minimize steps", md.minimize_steps);
    logger.key_value("Minimize max disp (nm)", md.minimize_max_displacement_nm);
    logger.key_value("Minimize force tol", md.minimize_force_tolerance);
    logger.key_value("Warmup steps", md.warmup_steps);
    logger.key_value("Steps/iteration", md.steps_per_iteration);
    logger.key_value("Checkpoint steps", md.checkpoint_interval_steps);

    logger.section("REMD");
    logger.key_value_string(
        "Ensemble",
        remd.ensemble == EnsembleKind::kSingle ? "single" :
        (remd.ensemble == EnsembleKind::kTemperatureRemd ? "temperature-remd" :
        (remd.ensemble == EnsembleKind::kHamiltonianRemd ? "hrex" :
        (remd.ensemble == EnsembleKind::kRest2 ? "rest2" :
        (remd.ensemble == EnsembleKind::kTemperatureLambdaRemd ? "t-lambda-remd" :
        (remd.ensemble == EnsembleKind::kAlchemicalHrex ? "alchemical-hrex" :
        (remd.ensemble == EnsembleKind::kExpandedAlchemy ? "expanded-alchemy" : "t-lambda-alchemy")))))));
    logger.key_value_string(
        "Exchange mode",
        remd.exchange_mode == ExchangeMode::kTemperature ? "temperature" :
        (remd.exchange_mode == ExchangeMode::kHamiltonian ? "hamiltonian" : "mixed"));
    logger.key_value_string(
        "Lambda schedule",
        interop.lambda_schedule_path.empty() ? "-" : interop.lambda_schedule_path);
    logger.key_value_string(
        "FE spec",
        interop.fe_spec_path.empty() ? "-" : interop.fe_spec_path);
    logger.key_value("Replicas", remd.replicas);
    logger.key_value("Iterations", remd.iterations);
    logger.key_value("T min (K)", remd.t_min_k);
    logger.key_value("T max (K)", remd.t_max_k);

    logger.section("CV/Bias");
    logger.key_value_string("Runtime CV", runtime_cv_kind_name(cv.kind));
    logger.key_value_string(
        "CV chain",
        cv.chain_user_set ? std::to_string(cv.chain) : "auto");
    logger.key_value_string("CV axis", std::string(1, cv.axis));
    logger.key_value("CV center (nm)", cv.center_nm);
    logger.key_value_string(
        "CV stride (steps)",
        cv.stride_steps == 0U ? "auto" : std::to_string(cv.stride_steps));
    logger.key_value_string("Bias", bias_kind_name(bias.kind));
    logger.key_value("Bias k (kJ/mol/nm^2)", bias.k_kjmol_nm2);
    logger.key_value("Bias center (nm)", bias.center_nm);
    logger.key_value("Bias half-width (nm)", bias.half_width_nm);
    logger.key_value("ABF min (nm)", abf.min_nm);
    logger.key_value("ABF max (nm)", abf.max_nm);
    logger.key_value("ABF bin width (nm)", abf.bin_width_nm);
    logger.key_value("ABF min samples", abf.min_samples);
    logger.key_value("ABF force cap (kJ/mol/nm)", abf.force_cap_kjmol_nm);
    logger.key_value_string(
        "ABF state stride (steps)",
        abf.state_stride_steps == 0U ? "auto" : std::to_string(abf.state_stride_steps));
    logger.key_value("ABF window id", abf.window_id);
    logger.key_value("ABF window count", abf.window_count);
    logger.key_value_string("ABF window label", abf.window_label.empty() ? "-" : abf.window_label);

    logger.section("Output");
    logger.key_value_string("Output directory", output.directory);
    logger.key_value_string("Trajectory", output.trajectory_name);
    logger.key_value(
        "Trajectory interval (steps)",
        output.trajectory_interval_steps == 0 ? md.steps_per_iteration : output.trajectory_interval_steps);
    logger.key_value_string("Restart", output.restart_name);
    logger.key_value_string("Statistics", output.statistics_name);
    logger.key_value_string("PSTAT format", pstat_format_name(output.pstat_format));
    logger.key_value_string("PSTAT compression", pstat_compression_name(output.pstat_compression));
    logger.key_value(
        "Statistics interval (steps)",
        output.statistics_interval_steps == 0 ? md.steps_per_iteration : output.statistics_interval_steps);
    logger.key_value_string("Global statistics", output.global_statistics_name);
    logger.key_value_string(
        output.trajectory_name.ends_with(".ptraj") ? "Frame index (legacy)" : "Frame index",
        output.frame_index_name);
    logger.key_value_string("Run log", output.log_name);
    logger.key_value(
        "Status log interval (steps)",
        output.status_log_interval_steps == 0
            ? (output.statistics_interval_steps == 0 ? md.steps_per_iteration : output.statistics_interval_steps)
            : output.status_log_interval_steps);
    logger.key_value_string("Terminal progress", output.terminal_progress ? "yes" : "no");
    logger.key_value("Terminal progress interval (%)", output.terminal_progress_interval_percent);

    logger.section("Runtime");
    const auto execution_plan = hpcmd::exec::build_replica_execution_plan(make_run_config().runtime, make_run_config().remd);
    logger.key_value("Workers", runtime.worker_threads);
    logger.key_value("Threads/replica", runtime.threads_per_replica);
    logger.key_value("Min particles/thread", runtime.min_particles_per_thread);
    logger.key_value(
        "Active replicas/wave",
        runtime.max_active_replicas == 0 ? execution_plan.active_replicas : std::min(runtime.max_active_replicas, execution_plan.active_replicas));
    logger.key_value("Replica waves", execution_plan.waves);
    logger.key_value("Team threads", execution_plan.team_threads);
    logger.key_value("Idle workers/wave", execution_plan.idle_worker_threads_per_wave);
    logger.key_value_string("Replica batching", execution_plan.batched ? "yes" : "no");
    logger.key_value_string("Require AVX2", runtime.require_avx2 ? "yes" : "no");
    logger.key_value_string("Pin threads", runtime.pin_threads ? "yes" : "no");
    logger.key_value_string("First-touch", runtime.first_touch_initialize ? "yes" : "no");
    logger.key_value_string("Placement", placement_policy_name(runtime.thread_placement));
    logger.key_value_string("Platform", platform_policy_name(runtime.platform_policy));
    logger.key_value_string("SIMD backend", simd_backend_name(runtime.simd_backend));
    logger.key_value("Seed", runtime.seed);
}

std::string Arguments::command_name() const {
    switch (command) {
        case CommandKind::kInit:
            return "init";
        case CommandKind::kConvert:
            return "convert";
        case CommandKind::kRun:
            return "run";
        case CommandKind::kResume:
            return "resume";
        case CommandKind::kValidate:
            return "validate";
        case CommandKind::kAnalyze:
            return "analyze";
        case CommandKind::kTrajInfo:
            return "traj-info";
        case CommandKind::kStatInfo:
            return "stat-info";
        case CommandKind::kUnknown:
        default:
            return "unknown";
    }
}

int Arguments::apply_option(
    const std::string& option,
    const std::string* next_value,
    ParseSource source,
    bool may_consume_next,
    bool* consumed_next) {
    if (consumed_next != nullptr) {
        *consumed_next = false;
    }

    const std::string trimmed = trim(option);
    if (trimmed.empty()) {
        return 0;
    }

    if (trimmed == "run" || trimmed == "-run") {
        command = CommandKind::kRun;
        return 0;
    }
    if (trimmed == "resume" || trimmed == "-resume") {
        command = CommandKind::kResume;
        return 0;
    }
    if (trimmed == "convert" || trimmed == "-convert") {
        command = CommandKind::kConvert;
        return 0;
    }
    if (trimmed == "init" || trimmed == "-init") {
        command = CommandKind::kInit;
        return 0;
    }
    if (trimmed == "validate" || trimmed == "-validate") {
        command = CommandKind::kValidate;
        return 0;
    }
    if (trimmed == "analyze" || trimmed == "-analyze") {
        command = CommandKind::kAnalyze;
        return 0;
    }
    if (trimmed == "traj-info" || trimmed == "-traj-info") {
        command = CommandKind::kTrajInfo;
        return 0;
    }
    if (trimmed == "stat-info" || trimmed == "-stat-info") {
        command = CommandKind::kStatInfo;
        return 0;
    }
    if (trimmed == "-h" || trimmed == "--help" || trimmed == "-help") {
        show_help = true;
        return 0;
    }

    const std::string key = lowercase(extract_key(trimmed));
    std::string value = extract_inline_value(trimmed);

    auto require_value = [&](const char* name) -> std::string {
        if (!value.empty()) {
            if (source == ParseSource::kCli) {
                throw std::runtime_error(
                    std::string("CLI syntax for ") + name +
                    " must be '-option value'. Use arg.in for '-option=value'.");
            }
            return value;
        }
        if (source == ParseSource::kArgFile) {
            throw std::runtime_error(
                std::string("arg.in syntax for ") + name +
                " must be '-option=value'.");
        }
        if (may_consume_next && next_value != nullptr && !starts_with_dash(*next_value)) {
            if (consumed_next != nullptr) {
                *consumed_next = true;
            }
            return *next_value;
        }
        throw std::runtime_error(std::string("Missing value for option ") + name + ".");
    };

    if (key == "-a") {
        interop.arg_file = require_value("-a");
        return parse_arg_file_internal(interop.arg_file, false);
    }
    if (key == "-model") {
        interop.model_dir = require_value("-model");
        return 0;
    }
    if (key == "-spec") {
        interop.init_spec_path = require_value("-spec");
        return 0;
    }
    if (key == "-ff" || key == "-forcefield" || key == "-forcefield-params") {
        interop.forcefield_path = require_value("-ff");
        return 0;
    }
    if (key == "-config") {
        interop.config_path = require_value("-config");
        return 0;
    }
    if (key == "-restart") {
        interop.restart_path = require_value("-restart");
        return 0;
    }
    if (key == "-reference") {
        interop.reference_path = require_value("-reference");
        return 0;
    }
    if (key == "-convert-in") {
        interop.convert_input_source = require_value("-convert-in");
        return 0;
    }
    if (key == "-convert-out") {
        interop.convert_output_model_path = require_value("-convert-out");
        return 0;
    }
    if (key == "-b") {
        const double parsed = std::stod(require_value("-b"));
        if (command == CommandKind::kAnalyze) {
            analysis.begin_ps = parsed;
        } else {
            interop.convert_begin_ps = parsed;
        }
        return 0;
    }
    if (key == "-e") {
        const double parsed = std::stod(require_value("-e"));
        if (command == CommandKind::kAnalyze) {
            analysis.end_ps = parsed;
        } else {
            interop.convert_end_ps = parsed;
        }
        return 0;
    }
    if (key == "-dt") {
        const double parsed = std::stod(require_value("-dt"));
        if (command == CommandKind::kAnalyze) {
            analysis.dt_ps = parsed;
        } else {
            interop.convert_dt_ps = parsed;
        }
        return 0;
    }
    if (key == "-manifest") {
        interop.analyze_manifest_path = require_value("-manifest");
        return 0;
    }
    if (key == "-dilute-manifest") {
        interop.dilute_manifest_path = require_value("-dilute-manifest");
        return 0;
    }
    if (key == "-fe-spec") {
        interop.fe_spec_path = require_value("-fe-spec");
        return 0;
    }
    if (key == "-out") {
        const std::string resolved = require_value("-out");
        if (command == CommandKind::kInit) {
            interop.init_output_model_path = resolved;
        } else if (command == CommandKind::kConvert) {
            interop.convert_output_model_path = resolved;
        } else {
            output.directory = resolved;
        }
        return 0;
    }
    if (key == "-traj") {
        const std::string resolved = require_value("-traj");
        if (command == CommandKind::kAnalyze || command == CommandKind::kTrajInfo) {
            interop.analyze_trajectory_path = resolved;
        } else {
            output.trajectory_name = resolved;
        }
        return 0;
    }
    if (key == "-traj-interval-steps" || key == "-trajectory-interval-steps") {
        output.trajectory_interval_steps =
            static_cast<std::size_t>(std::stoull(require_value("-traj-interval-steps")));
        return 0;
    }
    if (key == "-traj-velocities" || key == "-trajectory-velocities") {
        output.trajectory_velocities = value.empty() ? true : parse_bool_token(value, true);
        return 0;
    }
    if (key == "-stat") {
        const std::string resolved = require_value("-stat");
        if (command == CommandKind::kStatInfo || command == CommandKind::kAnalyze) {
            interop.analyze_statistics_path = resolved;
        } else {
            output.statistics_name = resolved;
        }
        return 0;
    }
    if (key == "-stat-interval-steps" || key == "-statistics-interval-steps") {
        output.statistics_interval_steps =
            static_cast<std::size_t>(std::stoull(require_value("-stat-interval-steps")));
        return 0;
    }
    if (key == "-pstat-format") {
        output.pstat_format = parse_pstat_format(require_value("-pstat-format"));
        return 0;
    }
    if (key == "-pstat-compression" || key == "-pstat-codec") {
        output.pstat_compression = parse_pstat_compression(require_value("-pstat-compression"));
        return 0;
    }
    if (key == "-cv") {
        cv.kind = parse_runtime_cv_kind(require_value("-cv"));
        return 0;
    }
    if (key == "-cv-chain") {
        cv.chain = static_cast<std::size_t>(std::stoull(require_value("-cv-chain")));
        cv.chain_user_set = true;
        return 0;
    }
    if (key == "-cv-axis") {
        const std::string axis = lowercase_token(require_value("-cv-axis"));
        if (axis.size() != 1U) {
            throw std::runtime_error("-cv-axis must be x, y, or z.");
        }
        cv.axis = axis.front();
        return 0;
    }
    if (key == "-cv-center-nm") {
        cv.center_nm = std::stod(require_value("-cv-center-nm"));
        return 0;
    }
    if (key == "-cv-stride-steps") {
        cv.stride_steps = static_cast<std::size_t>(std::stoull(require_value("-cv-stride-steps")));
        if (cv.stride_steps == 0U) {
            throw std::runtime_error("-cv-stride-steps must be > 0.");
        }
        cv.stride_user_set = true;
        return 0;
    }
    if (key == "-bias") {
        bias.kind = parse_bias_kind(require_value("-bias"));
        return 0;
    }
    if (key == "-bias-k-kjmol-nm2") {
        bias.k_kjmol_nm2 = std::stod(require_value("-bias-k-kjmol-nm2"));
        return 0;
    }
    if (key == "-bias-center-nm") {
        bias.center_nm = std::stod(require_value("-bias-center-nm"));
        return 0;
    }
    if (key == "-bias-half-width-nm") {
        bias.half_width_nm = std::stod(require_value("-bias-half-width-nm"));
        return 0;
    }
    if (key == "-abf-min-nm") {
        abf.min_nm = std::stod(require_value("-abf-min-nm"));
        abf.min_set = true;
        return 0;
    }
    if (key == "-abf-max-nm") {
        abf.max_nm = std::stod(require_value("-abf-max-nm"));
        abf.max_set = true;
        return 0;
    }
    if (key == "-abf-bin-width-nm") {
        abf.bin_width_nm = std::stod(require_value("-abf-bin-width-nm"));
        return 0;
    }
    if (key == "-abf-min-samples") {
        abf.min_samples = static_cast<std::size_t>(std::stoull(require_value("-abf-min-samples")));
        return 0;
    }
    if (key == "-abf-force-cap-kjmol-nm") {
        abf.force_cap_kjmol_nm = std::stod(require_value("-abf-force-cap-kjmol-nm"));
        return 0;
    }
    if (key == "-abf-state-stride-steps") {
        abf.state_stride_steps = static_cast<std::size_t>(std::stoull(require_value("-abf-state-stride-steps")));
        if (abf.state_stride_steps == 0U) {
            throw std::runtime_error("-abf-state-stride-steps must be > 0.");
        }
        abf.state_stride_user_set = true;
        return 0;
    }
    if (key == "-abf-window-id") {
        abf.window_id = static_cast<std::size_t>(std::stoull(require_value("-abf-window-id")));
        return 0;
    }
    if (key == "-abf-window-count") {
        abf.window_count = static_cast<std::size_t>(std::stoull(require_value("-abf-window-count")));
        return 0;
    }
    if (key == "-abf-window-label") {
        abf.window_label = require_value("-abf-window-label");
        return 0;
    }
    if (key == "-abf-window-manifest") {
        analysis.abf_window_manifest_path = require_value("-abf-window-manifest");
        return 0;
    }
    if (key == "-global-stat") {
        output.global_statistics_name = require_value("-global-stat");
        return 0;
    }
    if (key == "-frame-index") {
        output.frame_index_name = require_value("-frame-index");
        return 0;
    }
    if (key == "-exchange-log") {
        output.exchange_log_name = require_value("-exchange-log");
        return 0;
    }
    if (key == "-thermo-log") {
        output.thermo_log_name = require_value("-thermo-log");
        return 0;
    }
    if (key == "-resource-log") {
        output.resource_log_name = require_value("-resource-log");
        return 0;
    }
    if (key == "-log") {
        output.log_name = require_value("-log");
        return 0;
    }
    if (key == "-status-log-interval-steps") {
        output.status_log_interval_steps =
            static_cast<std::size_t>(std::stoull(require_value("-status-log-interval-steps")));
        return 0;
    }
    if (key == "-no-terminal-progress") {
        output.terminal_progress = false;
        return 0;
    }
    if (key == "-terminal-progress") {
        output.terminal_progress = value.empty() ? true : parse_bool_token(value, true);
        return 0;
    }
    if (key == "-terminal-progress-interval-percent" || key == "-terminal-progress-percent") {
        output.terminal_progress_interval_percent =
            std::stod(require_value("-terminal-progress-interval-percent"));
        if (output.terminal_progress_interval_percent <= 0.0) {
            throw std::runtime_error("-terminal-progress-interval-percent must be greater than zero.");
        }
        return 0;
    }
    if (key == "-threads") {
        runtime.worker_threads = static_cast<std::size_t>(std::stoull(require_value("-threads")));
        return 0;
    }
    if (key == "-threads-per-replica") {
        runtime.threads_per_replica =
            static_cast<std::size_t>(std::stoull(require_value("-threads-per-replica")));
        return 0;
    }
    if (key == "-min-particles-per-thread") {
        runtime.min_particles_per_thread =
            static_cast<std::size_t>(std::stoull(require_value("-min-particles-per-thread")));
        return 0;
    }
    if (key == "-active-replicas" || key == "-max-active-replicas") {
        runtime.max_active_replicas =
            static_cast<std::size_t>(std::stoull(require_value("-active-replicas")));
        return 0;
    }
    if (key == "-replicas") {
        remd.replicas = static_cast<std::size_t>(std::stoull(require_value("-replicas")));
        return 0;
    }
    if (key == "-ensemble") {
        remd.ensemble = parse_ensemble_kind(require_value("-ensemble"));
        if (remd.ensemble == EnsembleKind::kSingle) {
            remd.replicas = 1;
        } else if (remd.ensemble == EnsembleKind::kAlchemicalHrex ||
                   remd.ensemble == EnsembleKind::kExpandedAlchemy) {
            remd.exchange_mode = ExchangeMode::kHamiltonian;
        } else if (remd.ensemble == EnsembleKind::kTemperatureLambdaAlchemy) {
            remd.exchange_mode = ExchangeMode::kMixed;
        }
        return 0;
    }
    if (key == "-exchange-mode") {
        remd.exchange_mode = parse_exchange_mode(require_value("-exchange-mode"));
        return 0;
    }
    if (key == "-lambda-schedule") {
        interop.lambda_schedule_path = require_value("-lambda-schedule");
        return 0;
    }
    if (key == "-iterations") {
        remd.iterations = static_cast<std::size_t>(std::stoull(require_value("-iterations")));
        return 0;
    }
    if (key == "-steps") {
        md.steps_per_iteration =
            static_cast<std::size_t>(std::stoull(require_value("-steps")));
        return 0;
    }
    if (key == "-checkpoint-steps") {
        md.checkpoint_interval_steps =
            static_cast<std::size_t>(std::stoull(require_value("-checkpoint-steps")));
        return 0;
    }
    if (key == "-finite-check-interval-steps") {
        md.finite_check_interval_steps =
            static_cast<std::size_t>(std::stoull(require_value("-finite-check-interval-steps")));
        md.finite_check_interval_user_set = true;
        return 0;
    }
    if (key == "-md-fast-mode") {
        md.fast_mode = parse_md_fast_mode(require_value("-md-fast-mode"));
        return 0;
    }
    if (key == "-force-accumulation") {
        md.force_accumulation = parse_force_accumulation_mode(require_value("-force-accumulation"));
        return 0;
    }
    if (key == "-reduction-policy") {
        md.reduction_policy = parse_force_reduction_policy(require_value("-reduction-policy"));
        return 0;
    }
    if (key == "-force-buffer-touch-threshold") {
        md.force_buffer_touch_threshold = std::stod(require_value("-force-buffer-touch-threshold"));
        return 0;
    }
    if (key == "-pairlist-mode") {
        md.pairlist_mode = parse_pairlist_mode(require_value("-pairlist-mode"));
        return 0;
    }
    if (key == "-pairlist-skin-nm" || key == "-neighbor-skin-nm") {
        md.pairlist_skin_nm = std::stod(require_value("-pairlist-skin-nm"));
        return 0;
    }
    if (key == "-debye-exp") {
        md.debye_exp_mode = parse_debye_exp_mode(require_value("-debye-exp"));
        return 0;
    }
    if (key == "-warmup") {
        md.warmup_steps = static_cast<std::size_t>(std::stoull(require_value("-warmup")));
        return 0;
    }
    if (key == "-minimize-steps") {
        md.minimize_steps =
            static_cast<std::size_t>(std::stoull(require_value("-minimize-steps")));
        return 0;
    }
    if (key == "-minimize-displacement") {
        md.minimize_max_displacement_nm = std::stod(require_value("-minimize-displacement"));
        return 0;
    }
    if (key == "-minimize-force-tol") {
        md.minimize_force_tolerance = std::stod(require_value("-minimize-force-tol"));
        return 0;
    }
    if (key == "-timestep-fs") {
        md.timestep_fs = std::stod(require_value("-timestep-fs"));
        return 0;
    }
    if (key == "-collision-rate-ps") {
        md.collision_rate_ps = std::stod(require_value("-collision-rate-ps"));
        return 0;
    }
    if (key == "-warmup-collision-rate-ps") {
        md.warmup_collision_rate_ps = std::stod(require_value("-warmup-collision-rate-ps"));
        return 0;
    }
    if (key == "-integrator") {
        md.integrator = parse_integrator_kind(require_value("-integrator"));
        return 0;
    }
    if (key == "-initial-velocities") {
        md.initial_velocities = parse_initial_velocity_kind(require_value("-initial-velocities"));
        return 0;
    }
    if (key == "-minimizer") {
        md.minimizer = parse_minimizer_kind(require_value("-minimizer"));
        return 0;
    }
    if (key == "-tmin") {
        remd.t_min_k = std::stod(require_value("-tmin"));
        return 0;
    }
    if (key == "-tmax") {
        remd.t_max_k = std::stod(require_value("-tmax"));
        return 0;
    }
    if (key == "-pin" || key == "-pin-threads") {
        runtime.pin_threads = value.empty() ? true : parse_bool_token(value, true);
        return 0;
    }
    if (key == "-first-touch") {
        runtime.first_touch_initialize = value.empty() ? true : parse_bool_token(value, true);
        runtime.memory_placement = runtime.first_touch_initialize
            ? MemoryPlacementPolicy::kFirstTouchPerTeam
            : MemoryPlacementPolicy::kDefault;
        return 0;
    }
    if (key == "-no-first-touch") {
        runtime.first_touch_initialize = false;
        runtime.memory_placement = MemoryPlacementPolicy::kDefault;
        return 0;
    }
    if (key == "-placement") {
        const std::string selected = lowercase(require_value("-placement"));
        if (selected == "none") {
            runtime.thread_placement = ThreadPlacementPolicy::kNone;
        } else if (selected == "compact") {
            runtime.thread_placement = ThreadPlacementPolicy::kCompact;
        } else if (selected == "numa" || selected == "numa_local_replica_teams") {
            runtime.thread_placement = ThreadPlacementPolicy::kNumaLocalReplicaTeams;
        } else {
            throw std::runtime_error("Unsupported -placement value: " + selected);
        }
        return 0;
    }
    if (key == "-platform") {
        const std::string selected = lowercase(require_value("-platform"));
        if (selected == "auto") {
            runtime.platform_policy = RuntimePlatformPolicy::kAuto;
        } else if (selected == "generic") {
            runtime.platform_policy = RuntimePlatformPolicy::kGeneric;
        } else if (selected == "amd-epyc" || selected == "amd_epyc" || selected == "epyc") {
            runtime.platform_policy = RuntimePlatformPolicy::kAmdEpyc;
        } else {
            throw std::runtime_error("Unsupported -platform value: " + selected);
        }
        return 0;
    }
    if (key == "-simd") {
        const std::string selected = lowercase(require_value("-simd"));
        if (selected == "avx2") {
            runtime.simd_backend = SimdBackendPreference::kAvx2;
        } else if (selected == "prefer_avx512" || selected == "avx512") {
            runtime.simd_backend = SimdBackendPreference::kPreferAvx512;
        } else {
            throw std::runtime_error("Unsupported -simd value: " + selected);
        }
        return 0;
    }
    if (key == "-seed") {
        runtime.seed = static_cast<std::uint64_t>(std::stoull(require_value("-seed")));
        return 0;
    }
    if (key == "-density-bins") {
        analysis.density_bins =
            static_cast<std::size_t>(std::stoull(require_value("-density-bins")));
        return 0;
    }
    if (key == "-cv-blocks") {
        analysis.cv_blocks =
            static_cast<std::size_t>(std::stoull(require_value("-cv-blocks")));
        return 0;
    }
    if (key == "-cv-energy" || key == "-cv-energy-source") {
        analysis.cv_energy_source = lowercase_token(require_value("-cv-energy"));
        return 0;
    }
    if (key == "-suite") {
        analysis.suite = require_value("-suite");
        return 0;
    }
    if (key == "-observables") {
        analysis.observables = require_value("-observables");
        return 0;
    }
    if (key == "-distance-probes") {
        analysis.distance_probes = require_value("-distance-probes");
        return 0;
    }
    if (key == "-diffusion-max-lag-frames") {
        analysis.diffusion_max_lag_frames = static_cast<std::size_t>(
            std::stoull(require_value("-diffusion-max-lag-frames")));
        return 0;
    }
    if (key == "-mbar-target-points") {
        analysis.mbar_target_points =
            static_cast<std::size_t>(std::stoull(require_value("-mbar-target-points")));
        return 0;
    }
    if (key == "-mbar-boots" || key == "-mbar-bootstrap" || key == "-mbar-bootstraps") {
        analysis.mbar_bootstraps =
            static_cast<std::size_t>(std::stoull(require_value("-mbar-boots")));
        return 0;
    }
    if (key == "-mbar-stride") {
        analysis.mbar_stride =
            static_cast<std::size_t>(std::stoull(require_value("-mbar-stride")));
        return 0;
    }
    if (key == "-mbar-max-iter" || key == "-mbar-max-iterations") {
        analysis.mbar_max_iterations =
            static_cast<std::size_t>(std::stoull(require_value("-mbar-max-iter")));
        return 0;
    }
    if (key == "-mbar-tol" || key == "-mbar-tolerance") {
        analysis.mbar_tolerance = std::stod(require_value("-mbar-tol"));
        return 0;
    }
    if (key == "-mbar-accel-depth" || key == "-mbar-acceleration-depth") {
        analysis.mbar_acceleration_depth =
            static_cast<std::size_t>(std::stoull(require_value("-mbar-accel-depth")));
        return 0;
    }
    if (key == "-mbar-start-ps") {
        analysis.mbar_start_ps = std::stod(require_value("-mbar-start-ps"));
        return 0;
    }
    if (key == "-mbar-end-ps") {
        analysis.mbar_end_ps = std::stod(require_value("-mbar-end-ps"));
        return 0;
    }
    if (key == "-pbc") {
        analysis.pbc_mode = hpcmd::core::parse_pbc_mode(require_value("-pbc"));
        return 0;
    }
    if (key == "-phase-mode") {
        analysis.phase_mode = require_value("-phase-mode");
        return 0;
    }
    if (key == "-thermo-only") {
        analysis.thermo_only = true;
        return 0;
    }

    throw std::runtime_error("Unknown option: " + trimmed);
}

std::string Arguments::trim(std::string text) {
    auto not_space = [](unsigned char c) { return !std::isspace(c); };
    text.erase(text.begin(), std::find_if(text.begin(), text.end(), not_space));
    text.erase(std::find_if(text.rbegin(), text.rend(), not_space).base(), text.end());
    return text;
}

std::string Arguments::lowercase(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return text;
}

bool Arguments::parse_bool_token(std::string_view text, bool default_value) {
    if (text.empty()) {
        return default_value;
    }
    std::string token(text);
    token = lowercase(std::move(token));
    return token == "1" || token == "true" || token == "yes" || token == "on";
}

std::string Arguments::placement_policy_name(hpcmd::core::ThreadPlacementPolicy policy) {
    switch (policy) {
        case hpcmd::core::ThreadPlacementPolicy::kNone:
            return "none";
        case hpcmd::core::ThreadPlacementPolicy::kNumaLocalReplicaTeams:
            return "numa_local_replica_teams";
        case hpcmd::core::ThreadPlacementPolicy::kCompact:
        default:
            return "compact";
    }
}

std::string Arguments::simd_backend_name(hpcmd::core::SimdBackendPreference preference) {
    return std::string(hpcmd::core::simd_backend_name(preference));
}

std::string Arguments::platform_policy_name(hpcmd::core::RuntimePlatformPolicy policy) {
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

}  // namespace hpcmd::app
