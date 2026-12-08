#pragma once

#include <cstddef>
#include <functional>
#include <cstdint>
#include <vector>

#include "hpcmd/core/run_config.hpp"
#include "hpcmd/md/abf.hpp"
#include "hpcmd/md/bond_forces.hpp"
#include "hpcmd/md/minimizer.hpp"
#include "hpcmd/md/thermo_sample.hpp"

namespace hpcmd::md {

struct PreviewResult {
    std::size_t steps_completed = 0;
    std::size_t sample_interval = 1;
    MinimizerResult minimization{};
    ThermoSample initial{};
    ThermoSample final{};
};

using ThermoCallback = std::function<void(const ThermoSample&)>;
using FrameCallback = std::function<void(
    const hpcmd::core::SoAState& state,
    std::size_t step,
    std::size_t iteration)>;

struct SingleReplicaCheckpointView {
    const hpcmd::core::SoAState* state = nullptr;
    std::size_t warmup_steps_completed = 0;
    std::size_t production_steps_completed = 0;
    std::size_t iterations_completed = 0;
    double time_ps = 0.0;
    double temperature_k = 0.0;
    double target_temperature_k = 0.0;
    std::uint64_t rng_state = 0;
    std::uint64_t rng_stream = 0;
};

using CheckpointCallback = std::function<void(const SingleReplicaCheckpointView&)>;

struct SingleReplicaRunResult {
    std::size_t warmup_steps_completed = 0;
    std::size_t production_steps_completed = 0;
    std::size_t iterations_completed = 0;
    std::size_t thermo_sample_interval = 1;
    std::size_t trajectory_stride = 1;
    std::size_t trajectory_frames_written = 0;
    MinimizerResult minimization{};
    ThermoSample initial{};
    ThermoSample post_warmup{};
    ThermoSample final{};
    hpcmd::core::SoAState final_state{};
    std::uint64_t final_rng_state = 0;
    std::uint64_t final_rng_stream = 0;
    double final_time_ps = 0.0;
};

struct SingleReplicaContinuationState {
    hpcmd::core::SoAState state{};
    std::size_t warmup_steps_completed = 0;
    std::size_t production_steps_completed = 0;
    std::size_t iterations_completed = 0;
    double time_ps = 0.0;
    std::uint64_t rng_state = 0;
    std::uint64_t rng_stream = 0;
    std::vector<AbfBinSnapshot> abf_bins{};
    std::size_t abf_total_samples = 0;
    std::size_t abf_out_of_range_samples = 0;
};

[[nodiscard]] PreviewResult run_single_replica_bond_preview(
    const hpcmd::core::Model& model,
    const hpcmd::core::RunConfig& run_config,
    const ThermoCallback& on_sample = {});

[[nodiscard]] SingleReplicaRunResult run_single_replica_md(
    const hpcmd::core::Model& model,
    const hpcmd::core::RunConfig& run_config,
    const ThermoCallback& on_sample = {},
    const FrameCallback& on_frame = {},
    const CheckpointCallback& on_checkpoint = {});

[[nodiscard]] SingleReplicaRunResult resume_single_replica_md(
    const hpcmd::core::Model& model,
    const hpcmd::core::RunConfig& run_config,
    const SingleReplicaContinuationState& continuation,
    const ThermoCallback& on_sample = {},
    const FrameCallback& on_frame = {},
    const CheckpointCallback& on_checkpoint = {});

}  // namespace hpcmd::md
