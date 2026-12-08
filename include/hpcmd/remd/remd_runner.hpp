#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "hpcmd/core/model.hpp"
#include "hpcmd/core/run_config.hpp"
#include "hpcmd/md/abf.hpp"
#include "hpcmd/md/minimizer.hpp"
#include "hpcmd/md/thermo_sample.hpp"
#include "hpcmd/remd/exchange.hpp"

namespace hpcmd::remd {

struct ReplicaThermoSample {
    std::size_t replica_index = 0;
    std::size_t temperature_index = 0;
    std::size_t walker_id = 0;
    std::size_t lambda_index = 0;
    std::size_t hamiltonian_state_id = 0;
    double target_temperature_k = 0.0;
    double lambda = 1.0;
    hpcmd::md::ThermoSample sample{};
};

using RemdThermoCallback = std::function<void(const ReplicaThermoSample&)>;
using RemdExchangeCallback = std::function<void(const ExchangeAttempt&)>;
using RemdFrameCallback = std::function<void(
    const hpcmd::core::SoAState& state,
    std::size_t replica_index,
    std::size_t step,
    std::size_t iteration)>;

struct ReducedPotentialMatrixBlockView {
    std::size_t step = 0;
    std::size_t iteration = 0;
    std::size_t sweep = 0;
    std::size_t configuration_slot = 0;
    std::size_t configuration_walker_id = 0;
    std::size_t temperature_index = 0;
    std::size_t lambda_index = 0;
    std::size_t hamiltonian_state_id = 0;
    double time_ps = 0.0;
    double sampled_temperature_k = 0.0;
    double sampled_lambda = 1.0;
    std::vector<std::size_t> target_temperature_index{};
    std::vector<std::size_t> target_lambda_index{};
    std::vector<std::size_t> target_hamiltonian_state_id{};
    std::vector<double> target_temperature_k{};
    std::vector<double> target_lambda{};
    std::vector<double> beta_mol_per_kj{};
    std::vector<double> potential_kjmol{};
    std::vector<double> reduced_potential{};
};

using RemdReducedPotentialMatrixCallback =
    std::function<void(const ReducedPotentialMatrixBlockView&)>;

struct RemdReplicaCheckpointView {
    std::size_t replica_index = 0;
    std::size_t temperature_index = 0;
    std::size_t walker_id = 0;
    double target_temperature_k = 0.0;
    double potential_energy_kjmol = 0.0;
    double temperature_k = 0.0;
    const hpcmd::core::SoAState* state = nullptr;
    std::uint64_t rng_state = 0;
    std::uint64_t rng_stream = 0;
};

struct RemdCheckpointView {
    std::size_t warmup_steps_completed = 0;
    std::size_t production_steps_completed = 0;
    std::size_t iterations_completed = 0;
    double time_ps = 0.0;
    std::uint64_t exchange_rng_state = 0;
    std::uint64_t exchange_rng_stream = 0;
    std::vector<std::size_t> slot_to_walker{};
    std::vector<std::size_t> walker_to_slot{};
    std::vector<RemdReplicaCheckpointView> replicas{};
};

using RemdCheckpointCallback = std::function<void(const RemdCheckpointView&)>;

struct RemdReplicaResult {
    std::size_t replica_index = 0;
    std::size_t temperature_index = 0;
    std::size_t walker_id = 0;
    double target_temperature_k = 0.0;
    hpcmd::md::ThermoSample final{};
    hpcmd::core::SoAState final_state{};
    std::uint64_t final_rng_state = 0;
    std::uint64_t final_rng_stream = 0;
};

struct RemdRunResult {
    std::size_t replicas = 0;
    std::size_t warmup_steps_completed = 0;
    std::size_t production_steps_completed = 0;
    std::size_t iterations_completed = 0;
    std::size_t exchange_attempts = 0;
    std::size_t accepted_exchanges = 0;
    std::size_t trajectory_frames_written = 0;
    std::uint64_t exchange_rng_state = 0;
    std::uint64_t exchange_rng_stream = 0;
    double final_time_ps = 0.0;
    double segment_wall_seconds = 0.0;
    double replica_work_seconds = 0.0;
    double wave_idle_seconds = 0.0;
    double wave_idle_fraction = 0.0;
    double exchange_wall_seconds = 0.0;
    double exchange_energy_only_seconds = 0.0;
    double matrix_wall_seconds = 0.0;
    double matrix_energy_only_seconds = 0.0;
    std::size_t exchange_energy_evaluations = 0;
    std::size_t matrix_energy_evaluations = 0;
    std::size_t matrix_blocks_written = 0;
    hpcmd::md::MinimizerResult minimization{};
    TemperatureLadder ladder{};
    WalkerAssignment walker_assignment{};
    std::vector<RemdReplicaResult> replica_results{};
};

struct RemdReplicaContinuationState {
    std::size_t replica_index = 0;
    std::size_t temperature_index = 0;
    std::size_t walker_id = 0;
    double target_temperature_k = 0.0;
    hpcmd::core::SoAState state{};
    std::uint64_t rng_state = 0;
    std::uint64_t rng_stream = 0;
    std::vector<hpcmd::md::AbfBinSnapshot> abf_bins{};
    std::size_t abf_total_samples = 0;
    std::size_t abf_out_of_range_samples = 0;
};

struct RemdContinuationState {
    std::size_t warmup_steps_completed = 0;
    std::size_t production_steps_completed = 0;
    std::size_t iterations_completed = 0;
    double time_ps = 0.0;
    std::uint64_t exchange_rng_state = 0;
    std::uint64_t exchange_rng_stream = 0;
    std::vector<std::size_t> slot_to_walker{};
    std::vector<std::size_t> walker_to_slot{};
    std::vector<RemdReplicaContinuationState> replicas{};
};

void validate_remd_forcefield_compatibility(
    const hpcmd::core::Model& model,
    const hpcmd::core::RunConfig& run_config);

[[nodiscard]] RemdRunResult run_remd(
    const hpcmd::core::Model& model,
    const hpcmd::core::RunConfig& run_config,
    const RemdThermoCallback& on_sample = {},
    const RemdExchangeCallback& on_exchange = {},
    const RemdFrameCallback& on_frame = {},
    const RemdCheckpointCallback& on_checkpoint = {},
    const RemdReducedPotentialMatrixCallback& on_reduced_potential_matrix = {});

[[nodiscard]] RemdRunResult resume_remd(
    const hpcmd::core::Model& model,
    const hpcmd::core::RunConfig& run_config,
    const RemdContinuationState& continuation,
    const RemdThermoCallback& on_sample = {},
    const RemdExchangeCallback& on_exchange = {},
    const RemdFrameCallback& on_frame = {},
    const RemdCheckpointCallback& on_checkpoint = {},
    const RemdReducedPotentialMatrixCallback& on_reduced_potential_matrix = {});

}  // namespace hpcmd::remd
