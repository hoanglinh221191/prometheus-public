#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "hpcmd/core/model.hpp"
#include "hpcmd/core/run_config.hpp"
#include "hpcmd/remd/remd_runner.hpp"

namespace hpcmd::remd {

inline constexpr const char* kDefaultRemdManifestName = "remd_manifest.json";
inline constexpr const char* kRemdExchangeModeStateSwapVelocityRescale =
    "state_swap_velocity_rescale";

struct RemdOutputFiles {
    std::string trajectory_format{};
    std::string statistics_format{};
    std::filesystem::path run_log;
    std::filesystem::path run_status;
    std::filesystem::path global_statistics;
    std::vector<std::filesystem::path> replica_trajectories;
    std::vector<std::filesystem::path> replica_frame_indices;
    std::vector<std::filesystem::path> replica_restarts;
    std::vector<std::filesystem::path> replica_statistics;
};

struct RemdManifestReplicaRecord {
    std::size_t replica_index = 0;
    std::size_t temperature_index = 0;
    std::size_t walker_id = 0;
    double target_temperature_k = 0.0;
    std::filesystem::path trajectory;
    std::filesystem::path frame_index;
    std::filesystem::path restart;
    std::filesystem::path statistics;
    std::uint64_t rng_state = 0;
    std::uint64_t rng_stream = 0;
};

struct RemdManifestPayload {
    std::filesystem::path base_directory;
    std::size_t version = 0;
    std::size_t replicas = 0;
    std::size_t target_warmup_steps = 0;
    std::size_t warmup_steps_completed = 0;
    std::size_t production_steps_completed = 0;
    std::size_t iterations_completed = 0;
    std::size_t steps_per_iteration = 0;
    std::size_t checkpoint_interval_steps = 0;
    double time_ps = 0.0;
    double timestep_fs = 0.0;
    double collision_rate_ps = 0.0;
    std::string ensemble_kind{};
    std::string exchange_mode;
    std::string exchange_formula{};
    std::string lambda_schedule_path{};
    std::string lambda_schedule_preset{};
    std::string lambda_schedule_hash{};
    std::vector<hpcmd::core::AlchemicalLambdaState> resolved_lambda_states{};
    std::string trajectory_format{};
    std::string statistics_format{};
    hpcmd::core::CvConfig cv{};
    hpcmd::core::BiasConfig bias{};
    hpcmd::core::AbfConfig abf{};
    std::uint64_t exchange_rng_state = 0;
    std::uint64_t exchange_rng_stream = 0;
    std::vector<double> temperatures_k;
    std::vector<double> beta_mol_per_kj;
    std::vector<double> lambda_values;
    std::vector<std::size_t> hamiltonian_state_ids;
    std::vector<std::size_t> slot_to_walker;
    std::vector<std::size_t> walker_to_slot;
    RemdOutputFiles files{};
    std::vector<RemdManifestReplicaRecord> replica_records;
};

void write_remd_manifest(
    const std::filesystem::path& path,
    const hpcmd::core::Model& model,
    const hpcmd::core::RunConfig& run_config,
    const RemdRunResult& result,
    const RemdOutputFiles& files);

[[nodiscard]] RemdManifestPayload read_remd_manifest(
    const std::filesystem::path& path,
    const hpcmd::core::Model& model);

}  // namespace hpcmd::remd
