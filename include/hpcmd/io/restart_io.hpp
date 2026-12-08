#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>

#include "hpcmd/core/model.hpp"
#include "hpcmd/core/run_config.hpp"
#include "hpcmd/core/soa_state.hpp"

namespace hpcmd::io {

struct RestartMetadata {
    std::size_t warmup_steps_completed = 0;
    std::size_t production_steps_completed = 0;
    std::size_t iterations_completed = 0;
    std::size_t target_warmup_steps = 0;
    std::size_t steps_per_iteration = 0;
    double time_ps = 0.0;
    double temperature_k = 0.0;
    double target_temperature_k = 0.0;
    std::uint64_t rng_state = 0;
    std::uint64_t rng_stream = 0;
};

struct RestartPayload {
    std::uint32_t version = 0;
    std::size_t particle_count = 0;
    std::size_t padded_count = 0;
    std::size_t chain_count = 0;
    double timestep_fs = 0.0;
    double collision_rate_ps = 0.0;
    hpcmd::core::Box box{};
    RestartMetadata metadata{};
    hpcmd::core::SoAState state{};
};

[[nodiscard]] RestartPayload read_restart_file(
    const std::filesystem::path& path,
    const hpcmd::core::Model& model);

void write_restart_file(
    const std::filesystem::path& path,
    const hpcmd::core::Model& model,
    const hpcmd::core::RunConfig& run_config,
    const hpcmd::core::SoAState& state,
    const RestartMetadata& metadata);

}  // namespace hpcmd::io
