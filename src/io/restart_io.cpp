#include "hpcmd/io/restart_io.hpp"

#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include "hpcmd/io/atomic_file.hpp"

namespace hpcmd::io {
namespace {

inline constexpr char kRestartMagic[8] = {'P', 'R', 'S', 'T', 'v', '0', '0', '1'};

struct RestartHeaderPrefix {
    char magic[8];
    std::uint32_t version = 0;
    std::uint32_t reserved = 0;
};

struct RestartHeaderV1 {
    char magic[8];
    std::uint32_t version = 1;
    std::uint32_t reserved = 0;
    std::uint64_t particle_count = 0;
    std::uint64_t padded_count = 0;
    std::uint64_t chain_count = 0;
    std::uint64_t warmup_steps_completed = 0;
    std::uint64_t production_steps_completed = 0;
    std::uint64_t iterations_completed = 0;
    double time_ps = 0.0;
    double timestep_fs = 0.0;
    double collision_rate_ps = 0.0;
    double temperature_k = 0.0;
    std::uint64_t rng_state = 0;
    std::uint64_t rng_stream = 0;
    double box[9]{};
};

struct RestartHeaderV2 {
    char magic[8];
    std::uint32_t version = 2;
    std::uint32_t reserved = 0;
    std::uint64_t particle_count = 0;
    std::uint64_t padded_count = 0;
    std::uint64_t chain_count = 0;
    std::uint64_t warmup_steps_completed = 0;
    std::uint64_t production_steps_completed = 0;
    std::uint64_t iterations_completed = 0;
    std::uint64_t target_warmup_steps = 0;
    std::uint64_t steps_per_iteration = 0;
    double time_ps = 0.0;
    double timestep_fs = 0.0;
    double collision_rate_ps = 0.0;
    double temperature_k = 0.0;
    double target_temperature_k = 0.0;
    std::uint64_t rng_state = 0;
    std::uint64_t rng_stream = 0;
    double box[9]{};
};

template <typename BufferType>
void write_particle_block(
    std::ofstream& output,
    const BufferType& buffer,
    std::size_t particle_count,
    const char* label) {
    output.write(
        reinterpret_cast<const char*>(buffer.data()),
        static_cast<std::streamsize>(particle_count * sizeof(double)));
    if (!output) {
        throw std::runtime_error(std::string("Failed while writing restart block: ") + label);
    }
}

[[nodiscard]] bool boxes_match(
    const hpcmd::core::Box& lhs,
    const hpcmd::core::Box& rhs) noexcept {
    constexpr double kTolerance = 1.0e-9;
    auto near_equal = [](double a, double b) {
        return std::abs(a - b) <= kTolerance;
    };
    return
        near_equal(lhs.a.x, rhs.a.x) &&
        near_equal(lhs.a.y, rhs.a.y) &&
        near_equal(lhs.a.z, rhs.a.z) &&
        near_equal(lhs.b.x, rhs.b.x) &&
        near_equal(lhs.b.y, rhs.b.y) &&
        near_equal(lhs.b.z, rhs.b.z) &&
        near_equal(lhs.c.x, rhs.c.x) &&
        near_equal(lhs.c.y, rhs.c.y) &&
        near_equal(lhs.c.z, rhs.c.z);
}

template <typename BufferType>
void read_particle_block(
    std::ifstream& input,
    BufferType& buffer,
    std::size_t particle_count,
    const char* label) {
    input.read(
        reinterpret_cast<char*>(buffer.data()),
        static_cast<std::streamsize>(particle_count * sizeof(double)));
    if (!input) {
        throw std::runtime_error(std::string("Failed while reading restart block: ") + label);
    }
}

}  // namespace

RestartPayload read_restart_file(
    const std::filesystem::path& path,
    const hpcmd::core::Model& model) {
    std::ifstream input(path, std::ios::binary);
    if (!input.is_open()) {
        throw std::runtime_error("Unable to open restart file: " + path.string());
    }

    RestartHeaderPrefix prefix{};
    input.read(reinterpret_cast<char*>(&prefix), sizeof(prefix));
    if (!input) {
        throw std::runtime_error("Failed while reading restart header: " + path.string());
    }

    if (std::memcmp(prefix.magic, kRestartMagic, sizeof(kRestartMagic)) != 0) {
        throw std::runtime_error("Restart file has an unknown magic header: " + path.string());
    }

    input.seekg(0, std::ios::beg);

    RestartPayload payload;
    hpcmd::core::Box restart_box;
    if (prefix.version == 1U) {
        RestartHeaderV1 header{};
        input.read(reinterpret_cast<char*>(&header), sizeof(header));
        if (!input) {
            throw std::runtime_error("Failed while reading restart header: " + path.string());
        }
        if (header.particle_count != model.particle_count()) {
            throw std::runtime_error("Restart particle count does not match model.");
        }
        if (header.chain_count != model.chain_count) {
            throw std::runtime_error("Restart chain count does not match model.");
        }
        restart_box.a = {header.box[0], header.box[1], header.box[2]};
        restart_box.b = {header.box[3], header.box[4], header.box[5]};
        restart_box.c = {header.box[6], header.box[7], header.box[8]};
        payload.version = header.version;
        payload.particle_count = static_cast<std::size_t>(header.particle_count);
        payload.padded_count = static_cast<std::size_t>(header.padded_count);
        payload.chain_count = static_cast<std::size_t>(header.chain_count);
        payload.timestep_fs = header.timestep_fs;
        payload.collision_rate_ps = header.collision_rate_ps;
        payload.metadata.warmup_steps_completed =
            static_cast<std::size_t>(header.warmup_steps_completed);
        payload.metadata.production_steps_completed =
            static_cast<std::size_t>(header.production_steps_completed);
        payload.metadata.iterations_completed =
            static_cast<std::size_t>(header.iterations_completed);
        payload.metadata.time_ps = header.time_ps;
        payload.metadata.temperature_k = header.temperature_k;
        payload.metadata.rng_state = header.rng_state;
        payload.metadata.rng_stream = header.rng_stream;
    } else if (prefix.version == 2U) {
        RestartHeaderV2 header{};
        input.read(reinterpret_cast<char*>(&header), sizeof(header));
        if (!input) {
            throw std::runtime_error("Failed while reading restart header: " + path.string());
        }
        if (header.particle_count != model.particle_count()) {
            throw std::runtime_error("Restart particle count does not match model.");
        }
        if (header.chain_count != model.chain_count) {
            throw std::runtime_error("Restart chain count does not match model.");
        }
        restart_box.a = {header.box[0], header.box[1], header.box[2]};
        restart_box.b = {header.box[3], header.box[4], header.box[5]};
        restart_box.c = {header.box[6], header.box[7], header.box[8]};
        payload.version = header.version;
        payload.particle_count = static_cast<std::size_t>(header.particle_count);
        payload.padded_count = static_cast<std::size_t>(header.padded_count);
        payload.chain_count = static_cast<std::size_t>(header.chain_count);
        payload.timestep_fs = header.timestep_fs;
        payload.collision_rate_ps = header.collision_rate_ps;
        payload.metadata.warmup_steps_completed =
            static_cast<std::size_t>(header.warmup_steps_completed);
        payload.metadata.production_steps_completed =
            static_cast<std::size_t>(header.production_steps_completed);
        payload.metadata.iterations_completed =
            static_cast<std::size_t>(header.iterations_completed);
        payload.metadata.target_warmup_steps =
            static_cast<std::size_t>(header.target_warmup_steps);
        payload.metadata.steps_per_iteration =
            static_cast<std::size_t>(header.steps_per_iteration);
        payload.metadata.time_ps = header.time_ps;
        payload.metadata.temperature_k = header.temperature_k;
        payload.metadata.target_temperature_k = header.target_temperature_k;
        payload.metadata.rng_state = header.rng_state;
        payload.metadata.rng_stream = header.rng_stream;
    } else {
        throw std::runtime_error("Unsupported restart version: " + std::to_string(prefix.version));
    }

    if (!boxes_match(restart_box, model.box)) {
        throw std::runtime_error("Restart box does not match the loaded model.");
    }

    payload.box = restart_box;

    payload.state.resize(payload.particle_count);
    read_particle_block(input, payload.state.x, payload.particle_count, "x");
    read_particle_block(input, payload.state.y, payload.particle_count, "y");
    read_particle_block(input, payload.state.z, payload.particle_count, "z");
    read_particle_block(input, payload.state.vx, payload.particle_count, "vx");
    read_particle_block(input, payload.state.vy, payload.particle_count, "vy");
    read_particle_block(input, payload.state.vz, payload.particle_count, "vz");
    payload.state.zero_forces();

    return payload;
}

void write_restart_file(
    const std::filesystem::path& path,
    const hpcmd::core::Model& model,
    const hpcmd::core::RunConfig& run_config,
    const hpcmd::core::SoAState& state,
    const RestartMetadata& metadata) {
    const auto parent = path.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent);
    }

    const std::filesystem::path temp_path = make_atomic_temp_path(path);
    std::ofstream output(temp_path, std::ios::binary | std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open restart file: " + temp_path.string());
    }

    RestartHeaderV2 header{};
    std::memcpy(header.magic, kRestartMagic, sizeof(kRestartMagic));
    header.particle_count = model.particle_count();
    header.padded_count = state.padded_count;
    header.chain_count = model.chain_count;
    header.warmup_steps_completed = metadata.warmup_steps_completed;
    header.production_steps_completed = metadata.production_steps_completed;
    header.iterations_completed = metadata.iterations_completed;
    header.target_warmup_steps = metadata.target_warmup_steps;
    header.steps_per_iteration = metadata.steps_per_iteration;
    header.time_ps = metadata.time_ps;
    header.timestep_fs = run_config.md.timestep_fs;
    header.collision_rate_ps = run_config.md.collision_rate_ps;
    header.temperature_k = metadata.temperature_k;
    header.target_temperature_k = metadata.target_temperature_k;
    header.rng_state = metadata.rng_state;
    header.rng_stream = metadata.rng_stream;

    header.box[0] = model.box.a.x;
    header.box[1] = model.box.a.y;
    header.box[2] = model.box.a.z;
    header.box[3] = model.box.b.x;
    header.box[4] = model.box.b.y;
    header.box[5] = model.box.b.z;
    header.box[6] = model.box.c.x;
    header.box[7] = model.box.c.y;
    header.box[8] = model.box.c.z;

    output.write(reinterpret_cast<const char*>(&header), sizeof(header));
    if (!output) {
        throw std::runtime_error("Failed while writing restart header: " + path.string());
    }

    write_particle_block(output, state.x, model.particle_count(), "x");
    write_particle_block(output, state.y, model.particle_count(), "y");
    write_particle_block(output, state.z, model.particle_count(), "z");
    write_particle_block(output, state.vx, model.particle_count(), "vx");
    write_particle_block(output, state.vy, model.particle_count(), "vy");
    write_particle_block(output, state.vz, model.particle_count(), "vz");
    finish_atomic_output(output, temp_path);
    replace_file_atomically(temp_path, path);
}

}  // namespace hpcmd::io
