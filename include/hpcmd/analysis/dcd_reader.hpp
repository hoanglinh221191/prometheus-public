#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <vector>

namespace hpcmd::analysis {

struct DcdHeader {
    std::size_t atom_count = 0;
    std::size_t frame_count = 0;
    std::size_t start_step = 0;
    std::size_t save_interval_steps = 0;
    double timestep_akma = 0.0;
};

using DcdFrameCallback = std::function<void(
    std::size_t frame_index,
    const std::vector<float>& x,
    const std::vector<float>& y,
    const std::vector<float>& z)>;

[[nodiscard]] DcdHeader read_dcd_header(const std::filesystem::path& path);

void read_dcd_frames(
    const std::filesystem::path& path,
    const DcdFrameCallback& on_frame);

}  // namespace hpcmd::analysis
