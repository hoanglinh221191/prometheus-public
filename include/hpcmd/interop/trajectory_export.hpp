#pragma once

#include <cstddef>
#include <filesystem>

#include "hpcmd/core/model.hpp"
#include "hpcmd/core/pbc.hpp"

namespace hpcmd::interop {

struct PtrajToPdbOptions {
    double begin_ps = 0.0;
    double end_ps = -1.0;
    double dt_ps = 0.0;
    hpcmd::core::PbcMode pbc_mode = hpcmd::core::PbcMode::kWholeWrap;
};

struct PtrajToPdbResult {
    std::filesystem::path output_path{};
    std::size_t scanned_frames = 0;
    std::size_t written_frames = 0;
    std::size_t atoms_per_model = 0;
};

[[nodiscard]] PtrajToPdbResult convert_ptraj_to_pdb(
    const hpcmd::core::Model& model,
    const std::filesystem::path& trajectory_path,
    const std::filesystem::path& output_path,
    const PtrajToPdbOptions& options = {});

}  // namespace hpcmd::interop
