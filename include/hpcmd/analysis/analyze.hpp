#pragma once

#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

#include "hpcmd/core/pbc.hpp"
#include "hpcmd/analysis/mbar.hpp"
#include "hpcmd/core/model.hpp"

namespace hpcmd::analysis {

enum class CvEnergySource {
    kTotal,
    kPotential,
};

struct FrameIndexRecord {
    std::size_t frame_index = 0;
    std::string phase{};
    std::size_t iteration = 0;
    std::size_t step = 0;
    double time_ps = 0.0;
};

struct AnalysisOptions {
    std::string suite{"default"};
    std::string observables{};
    std::string distance_probes{};
    std::size_t density_bins = 64;
    std::size_t diffusion_max_lag_frames = 256;
    std::size_t cv_blocks = 10;
    CvEnergySource cv_energy_source = CvEnergySource::kTotal;
    MbarOptions mbar{};
    hpcmd::core::PbcMode pbc_mode = hpcmd::core::PbcMode::kWholeWrap;
    double begin_time_ps = 0.0;
    double end_time_ps = -1.0;
    double dt_ps = 0.0;
    std::size_t worker_threads = 1;
    bool thermo_only = false;
    std::filesystem::path statistics_path{};
    std::filesystem::path abf_window_manifest_path{};
    std::filesystem::path dilute_manifest_path{};
    std::filesystem::path fe_spec_path{};
    std::string phase_mode{};
};

struct AnalysisResult {
    bool remd = false;
    std::size_t frames = 0;
    std::size_t replicas = 0;
    bool wrote_mbar = false;
    std::size_t warnings = 0;
};

[[nodiscard]] std::vector<FrameIndexRecord> read_frame_index_csv(
    const std::filesystem::path& path);

[[nodiscard]] AnalysisResult analyze_single_trajectory(
    const hpcmd::core::Model& model,
    const std::filesystem::path& trajectory_path,
    const std::filesystem::path& output_dir,
    const AnalysisOptions& options = {});

[[nodiscard]] AnalysisResult analyze_remd_manifest(
    const hpcmd::core::Model& model,
    const std::filesystem::path& manifest_path,
    const std::filesystem::path& output_dir,
    const AnalysisOptions& options = {});

}  // namespace hpcmd::analysis
