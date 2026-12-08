#pragma once

#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

namespace hpcmd::analysis {

struct MbarStateData {
    double temperature_k = 0.0;
    std::vector<double> energies_kjmol{};
};

struct MbarOptions {
    std::size_t target_points = 200;
    std::size_t bootstraps = 0;
    std::size_t stride = 1;
    std::size_t max_iterations = 10000;
    std::size_t acceleration_depth = 5;
    double tolerance = 1.0e-8;
    double start_time_ps = 0.0;
    double end_time_ps = -1.0;
    bool write_trace = true;
};

struct MbarConvergenceTrace {
    std::size_t iteration = 0;
    double residual = 0.0;
    double residual_ratio = 0.0;
    double damping = 1.0;
    bool accelerated = false;
};

struct MbarResult {
    bool converged = false;
    bool used_bar = false;
    bool insufficient_overlap = false;
    bool stalled = false;
    bool finite = true;
    std::size_t iterations = 0;
    std::size_t max_iterations = 0;
    std::size_t acceleration_depth = 0;
    std::size_t bootstraps_completed = 0;
    std::size_t bootstraps_skipped = 0;
    double residual = 0.0;
    double best_residual = 0.0;
    double max_abs_residual = 0.0;
    double fixed_point_step = 0.0;
    double tolerance = 0.0;
    double elapsed_seconds = 0.0;
    double min_adjacent_overlap = 0.0;
    double peak_temperature_k = 0.0;
    double peak_heat_capacity_kjmol_per_k = 0.0;
    double peak_temperature_std_k = 0.0;
    std::string solver_mode{};
    std::vector<double> sampled_temperatures_k{};
    std::vector<std::size_t> sample_counts{};
    std::vector<double> reduced_free_energies{};
    std::vector<double> ess{};
    std::vector<double> adjacent_overlap{};
    std::vector<double> target_temperatures_k{};
    std::vector<double> mean_energy_kjmol{};
    std::vector<double> energy_stddev_kjmol{};
    std::vector<double> heat_capacity_kjmol_per_k{};
    std::vector<double> heat_capacity_stddev_kjmol_per_k{};
    std::vector<MbarConvergenceTrace> convergence_trace{};
};

struct MbarMatrixState {
    std::size_t temperature_index = 0;
    std::size_t lambda_index = 0;
    std::size_t hamiltonian_state_id = 0;
    double temperature_k = 0.0;
    double lambda = 1.0;
    double beta_mol_per_kj = 0.0;
};

struct MbarMatrixSample {
    std::size_t sampled_state = 0;
    std::vector<double> reduced_potential_by_state{};
};

struct MbarMatrixInput {
    std::vector<MbarMatrixState> states{};
    std::vector<std::size_t> sample_counts{};
    std::vector<MbarMatrixSample> samples{};
};

struct MbarMatrixResult {
    bool converged = false;
    bool finite = true;
    bool used_bar = false;
    bool insufficient_overlap = false;
    bool stalled = false;
    std::size_t iterations = 0;
    std::size_t max_iterations = 0;
    double residual = 0.0;
    double best_residual = 0.0;
    double max_abs_residual = 0.0;
    double fixed_point_step = 0.0;
    double tolerance = 0.0;
    double min_adjacent_overlap = 0.0;
    double reference_beta_mol_per_kj = 0.0;
    std::string solver_mode{};
    std::vector<std::size_t> sample_counts{};
    std::vector<double> reduced_free_energies{};
    std::vector<double> delta_f_from_state0{};
    std::vector<double> delta_g_from_state0_kjmol{};
    std::vector<double> ess{};
    std::vector<double> adjacent_overlap{};
    std::vector<std::vector<double>> overlap_matrix{};
};

[[nodiscard]] MbarResult run_mbar(
    const std::vector<MbarStateData>& states,
    const MbarOptions& options = {});

[[nodiscard]] MbarMatrixResult run_mbar_matrix(
    const MbarMatrixInput& input,
    const MbarOptions& options = {});

void write_mbar_outputs(
    const std::filesystem::path& output_dir,
    const MbarResult& result);

}  // namespace hpcmd::analysis
