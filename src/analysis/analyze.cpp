#include "hpcmd/analysis/analyze.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "hpcmd/analysis/dcd_reader.hpp"
#include "hpcmd/analysis/mbar.hpp"
#include "hpcmd/analysis/scientific_observables.hpp"
#include "hpcmd/core/pbc.hpp"
#include "hpcmd/exec/jthread_executor.hpp"
#include "hpcmd/fe/alchemical.hpp"
#include "hpcmd/io/pstat.hpp"
#include "hpcmd/io/ptraj.hpp"
#include "hpcmd/md/abf.hpp"
#include "hpcmd/md/cv.hpp"
#include "hpcmd/remd/exchange.hpp"
#include "hpcmd/remd/remd_manifest.hpp"

namespace hpcmd::analysis {
namespace {

inline constexpr std::size_t kDefaultHistogramBins = 100;
inline constexpr std::size_t kExchangeWindowIterations = 100;
inline constexpr double kTimeEpsilon = 1.0e-9;
inline constexpr double kBoltzmannKjMolK = 0.008314462618;
inline constexpr double kMolarToNumberDensityNm3 = 0.602214076;
inline constexpr std::uint64_t kAlchemicalBootstrapSeed = 0x5A17C0DE20260521ULL;
inline constexpr double kAbfMinimumOccupiedFraction = 0.8;
inline constexpr double kAbfHighOutOfRangeFraction = 0.05;
inline constexpr double kAbfHighOverlapDisagreementKjMolNm = 5.0;
inline constexpr std::size_t kAbfConvergedEnoughSamples = 2;

[[nodiscard]] std::string lowercase(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return text;
}

struct TrajectoryFrameContext {
    std::size_t frame_index = 0;
    std::string phase{};
    std::size_t iteration = 0;
    std::size_t step = 0;
    double time_ps = 0.0;
    std::size_t replica_slot = 0;
    std::size_t temperature_index = 0;
    std::size_t walker_id = 0;
    double target_temperature_k = 0.0;
};

struct FrameWindowState {
    double begin_ps = 0.0;
    double end_ps = -1.0;
    double dt_ps = 0.0;
    bool have_last_selected = false;
    double last_selected_time_ps = 0.0;

    [[nodiscard]] bool accept(double time_ps) {
        if (time_ps + kTimeEpsilon < begin_ps) {
            return false;
        }
        if (end_ps >= 0.0 && time_ps - kTimeEpsilon > end_ps) {
            return false;
        }
        if (dt_ps > 0.0 && have_last_selected &&
            time_ps + kTimeEpsilon < last_selected_time_ps + dt_ps) {
            return false;
        }
        have_last_selected = true;
        last_selected_time_ps = time_ps;
        return true;
    }
};

struct FileInspectionSummary {
    std::string kind{};
    std::string path{};
    std::uint64_t file_size_bytes = 0;
    std::uint64_t dirty_tail_bytes = 0;
    bool recoverable = false;
    bool clean_close = false;
    std::uint64_t model_fingerprint_u64 = 0;
};

struct AnalysisDiagnostics {
    std::vector<std::string> warnings{};
    std::vector<FileInspectionSummary> files{};
    std::size_t trajectory_frames_scanned = 0;
    std::size_t selected_frames = 0;
    std::size_t filtered_frames = 0;
    std::size_t thermo_samples_scanned = 0;
    std::size_t thermo_samples_selected = 0;
    std::size_t exchange_attempts_scanned = 0;
    std::size_t unmatched_trajectory_frames = 0;
    std::size_t missing_statistics_files = 0;
    bool statistics_available = false;
    bool wrote_resource_summary = false;
    double trajectory_seconds = 0.0;
    double statistics_seconds = 0.0;
    double metric_seconds = 0.0;
    double mbar_seconds = 0.0;
};

struct AxisDensityAccumulator {
    double length_nm = 0.0;
    double cross_section_nm2 = 0.0;
    std::vector<double> histogram{};
};

struct DensityAccumulator {
    std::size_t bins = 64;
    AxisDensityAccumulator x{};
    AxisDensityAccumulator y{};
    AxisDensityAccumulator z{};
    std::size_t frames = 0;
};

struct SummaryMetrics {
    double mean_largest_fraction = 0.0;
    double mean_second_largest_fraction = 0.0;
    double mean_cluster_count = 0.0;
    double mean_system_rg_nm = 0.0;
    double mean_largest_cluster_rg_nm = 0.0;
    double mean_chain_rg_nm = 0.0;
    double mean_contact_pair_fraction = 0.0;
    double mean_dense_chain_fraction = 0.0;
    double mean_largest_cluster_beads = 0.0;
    std::size_t thermo_samples = 0;
    double mean_potential_kjmol = 0.0;
    double mean_total_kjmol = 0.0;
    double mean_temperature_k = 0.0;
    double max_temperature_k = 0.0;
};

struct ChainRgStats {
    std::size_t samples = 0;
    double sum = 0.0;
    double sum_sq = 0.0;
    double min = std::numeric_limits<double>::max();
    double max = 0.0;
};

struct ContactLifetimeStats {
    std::size_t segments = 0;
    std::size_t total_frames = 0;
    std::size_t max_frames = 0;
    double total_duration_ps = 0.0;
    double max_duration_ps = 0.0;
    bool active = false;
    std::size_t current_frames = 0;
    double current_start_ps = 0.0;
    double current_last_ps = 0.0;
};

struct ThermoLite {
    std::string phase{};
    std::size_t replica_slot = 0;
    std::size_t temperature_index = 0;
    std::size_t walker_id = 0;
    double target_temperature_k = 0.0;
    std::size_t iteration = 0;
    std::size_t step = 0;
    double time_ps = 0.0;
    double bond_kjmol = 0.0;
    double hps_kjmol = 0.0;
    double debye_kjmol = 0.0;
    double potential_kjmol = 0.0;
    double kinetic_kjmol = 0.0;
    double total_kjmol = 0.0;
    double temperature_k = 0.0;
    double max_force_norm = 0.0;
    std::size_t neighbor_tile_pairs = 0;
    std::size_t neighbor_particle_pairs = 0;
    bool neighbor_list_rebuilt = false;
};

struct CvStateSeries {
    double target_temperature_k = 0.0;
    std::vector<double> total_energy_kjmol{};
    std::vector<double> potential_energy_kjmol{};
    double sum_potential_kjmol = 0.0;
    double sum_kinetic_kjmol = 0.0;
    double sum_observed_temperature_k = 0.0;
    double first_time_ps = std::numeric_limits<double>::infinity();
    double last_time_ps = -std::numeric_limits<double>::infinity();
};

struct ScalarStats {
    std::size_t samples = 0;
    double mean = 0.0;
    double stddev = 0.0;
    double standard_error = 0.0;
    double min = 0.0;
    double max = 0.0;
};

struct DirectCvSummary {
    std::size_t samples = 0;
    double mean_energy_kjmol = 0.0;
    double stddev_energy_kjmol = 0.0;
    double cv_kjmol_per_k = 0.0;
};

struct WalkerSummaryStats {
    std::size_t trace_samples = 0;
    std::size_t cluster_samples = 0;
    double slot_sum = 0.0;
    double target_temperature_sum = 0.0;
    double potential_sum = 0.0;
    double total_energy_sum = 0.0;
    std::size_t min_slot = std::numeric_limits<std::size_t>::max();
    std::size_t max_slot = 0;
    double cluster_count_sum = 0.0;
    double largest_cluster_fraction_sum = 0.0;
};

struct WalkerRoundtripStats {
    std::size_t hot_visits = 0;
    std::size_t roundtrips = 0;
    bool seen_cold = true;
    bool reached_hot_since_cold = false;
};

struct ExchangePairStats {
    double lower_temperature_k = 0.0;
    double upper_temperature_k = 0.0;
    std::size_t attempts = 0;
    std::size_t accepted = 0;
};

struct ExchangeWindowStats {
    double lower_temperature_k = 0.0;
    double upper_temperature_k = 0.0;
    std::size_t attempts = 0;
    std::size_t accepted = 0;
};

struct ResourceSummary {
    bool available = false;
    std::string command{};
    std::string status{};
    std::string note{};
    double wall_seconds = 0.0;
    double cpu_seconds = 0.0;
    double average_cpu_cores = 0.0;
    double rss_peak_mb = 0.0;
    std::size_t worker_threads = 0;
    std::size_t threads_per_replica = 0;
    std::size_t active_replicas = 0;
    std::size_t waves = 0;
};

struct AlchemicalWindowStats {
    struct DhdlSample {
        double elec_kjmol = 0.0;
        double nb_kjmol = 0.0;
    };

    std::size_t lambda_index = 0;
    std::size_t samples = 0;
    double lambda_elec_sum = 0.0;
    double lambda_nb_sum = 0.0;
    double dhdl_sum = 0.0;
    double dhdl_sq_sum = 0.0;
    double dhdl_elec_sum = 0.0;
    double dhdl_nb_sum = 0.0;
    double potential_sum = 0.0;
    double restraint_sum = 0.0;
    std::vector<DhdlSample> dhdl_samples{};
    std::vector<double> restraint_samples{};

    [[nodiscard]] double lambda_elec_mean() const noexcept {
        return samples == 0U ? 0.0 : lambda_elec_sum / static_cast<double>(samples);
    }

    [[nodiscard]] double lambda_nb_mean() const noexcept {
        return samples == 0U ? 0.0 : lambda_nb_sum / static_cast<double>(samples);
    }

    [[nodiscard]] double dhdl_mean() const noexcept {
        return samples == 0U ? 0.0 : dhdl_sum / static_cast<double>(samples);
    }

    [[nodiscard]] double dhdl_stderr() const noexcept {
        if (samples <= 1U) {
            return 0.0;
        }
        const double mean = dhdl_mean();
        const double variance =
            std::max(0.0, dhdl_sq_sum / static_cast<double>(samples) - mean * mean);
        return std::sqrt(variance / static_cast<double>(samples));
    }

    [[nodiscard]] double dhdl_elec_mean() const noexcept {
        return samples == 0U ? 0.0 : dhdl_elec_sum / static_cast<double>(samples);
    }

    [[nodiscard]] double dhdl_nb_mean() const noexcept {
        return samples == 0U ? 0.0 : dhdl_nb_sum / static_cast<double>(samples);
    }

    [[nodiscard]] double potential_mean() const noexcept {
        return samples == 0U ? 0.0 : potential_sum / static_cast<double>(samples);
    }

    [[nodiscard]] double restraint_mean() const noexcept {
        return samples == 0U ? 0.0 : restraint_sum / static_cast<double>(samples);
    }
};

struct MatrixStateKey {
    std::size_t temperature_index = 0;
    std::size_t lambda_index = 0;
    std::size_t hamiltonian_state_id = 0;

    [[nodiscard]] bool operator<(const MatrixStateKey& other) const noexcept {
        if (temperature_index != other.temperature_index) {
            return temperature_index < other.temperature_index;
        }
        if (lambda_index != other.lambda_index) {
            return lambda_index < other.lambda_index;
        }
        return hamiltonian_state_id < other.hamiltonian_state_id;
    }
};

struct AlchemicalFeDataset {
    std::string label{};
    std::filesystem::path manifest_path{};
    std::size_t replicas = 0;
    std::size_t total_samples = 0;
    std::vector<AlchemicalWindowStats> windows{};
    double coupling_delta_g_kjmol = 0.0;
    double decouple_delta_g_kjmol = 0.0;
    double mean_restraint_kjmol = 0.0;
    hpcmd::analysis::MbarMatrixInput matrix_input{};
    hpcmd::analysis::MbarMatrixResult matrix_mbar{};
    bool has_matrix_mbar = false;
    std::size_t matrix_blocks = 0;
    std::vector<double> independent_decouple_delta_g_kjmol{};
};

struct AlchemicalCorrectionSummary {
    hpcmd::fe::AlchemicalCorrectionConfig config{};
    std::filesystem::path spec_path{};
    double reference_temperature_k = 300.0;
    double standard_state_number_density_nm3 = 0.0;
    double restraint_volume_nm3 = 0.0;
    double dense_mean_restraint_kjmol = 0.0;
    double dilute_mean_restraint_kjmol = 0.0;
    double restraint_correction_kjmol = 0.0;
    double standard_state_correction_kjmol = 0.0;
    double total_correction_kjmol = 0.0;
};

struct UncertaintyEstimate {
    double stderr_kjmol = 0.0;
    std::size_t samples = 0;
    std::string status{"disabled"};
};

struct DatasetUncertainty {
    UncertaintyEstimate block{};
    UncertaintyEstimate bootstrap{};
    UncertaintyEstimate independent{};
};

struct ChainSpan {
    std::size_t begin = 0;
    std::size_t end = 0;
    std::size_t bead_count = 0;
};

struct ModelCache {
    std::vector<ChainSpan> chain_spans{};
    std::vector<std::size_t> particle_chain{};
    std::vector<double> particle_weights{};
    std::vector<std::size_t> chain_particle_count{};
    std::vector<std::size_t> pair_offsets{};
    std::uint64_t ptraj_fingerprint = 0;
    std::uint64_t pstat_fingerprint = 0;
    double max_contact_cutoff_nm = 0.0;
    double box_volume_nm3 = 0.0;
    std::size_t pair_count = 0;
};

struct MetricScratch {
    std::vector<float> x{};
    std::vector<float> y{};
    std::vector<float> z{};
    std::vector<int> cell_head{};
    std::vector<int> particle_next{};
    std::vector<std::uint8_t> pair_flags{};
    std::vector<std::size_t> dsu_parent{};
    std::vector<std::uint8_t> dsu_rank{};
    std::vector<std::size_t> root_chain_counts{};
    std::vector<std::size_t> root_bead_counts{};
    std::vector<std::size_t> all_particles{};
    std::vector<std::size_t> largest_cluster_particles{};
};

struct ContactGraph {
    std::size_t cluster_count = 0;
    std::size_t largest_root = 0;
    std::size_t largest_cluster_chains = 0;
    std::size_t largest_cluster_beads = 0;
    std::size_t second_largest_cluster_chains = 0;
    double largest_cluster_fraction = 0.0;
    double second_largest_cluster_fraction = 0.0;
    std::size_t contacting_chain_pairs = 0;
    std::size_t interchain_bead_contacts = 0;
    std::vector<std::uint8_t> pair_flags{};
    std::vector<bool> largest_cluster_chain_mask{};
    std::vector<std::pair<std::size_t, std::size_t>> cluster_histogram_entries{};
};

struct FrameMetrics {
    std::size_t cluster_count = 0;
    std::size_t largest_cluster_chains = 0;
    std::size_t largest_cluster_beads = 0;
    std::size_t second_largest_cluster_chains = 0;
    double largest_cluster_fraction = 0.0;
    double second_largest_cluster_fraction = 0.0;
    std::size_t dense_chain_count = 0;
    std::size_t dilute_chain_count = 0;
    double system_rg_nm = 0.0;
    double largest_cluster_rg_nm = 0.0;
    double mean_chain_rg_nm = 0.0;
    std::size_t contacting_chain_pairs = 0;
    double contact_pair_fraction = 0.0;
    std::size_t interchain_bead_contacts = 0;
    double dense_chain_fraction = 0.0;
    double dilute_chain_fraction = 0.0;
    double dense_chain_number_density_nm3 = 0.0;
    double dilute_chain_number_density_nm3 = 0.0;
    double dense_bead_number_density_nm3 = 0.0;
    double dilute_bead_number_density_nm3 = 0.0;
    std::vector<double> chain_rg_nm{};
    std::vector<bool> largest_cluster_chain_mask{};
    std::vector<std::uint8_t> pair_flags{};
    std::vector<std::pair<std::size_t, std::size_t>> cluster_histogram_entries{};
};

class DisjointSet {
public:
    DisjointSet(std::vector<std::size_t>& parent, std::vector<std::uint8_t>& rank, std::size_t size)
        : parent_(parent),
          rank_(rank) {
        parent_.resize(size);
        rank_.assign(size, 0U);
        for (std::size_t i = 0; i < size; ++i) {
            parent_[i] = i;
        }
    }

    std::size_t find(std::size_t value) {
        if (parent_[value] != value) {
            parent_[value] = find(parent_[value]);
        }
        return parent_[value];
    }

    void unite(std::size_t lhs, std::size_t rhs) {
        lhs = find(lhs);
        rhs = find(rhs);
        if (lhs == rhs) {
            return;
        }
        if (rank_[lhs] < rank_[rhs]) {
            std::swap(lhs, rhs);
        }
        parent_[rhs] = lhs;
        if (rank_[lhs] == rank_[rhs]) {
            ++rank_[lhs];
        }
    }

private:
    std::vector<std::size_t>& parent_;
    std::vector<std::uint8_t>& rank_;
};

[[nodiscard]] std::string trim(std::string text) {
    auto not_space = [](unsigned char c) { return std::isspace(c) == 0; };
    text.erase(text.begin(), std::find_if(text.begin(), text.end(), not_space));
    text.erase(std::find_if(text.rbegin(), text.rend(), not_space).base(), text.end());
    return text;
}

[[nodiscard]] std::vector<std::string> split_csv(const std::string& line) {
    std::vector<std::string> fields;
    std::stringstream stream(line);
    std::string field;
    while (std::getline(stream, field, ',')) {
        fields.push_back(trim(field));
    }
    return fields;
}

[[nodiscard]] std::string json_escape(const std::string& value) {
    std::string escaped;
    escaped.reserve(value.size());
    for (const char ch : value) {
        switch (ch) {
            case '\\':
                escaped += "\\\\";
                break;
            case '"':
                escaped += "\\\"";
                break;
            case '\n':
                escaped += "\\n";
                break;
            case '\r':
                escaped += "\\r";
                break;
            case '\t':
                escaped += "\\t";
                break;
            default:
                escaped += ch;
                break;
        }
    }
    return escaped;
}

[[nodiscard]] std::size_t pair_count_for_chains(std::size_t chain_count) {
    return chain_count < 2 ? 0U : chain_count * (chain_count - 1U) / 2U;
}

[[nodiscard]] std::size_t flat_pair_index(
    const ModelCache& cache,
    std::size_t chain_i,
    std::size_t chain_j) {
    if (chain_i > chain_j) {
        std::swap(chain_i, chain_j);
    }
    return cache.pair_offsets[chain_i] + (chain_j - chain_i - 1U);
}

[[nodiscard]] std::size_t bin_index(double coordinate, double box_length_nm, std::size_t bins) {
    if (box_length_nm <= 0.0 || bins == 0U) {
        return 0U;
    }
    double normalized = coordinate / box_length_nm;
    normalized -= std::floor(normalized);
    std::size_t index = static_cast<std::size_t>(normalized * static_cast<double>(bins));
    if (index >= bins) {
        index = bins - 1U;
    }
    return index;
}

[[nodiscard]] double box_volume_nm3(const hpcmd::core::Model& model) {
    const auto lengths = hpcmd::core::orthorhombic_box_lengths(model.box);
    return lengths.x * lengths.y * lengths.z;
}

[[nodiscard]] ModelCache build_model_cache(const hpcmd::core::Model& model) {
    ModelCache cache;
    cache.chain_spans.resize(model.chain_count);
    cache.chain_particle_count.resize(model.chain_count, 0U);
    cache.particle_chain.resize(model.particle_count(), 0U);
    cache.particle_weights.resize(model.particle_count(), 1.0);
    cache.pair_offsets.resize(model.chain_count, 0U);
    cache.ptraj_fingerprint = hpcmd::io::compute_ptraj_model_fingerprint(model);
    cache.pstat_fingerprint = hpcmd::io::compute_pstat_model_fingerprint(model);
    cache.box_volume_nm3 = box_volume_nm3(model);
    cache.pair_count = pair_count_for_chains(model.chain_count);

    std::size_t pair_offset = 0U;
    for (std::size_t chain = 0; chain < model.chain_count; ++chain) {
        const std::size_t begin = model.chain_offsets[chain];
        const std::size_t end = model.chain_offsets[chain + 1U];
        cache.chain_spans[chain] = ChainSpan{begin, end, end - begin};
        cache.chain_particle_count[chain] = end - begin;
        cache.pair_offsets[chain] = pair_offset;
        pair_offset += model.chain_count > chain + 1U ? model.chain_count - chain - 1U : 0U;
        for (std::size_t particle = begin; particle < end; ++particle) {
            cache.particle_chain[particle] = chain;
            const double mass = model.particles.mass[particle];
            cache.particle_weights[particle] = mass > 0.0 ? mass : 1.0;
        }
    }

    double max_sigma = 0.0;
    for (std::size_t particle = 0; particle < model.particle_count(); ++particle) {
        max_sigma = std::max(max_sigma, model.particles.sigma[particle]);
    }
    cache.max_contact_cutoff_nm = 1.2 * max_sigma;
    return cache;
}

void append_warning(AnalysisDiagnostics& diagnostics, const std::string& warning) {
    diagnostics.warnings.push_back(warning);
}

[[nodiscard]] bool boxes_compatible(
    const hpcmd::core::Box& lhs,
    const hpcmd::core::Box& rhs) {
    const auto a = hpcmd::core::orthorhombic_box_lengths(lhs);
    const auto b = hpcmd::core::orthorhombic_box_lengths(rhs);
    constexpr double kToleranceNm = 1.0e-6;
    return std::abs(a.x - b.x) <= kToleranceNm &&
           std::abs(a.y - b.y) <= kToleranceNm &&
           std::abs(a.z - b.z) <= kToleranceNm;
}

void append_fingerprint_warning(
    AnalysisDiagnostics& diagnostics,
    const std::string& kind,
    const std::filesystem::path& path,
    std::uint64_t file_fingerprint,
    std::uint64_t model_fingerprint) {
    std::ostringstream message;
    message << kind << " model fingerprint mismatch, but structural metadata is compatible; "
            << "continuing with warning. file_fingerprint=" << file_fingerprint
            << " model_fingerprint=" << model_fingerprint
            << " path=" << path.string();
    append_warning(diagnostics, message.str());
}

void record_ptraj_inspection(
    const hpcmd::core::Model& model,
    const std::filesystem::path& path,
    AnalysisDiagnostics& diagnostics) {
    if (!hpcmd::io::is_ptraj_path(path) || !std::filesystem::exists(path)) {
        return;
    }
    const auto inspection = hpcmd::io::inspect_ptraj(path);
    diagnostics.files.push_back(FileInspectionSummary{
        "trajectory",
        path.string(),
        inspection.file_size_bytes,
        inspection.dirty_tail_bytes,
        inspection.recoverable,
        inspection.clean_close,
        inspection.header.model_fingerprint_u64,
    });
    const std::uint64_t fingerprint = hpcmd::io::compute_ptraj_model_fingerprint(model);
    if (inspection.header.model_fingerprint_u64 != fingerprint) {
        if (inspection.header.particle_count != model.particle_count()) {
            throw std::runtime_error("Trajectory particle count mismatch: " + path.string());
        }
        if (inspection.header.chain_count != model.chain_count) {
            throw std::runtime_error("Trajectory chain count mismatch: " + path.string());
        }
        if (!boxes_compatible(inspection.header.box, model.box)) {
            throw std::runtime_error("Trajectory box mismatch: " + path.string());
        }
        append_fingerprint_warning(
            diagnostics,
            "Trajectory",
            path,
            inspection.header.model_fingerprint_u64,
            fingerprint);
    }
    if (inspection.dirty_tail_bytes > 0U) {
        append_warning(
            diagnostics,
            "Trajectory has a dirty tail beyond the last valid COMMIT and will be analyzed only up to the committed extent: " +
                path.string());
    }
}

void record_pstat_inspection(
    const hpcmd::core::Model& model,
    const std::filesystem::path& path,
    std::string kind,
    AnalysisDiagnostics& diagnostics) {
    if (!hpcmd::io::is_pstat_path(path) || !std::filesystem::exists(path)) {
        return;
    }
    const auto inspection = hpcmd::io::inspect_pstat(path);
    diagnostics.files.push_back(FileInspectionSummary{
        std::move(kind),
        path.string(),
        inspection.file_size_bytes,
        inspection.dirty_tail_bytes,
        inspection.recoverable,
        inspection.clean_close,
        inspection.header.model_fingerprint_u64,
    });
    const std::uint64_t fingerprint = hpcmd::io::compute_pstat_model_fingerprint(model);
    if (inspection.header.model_fingerprint_u64 != fingerprint) {
        if (!inspection.header.model_name.empty() && inspection.header.model_name != model.name) {
            throw std::runtime_error("Statistics model name mismatch: " + path.string());
        }
        if (!inspection.header.forcefield_id.empty() &&
            inspection.header.forcefield_id != model.forcefield.id) {
            throw std::runtime_error("Statistics forcefield id mismatch: " + path.string());
        }
        append_fingerprint_warning(
            diagnostics,
            "Statistics",
            path,
            inspection.header.model_fingerprint_u64,
            fingerprint);
    }
    if (inspection.dirty_tail_bytes > 0U) {
        append_warning(
            diagnostics,
            "Statistics file has a dirty tail beyond the last valid COMMIT and will be analyzed only up to the committed extent: " +
                path.string());
    }
}

void accumulate_density(
    DensityAccumulator& density,
    const std::vector<float>& x,
    const std::vector<float>& y,
    const std::vector<float>& z) {
    for (std::size_t particle = 0; particle < x.size(); ++particle) {
        density.x.histogram[bin_index(static_cast<double>(x[particle]), density.x.length_nm, density.bins)] += 1.0;
        density.y.histogram[bin_index(static_cast<double>(y[particle]), density.y.length_nm, density.bins)] += 1.0;
        density.z.histogram[bin_index(static_cast<double>(z[particle]), density.z.length_nm, density.bins)] += 1.0;
    }
    ++density.frames;
}

[[nodiscard]] hpcmd::core::Vec3d weighted_center_of_mass(
    const std::vector<std::size_t>& particles,
    const std::vector<double>& weights,
    const std::vector<float>& x,
    const std::vector<float>& y,
    const std::vector<float>& z) {
    hpcmd::core::Vec3d center{};
    double total_weight = 0.0;
    for (const std::size_t particle : particles) {
        const double weight = weights[particle];
        center.x += weight * static_cast<double>(x[particle]);
        center.y += weight * static_cast<double>(y[particle]);
        center.z += weight * static_cast<double>(z[particle]);
        total_weight += weight;
    }
    if (total_weight <= 0.0) {
        return {};
    }
    center.x /= total_weight;
    center.y /= total_weight;
    center.z /= total_weight;
    return center;
}

[[nodiscard]] double radius_of_gyration(
    const std::vector<std::size_t>& particles,
    const std::vector<double>& weights,
    const std::vector<float>& x,
    const std::vector<float>& y,
    const std::vector<float>& z) {
    if (particles.empty()) {
        return 0.0;
    }
    const auto center = weighted_center_of_mass(particles, weights, x, y, z);
    double total_weight = 0.0;
    double weighted_sum = 0.0;
    for (const std::size_t particle : particles) {
        const double weight = weights[particle];
        const double dx = static_cast<double>(x[particle]) - center.x;
        const double dy = static_cast<double>(y[particle]) - center.y;
        const double dz = static_cast<double>(z[particle]) - center.z;
        weighted_sum += weight * (dx * dx + dy * dy + dz * dz);
        total_weight += weight;
    }
    return total_weight <= 0.0 ? 0.0 : std::sqrt(weighted_sum / total_weight);
}

[[nodiscard]] double chain_radius_of_gyration(
    const ChainSpan& span,
    const std::vector<double>& weights,
    const std::vector<float>& x,
    const std::vector<float>& y,
    const std::vector<float>& z) {
    if (span.bead_count == 0U) {
        return 0.0;
    }
    double total_weight = 0.0;
    hpcmd::core::Vec3d center{};
    for (std::size_t particle = span.begin; particle < span.end; ++particle) {
        const double weight = weights[particle];
        center.x += weight * static_cast<double>(x[particle]);
        center.y += weight * static_cast<double>(y[particle]);
        center.z += weight * static_cast<double>(z[particle]);
        total_weight += weight;
    }
    if (total_weight <= 0.0) {
        return 0.0;
    }
    center.x /= total_weight;
    center.y /= total_weight;
    center.z /= total_weight;
    double weighted_sum = 0.0;
    for (std::size_t particle = span.begin; particle < span.end; ++particle) {
        const double weight = weights[particle];
        const double dx = static_cast<double>(x[particle]) - center.x;
        const double dy = static_cast<double>(y[particle]) - center.y;
        const double dz = static_cast<double>(z[particle]) - center.z;
        weighted_sum += weight * (dx * dx + dy * dy + dz * dz);
    }
    return std::sqrt(weighted_sum / total_weight);
}

void ensure_scratch_capacity(
    MetricScratch& scratch,
    const hpcmd::core::Model& model,
    const ModelCache& cache) {
    const std::size_t particles = model.particle_count();
    scratch.x.resize(particles);
    scratch.y.resize(particles);
    scratch.z.resize(particles);
    scratch.particle_next.resize(particles, -1);
    scratch.pair_flags.resize(cache.pair_count, 0U);
    scratch.dsu_parent.resize(model.chain_count);
    scratch.dsu_rank.resize(model.chain_count);
    scratch.root_chain_counts.resize(model.chain_count, 0U);
    scratch.root_bead_counts.resize(model.chain_count, 0U);
    if (scratch.all_particles.size() != particles) {
        scratch.all_particles.resize(particles);
        std::iota(scratch.all_particles.begin(), scratch.all_particles.end(), 0U);
    }
    scratch.largest_cluster_particles.clear();
    if (scratch.largest_cluster_particles.capacity() < particles) {
        scratch.largest_cluster_particles.reserve(particles);
    }
}

[[nodiscard]] std::size_t coordinate_to_cell(
    double coordinate,
    double box_length,
    std::size_t cells) {
    if (cells <= 1U || box_length <= 0.0) {
        return 0U;
    }
    const double wrapped = hpcmd::core::wrap_coordinate(coordinate, box_length);
    const std::size_t index =
        static_cast<std::size_t>((wrapped / box_length) * static_cast<double>(cells));
    return std::min(cells - 1U, index);
}

[[nodiscard]] ContactGraph build_contact_graph(
    const hpcmd::core::Model& model,
    const ModelCache& cache,
    const std::vector<float>& x,
    const std::vector<float>& y,
    const std::vector<float>& z,
    MetricScratch& scratch,
    ScientificObservables* scientific) {
    ensure_scratch_capacity(scratch, model, cache);
    std::fill(scratch.pair_flags.begin(), scratch.pair_flags.end(), 0U);
    std::fill(scratch.root_chain_counts.begin(), scratch.root_chain_counts.end(), 0U);
    std::fill(scratch.root_bead_counts.begin(), scratch.root_bead_counts.end(), 0U);

    ContactGraph graph;
    graph.pair_flags.assign(cache.pair_count, 0U);
    graph.largest_cluster_chain_mask.assign(model.chain_count, false);
    if (model.chain_count == 0U || model.particle_count() == 0U) {
        return graph;
    }

    DisjointSet dsu(scratch.dsu_parent, scratch.dsu_rank, model.chain_count);
    const auto box_lengths = hpcmd::core::orthorhombic_box_lengths(model.box);

    double cell_size_nm = std::max(cache.max_contact_cutoff_nm, 1.0e-6);
    if (box_lengths.x > 0.0 && box_lengths.y > 0.0 && box_lengths.z > 0.0) {
        const double target_cells =
            std::max<double>(1.0, static_cast<double>(model.particle_count()) * 8.0);
        const double uniform_size =
            std::cbrt((box_lengths.x * box_lengths.y * box_lengths.z) / target_cells);
        cell_size_nm = std::max(cell_size_nm, uniform_size);
    }

    const std::size_t cells_x = std::max<std::size_t>(1U, static_cast<std::size_t>(std::floor(box_lengths.x / cell_size_nm)));
    const std::size_t cells_y = std::max<std::size_t>(1U, static_cast<std::size_t>(std::floor(box_lengths.y / cell_size_nm)));
    const std::size_t cells_z = std::max<std::size_t>(1U, static_cast<std::size_t>(std::floor(box_lengths.z / cell_size_nm)));
    const std::size_t cell_count = std::max<std::size_t>(1U, cells_x * cells_y * cells_z);
    scratch.cell_head.assign(cell_count, -1);
    std::fill(scratch.particle_next.begin(), scratch.particle_next.end(), -1);

    for (std::size_t particle = 0; particle < model.particle_count(); ++particle) {
        const std::size_t cell_x = coordinate_to_cell(static_cast<double>(x[particle]), box_lengths.x, cells_x);
        const std::size_t cell_y = coordinate_to_cell(static_cast<double>(y[particle]), box_lengths.y, cells_y);
        const std::size_t cell_z = coordinate_to_cell(static_cast<double>(z[particle]), box_lengths.z, cells_z);
        const std::size_t cell_index = cell_x + cells_x * (cell_y + cells_y * cell_z);
        scratch.particle_next[particle] = scratch.cell_head[cell_index];
        scratch.cell_head[cell_index] = static_cast<int>(particle);
    }

    for (std::size_t cell_z = 0; cell_z < cells_z; ++cell_z) {
        for (std::size_t cell_y = 0; cell_y < cells_y; ++cell_y) {
            for (std::size_t cell_x = 0; cell_x < cells_x; ++cell_x) {
                const std::size_t cell_index = cell_x + cells_x * (cell_y + cells_y * cell_z);
                std::array<std::size_t, 27> neighbors{};
                std::size_t neighbor_count = 0U;
                for (int dz = -1; dz <= 1; ++dz) {
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            const std::size_t nx =
                                static_cast<std::size_t>((static_cast<int>(cell_x) + dx + static_cast<int>(cells_x)) %
                                                         static_cast<int>(cells_x));
                            const std::size_t ny =
                                static_cast<std::size_t>((static_cast<int>(cell_y) + dy + static_cast<int>(cells_y)) %
                                                         static_cast<int>(cells_y));
                            const std::size_t nz =
                                static_cast<std::size_t>((static_cast<int>(cell_z) + dz + static_cast<int>(cells_z)) %
                                                         static_cast<int>(cells_z));
                            const std::size_t neighbor_index = nx + cells_x * (ny + cells_y * nz);
                            if (neighbor_index < cell_index) {
                                continue;
                            }
                            bool already_present = false;
                            for (std::size_t index = 0; index < neighbor_count; ++index) {
                                if (neighbors[index] == neighbor_index) {
                                    already_present = true;
                                    break;
                                }
                            }
                            if (!already_present) {
                                neighbors[neighbor_count++] = neighbor_index;
                            }
                        }
                    }
                }

                for (std::size_t neighbor_slot = 0; neighbor_slot < neighbor_count; ++neighbor_slot) {
                    const std::size_t neighbor_index = neighbors[neighbor_slot];
                    for (int particle_i = scratch.cell_head[cell_index];
                         particle_i >= 0;
                         particle_i = scratch.particle_next[static_cast<std::size_t>(particle_i)]) {
                        for (int particle_j = scratch.cell_head[neighbor_index];
                             particle_j >= 0;
                             particle_j = scratch.particle_next[static_cast<std::size_t>(particle_j)]) {
                            if (cell_index == neighbor_index && particle_j <= particle_i) {
                                continue;
                            }
                            const std::size_t i = static_cast<std::size_t>(particle_i);
                            const std::size_t j = static_cast<std::size_t>(particle_j);
                            std::size_t chain_i = cache.particle_chain[i];
                            std::size_t chain_j = cache.particle_chain[j];
                            if (chain_i == chain_j) {
                                continue;
                            }
                            const double cutoff =
                                0.6 * (model.particles.sigma[i] + model.particles.sigma[j]);
                            const double dx = hpcmd::core::min_image_delta_component(
                                static_cast<double>(x[i]),
                                static_cast<double>(x[j]),
                                box_lengths.x);
                            const double dy = hpcmd::core::min_image_delta_component(
                                static_cast<double>(y[i]),
                                static_cast<double>(y[j]),
                                box_lengths.y);
                            const double dz = hpcmd::core::min_image_delta_component(
                                static_cast<double>(z[i]),
                                static_cast<double>(z[j]),
                                box_lengths.z);
                            const double distance_sq = dx * dx + dy * dy + dz * dz;
                            if (distance_sq > cutoff * cutoff) {
                                continue;
                            }
                            if (scientific != nullptr) {
                                scientific->observe_interchain_contact(i, j);
                            }
                            ++graph.interchain_bead_contacts;
                            if (chain_i > chain_j) {
                                std::swap(chain_i, chain_j);
                            }
                            const std::size_t pair_index = flat_pair_index(cache, chain_i, chain_j);
                            if (scratch.pair_flags[pair_index] == 0U) {
                                scratch.pair_flags[pair_index] = 1U;
                                ++graph.contacting_chain_pairs;
                                dsu.unite(chain_i, chain_j);
                            }
                        }
                    }
                }
            }
        }
    }

    for (std::size_t chain = 0; chain < model.chain_count; ++chain) {
        const std::size_t root = dsu.find(chain);
        ++scratch.root_chain_counts[root];
        scratch.root_bead_counts[root] += cache.chain_particle_count[chain];
    }

    std::size_t largest_root = 0U;
    std::size_t largest_chains = 0U;
    std::size_t largest_beads = 0U;
    std::size_t second_largest = 0U;
    for (std::size_t root = 0; root < model.chain_count; ++root) {
        const std::size_t chain_size = scratch.root_chain_counts[root];
        if (chain_size == 0U) {
            continue;
        }
        ++graph.cluster_count;
        graph.cluster_histogram_entries.emplace_back(chain_size, scratch.root_bead_counts[root]);
        const std::size_t bead_size = scratch.root_bead_counts[root];
        const bool better_than_largest =
            chain_size > largest_chains ||
            (chain_size == largest_chains && bead_size > largest_beads) ||
            (chain_size == largest_chains && bead_size == largest_beads && root < largest_root);
        if (better_than_largest) {
            second_largest = largest_chains;
            largest_root = root;
            largest_chains = chain_size;
            largest_beads = bead_size;
        } else if (chain_size > second_largest) {
            second_largest = chain_size;
        }
    }

    graph.largest_root = largest_root;
    graph.largest_cluster_chains = largest_chains;
    graph.largest_cluster_beads = largest_beads;
    graph.second_largest_cluster_chains = second_largest;
    graph.largest_cluster_fraction =
        model.chain_count == 0U ? 0.0 : static_cast<double>(largest_chains) / static_cast<double>(model.chain_count);
    graph.second_largest_cluster_fraction =
        model.chain_count == 0U ? 0.0 : static_cast<double>(second_largest) / static_cast<double>(model.chain_count);

    graph.largest_cluster_chain_mask.assign(model.chain_count, false);
    for (std::size_t chain = 0; chain < model.chain_count; ++chain) {
        graph.largest_cluster_chain_mask[chain] = largest_chains > 0U && dsu.find(chain) == largest_root;
    }
    graph.pair_flags.assign(scratch.pair_flags.begin(), scratch.pair_flags.end());
    return graph;
}

[[nodiscard]] FrameMetrics finalize_frame_metrics(
    const hpcmd::core::Model& model,
    const ModelCache& cache,
    const ContactGraph& graph,
    const std::vector<float>& x,
    const std::vector<float>& y,
    const std::vector<float>& z,
    DensityAccumulator& density,
    hpcmd::exec::JThreadExecutor* executor,
    MetricScratch& scratch,
    ScientificObservables* scientific,
    double time_ps) {
    FrameMetrics metrics;
    metrics.cluster_count = graph.cluster_count;
    metrics.largest_cluster_chains = graph.largest_cluster_chains;
    metrics.largest_cluster_beads = graph.largest_cluster_beads;
    metrics.second_largest_cluster_chains = graph.second_largest_cluster_chains;
    metrics.largest_cluster_fraction = graph.largest_cluster_fraction;
    metrics.second_largest_cluster_fraction = graph.second_largest_cluster_fraction;
    metrics.contacting_chain_pairs = graph.contacting_chain_pairs;
    metrics.contact_pair_fraction =
        cache.pair_count == 0U ? 0.0 : static_cast<double>(graph.contacting_chain_pairs) / static_cast<double>(cache.pair_count);
    metrics.interchain_bead_contacts = graph.interchain_bead_contacts;
    metrics.largest_cluster_chain_mask = graph.largest_cluster_chain_mask;
    metrics.pair_flags = graph.pair_flags;
    metrics.cluster_histogram_entries = graph.cluster_histogram_entries;
    metrics.chain_rg_nm.assign(model.chain_count, 0.0);

    metrics.system_rg_nm = radius_of_gyration(scratch.all_particles, cache.particle_weights, x, y, z);

    scratch.largest_cluster_particles.clear();
    const bool parallel_chain_rg =
        executor != nullptr &&
        executor->worker_count() > 1U &&
        model.chain_count >= executor->worker_count() * 2U;
    if (parallel_chain_rg) {
        executor->parallel_for(
            0,
            model.chain_count,
            [&](hpcmd::exec::IndexRange range) {
                for (std::size_t chain = range.begin; chain < range.end; ++chain) {
                    const ChainSpan& span = cache.chain_spans[chain];
                    metrics.chain_rg_nm[chain] =
                        chain_radius_of_gyration(span, cache.particle_weights, x, y, z);
                }
            });
    } else {
        for (std::size_t chain = 0; chain < model.chain_count; ++chain) {
            const ChainSpan& span = cache.chain_spans[chain];
            metrics.chain_rg_nm[chain] =
                chain_radius_of_gyration(span, cache.particle_weights, x, y, z);
        }
    }

    for (std::size_t chain = 0; chain < model.chain_count; ++chain) {
        const ChainSpan& span = cache.chain_spans[chain];
        metrics.mean_chain_rg_nm += metrics.chain_rg_nm[chain];
        if (metrics.largest_cluster_chain_mask[chain]) {
            for (std::size_t particle = span.begin; particle < span.end; ++particle) {
                scratch.largest_cluster_particles.push_back(particle);
            }
        }
    }
    if (model.chain_count > 0U) {
        metrics.mean_chain_rg_nm /= static_cast<double>(model.chain_count);
    }
    metrics.largest_cluster_rg_nm =
        radius_of_gyration(scratch.largest_cluster_particles, cache.particle_weights, x, y, z);

    metrics.dense_chain_count = metrics.largest_cluster_chains >= 2U ? metrics.largest_cluster_chains : 0U;
    metrics.dilute_chain_count = model.chain_count - metrics.dense_chain_count;
    metrics.dense_chain_fraction =
        model.chain_count == 0U ? 0.0 : static_cast<double>(metrics.dense_chain_count) / static_cast<double>(model.chain_count);
    metrics.dilute_chain_fraction =
        model.chain_count == 0U ? 0.0 : static_cast<double>(metrics.dilute_chain_count) / static_cast<double>(model.chain_count);

    const std::size_t dense_beads = metrics.dense_chain_count > 0U ? metrics.largest_cluster_beads : 0U;
    const std::size_t dilute_beads = model.particle_count() - dense_beads;
    if (cache.box_volume_nm3 > 0.0) {
        metrics.dense_chain_number_density_nm3 =
            static_cast<double>(metrics.dense_chain_count) / cache.box_volume_nm3;
        metrics.dilute_chain_number_density_nm3 =
            static_cast<double>(metrics.dilute_chain_count) / cache.box_volume_nm3;
        metrics.dense_bead_number_density_nm3 =
            static_cast<double>(dense_beads) / cache.box_volume_nm3;
        metrics.dilute_bead_number_density_nm3 =
            static_cast<double>(dilute_beads) / cache.box_volume_nm3;
    }

    accumulate_density(density, x, y, z);
    if (scientific != nullptr) {
        scientific->end_frame(x, y, z, graph.pair_flags, time_ps);
    }
    return metrics;
}

[[nodiscard]] FrameMetrics compute_frame_metrics(
    const hpcmd::core::Model& model,
    const ModelCache& cache,
    MetricScratch& scratch,
    const std::vector<float>& input_x,
    const std::vector<float>& input_y,
    const std::vector<float>& input_z,
    hpcmd::core::PbcMode pbc_mode,
    DensityAccumulator& density,
    hpcmd::exec::JThreadExecutor* executor,
    ScientificObservables* scientific = nullptr,
    double time_ps = 0.0) {
    if (scientific != nullptr) {
        scientific->begin_frame(time_ps);
    }
    const std::vector<float>* x = &input_x;
    const std::vector<float>* y = &input_y;
    const std::vector<float>* z = &input_z;

    if (pbc_mode != hpcmd::core::PbcMode::kRaw) {
        ensure_scratch_capacity(scratch, model, cache);
        std::copy(input_x.begin(), input_x.end(), scratch.x.begin());
        std::copy(input_y.begin(), input_y.end(), scratch.y.begin());
        std::copy(input_z.begin(), input_z.end(), scratch.z.begin());
        hpcmd::core::make_model_chains_whole(model, scratch.x, scratch.y, scratch.z);
        if (pbc_mode == hpcmd::core::PbcMode::kWholeWrap) {
            hpcmd::core::wrap_model_chains_by_center_of_mass(model, scratch.x, scratch.y, scratch.z);
            x = &scratch.x;
            y = &scratch.y;
            z = &scratch.z;
            const auto graph = build_contact_graph(model, cache, *x, *y, *z, scratch, scientific);
            return finalize_frame_metrics(
                model, cache, graph, *x, *y, *z, density, executor, scratch, scientific, time_ps);
        }

        const auto graph = build_contact_graph(
            model, cache, scratch.x, scratch.y, scratch.z, scratch, scientific);
        hpcmd::core::center_clustered_system_on_chain_mask(
            model,
            graph.largest_cluster_chain_mask,
            scratch.x,
            scratch.y,
            scratch.z);
        return finalize_frame_metrics(
            model, cache, graph, scratch.x, scratch.y, scratch.z, density, executor, scratch, scientific, time_ps);
    }

    const auto graph = build_contact_graph(model, cache, *x, *y, *z, scratch, scientific);
    return finalize_frame_metrics(
        model, cache, graph, *x, *y, *z, density, executor, scratch, scientific, time_ps);
}

void update_summary(
    SummaryMetrics& summary,
    const FrameMetrics& metrics) {
    summary.mean_largest_fraction += metrics.largest_cluster_fraction;
    summary.mean_second_largest_fraction += metrics.second_largest_cluster_fraction;
    summary.mean_cluster_count += static_cast<double>(metrics.cluster_count);
    summary.mean_system_rg_nm += metrics.system_rg_nm;
    summary.mean_largest_cluster_rg_nm += metrics.largest_cluster_rg_nm;
    summary.mean_chain_rg_nm += metrics.mean_chain_rg_nm;
    summary.mean_contact_pair_fraction += metrics.contact_pair_fraction;
    summary.mean_dense_chain_fraction += metrics.dense_chain_fraction;
    summary.mean_largest_cluster_beads += static_cast<double>(metrics.largest_cluster_beads);
}

void normalize_summary(
    SummaryMetrics& summary,
    std::size_t frames) {
    if (frames == 0U) {
        return;
    }
    const double inverse = 1.0 / static_cast<double>(frames);
    summary.mean_largest_fraction *= inverse;
    summary.mean_second_largest_fraction *= inverse;
    summary.mean_cluster_count *= inverse;
    summary.mean_system_rg_nm *= inverse;
    summary.mean_largest_cluster_rg_nm *= inverse;
    summary.mean_chain_rg_nm *= inverse;
    summary.mean_contact_pair_fraction *= inverse;
    summary.mean_dense_chain_fraction *= inverse;
    summary.mean_largest_cluster_beads *= inverse;
}

void update_chain_rg_stats(
    std::vector<ChainRgStats>& stats,
    const std::vector<double>& chain_rg) {
    for (std::size_t chain = 0; chain < chain_rg.size(); ++chain) {
        ChainRgStats& entry = stats[chain];
        const double value = chain_rg[chain];
        ++entry.samples;
        entry.sum += value;
        entry.sum_sq += value * value;
        entry.min = std::min(entry.min, value);
        entry.max = std::max(entry.max, value);
    }
}

void update_contact_counts(
    std::vector<std::size_t>& counts,
    const std::vector<std::uint8_t>& flags) {
    for (std::size_t index = 0; index < std::min(counts.size(), flags.size()); ++index) {
        if (flags[index] != 0U) {
            ++counts[index];
        }
    }
}

void update_contact_lifetimes(
    std::vector<ContactLifetimeStats>& lifetimes,
    const std::vector<std::uint8_t>& flags,
    double time_ps) {
    for (std::size_t index = 0; index < std::min(lifetimes.size(), flags.size()); ++index) {
        ContactLifetimeStats& entry = lifetimes[index];
        if (flags[index] != 0U) {
            if (!entry.active) {
                entry.active = true;
                entry.current_frames = 1U;
                entry.current_start_ps = time_ps;
                entry.current_last_ps = time_ps;
            } else {
                ++entry.current_frames;
                entry.current_last_ps = time_ps;
            }
        } else if (entry.active) {
            ++entry.segments;
            entry.total_frames += entry.current_frames;
            entry.max_frames = std::max(entry.max_frames, entry.current_frames);
            const double duration = std::max(0.0, entry.current_last_ps - entry.current_start_ps);
            entry.total_duration_ps += duration;
            entry.max_duration_ps = std::max(entry.max_duration_ps, duration);
            entry.active = false;
            entry.current_frames = 0U;
            entry.current_start_ps = 0.0;
            entry.current_last_ps = 0.0;
        }
    }
}

void finalize_contact_lifetimes(std::vector<ContactLifetimeStats>& lifetimes) {
    for (auto& entry : lifetimes) {
        if (!entry.active) {
            continue;
        }
        ++entry.segments;
        entry.total_frames += entry.current_frames;
        entry.max_frames = std::max(entry.max_frames, entry.current_frames);
        const double duration = std::max(0.0, entry.current_last_ps - entry.current_start_ps);
        entry.total_duration_ps += duration;
        entry.max_duration_ps = std::max(entry.max_duration_ps, duration);
        entry.active = false;
        entry.current_frames = 0U;
        entry.current_start_ps = 0.0;
        entry.current_last_ps = 0.0;
    }
}

void accumulate_cluster_histogram(
    std::map<std::pair<std::size_t, std::size_t>, std::size_t>& histogram,
    const std::vector<std::pair<std::size_t, std::size_t>>& entries) {
    for (const auto& entry : entries) {
        ++histogram[entry];
    }
}

void write_density_file(
    const std::filesystem::path& path,
    const AxisDensityAccumulator& axis,
    std::size_t bins,
    std::size_t frames) {
    std::ofstream output(path, std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open density output: " + path.string());
    }
    const double bin_width = axis.length_nm / static_cast<double>(bins);
    const double volume_per_bin = bin_width * axis.cross_section_nm2;
    output << "bin,position_nm,number_density\n";
    for (std::size_t bin = 0; bin < bins; ++bin) {
        const double density =
            frames == 0U || volume_per_bin <= 0.0
                ? 0.0
                : axis.histogram[bin] / (static_cast<double>(frames) * volume_per_bin);
        output << bin << ','
               << std::setprecision(17) << (static_cast<double>(bin) + 0.5) * bin_width << ','
               << std::setprecision(17) << density << '\n';
    }
}

void write_chain_rg_summary(
    const std::filesystem::path& path,
    const std::vector<ChainRgStats>& chain_stats) {
    std::ofstream output(path, std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open chain_rg_summary.csv for writing.");
    }
    output << "chain,mean_rg_nm,std_rg_nm,min_rg_nm,max_rg_nm\n";
    for (std::size_t chain = 0; chain < chain_stats.size(); ++chain) {
        const ChainRgStats& stats = chain_stats[chain];
        const double mean = stats.samples == 0U ? 0.0 : stats.sum / static_cast<double>(stats.samples);
        double variance = 0.0;
        if (stats.samples > 0U) {
            variance = std::max(0.0, stats.sum_sq / static_cast<double>(stats.samples) - mean * mean);
        }
        output << chain << ','
               << std::setprecision(17) << mean << ','
               << std::setprecision(17) << std::sqrt(variance) << ','
               << std::setprecision(17) << (stats.samples == 0U ? 0.0 : stats.min) << ','
               << std::setprecision(17) << (stats.samples == 0U ? 0.0 : stats.max) << '\n';
    }
}

void write_chain_contact_probability(
    const std::filesystem::path& path,
    std::size_t chain_count,
    const std::vector<std::size_t>& contact_counts,
    std::size_t total_frames) {
    std::ofstream output(path, std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open chain_contact_probability.csv for writing.");
    }
    output << "chain_i,chain_j,contact_probability,contact_frames,total_frames\n";
    std::size_t flat_index = 0U;
    for (std::size_t chain_i = 0; chain_i < chain_count; ++chain_i) {
        for (std::size_t chain_j = chain_i + 1U; chain_j < chain_count; ++chain_j) {
            const std::size_t contact_frames =
                flat_index < contact_counts.size() ? contact_counts[flat_index] : 0U;
            const double probability =
                total_frames == 0U ? 0.0 : static_cast<double>(contact_frames) / static_cast<double>(total_frames);
            output << chain_i << ','
                   << chain_j << ','
                   << std::setprecision(17) << probability << ','
                   << contact_frames << ','
                   << total_frames << '\n';
            ++flat_index;
        }
    }
}

void write_contact_lifetime_summary(
    const std::filesystem::path& path,
    std::size_t chain_count,
    const std::vector<ContactLifetimeStats>& lifetimes) {
    std::ofstream output(path, std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open contact_lifetime_summary.csv for writing.");
    }
    output << "chain_i,chain_j,segments,total_contact_frames,mean_lifetime_frames,max_lifetime_frames,"
              "mean_lifetime_ps,max_lifetime_ps\n";
    std::size_t flat_index = 0U;
    for (std::size_t chain_i = 0; chain_i < chain_count; ++chain_i) {
        for (std::size_t chain_j = chain_i + 1U; chain_j < chain_count; ++chain_j) {
            const ContactLifetimeStats& stats = lifetimes[flat_index++];
            const double mean_frames =
                stats.segments == 0U ? 0.0 : static_cast<double>(stats.total_frames) / static_cast<double>(stats.segments);
            const double mean_ps =
                stats.segments == 0U ? 0.0 : stats.total_duration_ps / static_cast<double>(stats.segments);
            output << chain_i << ','
                   << chain_j << ','
                   << stats.segments << ','
                   << stats.total_frames << ','
                   << std::setprecision(17) << mean_frames << ','
                   << stats.max_frames << ','
                   << std::setprecision(17) << mean_ps << ','
                   << std::setprecision(17) << stats.max_duration_ps << '\n';
        }
    }
}

void write_cluster_size_histogram(
    const std::filesystem::path& path,
    const std::map<std::pair<std::size_t, std::size_t>, std::size_t>& histogram,
    std::size_t frames) {
    std::ofstream output(path, std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open cluster_size_histogram.csv for writing.");
    }
    output << "cluster_chains,cluster_beads,observations,frame_fraction\n";
    for (const auto& [key, count] : histogram) {
        output << key.first << ','
               << key.second << ','
               << count << ','
               << std::setprecision(17)
               << (frames == 0U ? 0.0 : static_cast<double>(count) / static_cast<double>(frames))
               << '\n';
    }
}

[[nodiscard]] std::vector<std::tuple<std::size_t, double, std::size_t, double>> build_histogram(
    const std::vector<double>& values,
    std::size_t bins) {
    std::vector<std::tuple<std::size_t, double, std::size_t, double>> rows;
    if (values.empty() || bins == 0U) {
        return rows;
    }
    const auto [min_it, max_it] = std::minmax_element(values.begin(), values.end());
    const double min_value = *min_it;
    const double max_value = *max_it;
    const double width = max_value > min_value
        ? (max_value - min_value) / static_cast<double>(bins)
        : 1.0;
    std::vector<std::size_t> counts(bins, 0U);
    for (const double value : values) {
        std::size_t index = width <= 0.0 ? 0U : static_cast<std::size_t>((value - min_value) / width);
        if (index >= bins) {
            index = bins - 1U;
        }
        ++counts[index];
    }
    rows.reserve(bins);
    for (std::size_t bin = 0; bin < bins; ++bin) {
        const double center = min_value + (static_cast<double>(bin) + 0.5) * width;
        const double fraction =
            values.empty() ? 0.0 : static_cast<double>(counts[bin]) / static_cast<double>(values.size());
        rows.emplace_back(bin, center, counts[bin], fraction);
    }
    return rows;
}

void write_temperature_histogram(
    const std::filesystem::path& path,
    const std::vector<double>& temperatures) {
    std::ofstream output(path, std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open temperature_histogram.csv for writing.");
    }
    output << "bin,center_k,count,fraction\n";
    for (const auto& row : build_histogram(temperatures, kDefaultHistogramBins)) {
        output << std::get<0>(row) << ','
               << std::setprecision(17) << std::get<1>(row) << ','
               << std::get<2>(row) << ','
               << std::setprecision(17) << std::get<3>(row) << '\n';
    }
}

void write_energy_histogram(
    const std::filesystem::path& path,
    const std::vector<double>& potentials,
    const std::vector<double>& totals) {
    std::ofstream output(path, std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open energy_histogram.csv for writing.");
    }
    output << "kind,bin,center_kjmol,count,fraction\n";
    for (const auto& row : build_histogram(potentials, kDefaultHistogramBins)) {
        output << "potential,"
               << std::get<0>(row) << ','
               << std::setprecision(17) << std::get<1>(row) << ','
               << std::get<2>(row) << ','
               << std::setprecision(17) << std::get<3>(row) << '\n';
    }
    for (const auto& row : build_histogram(totals, kDefaultHistogramBins)) {
        output << "total,"
               << std::get<0>(row) << ','
               << std::setprecision(17) << std::get<1>(row) << ','
               << std::get<2>(row) << ','
               << std::setprecision(17) << std::get<3>(row) << '\n';
    }
}

void write_resource_summary(
    const std::filesystem::path& path,
    const ResourceSummary& summary) {
    if (!summary.available) {
        return;
    }
    std::ofstream output(path, std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open resource_summary.json for writing.");
    }
    output << "{\n";
    output << "  \"format\": \"PROMETHEUS_RESOURCE_SUMMARY\",\n";
    output << "  \"command\": \"" << json_escape(summary.command) << "\",\n";
    output << "  \"status\": \"" << json_escape(summary.status) << "\",\n";
    output << "  \"note\": \"" << json_escape(summary.note) << "\",\n";
    output << "  \"wall_seconds\": " << std::setprecision(17) << summary.wall_seconds << ",\n";
    output << "  \"cpu_seconds\": " << std::setprecision(17) << summary.cpu_seconds << ",\n";
    output << "  \"average_cpu_cores\": " << std::setprecision(17) << summary.average_cpu_cores << ",\n";
    output << "  \"rss_peak_mb\": " << std::setprecision(17) << summary.rss_peak_mb << ",\n";
    output << "  \"worker_threads\": " << summary.worker_threads << ",\n";
    output << "  \"threads_per_replica\": " << summary.threads_per_replica << ",\n";
    output << "  \"active_replicas\": " << summary.active_replicas << ",\n";
    output << "  \"waves\": " << summary.waves << "\n";
    output << "}\n";
}

[[nodiscard]] std::optional<std::string> json_string_value(
    const std::string& json,
    const std::string& key) {
    const std::string needle = "\"" + key + "\"";
    const auto key_pos = json.find(needle);
    if (key_pos == std::string::npos) {
        return std::nullopt;
    }
    const auto colon_pos = json.find(':', key_pos + needle.size());
    if (colon_pos == std::string::npos) {
        return std::nullopt;
    }
    const auto first_quote = json.find('"', colon_pos + 1U);
    if (first_quote == std::string::npos) {
        return std::nullopt;
    }
    const auto second_quote = json.find('"', first_quote + 1U);
    if (second_quote == std::string::npos) {
        return std::nullopt;
    }
    return json.substr(first_quote + 1U, second_quote - first_quote - 1U);
}

[[nodiscard]] std::optional<double> json_number_value(
    const std::string& json,
    const std::string& key) {
    const std::string needle = "\"" + key + "\"";
    const auto key_pos = json.find(needle);
    if (key_pos == std::string::npos) {
        return std::nullopt;
    }
    const auto colon_pos = json.find(':', key_pos + needle.size());
    if (colon_pos == std::string::npos) {
        return std::nullopt;
    }
    auto start = colon_pos + 1U;
    while (start < json.size() && std::isspace(static_cast<unsigned char>(json[start])) != 0) {
        ++start;
    }
    auto end = start;
    while (end < json.size() &&
           json[end] != ',' &&
           json[end] != '\n' &&
           json[end] != '\r' &&
           json[end] != '}') {
        ++end;
    }
    if (start >= end) {
        return std::nullopt;
    }
    return std::stod(trim(json.substr(start, end - start)));
}

[[nodiscard]] ResourceSummary parse_resource_summary(const std::string& json) {
    ResourceSummary summary;
    summary.available = true;
    summary.command = json_string_value(json, "command").value_or(std::string{});
    summary.status = json_string_value(json, "status").value_or(std::string{});
    summary.note = json_string_value(json, "note").value_or(std::string{});
    summary.wall_seconds = json_number_value(json, "wall_seconds").value_or(0.0);
    summary.cpu_seconds = json_number_value(json, "cpu_seconds").value_or(0.0);
    summary.average_cpu_cores = json_number_value(json, "average_cpu_cores").value_or(0.0);
    summary.rss_peak_mb = json_number_value(json, "rss_peak_mb").value_or(0.0);
    summary.worker_threads = static_cast<std::size_t>(json_number_value(json, "worker_threads").value_or(0.0));
    summary.threads_per_replica = static_cast<std::size_t>(json_number_value(json, "threads_per_replica").value_or(0.0));
    summary.active_replicas = static_cast<std::size_t>(json_number_value(json, "active_replicas").value_or(0.0));
    summary.waves = static_cast<std::size_t>(json_number_value(json, "waves").value_or(0.0));
    return summary;
}

void write_summary_json(
    const std::filesystem::path& path,
    const AnalysisResult& result,
    const SummaryMetrics& metrics) {
    std::ofstream output(path, std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open analysis summary: " + path.string());
    }
    output << "{\n";
    output << "  \"format\": \"PROMETHEUS_ANALYSIS_SUMMARY\",\n";
    output << "  \"remd\": " << (result.remd ? "true" : "false") << ",\n";
    output << "  \"frames\": " << result.frames << ",\n";
    output << "  \"replicas\": " << result.replicas << ",\n";
    output << "  \"wrote_mbar\": " << (result.wrote_mbar ? "true" : "false") << ",\n";
    output << "  \"warning_count\": " << result.warnings << ",\n";
    output << "  \"mean_largest_cluster_fraction\": " << std::setprecision(17)
           << metrics.mean_largest_fraction << ",\n";
    output << "  \"mean_second_largest_cluster_fraction\": " << std::setprecision(17)
           << metrics.mean_second_largest_fraction << ",\n";
    output << "  \"mean_cluster_count\": " << std::setprecision(17)
           << metrics.mean_cluster_count << ",\n";
    output << "  \"mean_system_rg_nm\": " << std::setprecision(17)
           << metrics.mean_system_rg_nm << ",\n";
    output << "  \"mean_largest_cluster_rg_nm\": " << std::setprecision(17)
           << metrics.mean_largest_cluster_rg_nm << ",\n";
    output << "  \"mean_chain_rg_nm\": " << std::setprecision(17)
           << metrics.mean_chain_rg_nm << ",\n";
    output << "  \"mean_contact_pair_fraction\": " << std::setprecision(17)
           << metrics.mean_contact_pair_fraction << ",\n";
    output << "  \"mean_dense_chain_fraction\": " << std::setprecision(17)
           << metrics.mean_dense_chain_fraction << ",\n";
    output << "  \"mean_largest_cluster_beads\": " << std::setprecision(17)
           << metrics.mean_largest_cluster_beads << ",\n";
    output << "  \"thermo_samples\": " << metrics.thermo_samples << ",\n";
    output << "  \"mean_potential_kjmol\": " << std::setprecision(17)
           << metrics.mean_potential_kjmol << ",\n";
    output << "  \"mean_total_kjmol\": " << std::setprecision(17)
           << metrics.mean_total_kjmol << ",\n";
    output << "  \"mean_temperature_k\": " << std::setprecision(17)
           << metrics.mean_temperature_k << ",\n";
    output << "  \"max_temperature_k\": " << std::setprecision(17)
           << metrics.max_temperature_k << "\n";
    output << "}\n";
}

void write_analysis_diagnostics(
    const std::filesystem::path& path,
    const AnalysisResult& result,
    const AnalysisOptions& options,
    const AnalysisDiagnostics& diagnostics,
    std::uint64_t model_fingerprint_u64) {
    std::ofstream output(path, std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open analysis_diagnostics.json for writing.");
    }
    output << "{\n";
    output << "  \"format\": \"PROMETHEUS_ANALYSIS_DIAGNOSTICS\",\n";
    output << "  \"remd\": " << (result.remd ? "true" : "false") << ",\n";
    output << "  \"model_fingerprint_u64\": " << model_fingerprint_u64 << ",\n";
    output << "  \"pbc_mode\": \"" << json_escape(hpcmd::core::pbc_mode_name(options.pbc_mode)) << "\",\n";
    output << "  \"begin_time_ps\": " << std::setprecision(17) << options.begin_time_ps << ",\n";
    output << "  \"end_time_ps\": " << std::setprecision(17) << options.end_time_ps << ",\n";
    output << "  \"dt_ps\": " << std::setprecision(17) << options.dt_ps << ",\n";
    output << "  \"worker_threads\": " << options.worker_threads << ",\n";
    output << "  \"trajectory_frames_scanned\": " << diagnostics.trajectory_frames_scanned << ",\n";
    output << "  \"selected_frames\": " << diagnostics.selected_frames << ",\n";
    output << "  \"filtered_frames\": " << diagnostics.filtered_frames << ",\n";
    output << "  \"thermo_samples_scanned\": " << diagnostics.thermo_samples_scanned << ",\n";
    output << "  \"thermo_samples_selected\": " << diagnostics.thermo_samples_selected << ",\n";
    output << "  \"exchange_attempts_scanned\": " << diagnostics.exchange_attempts_scanned << ",\n";
    output << "  \"unmatched_trajectory_frames\": " << diagnostics.unmatched_trajectory_frames << ",\n";
    output << "  \"missing_statistics_files\": " << diagnostics.missing_statistics_files << ",\n";
    output << "  \"statistics_available\": " << (diagnostics.statistics_available ? "true" : "false") << ",\n";
    output << "  \"wrote_resource_summary\": " << (diagnostics.wrote_resource_summary ? "true" : "false") << ",\n";
    output << "  \"timings\": {\n";
    output << "    \"trajectory_seconds\": " << std::setprecision(17) << diagnostics.trajectory_seconds << ",\n";
    output << "    \"statistics_seconds\": " << std::setprecision(17) << diagnostics.statistics_seconds << ",\n";
    output << "    \"metric_seconds\": " << std::setprecision(17) << diagnostics.metric_seconds << ",\n";
    output << "    \"mbar_seconds\": " << std::setprecision(17) << diagnostics.mbar_seconds << "\n";
    output << "  },\n";
    output << "  \"warnings\": [";
    for (std::size_t index = 0; index < diagnostics.warnings.size(); ++index) {
        if (index != 0U) {
            output << ',';
        }
        output << "\n    \"" << json_escape(diagnostics.warnings[index]) << '"';
    }
    if (!diagnostics.warnings.empty()) {
        output << '\n';
    }
    output << "  ],\n";
    output << "  \"files\": [";
    for (std::size_t index = 0; index < diagnostics.files.size(); ++index) {
        const auto& file = diagnostics.files[index];
        if (index != 0U) {
            output << ',';
        }
        output << "\n    {\n";
        output << "      \"kind\": \"" << json_escape(file.kind) << "\",\n";
        output << "      \"path\": \"" << json_escape(file.path) << "\",\n";
        output << "      \"file_size_bytes\": " << file.file_size_bytes << ",\n";
        output << "      \"dirty_tail_bytes\": " << file.dirty_tail_bytes << ",\n";
        output << "      \"recoverable\": " << (file.recoverable ? "true" : "false") << ",\n";
        output << "      \"clean_close\": " << (file.clean_close ? "true" : "false") << ",\n";
        output << "      \"model_fingerprint_u64\": " << file.model_fingerprint_u64 << "\n";
        output << "    }";
    }
    if (!diagnostics.files.empty()) {
        output << '\n';
    }
    output << "  ]\n";
    output << "}\n";
}

void write_analysis_manifest(
    const std::filesystem::path& path,
    const hpcmd::core::Model& model,
    const AnalysisResult& result,
    const AnalysisOptions& options,
    const AnalysisDiagnostics& diagnostics) {
    std::ofstream output(path, std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open analysis_manifest.json for writing.");
    }
    output << "{\n";
    output << "  \"format\": \"PROMETHEUS_ANALYSIS_MANIFEST\",\n";
    output << "  \"version\": 1,\n";
    output << "  \"suite\": \"" << json_escape(options.suite) << "\",\n";
    output << "  \"observables\": \"" << json_escape(options.observables) << "\",\n";
    output << "  \"distance_probes\": \"" << json_escape(options.distance_probes) << "\",\n";
    output << "  \"remd\": " << (result.remd ? "true" : "false") << ",\n";
    output << "  \"frames\": " << result.frames << ",\n";
    output << "  \"replicas\": " << result.replicas << ",\n";
    output << "  \"model\": {\n";
    output << "    \"name\": \"" << json_escape(model.name) << "\",\n";
    output << "    \"particles\": " << model.particle_count() << ",\n";
    output << "    \"chains\": " << model.chain_count << ",\n";
    output << "    \"forcefield_id\": \"" << json_escape(model.forcefield.id) << "\",\n";
    output << "    \"forcefield_hash\": \"" << json_escape(model.forcefield.hash) << "\"\n";
    output << "  },\n";
    output << "  \"inputs\": {\n";
    output << "    \"trajectory_frames_scanned\": " << diagnostics.trajectory_frames_scanned << ",\n";
    output << "    \"thermo_samples_scanned\": " << diagnostics.thermo_samples_scanned << ",\n";
    output << "    \"exchange_attempts_scanned\": " << diagnostics.exchange_attempts_scanned << "\n";
    output << "  },\n";
    output << "  \"outputs\": [\n";
    output << "    \"analysis_summary.json\", \"analysis_diagnostics.json\", \"cluster_timeseries.csv\",\n";
    output << "    \"chain_rg_summary.csv\", \"chain_contact_probability.csv\", \"contact_lifetime_summary.csv\",\n";
    output << "    \"cluster_size_histogram.csv\", \"density_x.csv\", \"density_y.csv\", \"density_z.csv\",\n";
    output << "    \"methods_report.json\", \"methods_report.md\", \"convergence_summary.csv\", \"uncertainty_summary.csv\"";
    if (scientific_observables_requested(options.suite, options.observables) ||
        !options.distance_probes.empty()) {
        output << ",\n"
               << "    \"scientific_observables.json\", \"species_density_z.csv\", \"coexistence_by_species.csv\",\n"
               << "    \"residue_contact_probability.csv\", \"distance_probe_summary.csv\", \"distance_probe_histogram.csv\",\n"
               << "    \"species_relative_msd.csv\", \"relative_diffusion_summary.csv\", \"species_network.csv\",\n"
               << "    \"network_summary.csv\", \"restraint_integrity.csv\"";
    }
    output << '\n';
    output << "  ]\n";
    output << "}\n";
}

void write_methods_report(
    const std::filesystem::path& json_path,
    const std::filesystem::path& markdown_path,
    const hpcmd::core::Model& model,
    const AnalysisResult& result,
    const AnalysisOptions& options,
    const SummaryMetrics& summary) {
    std::ofstream json(json_path, std::ios::out | std::ios::trunc);
    if (!json.is_open()) {
        throw std::runtime_error("Unable to open methods_report.json for writing.");
    }
    json << "{\n";
    json << "  \"format\": \"PROMETHEUS_METHODS_REPORT\",\n";
    json << "  \"suite\": \"" << json_escape(options.suite) << "\",\n";
    json << "  \"observables\": \"" << json_escape(options.observables) << "\",\n";
    json << "  \"distance_probes\": \"" << json_escape(options.distance_probes) << "\",\n";
    json << "  \"forcefield_id\": \"" << json_escape(model.forcefield.id) << "\",\n";
    json << "  \"forcefield_hash\": \"" << json_escape(model.forcefield.hash) << "\",\n";
    json << "  \"pbc_mode\": \"" << json_escape(hpcmd::core::pbc_mode_name(options.pbc_mode)) << "\",\n";
    json << "  \"frames_analyzed\": " << result.frames << ",\n";
    json << "  \"mean_largest_cluster_fraction\": " << std::setprecision(17)
         << summary.mean_largest_fraction << "\n";
    json << "}\n";

    std::ofstream md(markdown_path, std::ios::out | std::ios::trunc);
    if (!md.is_open()) {
        throw std::runtime_error("Unable to open methods_report.md for writing.");
    }
    md << "# PROMETHEUS Analysis Methods\n\n";
    md << "- Suite: " << options.suite << "\n";
    md << "- Observables: " << (options.observables.empty() ? "default" : options.observables) << "\n";
    md << "- Distance probes: " << (options.distance_probes.empty() ? "none" : options.distance_probes) << "\n";
    md << "- Model: " << model.name << " (" << model.particle_count() << " beads, "
       << model.chain_count << " chains)\n";
    md << "- Forcefield: " << model.forcefield.id << " / " << model.forcefield.hash << "\n";
    md << "- PBC treatment: " << hpcmd::core::pbc_mode_name(options.pbc_mode) << "\n";
    md << "- Frames analyzed: " << result.frames << "\n\n";
    md << "LLPS/IDP observables currently include cluster fractions, dense/dilute chain and bead "
          "concentration proxies, chain Rg distributions, contact probabilities, contact lifetimes, "
          "axis density profiles, REMD mixing diagnostics when a manifest is supplied, and MBAR heat "
          "capacity estimates when overlap is sufficient.\n";
    if (scientific_observables_requested(options.suite, options.observables) ||
        !options.distance_probes.empty()) {
        md << "\nScientific-coexistence outputs add species-resolved chain-COM plateaus, residue contact "
              "probabilities, requested intrachain distance distributions, relative CG diffusion, "
              "assembly contact-network edges, and ENM/interface-restraint strain. Network edges are "
              "not a geometric spanning-percolation certificate.\n";
    }
}

void write_convergence_summary(
    const std::filesystem::path& path,
    const AnalysisResult& result,
    const SummaryMetrics& summary,
    const AnalysisDiagnostics& diagnostics) {
    std::ofstream output(path, std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open convergence_summary.csv for writing.");
    }
    output << "metric,value,note\n";
    output << "frames_analyzed," << result.frames << ",selected trajectory frames\n";
    output << "filtered_frames," << diagnostics.filtered_frames << ",excluded by time window or stride\n";
    output << "unmatched_trajectory_frames," << diagnostics.unmatched_trajectory_frames
           << ",trajectory/statistics consistency check\n";
    output << "mean_largest_cluster_fraction," << std::setprecision(17)
           << summary.mean_largest_fraction << ",LLPS order parameter\n";
    output << "mean_contact_pair_fraction," << std::setprecision(17)
           << summary.mean_contact_pair_fraction << ",chain contact convergence proxy\n";
    output << "thermo_samples," << summary.thermo_samples << ",selected PSTAT samples\n";
}

void write_uncertainty_summary(
    const std::filesystem::path& path,
    const AnalysisResult& result,
    const SummaryMetrics& summary) {
    std::ofstream output(path, std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open uncertainty_summary.csv for writing.");
    }
    const double conservative_block_count =
        result.frames < 5U ? 1.0 : static_cast<double>(std::min<std::size_t>(10U, result.frames));
    const double frame_scale = result.frames == 0U ? 0.0 : 1.0 / std::sqrt(static_cast<double>(result.frames));
    output << "metric,estimate,stderr_conservative,method\n";
    output << "largest_cluster_fraction," << std::setprecision(17) << summary.mean_largest_fraction << ','
           << std::setprecision(17) << frame_scale << ",frame-count conservative proxy\n";
    output << "mean_chain_rg_nm," << std::setprecision(17) << summary.mean_chain_rg_nm << ','
           << std::setprecision(17) << frame_scale * std::max(1.0, summary.mean_chain_rg_nm)
           << ",block bootstrap placeholder\n";
    output << "block_count," << conservative_block_count << ",0,planned fixed-width block bootstrap\n";
}

[[nodiscard]] std::vector<FrameIndexRecord> synthetic_frame_index(
    const DcdHeader& header,
    std::size_t actual_frames) {
    std::vector<FrameIndexRecord> records;
    records.reserve(actual_frames);
    for (std::size_t frame = 0; frame < actual_frames; ++frame) {
        records.push_back(FrameIndexRecord{
            frame,
            "unknown",
            frame + 1U,
            header.start_step + frame * std::max<std::size_t>(1U, header.save_interval_steps),
            0.0,
        });
    }
    return records;
}

[[nodiscard]] std::filesystem::path guess_frame_index_path(const std::filesystem::path& trajectory_path) {
    return trajectory_path.parent_path() / "frame_index.csv";
}

[[nodiscard]] std::uint64_t thermo_key(std::size_t iteration, std::size_t step) {
    return (static_cast<std::uint64_t>(iteration) << 32U) ^ static_cast<std::uint64_t>(step);
}

template <typename Callback>
void for_each_selected_trajectory_frame(
    const std::filesystem::path& trajectory_path,
    std::vector<FrameIndexRecord>* legacy_frame_index,
    const AnalysisOptions& options,
    AnalysisDiagnostics& diagnostics,
    const Callback& on_frame) {
    FrameWindowState window{
        options.begin_time_ps,
        options.end_time_ps,
        options.dt_ps,
        false,
        0.0,
    };

    auto on_context_frame =
        [&](const TrajectoryFrameContext& context,
            const std::vector<float>& x,
            const std::vector<float>& y,
            const std::vector<float>& z) {
            ++diagnostics.trajectory_frames_scanned;
            if (!window.accept(context.time_ps)) {
                ++diagnostics.filtered_frames;
                return;
            }
            ++diagnostics.selected_frames;
            on_frame(context, x, y, z);
        };

    if (hpcmd::io::is_ptraj_path(trajectory_path)) {
        hpcmd::io::read_ptraj_frames(
            trajectory_path,
            [&](const hpcmd::io::PtrajFrameMetadata& metadata,
                const std::vector<float>& x,
                const std::vector<float>& y,
                const std::vector<float>& z,
                const std::vector<float>&,
                const std::vector<float>&,
                const std::vector<float>&) {
                on_context_frame(
                    TrajectoryFrameContext{
                        metadata.frame_index,
                        metadata.phase,
                        metadata.iteration,
                        metadata.step,
                        metadata.time_ps,
                        metadata.replica_slot,
                        metadata.temperature_index,
                        metadata.walker_id,
                        metadata.target_temperature_k,
                    },
                    x,
                    y,
                    z);
            });
        return;
    }

    const auto header = read_dcd_header(trajectory_path);
    bool warned_filter_without_time = false;
    read_dcd_frames(
        trajectory_path,
        [&](std::size_t frame,
            const std::vector<float>& x,
            const std::vector<float>& y,
            const std::vector<float>& z) {
            if (legacy_frame_index != nullptr && legacy_frame_index->empty()) {
                *legacy_frame_index =
                    synthetic_frame_index(header, header.frame_count == 0U ? frame + 1U : header.frame_count);
            }
            TrajectoryFrameContext context{};
            if (legacy_frame_index == nullptr || legacy_frame_index->empty()) {
                const auto records = synthetic_frame_index(header, frame + 1U);
                const auto& record = records.back();
                context.frame_index = record.frame_index;
                context.phase = record.phase;
                context.iteration = record.iteration;
                context.step = record.step;
                context.time_ps = record.time_ps;
                if ((options.begin_time_ps > 0.0 || options.end_time_ps >= 0.0 || options.dt_ps > 0.0) &&
                    !warned_filter_without_time) {
                    warned_filter_without_time = true;
                    append_warning(
                        diagnostics,
                        "Legacy DCD trajectory does not provide time metadata without frame_index.csv; analyze windowing uses synthetic time_ps=0.");
                }
            } else {
                FrameIndexRecord fallback_record{};
                const FrameIndexRecord* record = nullptr;
                if (frame < legacy_frame_index->size()) {
                    record = &legacy_frame_index->at(frame);
                } else {
                    const auto fallback_records = synthetic_frame_index(header, frame + 1U);
                    fallback_record = fallback_records.back();
                    record = &fallback_record;
                }
                context.frame_index = record->frame_index;
                context.phase = record->phase;
                context.iteration = record->iteration;
                context.step = record->step;
                context.time_ps = record->time_ps;
            }
            on_context_frame(context, x, y, z);
        });
}

[[nodiscard]] std::string thermo_phase_name(hpcmd::md::ThermoPhase phase) {
    switch (phase) {
        case hpcmd::md::ThermoPhase::kWarmup:
            return "warmup";
        case hpcmd::md::ThermoPhase::kProduction:
            return "production";
        case hpcmd::md::ThermoPhase::kInitial:
        default:
            return "initial";
    }
}

void write_thermo_row(std::ofstream& output, const ThermoLite& sample) {
    output << sample.phase << ','
           << sample.replica_slot << ','
           << sample.temperature_index << ','
           << sample.walker_id << ','
           << std::setprecision(17) << sample.target_temperature_k << ','
           << sample.iteration << ','
           << sample.step << ','
           << std::setprecision(17) << sample.time_ps << ','
           << std::setprecision(17) << sample.bond_kjmol << ','
           << std::setprecision(17) << sample.hps_kjmol << ','
           << std::setprecision(17) << sample.debye_kjmol << ','
           << std::setprecision(17) << sample.potential_kjmol << ','
           << std::setprecision(17) << sample.kinetic_kjmol << ','
           << std::setprecision(17) << sample.total_kjmol << ','
           << std::setprecision(17) << sample.temperature_k << ','
           << std::setprecision(17) << sample.max_force_norm << ','
           << sample.neighbor_tile_pairs << ','
           << sample.neighbor_particle_pairs << ','
           << (sample.neighbor_list_rebuilt ? 1 : 0) << '\n';
}

[[nodiscard]] ThermoLite make_thermo_lite(const hpcmd::io::PstatThermoSample& sample) {
    ThermoLite row;
    row.phase = thermo_phase_name(sample.sample.phase);
    row.replica_slot = sample.replica_slot;
    row.temperature_index = sample.temperature_index;
    row.walker_id = sample.walker_id;
    row.target_temperature_k = sample.target_temperature_k;
    row.iteration = sample.sample.iteration;
    row.step = sample.sample.step;
    row.time_ps = sample.sample.time_ps;
    row.bond_kjmol = sample.sample.bond_potential_kjmol;
    row.hps_kjmol = sample.sample.hps_potential_kjmol;
    row.debye_kjmol = sample.sample.debye_potential_kjmol;
    row.potential_kjmol = sample.sample.potential_energy_kjmol;
    row.kinetic_kjmol = sample.sample.kinetic_energy_kjmol;
    row.total_kjmol = sample.sample.total_energy_kjmol;
    row.temperature_k = sample.sample.temperature_k;
    row.max_force_norm = sample.sample.max_force_norm;
    row.neighbor_tile_pairs = sample.sample.neighbor_tile_pairs;
    row.neighbor_particle_pairs = sample.sample.neighbor_particle_pairs;
    row.neighbor_list_rebuilt = sample.sample.neighbor_list_rebuilt;
    return row;
}

struct CvTimeseriesSource {
    std::filesystem::path statistics_path{};
    std::string label{};
};

void write_cv_timeseries_if_available(
    const std::filesystem::path& output_dir,
    const std::vector<CvTimeseriesSource>& sources) {
    std::unique_ptr<std::ofstream> output;
    const auto ensure_open = [&]() -> std::ofstream& {
        if (!output) {
            output = std::make_unique<std::ofstream>(
                output_dir / "cv_timeseries.csv",
                std::ios::out | std::ios::trunc);
            if (!output->is_open()) {
                throw std::runtime_error("Unable to open cv_timeseries.csv for writing.");
            }
            *output
                << "source,phase,replica_slot,temperature_index,walker_id,iteration,step,time_ps,"
                   "target_temperature_k,lambda_index,hamiltonian_state_id,lambda,cv_kind,chain,axis,"
                   "cv_center_nm,value_nm,bias_kind,bias_center_nm,bias_half_width_nm,bias_k_kjmol_nm2,"
                   "bias_energy_kjmol,bias_force_kjmol_per_nm\n";
        }
        return *output;
    };

    for (const auto& source : sources) {
        if (source.statistics_path.empty() || !std::filesystem::exists(source.statistics_path)) {
            continue;
        }
        hpcmd::io::for_each_pstat_cv_sample(
            source.statistics_path,
            [&](const hpcmd::io::PstatCvSample& sample) {
                std::ofstream& csv = ensure_open();
                csv << source.label << ','
                    << thermo_phase_name(sample.phase) << ','
                    << sample.replica_slot << ','
                    << sample.temperature_index << ','
                    << sample.walker_id << ','
                    << sample.iteration << ','
                    << sample.step << ','
                    << std::setprecision(17) << sample.time_ps << ','
                    << std::setprecision(17) << sample.target_temperature_k << ','
                    << sample.lambda_index << ','
                    << sample.hamiltonian_state_id << ','
                    << std::setprecision(17) << sample.lambda << ','
                    << hpcmd::md::runtime_cv_kind_name(sample.cv_kind) << ','
                    << sample.chain << ','
                    << sample.axis << ','
                    << std::setprecision(17) << sample.cv_center_nm << ','
                    << std::setprecision(17) << sample.value_nm << ','
                    << hpcmd::md::bias_kind_name(sample.bias_kind) << ','
                    << std::setprecision(17) << sample.bias_center_nm << ','
                    << std::setprecision(17) << sample.bias_half_width_nm << ','
                    << std::setprecision(17) << sample.bias_k_kjmol_nm2 << ','
                    << std::setprecision(17) << sample.bias_energy_kjmol << ','
                    << std::setprecision(17) << sample.bias_force_kjmol_per_nm << '\n';
            });
    }
}

[[nodiscard]] bool is_abf_suite(const AnalysisOptions& options) {
    return lowercase(options.suite) == "abf-pmf";
}

struct AbfSourceSummary {
    std::size_t window_id = 0;
    std::string label{};
    double min_nm = 0.0;
    double max_nm = 0.0;
    std::size_t occupied_bins = 0;
    std::size_t samples = 0;
    std::size_t out_of_range_samples = 0;
};

struct AbfWindowManifestRow {
    std::size_t window_id = 0;
    std::string label{};
    std::filesystem::path statistics_path{};
    std::filesystem::path remd_manifest_path{};
};

struct AbfWindowData {
    std::size_t window_id = 0;
    std::string label{};
    double min_nm = 0.0;
    double max_nm = 0.0;
    std::map<std::size_t, hpcmd::md::AbfBinSnapshot> bins_by_global_index{};
    std::size_t samples = 0;
    std::size_t out_of_range_samples = 0;
    std::size_t occupied_bins = 0;
};

struct AbfAggregate {
    bool initialized = false;
    hpcmd::core::RuntimeCvKind cv_kind = hpcmd::core::RuntimeCvKind::kOff;
    std::size_t chain = 0;
    char axis = 'z';
    double cv_center_nm = 0.0;
    double min_nm = 0.0;
    double max_nm = 0.0;
    double bin_width_nm = 0.0;
    std::size_t bins = 0;
    std::vector<hpcmd::md::AbfBinSnapshot> snapshots{};
    std::vector<double> applied_bias_force_by_bin{};
    std::vector<bool> force_cap_clipped_by_bin{};
    std::vector<AbfSourceSummary> source_summaries{};
    bool stitched = false;
    std::size_t window_count = 1;
    std::size_t overlap_bin_count = 0;
    double overlap_rms_disagreement = 0.0;
    double overlap_max_disagreement = 0.0;
    std::vector<std::string> window_warnings{};
};

struct AbfDiagnosticsSummary {
    std::size_t source_count = 0;
    std::size_t bin_count = 0;
    std::size_t occupied_bins = 0;
    double occupied_fraction = 0.0;
    std::size_t total_samples = 0;
    std::size_t out_of_range_samples = 0;
    double out_of_range_fraction = 0.0;
    std::size_t force_cap_clipped_bins = 0;
    bool stitched = false;
    std::size_t window_count = 1;
    std::size_t overlap_bin_count = 0;
    double overlap_rms_disagreement = 0.0;
    double overlap_max_disagreement = 0.0;
    std::size_t window_warning_count = 0;
    double pmf_min_kjmol = 0.0;
    double pmf_max_kjmol = 0.0;
    double pmf_range_kjmol = 0.0;
    std::vector<std::string> warnings{};
};

void validate_abf_definition(const AbfAggregate& aggregate, const hpcmd::io::PstatAbfBinState& state) {
    const double tolerance = 1.0e-10;
    if (state.bias_kind != hpcmd::core::BiasKind::kAbf) {
        throw std::runtime_error("ABF PMF analysis found a non-ABF bin-state record.");
    }
    if (state.cv_kind != aggregate.cv_kind ||
        state.chain != aggregate.chain ||
        state.axis != aggregate.axis ||
        std::abs(state.cv_center_nm - aggregate.cv_center_nm) > tolerance ||
        std::abs(state.range_min_nm - aggregate.min_nm) > tolerance ||
        std::abs(state.range_max_nm - aggregate.max_nm) > tolerance ||
        std::abs(state.bin_width_nm - aggregate.bin_width_nm) > tolerance ||
        state.histogram_bins != aggregate.bins) {
        throw std::runtime_error("ABF PMF analysis requires identical CV and ABF bin definitions across sources.");
    }
}

void merge_abf_snapshot(
    hpcmd::md::AbfBinSnapshot& aggregate,
    const hpcmd::io::PstatAbfBinState& state) {
    if (state.bin_samples == 0U) {
        return;
    }
    if (aggregate.samples == 0U) {
        aggregate.samples = state.bin_samples;
        aggregate.mean_force_kjmol_per_nm = state.mean_force_kjmol_per_nm;
        aggregate.force_m2 = state.force_m2;
        return;
    }
    const double left_n = static_cast<double>(aggregate.samples);
    const double right_n = static_cast<double>(state.bin_samples);
    const double delta = state.mean_force_kjmol_per_nm - aggregate.mean_force_kjmol_per_nm;
    const double total_n = left_n + right_n;
    aggregate.mean_force_kjmol_per_nm += delta * right_n / total_n;
    aggregate.force_m2 += state.force_m2 + delta * delta * left_n * right_n / total_n;
    aggregate.samples += state.bin_samples;
}

[[nodiscard]] bool abf_state_indicates_force_cap_clipping(
    const hpcmd::io::PstatAbfBinState& state) noexcept {
    const double mean_magnitude = std::abs(state.mean_force_kjmol_per_nm);
    const double applied_magnitude = std::abs(state.applied_bias_force_kjmol_per_nm);
    return state.bin_samples > 0U &&
           applied_magnitude > 0.0 &&
           mean_magnitude > applied_magnitude + 1.0e-12;
}

void accumulate_abf_source(
    AbfAggregate& aggregate,
    const std::filesystem::path& statistics_path) {
    std::map<std::size_t, hpcmd::io::PstatAbfBinState> latest_by_bin;
    hpcmd::io::for_each_pstat_abf_bin_state(
        statistics_path,
        [&](const hpcmd::io::PstatAbfBinState& state) {
            latest_by_bin[state.bin_index] = state;
        });
    if (latest_by_bin.empty()) {
        return;
    }

    const auto& first = latest_by_bin.begin()->second;
    if (!aggregate.initialized) {
        aggregate.initialized = true;
        aggregate.cv_kind = first.cv_kind;
        aggregate.chain = first.chain;
        aggregate.axis = first.axis;
        aggregate.cv_center_nm = first.cv_center_nm;
        aggregate.min_nm = first.range_min_nm;
        aggregate.max_nm = first.range_max_nm;
        aggregate.bin_width_nm = first.bin_width_nm;
        aggregate.bins = first.histogram_bins;
        aggregate.window_count = first.window_count == 0U ? 1U : first.window_count;
        aggregate.snapshots.resize(aggregate.bins);
        aggregate.applied_bias_force_by_bin.assign(aggregate.bins, 0.0);
        aggregate.force_cap_clipped_by_bin.assign(aggregate.bins, false);
        for (std::size_t bin = 0; bin < aggregate.bins; ++bin) {
            const double min_nm = aggregate.min_nm + static_cast<double>(bin) * aggregate.bin_width_nm;
            aggregate.snapshots[bin].bin_index = bin;
            aggregate.snapshots[bin].min_nm = min_nm;
            aggregate.snapshots[bin].max_nm = std::min(aggregate.max_nm, min_nm + aggregate.bin_width_nm);
            aggregate.snapshots[bin].center_nm = 0.5 * (aggregate.snapshots[bin].min_nm + aggregate.snapshots[bin].max_nm);
        }
    }

    AbfSourceSummary summary;
    summary.window_id = first.window_id;
    summary.label = "window_" + std::to_string(first.window_id);
    summary.min_nm = first.range_min_nm;
    summary.max_nm = first.range_max_nm;
    for (const auto& [bin, state] : latest_by_bin) {
        validate_abf_definition(aggregate, state);
        if (bin >= aggregate.snapshots.size()) {
            throw std::runtime_error("ABF bin-state record index is outside the configured histogram.");
        }
        merge_abf_snapshot(aggregate.snapshots[bin], state);
        if (state.bin_samples > 0U) {
            ++summary.occupied_bins;
            aggregate.applied_bias_force_by_bin[bin] = state.applied_bias_force_kjmol_per_nm;
            aggregate.force_cap_clipped_by_bin[bin] =
                aggregate.force_cap_clipped_by_bin[bin] ||
                abf_state_indicates_force_cap_clipping(state);
        }
        summary.samples = std::max(summary.samples, state.total_samples);
        summary.out_of_range_samples = std::max(summary.out_of_range_samples, state.out_of_range_samples);
    }
    aggregate.source_summaries.push_back(summary);
}

[[nodiscard]] std::map<std::size_t, hpcmd::io::PstatAbfBinState> read_latest_abf_states_by_bin(
    const std::filesystem::path& statistics_path) {
    std::map<std::size_t, hpcmd::io::PstatAbfBinState> latest_by_bin;
    hpcmd::io::for_each_pstat_abf_bin_state(
        statistics_path,
        [&](const hpcmd::io::PstatAbfBinState& state) {
            latest_by_bin[state.bin_index] = state;
        });
    return latest_by_bin;
}

[[nodiscard]] std::filesystem::path resolve_manifest_relative_path(
    const std::filesystem::path& base,
    const std::string& value) {
    if (value.empty()) {
        return {};
    }
    std::filesystem::path path(value);
    if (path.is_relative()) {
        path = base / path;
    }
    return path.lexically_normal();
}

[[nodiscard]] std::vector<AbfWindowManifestRow> read_abf_window_manifest(
    const std::filesystem::path& manifest_path) {
    std::ifstream input(manifest_path);
    if (!input.is_open()) {
        throw std::runtime_error("Unable to open ABF window manifest: " + manifest_path.string());
    }
    std::string header_line;
    if (!std::getline(input, header_line)) {
        throw std::runtime_error("ABF window manifest is empty: " + manifest_path.string());
    }
    const auto header = split_csv(header_line);
    std::map<std::string, std::size_t> columns;
    for (std::size_t i = 0; i < header.size(); ++i) {
        columns[lowercase(header[i])] = i;
    }
    const auto require_column = [&](const std::string& name) -> std::size_t {
        const auto found = columns.find(name);
        if (found == columns.end()) {
            throw std::runtime_error("ABF window manifest is missing required column: " + name);
        }
        return found->second;
    };
    const std::size_t window_id_column = require_column("window_id");
    const std::size_t label_column = require_column("label");
    const std::size_t statistics_column = require_column("statistics_path");
    const auto remd_column = columns.find("remd_manifest_path");
    const std::filesystem::path base = manifest_path.parent_path();

    std::vector<AbfWindowManifestRow> rows;
    std::set<std::size_t> seen_window_ids;
    std::string line;
    std::size_t line_number = 1;
    while (std::getline(input, line)) {
        ++line_number;
        if (line.empty()) {
            continue;
        }
        const auto fields = split_csv(line);
        const auto field = [&](std::size_t index) -> std::string {
            return index < fields.size() ? fields[index] : std::string{};
        };
        AbfWindowManifestRow row;
        row.window_id = static_cast<std::size_t>(std::stoull(field(window_id_column)));
        row.label = field(label_column);
        if (row.label.empty()) {
            throw std::runtime_error("ABF window manifest label is empty on line " + std::to_string(line_number));
        }
        if (!seen_window_ids.insert(row.window_id).second) {
            throw std::runtime_error("ABF window manifest contains duplicate window_id: " + std::to_string(row.window_id));
        }
        row.statistics_path = resolve_manifest_relative_path(base, field(statistics_column));
        if (remd_column != columns.end()) {
            row.remd_manifest_path = resolve_manifest_relative_path(base, field(remd_column->second));
        }
        const bool has_statistics = !row.statistics_path.empty();
        const bool has_remd = !row.remd_manifest_path.empty();
        if (has_statistics == has_remd) {
            throw std::runtime_error(
                "ABF window manifest line " + std::to_string(line_number) +
                " must provide exactly one of statistics_path or remd_manifest_path.");
        }
        if (has_statistics && !std::filesystem::exists(row.statistics_path)) {
            throw std::runtime_error("ABF window statistics file does not exist: " + row.statistics_path.string());
        }
        if (has_remd && !std::filesystem::exists(row.remd_manifest_path)) {
            throw std::runtime_error("ABF window REMD manifest does not exist: " + row.remd_manifest_path.string());
        }
        rows.push_back(std::move(row));
    }
    if (rows.empty()) {
        throw std::runtime_error("ABF window manifest does not contain any windows: " + manifest_path.string());
    }
    std::sort(rows.begin(), rows.end(), [](const auto& left, const auto& right) {
        return left.window_id < right.window_id;
    });
    return rows;
}

void validate_abf_window_state_common(
    const AbfAggregate& aggregate,
    const hpcmd::io::PstatAbfBinState& state) {
    const double tolerance = 1.0e-10;
    if (state.bias_kind != hpcmd::core::BiasKind::kAbf) {
        throw std::runtime_error("Windowed ABF analysis found a non-ABF bin-state record.");
    }
    if (state.cv_kind != aggregate.cv_kind ||
        state.chain != aggregate.chain ||
        state.axis != aggregate.axis ||
        std::abs(state.cv_center_nm - aggregate.cv_center_nm) > tolerance ||
        std::abs(state.bin_width_nm - aggregate.bin_width_nm) > tolerance) {
        throw std::runtime_error("Windowed ABF analysis requires compatible CV metadata and bin width.");
    }
}

[[nodiscard]] std::size_t global_abf_bin_index(
    double global_min_nm,
    double bin_min_nm,
    double bin_width_nm) {
    const double raw = (bin_min_nm - global_min_nm) / bin_width_nm;
    const double rounded = std::round(raw);
    if (std::abs(raw - rounded) > 1.0e-8) {
        throw std::runtime_error("Windowed ABF analysis found a misaligned ABF grid.");
    }
    return static_cast<std::size_t>(rounded);
}

void merge_window_snapshot(
    hpcmd::md::AbfBinSnapshot& aggregate,
    const hpcmd::md::AbfBinSnapshot& state) {
    if (state.samples == 0U) {
        return;
    }
    if (aggregate.samples == 0U) {
        aggregate.samples = state.samples;
        aggregate.mean_force_kjmol_per_nm = state.mean_force_kjmol_per_nm;
        aggregate.force_m2 = state.force_m2;
        return;
    }
    const double left_n = static_cast<double>(aggregate.samples);
    const double right_n = static_cast<double>(state.samples);
    const double delta = state.mean_force_kjmol_per_nm - aggregate.mean_force_kjmol_per_nm;
    const double total_n = left_n + right_n;
    aggregate.mean_force_kjmol_per_nm += delta * right_n / total_n;
    aggregate.force_m2 += state.force_m2 + delta * delta * left_n * right_n / total_n;
    aggregate.samples += state.samples;
}

[[nodiscard]] std::vector<std::filesystem::path> abf_statistics_paths_for_window(
    const hpcmd::core::Model& model,
    const AbfWindowManifestRow& row) {
    if (!row.statistics_path.empty()) {
        return {row.statistics_path};
    }
    const auto manifest = hpcmd::remd::read_remd_manifest(row.remd_manifest_path, model);
    if (manifest.statistics_format != "pstat") {
        throw std::runtime_error("Windowed ABF analysis requires native .pstat slot statistics.");
    }
    std::vector<std::filesystem::path> paths;
    paths.reserve(manifest.replica_records.size());
    for (const auto& record : manifest.replica_records) {
        paths.push_back((manifest.base_directory / record.statistics).lexically_normal());
    }
    return paths;
}

[[nodiscard]] std::vector<hpcmd::io::PstatAbfBinState> read_window_states(
    const hpcmd::core::Model& model,
    const AbfWindowManifestRow& row) {
    std::vector<hpcmd::io::PstatAbfBinState> states;
    for (const auto& path : abf_statistics_paths_for_window(model, row)) {
        if (!std::filesystem::exists(path)) {
            throw std::runtime_error("ABF window statistics file does not exist: " + path.string());
        }
        const auto latest_by_bin = read_latest_abf_states_by_bin(path);
        for (const auto& [bin, state] : latest_by_bin) {
            (void)bin;
            states.push_back(state);
        }
    }
    if (states.empty()) {
        throw std::runtime_error("ABF window has no ABF bin-state records: " + row.label);
    }
    return states;
}

struct AbfWindowOverlapRow {
    std::size_t left_window_id = 0;
    std::size_t right_window_id = 0;
    std::size_t overlap_bins = 0;
    double rms_disagreement = 0.0;
    double max_disagreement = 0.0;
};

void write_abf_window_outputs(
    const std::filesystem::path& output_dir,
    const AbfAggregate& aggregate,
    const std::vector<AbfWindowData>& windows,
    const std::vector<AbfWindowOverlapRow>& overlap_rows) {
    std::ofstream coverage(output_dir / "abf_window_coverage.csv", std::ios::out | std::ios::trunc);
    if (!coverage.is_open()) {
        throw std::runtime_error("Unable to open abf_window_coverage.csv for writing.");
    }
    coverage << "window_id,label,range_min_nm,range_max_nm,bins,occupied_bins,samples,out_of_range_samples,occupied_fraction\n";
    for (const auto& window : windows) {
        const std::size_t bins = window.bins_by_global_index.size();
        const double occupied_fraction =
            bins == 0U ? 0.0 : static_cast<double>(window.occupied_bins) / static_cast<double>(bins);
        coverage << window.window_id << ','
                 << window.label << ','
                 << std::setprecision(17) << window.min_nm << ','
                 << std::setprecision(17) << window.max_nm << ','
                 << bins << ','
                 << window.occupied_bins << ','
                 << window.samples << ','
                 << window.out_of_range_samples << ','
                 << std::setprecision(17) << occupied_fraction << '\n';
    }

    std::ofstream overlap(output_dir / "abf_window_overlap.csv", std::ios::out | std::ios::trunc);
    if (!overlap.is_open()) {
        throw std::runtime_error("Unable to open abf_window_overlap.csv for writing.");
    }
    overlap << "left_window_id,right_window_id,overlap_bins,rms_mean_force_diff_kjmol_per_nm,max_mean_force_diff_kjmol_per_nm\n";
    for (const auto& row : overlap_rows) {
        overlap << row.left_window_id << ','
                << row.right_window_id << ','
                << row.overlap_bins << ','
                << std::setprecision(17) << row.rms_disagreement << ','
                << std::setprecision(17) << row.max_disagreement << '\n';
    }

    std::ofstream summary(output_dir / "abf_window_summary.json", std::ios::out | std::ios::trunc);
    if (!summary.is_open()) {
        throw std::runtime_error("Unable to open abf_window_summary.json for writing.");
    }
    summary << "{\n";
    summary << "  \"window_count\": " << windows.size() << ",\n";
    summary << "  \"source_count\": " << aggregate.source_summaries.size() << ",\n";
    summary << "  \"global_min_nm\": " << std::setprecision(17) << aggregate.min_nm << ",\n";
    summary << "  \"global_max_nm\": " << std::setprecision(17) << aggregate.max_nm << ",\n";
    summary << "  \"bin_width_nm\": " << std::setprecision(17) << aggregate.bin_width_nm << ",\n";
    summary << "  \"global_bins\": " << aggregate.bins << ",\n";
    summary << "  \"overlap_bin_count\": " << aggregate.overlap_bin_count << ",\n";
    summary << "  \"overlap_rms_disagreement_kjmol_per_nm\": "
            << std::setprecision(17) << aggregate.overlap_rms_disagreement << ",\n";
    summary << "  \"overlap_max_disagreement_kjmol_per_nm\": "
            << std::setprecision(17) << aggregate.overlap_max_disagreement << ",\n";
    summary << "  \"warning_count\": " << aggregate.window_warnings.size() << ",\n";
    summary << "  \"warnings\": [";
    for (std::size_t i = 0; i < aggregate.window_warnings.size(); ++i) {
        if (i != 0U) {
            summary << ", ";
        }
        summary << '"' << json_escape(aggregate.window_warnings[i]) << '"';
    }
    summary << "]\n";
    summary << "}\n";
}

[[nodiscard]] AbfAggregate build_windowed_abf_aggregate(
    const hpcmd::core::Model& model,
    const std::filesystem::path& manifest_path,
    std::vector<AbfWindowData>& windows,
    std::vector<AbfWindowOverlapRow>& overlap_rows) {
    const auto rows = read_abf_window_manifest(manifest_path);
    struct RawWindow {
        AbfWindowManifestRow row;
        std::vector<hpcmd::io::PstatAbfBinState> states;
    };
    std::vector<RawWindow> raw_windows;
    raw_windows.reserve(rows.size());
    AbfAggregate aggregate;
    aggregate.stitched = rows.size() > 1U;
    aggregate.window_count = rows.size();
    bool common_initialized = false;
    double global_min_nm = 0.0;
    double global_max_nm = 0.0;
    for (const auto& row : rows) {
        RawWindow raw{row, read_window_states(model, row)};
        for (const auto& state : raw.states) {
            if (!common_initialized) {
                common_initialized = true;
                aggregate.initialized = true;
                aggregate.cv_kind = state.cv_kind;
                aggregate.chain = state.chain;
                aggregate.axis = state.axis;
                aggregate.cv_center_nm = state.cv_center_nm;
                aggregate.bin_width_nm = state.bin_width_nm;
                global_min_nm = state.range_min_nm;
                global_max_nm = state.range_max_nm;
            } else {
                validate_abf_window_state_common(aggregate, state);
                global_min_nm = std::min(global_min_nm, state.range_min_nm);
                global_max_nm = std::max(global_max_nm, state.range_max_nm);
            }
        }
        raw_windows.push_back(std::move(raw));
    }
    if (!aggregate.initialized) {
        throw std::runtime_error("Windowed ABF analysis did not find ABF bin-state records.");
    }
    aggregate.min_nm = global_min_nm;
    aggregate.max_nm = global_max_nm;
    aggregate.bins = static_cast<std::size_t>(
        std::ceil((aggregate.max_nm - aggregate.min_nm) / aggregate.bin_width_nm));
    if (aggregate.bins == 0U) {
        throw std::runtime_error("Windowed ABF analysis produced an empty global grid.");
    }
    aggregate.snapshots.resize(aggregate.bins);
    aggregate.applied_bias_force_by_bin.assign(aggregate.bins, 0.0);
    aggregate.force_cap_clipped_by_bin.assign(aggregate.bins, false);
    for (std::size_t bin = 0; bin < aggregate.bins; ++bin) {
        const double min_nm = aggregate.min_nm + static_cast<double>(bin) * aggregate.bin_width_nm;
        aggregate.snapshots[bin].bin_index = bin;
        aggregate.snapshots[bin].min_nm = min_nm;
        aggregate.snapshots[bin].max_nm = std::min(aggregate.max_nm, min_nm + aggregate.bin_width_nm);
        aggregate.snapshots[bin].center_nm =
            0.5 * (aggregate.snapshots[bin].min_nm + aggregate.snapshots[bin].max_nm);
    }

    windows.clear();
    windows.reserve(raw_windows.size());
    for (const auto& raw : raw_windows) {
        AbfWindowData window;
        window.window_id = raw.row.window_id;
        window.label = raw.row.label;
        bool range_initialized = false;
        for (const auto& state : raw.states) {
            validate_abf_window_state_common(aggregate, state);
            if (!range_initialized) {
                range_initialized = true;
                window.min_nm = state.range_min_nm;
                window.max_nm = state.range_max_nm;
            } else {
                window.min_nm = std::min(window.min_nm, state.range_min_nm);
                window.max_nm = std::max(window.max_nm, state.range_max_nm);
            }
            const std::size_t global_bin =
                global_abf_bin_index(aggregate.min_nm, state.bin_min_nm, aggregate.bin_width_nm);
            if (global_bin >= aggregate.snapshots.size()) {
                throw std::runtime_error("Windowed ABF global bin index is outside the stitched grid.");
            }
            auto& snapshot = window.bins_by_global_index[global_bin];
            if (snapshot.samples == 0U) {
                snapshot = aggregate.snapshots[global_bin];
            }
            merge_abf_snapshot(snapshot, state);
            window.out_of_range_samples = std::max(window.out_of_range_samples, state.out_of_range_samples);
            aggregate.applied_bias_force_by_bin[global_bin] = state.applied_bias_force_kjmol_per_nm;
            aggregate.force_cap_clipped_by_bin[global_bin] =
                aggregate.force_cap_clipped_by_bin[global_bin] ||
                abf_state_indicates_force_cap_clipping(state);
        }
        for (const auto& [global_bin, snapshot] : window.bins_by_global_index) {
            if (snapshot.samples > 0U) {
                ++window.occupied_bins;
                window.samples += snapshot.samples;
                merge_window_snapshot(aggregate.snapshots[global_bin], snapshot);
            }
        }
        if (!window.bins_by_global_index.empty()) {
            const auto first = window.bins_by_global_index.begin();
            const auto last = std::prev(window.bins_by_global_index.end());
            if (first->second.samples == 0U || last->second.samples == 0U) {
                aggregate.window_warnings.push_back(
                    "Window underlap warning: window " + std::to_string(window.window_id) +
                    " has an unsampled boundary bin.");
            }
        }
        aggregate.source_summaries.push_back(
            AbfSourceSummary{
                window.window_id,
                window.label,
                window.min_nm,
                window.max_nm,
                window.occupied_bins,
                window.samples,
                window.out_of_range_samples,
            });
        windows.push_back(std::move(window));
    }

    double overlap_square_sum = 0.0;
    std::size_t overlap_diff_count = 0;
    for (std::size_t i = 1; i < windows.size(); ++i) {
        const auto& left = windows[i - 1U];
        const auto& right = windows[i];
        AbfWindowOverlapRow row;
        row.left_window_id = left.window_id;
        row.right_window_id = right.window_id;
        for (const auto& [global_bin, left_bin] : left.bins_by_global_index) {
            const auto right_found = right.bins_by_global_index.find(global_bin);
            if (right_found == right.bins_by_global_index.end()) {
                continue;
            }
            const auto& right_bin = right_found->second;
            if (left_bin.samples == 0U || right_bin.samples == 0U) {
                continue;
            }
            const double diff =
                std::abs(left_bin.mean_force_kjmol_per_nm - right_bin.mean_force_kjmol_per_nm);
            ++row.overlap_bins;
            row.max_disagreement = std::max(row.max_disagreement, diff);
            row.rms_disagreement += diff * diff;
            overlap_square_sum += diff * diff;
            ++overlap_diff_count;
        }
        if (row.overlap_bins == 0U) {
            aggregate.window_warnings.push_back(
                "Missing overlap warning: windows " + std::to_string(left.window_id) +
                " and " + std::to_string(right.window_id) + " share no occupied ABF bins.");
        } else {
            row.rms_disagreement = std::sqrt(row.rms_disagreement / static_cast<double>(row.overlap_bins));
            if (row.max_disagreement > kAbfHighOverlapDisagreementKjMolNm) {
                aggregate.window_warnings.push_back(
                    "Overlap disagreement warning: windows " + std::to_string(left.window_id) +
                    " and " + std::to_string(right.window_id) +
                    " exceed the mean-force disagreement threshold.");
            }
        }
        aggregate.overlap_bin_count += row.overlap_bins;
        aggregate.overlap_max_disagreement =
            std::max(aggregate.overlap_max_disagreement, row.max_disagreement);
        overlap_rows.push_back(row);
    }
    if (overlap_diff_count > 0U) {
        aggregate.overlap_rms_disagreement =
            std::sqrt(overlap_square_sum / static_cast<double>(overlap_diff_count));
    }
    return aggregate;
}

[[nodiscard]] AbfDiagnosticsSummary summarize_abf_diagnostics(
    const AbfAggregate& aggregate,
    const std::vector<hpcmd::md::AbfPmfBin>& pmf) {
    AbfDiagnosticsSummary summary;
    summary.source_count = aggregate.source_summaries.size();
    summary.bin_count = aggregate.snapshots.size();
    summary.stitched = aggregate.stitched;
    summary.window_count = aggregate.window_count;
    summary.overlap_bin_count = aggregate.overlap_bin_count;
    summary.overlap_rms_disagreement = aggregate.overlap_rms_disagreement;
    summary.overlap_max_disagreement = aggregate.overlap_max_disagreement;
    summary.window_warning_count = aggregate.window_warnings.size();
    for (const auto& bin : aggregate.snapshots) {
        if (bin.samples > 0U) {
            ++summary.occupied_bins;
        }
        if (bin.samples > 0U && bin.samples < kAbfConvergedEnoughSamples) {
            summary.warnings.push_back(
                "Slow-bin warning: bin " + std::to_string(bin.bin_index) +
                " has fewer than " + std::to_string(kAbfConvergedEnoughSamples) +
                " samples; short smokes are not convergence claims.");
        }
    }
    summary.occupied_fraction =
        summary.bin_count == 0U
            ? 0.0
            : static_cast<double>(summary.occupied_bins) / static_cast<double>(summary.bin_count);
    for (const auto& source : aggregate.source_summaries) {
        summary.total_samples += source.samples;
        summary.out_of_range_samples += source.out_of_range_samples;
    }
    summary.out_of_range_fraction =
        summary.total_samples == 0U
            ? 0.0
            : static_cast<double>(summary.out_of_range_samples) /
                  static_cast<double>(summary.total_samples);
    for (bool clipped : aggregate.force_cap_clipped_by_bin) {
        if (clipped) {
            ++summary.force_cap_clipped_bins;
        }
    }
    if (!pmf.empty()) {
        summary.pmf_min_kjmol = pmf.front().pmf_kjmol;
        summary.pmf_max_kjmol = pmf.front().pmf_kjmol;
        for (const auto& bin : pmf) {
            summary.pmf_min_kjmol = std::min(summary.pmf_min_kjmol, bin.pmf_kjmol);
            summary.pmf_max_kjmol = std::max(summary.pmf_max_kjmol, bin.pmf_kjmol);
        }
        summary.pmf_range_kjmol = summary.pmf_max_kjmol - summary.pmf_min_kjmol;
    }
    if (summary.occupied_fraction < kAbfMinimumOccupiedFraction) {
        summary.warnings.push_back(
            "Bin coverage warning: occupied-bin fraction " +
            std::to_string(summary.occupied_fraction) +
            " is below the 0.8 diagnostic threshold.");
    }
    if (!aggregate.snapshots.empty() &&
        (aggregate.snapshots.front().samples == 0U || aggregate.snapshots.back().samples == 0U)) {
        summary.warnings.push_back(
            "Boundary coverage warning: first or last ABF bin is unoccupied; PMF boundaries are under-sampled.");
    }
    if (summary.out_of_range_fraction > kAbfHighOutOfRangeFraction) {
        summary.warnings.push_back(
            "High out-of-range warning: out-of-range fraction " +
            std::to_string(summary.out_of_range_fraction) +
            " is above the 0.05 diagnostic threshold.");
    }
    if (summary.force_cap_clipped_bins > 0U) {
        summary.warnings.push_back(
            "Force-cap clipping warning: " + std::to_string(summary.force_cap_clipped_bins) +
            " occupied ABF bins show capped adaptive force.");
    }
    for (const auto& warning : aggregate.window_warnings) {
        summary.warnings.push_back(warning);
    }
    return summary;
}

void write_abf_summary_json(
    const std::filesystem::path& path,
    const AbfDiagnosticsSummary& summary) {
    std::ofstream output(path, std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open abf_summary.json for writing.");
    }
    output << "{\n";
    output << "  \"source_count\": " << summary.source_count << ",\n";
    output << "  \"bin_count\": " << summary.bin_count << ",\n";
    output << "  \"occupied_bins\": " << summary.occupied_bins << ",\n";
    output << "  \"occupied_fraction\": " << std::setprecision(17) << summary.occupied_fraction << ",\n";
    output << "  \"total_samples\": " << summary.total_samples << ",\n";
    output << "  \"out_of_range_samples\": " << summary.out_of_range_samples << ",\n";
    output << "  \"out_of_range_fraction\": " << std::setprecision(17) << summary.out_of_range_fraction << ",\n";
    output << "  \"force_cap_clipped_bins\": " << summary.force_cap_clipped_bins << ",\n";
    output << "  \"window_count\": " << summary.window_count << ",\n";
    output << "  \"stitched\": " << (summary.stitched ? "true" : "false") << ",\n";
    output << "  \"overlap_bin_count\": " << summary.overlap_bin_count << ",\n";
    output << "  \"overlap_rms_disagreement_kjmol_per_nm\": "
           << std::setprecision(17) << summary.overlap_rms_disagreement << ",\n";
    output << "  \"overlap_max_disagreement_kjmol_per_nm\": "
           << std::setprecision(17) << summary.overlap_max_disagreement << ",\n";
    output << "  \"window_warning_count\": " << summary.window_warning_count << ",\n";
    output << "  \"pmf_min_kjmol\": " << std::setprecision(17) << summary.pmf_min_kjmol << ",\n";
    output << "  \"pmf_max_kjmol\": " << std::setprecision(17) << summary.pmf_max_kjmol << ",\n";
    output << "  \"pmf_range_kjmol\": " << std::setprecision(17) << summary.pmf_range_kjmol << ",\n";
    output << "  \"warning_count\": " << summary.warnings.size() << ",\n";
    output << "  \"warnings\": [";
    for (std::size_t i = 0; i < summary.warnings.size(); ++i) {
        if (i != 0U) {
            output << ", ";
        }
        output << '"' << json_escape(summary.warnings[i]) << '"';
    }
    output << "]\n";
    output << "}\n";
}

[[nodiscard]] std::size_t write_abf_pmf_outputs(
    const std::filesystem::path& output_dir,
    const AbfAggregate& aggregate,
    const std::vector<CvTimeseriesSource>& cv_sources) {
    if (!aggregate.initialized) {
        throw std::runtime_error("analyze -suite abf-pmf did not find ABF bin-state records.");
    }
    std::filesystem::create_directories(output_dir);

    std::ofstream mean_force(output_dir / "abf_mean_force.csv", std::ios::out | std::ios::trunc);
    if (!mean_force.is_open()) {
        throw std::runtime_error("Unable to open abf_mean_force.csv for writing.");
    }
    mean_force << "bin_index,bin_center_nm,bin_min_nm,bin_max_nm,samples,mean_force_kjmol_per_nm,"
                  "force_variance_kjmol2_per_nm2,force_std_error_kjmol_per_nm,converged_enough\n";
    for (const auto& bin : aggregate.snapshots) {
        const double force_variance =
            bin.samples > 1U
                ? bin.force_m2 / static_cast<double>(bin.samples - 1U)
                : 0.0;
        const double force_standard_error =
            bin.samples > 1U
                ? std::sqrt(force_variance / static_cast<double>(bin.samples))
                : 0.0;
        const bool converged_enough = bin.samples >= kAbfConvergedEnoughSamples;
        mean_force << bin.bin_index << ','
                   << std::setprecision(17) << bin.center_nm << ','
                   << std::setprecision(17) << bin.min_nm << ','
                   << std::setprecision(17) << bin.max_nm << ','
                   << bin.samples << ','
                   << std::setprecision(17) << bin.mean_force_kjmol_per_nm << ','
                   << std::setprecision(17) << force_variance << ','
                   << std::setprecision(17) << force_standard_error << ','
                   << (converged_enough ? "true" : "false") << '\n';
    }

    std::ofstream histogram(output_dir / "abf_histogram.csv", std::ios::out | std::ios::trunc);
    if (!histogram.is_open()) {
        throw std::runtime_error("Unable to open abf_histogram.csv for writing.");
    }
    histogram << "bin_index,bin_center_nm,bin_min_nm,bin_max_nm,samples\n";
    for (const auto& bin : aggregate.snapshots) {
        histogram << bin.bin_index << ','
                  << std::setprecision(17) << bin.center_nm << ','
                  << std::setprecision(17) << bin.min_nm << ','
                  << std::setprecision(17) << bin.max_nm << ','
                  << bin.samples << '\n';
    }

    const auto pmf = hpcmd::md::integrate_abf_pmf(aggregate.snapshots);
    std::ofstream pmf_file(output_dir / "abf_pmf.csv", std::ios::out | std::ios::trunc);
    if (!pmf_file.is_open()) {
        throw std::runtime_error("Unable to open abf_pmf.csv for writing.");
    }
    pmf_file << "bin_index,bin_center_nm,samples,mean_force_kjmol_per_nm,pmf_kjmol\n";
    for (const auto& bin : pmf) {
        pmf_file << bin.bin_index << ','
                 << std::setprecision(17) << bin.center_nm << ','
                 << bin.samples << ','
                 << std::setprecision(17) << bin.mean_force_kjmol_per_nm << ','
                 << std::setprecision(17) << bin.pmf_kjmol << '\n';
    }

    const AbfDiagnosticsSummary diagnostics = summarize_abf_diagnostics(aggregate, pmf);
    write_abf_summary_json(output_dir / "abf_summary.json", diagnostics);

    std::ofstream report(output_dir / "abf_report.md", std::ios::out | std::ios::trunc);
    if (!report.is_open()) {
        throw std::runtime_error("Unable to open abf_report.md for writing.");
    }
    report << "# ABF PMF Report\n\n";
    report << "- CV: " << hpcmd::md::runtime_cv_kind_name(aggregate.cv_kind) << "\n";
    report << "- Chain: " << aggregate.chain << "\n";
    report << "- Axis: " << aggregate.axis << "\n";
    report << "- Range nm: [" << std::setprecision(17) << aggregate.min_nm << ", "
           << aggregate.max_nm << "]\n";
    report << "- Bin width nm: " << std::setprecision(17) << aggregate.bin_width_nm << "\n";
    report << "- Bins: " << aggregate.bins << "\n";
    report << "- Sources: " << aggregate.source_summaries.size() << "\n";
    report << "- Stitched windows: " << (diagnostics.stitched ? "yes" : "no") << "\n";
    report << "- Window count: " << diagnostics.window_count << "\n";
    report << "- Overlap bins: " << diagnostics.overlap_bin_count << "\n";
    report << "- Overlap RMS disagreement (kJ/mol/nm): "
           << std::setprecision(17) << diagnostics.overlap_rms_disagreement << "\n";
    report << "- Overlap max disagreement (kJ/mol/nm): "
           << std::setprecision(17) << diagnostics.overlap_max_disagreement << "\n";
    report << "- Occupied bins: " << diagnostics.occupied_bins << "\n";
    report << "- Occupied fraction: " << std::setprecision(17) << diagnostics.occupied_fraction << "\n";
    report << "- Total ABF samples: " << diagnostics.total_samples << "\n";
    report << "- Out-of-range samples: " << diagnostics.out_of_range_samples << "\n";
    report << "- Out-of-range fraction: " << std::setprecision(17) << diagnostics.out_of_range_fraction << "\n";
    report << "- Force-cap clipped bins: " << diagnostics.force_cap_clipped_bins << "\n";
    report << "- PMF range (kJ/mol): " << std::setprecision(17) << diagnostics.pmf_range_kjmol << "\n";
    report << "- Warning count: " << diagnostics.warnings.size() << "\n";
    if (!diagnostics.warnings.empty()) {
        report << "\n## Warnings\n\n";
        for (const auto& warning : diagnostics.warnings) {
            report << "- " << warning << "\n";
        }
    }
    report << "\nSign convention: PMF is integrated from the recorded mean force along increasing CV, with the first bin set to zero.\n";

    write_cv_timeseries_if_available(output_dir, cv_sources);
    return diagnostics.warnings.size();
}

AnalysisResult analyze_abf_pmf_from_sources(
    const std::filesystem::path& output_dir,
    const std::vector<CvTimeseriesSource>& sources,
    bool remd) {
    AbfAggregate aggregate;
    for (const auto& source : sources) {
        if (!source.statistics_path.empty() && std::filesystem::exists(source.statistics_path)) {
            accumulate_abf_source(aggregate, source.statistics_path);
        }
    }
    const std::size_t warning_count = write_abf_pmf_outputs(output_dir, aggregate, sources);
    AnalysisResult result;
    result.remd = remd;
    result.frames = 0U;
    result.replicas = remd ? sources.size() : 1U;
    result.wrote_mbar = false;
    result.warnings = warning_count;
    return result;
}

AnalysisResult analyze_abf_pmf_window_manifest(
    const hpcmd::core::Model& model,
    const std::filesystem::path& output_dir,
    const std::filesystem::path& window_manifest_path) {
    std::vector<AbfWindowData> windows;
    std::vector<AbfWindowOverlapRow> overlap_rows;
    const AbfAggregate aggregate =
        build_windowed_abf_aggregate(model, window_manifest_path, windows, overlap_rows);
    const std::size_t warning_count = write_abf_pmf_outputs(output_dir, aggregate, {});
    write_abf_window_outputs(output_dir, aggregate, windows, overlap_rows);
    AnalysisResult result;
    result.remd = false;
    result.frames = 0U;
    result.replicas = windows.size();
    result.wrote_mbar = false;
    result.warnings = warning_count;
    return result;
}

void write_thermo_header(std::ofstream& output) {
    output << "phase,replica_slot,temperature_index,walker_id,target_temperature_k,iteration,step,time_ps,"
              "bond_kjmol,hps_kjmol,debye_kjmol,potential_kjmol,kinetic_kjmol,total_kjmol,temperature_k,"
              "max_force_norm,neighbor_tile_pairs,neighbor_particle_pairs,neighbor_list_rebuilt\n";
}

template <typename Callback>
void for_each_selected_thermo_sample(
    const std::filesystem::path& statistics_path,
    const AnalysisOptions& options,
    AnalysisDiagnostics& diagnostics,
    const Callback& on_sample) {
    FrameWindowState window{
        options.begin_time_ps,
        options.end_time_ps,
        options.dt_ps,
        false,
        0.0,
    };
    hpcmd::io::for_each_pstat_thermo_sample(
        statistics_path,
        [&](const hpcmd::io::PstatThermoSample& sample) {
            ++diagnostics.thermo_samples_scanned;
            const ThermoLite row = make_thermo_lite(sample);
            if (!window.accept(row.time_ps)) {
                return;
            }
            ++diagnostics.thermo_samples_selected;
            on_sample(row);
        });
}

void accumulate_thermo_summary(
    SummaryMetrics& summary,
    const ThermoLite& sample) {
    ++summary.thermo_samples;
    summary.mean_potential_kjmol += sample.potential_kjmol;
    summary.mean_total_kjmol += sample.total_kjmol;
    summary.mean_temperature_k += sample.temperature_k;
    summary.max_temperature_k = std::max(summary.max_temperature_k, sample.temperature_k);
}

void normalize_thermo_summary(SummaryMetrics& summary) {
    if (summary.thermo_samples == 0U) {
        return;
    }
    const double inverse = 1.0 / static_cast<double>(summary.thermo_samples);
    summary.mean_potential_kjmol *= inverse;
    summary.mean_total_kjmol *= inverse;
    summary.mean_temperature_k *= inverse;
}

void write_single_thermo_outputs(
    const std::filesystem::path& statistics_path,
    const std::filesystem::path& output_dir,
    const AnalysisOptions& options,
    AnalysisDiagnostics& diagnostics,
    SummaryMetrics& summary) {
    if (!std::filesystem::exists(statistics_path)) {
        ++diagnostics.missing_statistics_files;
        append_warning(
            diagnostics,
            "No native stat.pstat was found for single-run thermo analysis; skipping thermo-derived outputs.");
        return;
    }

    diagnostics.statistics_available = true;
    std::ofstream thermo_file(output_dir / "thermo_timeseries.csv", std::ios::out | std::ios::trunc);
    if (!thermo_file.is_open()) {
        throw std::runtime_error("Unable to open thermo_timeseries.csv for writing.");
    }
    write_thermo_header(thermo_file);

    std::vector<double> potential_values;
    std::vector<double> total_values;
    std::vector<double> temperature_values;
    auto statistics_begin = std::chrono::steady_clock::now();
    for_each_selected_thermo_sample(
        statistics_path,
        options,
        diagnostics,
        [&](const ThermoLite& sample) {
            write_thermo_row(thermo_file, sample);
            potential_values.push_back(sample.potential_kjmol);
            total_values.push_back(sample.total_kjmol);
            temperature_values.push_back(sample.temperature_k);
            accumulate_thermo_summary(summary, sample);
        });
    diagnostics.statistics_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - statistics_begin).count();
    normalize_thermo_summary(summary);

    write_energy_histogram(output_dir / "energy_histogram.csv", potential_values, total_values);
    write_temperature_histogram(output_dir / "temperature_histogram.csv", temperature_values);

    std::optional<ResourceSummary> latest_resource;
    hpcmd::io::for_each_pstat_resource_report(
        statistics_path,
        [&](const hpcmd::io::PstatResourceReportRecord& report) {
            latest_resource = parse_resource_summary(report.json);
        });
    if (latest_resource.has_value()) {
        write_resource_summary(output_dir / "resource_summary.json", *latest_resource);
        diagnostics.wrote_resource_summary = true;
    }
}

[[nodiscard]] bool accept_mbar_time_window(const ThermoLite& row, const AnalysisOptions& options) {
    if (row.phase != "production") {
        return false;
    }
    const double begin_ps = std::max(options.begin_time_ps, options.mbar.start_time_ps);
    double end_ps = options.end_time_ps;
    if (options.mbar.end_time_ps >= 0.0) {
        end_ps = end_ps >= 0.0 ? std::min(end_ps, options.mbar.end_time_ps) : options.mbar.end_time_ps;
    }
    if (row.time_ps + kTimeEpsilon < begin_ps) {
        return false;
    }
    if (end_ps >= 0.0 && row.time_ps - kTimeEpsilon > end_ps) {
        return false;
    }
    return true;
}

[[nodiscard]] ScalarStats summarize_scalars(const std::vector<double>& values) {
    ScalarStats stats;
    stats.samples = values.size();
    if (values.empty()) {
        return stats;
    }
    stats.min = *std::min_element(values.begin(), values.end());
    stats.max = *std::max_element(values.begin(), values.end());
    const double sum = std::accumulate(values.begin(), values.end(), 0.0);
    stats.mean = sum / static_cast<double>(values.size());
    double variance = 0.0;
    for (const double value : values) {
        const double delta = value - stats.mean;
        variance += delta * delta;
    }
    variance /= static_cast<double>(values.size());
    stats.stddev = std::sqrt(std::max(0.0, variance));
    stats.standard_error =
        values.size() > 1U ? stats.stddev / std::sqrt(static_cast<double>(values.size())) : 0.0;
    return stats;
}

[[nodiscard]] DirectCvSummary summarize_direct_cv(
    const std::vector<double>& energies,
    double temperature_k,
    std::size_t begin,
    std::size_t end) {
    DirectCvSummary summary;
    end = std::min(end, energies.size());
    if (begin >= end || temperature_k <= 0.0) {
        return summary;
    }
    summary.samples = end - begin;
    double sum = 0.0;
    double sum_sq = 0.0;
    for (std::size_t i = begin; i < end; ++i) {
        sum += energies[i];
        sum_sq += energies[i] * energies[i];
    }
    summary.mean_energy_kjmol = sum / static_cast<double>(summary.samples);
    double variance =
        sum_sq / static_cast<double>(summary.samples) -
        summary.mean_energy_kjmol * summary.mean_energy_kjmol;
    variance = std::max(0.0, variance);
    summary.stddev_energy_kjmol = std::sqrt(variance);
    summary.cv_kjmol_per_k =
        variance / (kBoltzmannKjMolK * temperature_k * temperature_k);
    return summary;
}

[[nodiscard]] const char* cv_energy_source_name(CvEnergySource source) noexcept {
    switch (source) {
        case CvEnergySource::kPotential:
            return "potential";
        case CvEnergySource::kTotal:
        default:
            return "total";
    }
}

[[nodiscard]] const std::vector<double>& cv_energy_values(
    const CvStateSeries& series,
    CvEnergySource source) noexcept {
    return source == CvEnergySource::kPotential
        ? series.potential_energy_kjmol
        : series.total_energy_kjmol;
}

[[nodiscard]] std::vector<MbarStateData> make_mbar_states_from_series(
    const std::vector<CvStateSeries>& series,
    const AnalysisOptions& options,
    std::optional<std::size_t> block_index = std::nullopt) {
    std::vector<MbarStateData> states(series.size());
    const std::size_t blocks = std::max<std::size_t>(1U, options.cv_blocks);
    const std::size_t stride = std::max<std::size_t>(1U, options.mbar.stride);
    for (std::size_t state = 0; state < series.size(); ++state) {
        states[state].temperature_k = series[state].target_temperature_k;
        const auto& energies = cv_energy_values(series[state], options.cv_energy_source);
        const std::size_t sample_count = energies.size();
        std::size_t begin = 0;
        std::size_t end = sample_count;
        if (block_index.has_value()) {
            begin = (*block_index * sample_count) / blocks;
            end = ((*block_index + 1U) * sample_count) / blocks;
        }
        for (std::size_t i = begin; i < end; ++i) {
            if (((i - begin) % stride) == 0U) {
                states[state].energies_kjmol.push_back(energies[i]);
            }
        }
    }
    return states;
}

[[nodiscard]] double curve_value_at_temperature(
    const std::vector<double>& temperatures,
    const std::vector<double>& values,
    double target_temperature_k) {
    if (temperatures.empty() || values.empty()) {
        return 0.0;
    }
    std::size_t best = 0;
    double best_delta = std::abs(temperatures.front() - target_temperature_k);
    for (std::size_t i = 1; i < temperatures.size(); ++i) {
        const double delta = std::abs(temperatures[i] - target_temperature_k);
        if (delta < best_delta) {
            best = i;
            best_delta = delta;
        }
    }
    return best < values.size() ? values[best] : 0.0;
}

[[nodiscard]] bool peak_is_near_curve_edge(const MbarResult& result) {
    if (result.target_temperatures_k.empty() || result.heat_capacity_kjmol_per_k.empty()) {
        return false;
    }
    std::size_t best = 0;
    double best_delta = std::abs(result.target_temperatures_k.front() - result.peak_temperature_k);
    for (std::size_t i = 1; i < result.target_temperatures_k.size(); ++i) {
        const double delta = std::abs(result.target_temperatures_k[i] - result.peak_temperature_k);
        if (delta < best_delta) {
            best = i;
            best_delta = delta;
        }
    }
    constexpr std::size_t kEdgePoints = 2U;
    return best < kEdgePoints || best + kEdgePoints >= result.target_temperatures_k.size();
}

void write_temperature_energy_summary(
    const std::filesystem::path& output_dir,
    const std::vector<CvStateSeries>& series) {
    std::ofstream output(output_dir / "temperature_energy_summary.csv", std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open temperature_energy_summary.csv for writing.");
    }
    output << "temperature_index,target_temperature_k,samples,first_time_ps,last_time_ps,"
              "mean_total_kjmol,stddev_total_kjmol,cv_total_kjmol_per_k,"
              "mean_potential_kjmol,stddev_potential_kjmol,cv_potential_kjmol_per_k,mean_kinetic_kjmol,"
              "mean_observed_temperature_k\n";
    for (std::size_t state = 0; state < series.size(); ++state) {
        const auto total_direct = summarize_direct_cv(
            series[state].total_energy_kjmol,
            series[state].target_temperature_k,
            0,
            series[state].total_energy_kjmol.size());
        const auto potential_direct = summarize_direct_cv(
            series[state].potential_energy_kjmol,
            series[state].target_temperature_k,
            0,
            series[state].potential_energy_kjmol.size());
        const double inverse =
            total_direct.samples == 0U ? 0.0 : 1.0 / static_cast<double>(total_direct.samples);
        output << state << ','
               << std::setprecision(17) << series[state].target_temperature_k << ','
               << total_direct.samples << ','
               << std::setprecision(17)
               << (std::isfinite(series[state].first_time_ps) ? series[state].first_time_ps : 0.0) << ','
               << std::setprecision(17)
               << (std::isfinite(series[state].last_time_ps) ? series[state].last_time_ps : 0.0) << ','
               << std::setprecision(17) << total_direct.mean_energy_kjmol << ','
               << std::setprecision(17) << total_direct.stddev_energy_kjmol << ','
               << std::setprecision(17) << total_direct.cv_kjmol_per_k << ','
               << std::setprecision(17) << potential_direct.mean_energy_kjmol << ','
               << std::setprecision(17) << potential_direct.stddev_energy_kjmol << ','
               << std::setprecision(17) << potential_direct.cv_kjmol_per_k << ','
               << std::setprecision(17) << series[state].sum_kinetic_kjmol * inverse << ','
               << std::setprecision(17) << series[state].sum_observed_temperature_k * inverse << '\n';
    }
}

void write_direct_cv_summary(
    const std::filesystem::path& output_dir,
    const std::vector<CvStateSeries>& series,
    const std::vector<MbarStateData>& mbar_states,
    const MbarResult& mbar_result,
    CvEnergySource energy_source) {
    std::ofstream output(output_dir / "direct_cv_by_temperature.csv", std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open direct_cv_by_temperature.csv for writing.");
    }
    output << "temperature_index,target_temperature_k,energy_source,samples,mbar_samples,mean_energy_kjmol,"
              "stddev_energy_kjmol,direct_cv_kjmol_per_k,mbar_cv_kjmol_per_k,"
              "direct_minus_mbar_cv_kjmol_per_k\n";
    for (std::size_t state = 0; state < series.size(); ++state) {
        const auto& energies = cv_energy_values(series[state], energy_source);
        const auto direct = summarize_direct_cv(
            energies,
            series[state].target_temperature_k,
            0,
            energies.size());
        const double mbar_cv = curve_value_at_temperature(
            mbar_result.target_temperatures_k,
            mbar_result.heat_capacity_kjmol_per_k,
            series[state].target_temperature_k);
        output << state << ','
               << std::setprecision(17) << series[state].target_temperature_k << ','
               << cv_energy_source_name(energy_source) << ','
               << direct.samples << ','
               << (state < mbar_states.size() ? mbar_states[state].energies_kjmol.size() : 0U) << ','
               << std::setprecision(17) << direct.mean_energy_kjmol << ','
               << std::setprecision(17) << direct.stddev_energy_kjmol << ','
               << std::setprecision(17) << direct.cv_kjmol_per_k << ','
               << std::setprecision(17) << mbar_cv << ','
               << std::setprecision(17) << (direct.cv_kjmol_per_k - mbar_cv) << '\n';
    }
}

[[nodiscard]] std::vector<std::vector<double>> write_block_cv_summary(
    const std::filesystem::path& output_dir,
    const std::vector<CvStateSeries>& series,
    const AnalysisOptions& options) {
    std::vector<std::vector<double>> block_cvs(series.size());
    const std::size_t blocks = std::max<std::size_t>(1U, options.cv_blocks);
    std::ofstream output(output_dir / "block_cv_by_temperature.csv", std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open block_cv_by_temperature.csv for writing.");
    }
    output << "temperature_index,target_temperature_k,energy_source,blocks,mean_cv_kjmol_per_k,stderr_cv_kjmol_per_k,"
              "min_cv_kjmol_per_k,max_cv_kjmol_per_k,first_block_cv_kjmol_per_k,"
              "last_block_cv_kjmol_per_k,early_late_drift_kjmol_per_k\n";
    for (std::size_t state = 0; state < series.size(); ++state) {
        block_cvs[state].reserve(blocks);
        const auto& energies = cv_energy_values(series[state], options.cv_energy_source);
        const std::size_t samples = energies.size();
        for (std::size_t block = 0; block < blocks; ++block) {
            const std::size_t begin = (block * samples) / blocks;
            const std::size_t end = ((block + 1U) * samples) / blocks;
            const auto direct = summarize_direct_cv(
                energies,
                series[state].target_temperature_k,
                begin,
                end);
            if (direct.samples > 0U) {
                block_cvs[state].push_back(direct.cv_kjmol_per_k);
            }
        }
        const auto stats = summarize_scalars(block_cvs[state]);
        const double first = block_cvs[state].empty() ? 0.0 : block_cvs[state].front();
        const double last = block_cvs[state].empty() ? 0.0 : block_cvs[state].back();
        output << state << ','
               << std::setprecision(17) << series[state].target_temperature_k << ','
               << cv_energy_source_name(options.cv_energy_source) << ','
               << stats.samples << ','
               << std::setprecision(17) << stats.mean << ','
               << std::setprecision(17) << stats.standard_error << ','
               << std::setprecision(17) << stats.min << ','
               << std::setprecision(17) << stats.max << ','
               << std::setprecision(17) << first << ','
               << std::setprecision(17) << last << ','
               << std::setprecision(17) << (last - first) << '\n';
    }
    return block_cvs;
}

[[nodiscard]] std::vector<MbarResult> write_mbar_block_cv(
    const std::filesystem::path& output_dir,
    const std::vector<CvStateSeries>& series,
    const AnalysisOptions& options) {
    const std::size_t blocks = std::max<std::size_t>(1U, options.cv_blocks);
    std::vector<MbarResult> block_results;
    block_results.reserve(blocks);
    std::ofstream output(output_dir / "mbar_block_cv.dat", std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open mbar_block_cv.dat for writing.");
    }
    output << "# energy_source=" << cv_energy_source_name(options.cv_energy_source) << "\n";
    output << "# block T(K) <E>(kJ/mol) Cv(kJ/mol/K) converged residual peak_T(K) peak_Cv(kJ/mol/K)\n";
    for (std::size_t block = 0; block < blocks; ++block) {
        auto states = make_mbar_states_from_series(series, options, block);
        const bool complete = std::all_of(states.begin(), states.end(), [](const MbarStateData& state) {
            return state.temperature_k > 0.0 && !state.energies_kjmol.empty();
        });
        if (!complete) {
            continue;
        }
        MbarOptions block_options = options.mbar;
        block_options.write_trace = false;
        block_options.bootstraps = 0;
        const auto result = run_mbar(states, block_options);
        for (std::size_t i = 0; i < result.target_temperatures_k.size(); ++i) {
            output << block << ' '
                   << std::setprecision(17) << result.target_temperatures_k[i] << ' '
                   << std::setprecision(17) << result.mean_energy_kjmol[i] << ' '
                   << std::setprecision(17) << result.heat_capacity_kjmol_per_k[i] << ' '
                   << (result.converged ? "true" : "false") << ' '
                   << std::setprecision(17) << result.residual << ' '
                   << std::setprecision(17) << result.peak_temperature_k << ' '
                   << std::setprecision(17) << result.peak_heat_capacity_kjmol_per_k << '\n';
        }
        block_results.push_back(result);
    }
    return block_results;
}

void write_cv_analysis_summary(
    const std::filesystem::path& output_dir,
    const hpcmd::remd::RemdManifestPayload& manifest,
    const std::vector<CvStateSeries>& series,
    const MbarResult& mbar_result,
    const std::vector<MbarResult>& block_results,
    CvEnergySource energy_source,
    const AnalysisDiagnostics& diagnostics) {
    std::size_t total_samples = 0;
    std::size_t direct_peak_index = 0;
    double direct_peak_cv = -std::numeric_limits<double>::infinity();
    for (std::size_t state = 0; state < series.size(); ++state) {
        const auto& energies = cv_energy_values(series[state], energy_source);
        total_samples += energies.size();
        const auto direct = summarize_direct_cv(
            energies,
            series[state].target_temperature_k,
            0,
            energies.size());
        if (direct.cv_kjmol_per_k > direct_peak_cv) {
            direct_peak_cv = direct.cv_kjmol_per_k;
            direct_peak_index = state;
        }
    }
    std::vector<double> block_peak_temperatures;
    block_peak_temperatures.reserve(block_results.size());
    for (const auto& block : block_results) {
        block_peak_temperatures.push_back(block.peak_temperature_k);
    }
    const auto block_peak_stats = summarize_scalars(block_peak_temperatures);
    const bool mbar_peak_on_edge = peak_is_near_curve_edge(mbar_result);

    std::ofstream output(output_dir / "cv_analysis_summary.json", std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open cv_analysis_summary.json for writing.");
    }
    output << "{\n";
    output << "  \"format\": \"PROMETHEUS_CV_ANALYSIS_SUMMARY\",\n";
    output << "  \"cv_energy_source\": \"" << cv_energy_source_name(energy_source) << "\",\n";
    output << "  \"replicas\": " << manifest.replicas << ",\n";
    output << "  \"production_samples_selected\": " << total_samples << ",\n";
    output << "  \"mbar_converged\": " << (mbar_result.converged ? "true" : "false") << ",\n";
    output << "  \"mbar_iterations\": " << mbar_result.iterations << ",\n";
    output << "  \"mbar_residual\": " << std::setprecision(17) << mbar_result.residual << ",\n";
    output << "  \"mbar_best_residual\": " << std::setprecision(17) << mbar_result.best_residual << ",\n";
    output << "  \"mbar_min_adjacent_overlap\": " << std::setprecision(17)
           << mbar_result.min_adjacent_overlap << ",\n";
    output << "  \"mbar_peak_temperature_k\": " << std::setprecision(17)
           << mbar_result.peak_temperature_k << ",\n";
    output << "  \"mbar_peak_heat_capacity_kjmol_per_k\": " << std::setprecision(17)
           << mbar_result.peak_heat_capacity_kjmol_per_k << ",\n";
    output << "  \"mbar_peak_on_ladder_edge\": " << (mbar_peak_on_edge ? "true" : "false") << ",\n";
    output << "  \"direct_peak_temperature_k\": " << std::setprecision(17)
           << (direct_peak_index < series.size() ? series[direct_peak_index].target_temperature_k : 0.0) << ",\n";
    output << "  \"direct_peak_heat_capacity_kjmol_per_k\": " << std::setprecision(17)
           << direct_peak_cv << ",\n";
    output << "  \"block_mbar_runs\": " << block_results.size() << ",\n";
    output << "  \"block_peak_temperature_mean_k\": " << std::setprecision(17)
           << block_peak_stats.mean << ",\n";
    output << "  \"block_peak_temperature_stderr_k\": " << std::setprecision(17)
           << block_peak_stats.standard_error << ",\n";
    output << "  \"warning_count\": " << diagnostics.warnings.size() << "\n";
    output << "}\n";
}

void write_cv_analysis_report(
    const std::filesystem::path& output_dir,
    const std::vector<CvStateSeries>& series,
    const MbarResult& mbar_result,
    const std::vector<MbarResult>& block_results,
    CvEnergySource energy_source) {
    std::ofstream output(output_dir / "cv_analysis_report.md", std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open cv_analysis_report.md for writing.");
    }
    std::size_t total_samples = 0;
    for (const auto& state : series) {
        total_samples += cv_energy_values(state, energy_source).size();
    }
    const bool mbar_peak_on_edge = peak_is_near_curve_edge(mbar_result);
    output << "# PROMETHEUS Thermo Cv Analysis\n\n";
    output << "- Energy source: " << cv_energy_source_name(energy_source) << "\n";
    output << "- Production PSTAT samples: " << total_samples << "\n";
    output << "- MBAR converged: " << (mbar_result.converged ? "yes" : "no")
           << " after " << mbar_result.iterations << " iterations\n";
    output << "- MBAR residual: " << std::setprecision(8) << mbar_result.residual
           << " (best " << mbar_result.best_residual << ")\n";
    output << "- Minimum adjacent overlap: " << std::setprecision(8)
           << mbar_result.min_adjacent_overlap << "\n";
    output << "- MBAR Cv peak: " << std::setprecision(8)
           << mbar_result.peak_heat_capacity_kjmol_per_k << " kJ/mol/K at "
           << mbar_result.peak_temperature_k << " K\n";
    output << "- Block MBAR runs: " << block_results.size() << "\n\n";
    if (mbar_peak_on_edge) {
        output << "The MBAR Cv maximum is on a temperature-ladder edge, so it should not be treated "
                  "as a resolved transition peak without extending or shifting the ladder.\n\n";
    }
    output << "Cv is a thermodynamic signal only. For FUS LC/FUS LCD LLPS, structural observables "
              "such as dense/dilute density, largest-cluster fraction, chain contacts, and Rg are "
              "needed before assigning an LLPS transition temperature.\n";
}

[[nodiscard]] AnalysisResult analyze_remd_thermo_only(
    const hpcmd::core::Model& model,
    const std::filesystem::path& manifest_path,
    const std::filesystem::path& output_dir,
    const AnalysisOptions& options) {
    std::filesystem::create_directories(output_dir);
    AnalysisDiagnostics diagnostics;
    diagnostics.statistics_available = true;
    const auto manifest = hpcmd::remd::read_remd_manifest(manifest_path, model);
    if (manifest.statistics_format != "pstat") {
        throw std::runtime_error("Thermo-only REMD analyze requires native .pstat statistics.");
    }
    std::vector<CvStateSeries> series(manifest.replicas);
    std::vector<CvTimeseriesSource> cv_sources;
    SummaryMetrics summary{};

    auto statistics_begin = std::chrono::steady_clock::now();
    for (const auto& record : manifest.replica_records) {
        const std::filesystem::path statistics_path =
            record.statistics.is_absolute()
                ? record.statistics
                : manifest.base_directory / record.statistics;
        cv_sources.push_back(
            CvTimeseriesSource{
                statistics_path,
                "replica_" + std::to_string(record.replica_index),
            });
        record_pstat_inspection(model, statistics_path, "replica_statistics", diagnostics);
        hpcmd::io::for_each_pstat_thermo_sample(
            statistics_path,
            [&](const hpcmd::io::PstatThermoSample& sample) {
                ++diagnostics.thermo_samples_scanned;
                const ThermoLite row = make_thermo_lite(sample);
                if (!accept_mbar_time_window(row, options)) {
                    return;
                }
                if (row.temperature_index >= series.size()) {
                    throw std::runtime_error("PSTAT temperature index is outside the REMD manifest ladder.");
                }
                ++diagnostics.thermo_samples_selected;
                auto& state = series[row.temperature_index];
                state.target_temperature_k = row.target_temperature_k;
                state.total_energy_kjmol.push_back(row.total_kjmol);
                state.potential_energy_kjmol.push_back(row.potential_kjmol);
                state.sum_potential_kjmol += row.potential_kjmol;
                state.sum_kinetic_kjmol += row.kinetic_kjmol;
                state.sum_observed_temperature_k += row.temperature_k;
                state.first_time_ps = std::min(state.first_time_ps, row.time_ps);
                state.last_time_ps = std::max(state.last_time_ps, row.time_ps);
                accumulate_thermo_summary(summary, row);
            });
    }
    diagnostics.statistics_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - statistics_begin).count();
    normalize_thermo_summary(summary);

    for (std::size_t state = 0; state < series.size(); ++state) {
        const auto& energies = cv_energy_values(series[state], options.cv_energy_source);
        if (series[state].target_temperature_k <= 0.0 ||
            energies.empty()) {
            throw std::runtime_error(
                "Thermo-only REMD analyze found no production samples for temperature index " +
                std::to_string(state));
        }
    }

    write_temperature_energy_summary(output_dir, series);
    const auto mbar_states = make_mbar_states_from_series(series, options);
    auto mbar_begin = std::chrono::steady_clock::now();
    const auto mbar_result = run_mbar(mbar_states, options.mbar);
    write_mbar_outputs(output_dir, mbar_result);
    diagnostics.mbar_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - mbar_begin).count();
    write_direct_cv_summary(
        output_dir,
        series,
        mbar_states,
        mbar_result,
        options.cv_energy_source);
    const auto direct_block_cvs = write_block_cv_summary(output_dir, series, options);
    (void)direct_block_cvs;
    const auto block_results = write_mbar_block_cv(output_dir, series, options);
    write_cv_analysis_summary(
        output_dir,
        manifest,
        series,
        mbar_result,
        block_results,
        options.cv_energy_source,
        diagnostics);
    write_cv_analysis_report(output_dir, series, mbar_result, block_results, options.cv_energy_source);
    write_cv_timeseries_if_available(output_dir, cv_sources);

    AnalysisResult result;
    result.remd = true;
    result.frames = 0;
    result.replicas = manifest.replica_records.size();
    result.wrote_mbar = true;
    result.warnings = diagnostics.warnings.size();
    write_analysis_diagnostics(
        output_dir / "analysis_diagnostics.json",
        result,
        options,
        diagnostics,
        hpcmd::io::compute_pstat_model_fingerprint(model));
    return result;
}

struct ExchangeWindowKey {
    std::size_t lower = 0;
    std::size_t upper = 0;
    std::size_t start_iteration = 0;

    [[nodiscard]] bool operator<(const ExchangeWindowKey& other) const noexcept {
        if (lower != other.lower) {
            return lower < other.lower;
        }
        if (upper != other.upper) {
            return upper < other.upper;
        }
        return start_iteration < other.start_iteration;
    }
};

[[nodiscard]] std::size_t roundtrip_window_start(std::size_t iteration) {
    return (iteration / kExchangeWindowIterations) * kExchangeWindowIterations;
}

void write_cluster_headers(
    std::ofstream& output,
    bool include_replica,
    bool include_walker_prefix) {
    if (include_walker_prefix) {
        output << "walker_id,";
    }
    if (include_replica) {
        output << "replica,";
    }
    output << "frame,phase,iteration,step,time_ps,cluster_count,largest_cluster_chains,largest_cluster_beads,"
              "second_largest_cluster_chains,largest_cluster_fraction,second_largest_cluster_fraction,"
              "dense_chain_count,dilute_chain_count,system_rg_nm,largest_cluster_rg_nm,mean_chain_rg_nm,"
              "contacting_chain_pairs,contact_pair_fraction,interchain_bead_contacts,"
              "dense_chain_fraction,dilute_chain_fraction,dense_chain_number_density_nm3,"
              "dilute_chain_number_density_nm3,dense_bead_number_density_nm3,dilute_bead_number_density_nm3\n";
}

void write_cluster_row(
    std::ofstream& output,
    const FrameMetrics& metrics,
    const TrajectoryFrameContext& context,
    std::optional<std::size_t> replica_slot = std::nullopt,
    std::optional<std::size_t> walker_id = std::nullopt,
    std::optional<std::size_t> frame_index = std::nullopt) {
    if (walker_id.has_value()) {
        output << *walker_id << ',';
    }
    if (replica_slot.has_value()) {
        output << *replica_slot << ',';
    }
    output << (frame_index.has_value() ? *frame_index : context.frame_index) << ','
           << context.phase << ','
           << context.iteration << ','
           << context.step << ','
           << std::setprecision(17) << context.time_ps << ','
           << metrics.cluster_count << ','
           << metrics.largest_cluster_chains << ','
           << metrics.largest_cluster_beads << ','
           << metrics.second_largest_cluster_chains << ','
           << std::setprecision(17) << metrics.largest_cluster_fraction << ','
           << std::setprecision(17) << metrics.second_largest_cluster_fraction << ','
           << metrics.dense_chain_count << ','
           << metrics.dilute_chain_count << ','
           << std::setprecision(17) << metrics.system_rg_nm << ','
           << std::setprecision(17) << metrics.largest_cluster_rg_nm << ','
           << std::setprecision(17) << metrics.mean_chain_rg_nm << ','
           << metrics.contacting_chain_pairs << ','
           << std::setprecision(17) << metrics.contact_pair_fraction << ','
           << metrics.interchain_bead_contacts << ','
           << std::setprecision(17) << metrics.dense_chain_fraction << ','
           << std::setprecision(17) << metrics.dilute_chain_fraction << ','
           << std::setprecision(17) << metrics.dense_chain_number_density_nm3 << ','
           << std::setprecision(17) << metrics.dilute_chain_number_density_nm3 << ','
           << std::setprecision(17) << metrics.dense_bead_number_density_nm3 << ','
           << std::setprecision(17) << metrics.dilute_bead_number_density_nm3 << '\n';
}

[[nodiscard]] bool is_alchemical_suite(const AnalysisOptions& options) {
    const std::string lowered = lowercase(options.suite);
    return lowered == "alchemical-fe" || lowered == "alchemical_fe" || lowered == "alchemy-fe";
}

[[nodiscard]] std::filesystem::path resolve_manifest_relative_path(
    const hpcmd::remd::RemdManifestPayload& manifest,
    const std::filesystem::path& path) {
    return path.is_absolute() ? path : (manifest.base_directory / path);
}

void add_matrix_state_if_needed(
    const MatrixStateKey& key,
    double temperature_k,
    double lambda,
    double beta_mol_per_kj,
    std::map<MatrixStateKey, std::size_t>& state_index,
    MbarMatrixInput& input) {
    if (state_index.find(key) != state_index.end()) {
        return;
    }
    const std::size_t index = input.states.size();
    state_index.emplace(key, index);
    input.states.push_back(MbarMatrixState{
        key.temperature_index,
        key.lambda_index,
        key.hamiltonian_state_id,
        temperature_k,
        lambda,
        beta_mol_per_kj,
    });
}

[[nodiscard]] double decouple_delta_g_from_matrix_mbar(const AlchemicalFeDataset& dataset) {
    if (!dataset.has_matrix_mbar || dataset.matrix_input.states.size() < 2U) {
        return dataset.decouple_delta_g_kjmol;
    }
    std::size_t reference_temperature_index = dataset.matrix_input.states.front().temperature_index;
    for (const auto& state : dataset.matrix_input.states) {
        reference_temperature_index = std::min(reference_temperature_index, state.temperature_index);
    }

    std::optional<std::size_t> coupled_state;
    std::optional<std::size_t> decoupled_state;
    double max_lambda = -std::numeric_limits<double>::infinity();
    double min_lambda = std::numeric_limits<double>::infinity();
    for (std::size_t state_index = 0; state_index < dataset.matrix_input.states.size(); ++state_index) {
        const auto& state = dataset.matrix_input.states[state_index];
        if (state.temperature_index != reference_temperature_index) {
            continue;
        }
        if (state.lambda > max_lambda) {
            max_lambda = state.lambda;
            coupled_state = state_index;
        }
        if (state.lambda < min_lambda) {
            min_lambda = state.lambda;
            decoupled_state = state_index;
        }
    }
    if (!coupled_state.has_value() || !decoupled_state.has_value()) {
        return dataset.decouple_delta_g_kjmol;
    }
    if (*coupled_state == *decoupled_state) {
        coupled_state = 0U;
        decoupled_state = dataset.matrix_input.states.size() - 1U;
    }
    double beta = dataset.matrix_input.states[*coupled_state].beta_mol_per_kj;
    if (beta <= 0.0 && dataset.matrix_input.states[*coupled_state].temperature_k > 0.0) {
        beta = 1.0 / (hpcmd::remd::kGasConstantKjMolK * dataset.matrix_input.states[*coupled_state].temperature_k);
    }
    if (beta <= 0.0) {
        return dataset.decouple_delta_g_kjmol;
    }
    return (dataset.matrix_mbar.reduced_free_energies[*decoupled_state] -
            dataset.matrix_mbar.reduced_free_energies[*coupled_state]) / beta;
}

[[nodiscard]] std::optional<std::size_t> matrix_state_for_lambda_index(
    const AlchemicalFeDataset& dataset,
    std::size_t lambda_index) {
    if (!dataset.has_matrix_mbar || dataset.matrix_input.states.empty()) {
        return std::nullopt;
    }
    std::size_t reference_temperature_index = dataset.matrix_input.states.front().temperature_index;
    for (const auto& state : dataset.matrix_input.states) {
        reference_temperature_index = std::min(reference_temperature_index, state.temperature_index);
    }
    for (std::size_t index = 0; index < dataset.matrix_input.states.size(); ++index) {
        const auto& state = dataset.matrix_input.states[index];
        if (state.temperature_index == reference_temperature_index &&
            state.lambda_index == lambda_index) {
            return index;
        }
    }
    return std::nullopt;
}

void accumulate_alchemical_sample(
    AlchemicalWindowStats& stats,
    const hpcmd::io::PstatAlchemicalSample& sample) {
    stats.lambda_index = sample.lambda_index;
    ++stats.samples;
    stats.lambda_elec_sum += sample.lambda_elec;
    stats.lambda_nb_sum += sample.lambda_nb;
    const double dhdl = sample.dhdl_elec_kjmol + sample.dhdl_nb_kjmol;
    stats.dhdl_sum += dhdl;
    stats.dhdl_sq_sum += dhdl * dhdl;
    stats.dhdl_elec_sum += sample.dhdl_elec_kjmol;
    stats.dhdl_nb_sum += sample.dhdl_nb_kjmol;
    stats.potential_sum += sample.potential_energy_kjmol;
    stats.restraint_sum += sample.restraint_potential_kjmol;
    stats.dhdl_samples.push_back(
        AlchemicalWindowStats::DhdlSample{sample.dhdl_elec_kjmol, sample.dhdl_nb_kjmol});
    stats.restraint_samples.push_back(sample.restraint_potential_kjmol);
}

void sort_alchemical_windows(std::vector<AlchemicalWindowStats>& windows) {
    std::sort(
        windows.begin(),
        windows.end(),
        [](const AlchemicalWindowStats& lhs, const AlchemicalWindowStats& rhs) {
            return lhs.lambda_index > rhs.lambda_index;
        });
}

[[nodiscard]] double ti_interval_coupling_delta_g(
    const AlchemicalWindowStats& a,
    const AlchemicalWindowStats& b) noexcept {
    const double dlambda_elec = b.lambda_elec_mean() - a.lambda_elec_mean();
    const double dlambda_nb = b.lambda_nb_mean() - a.lambda_nb_mean();
    return
        0.5 * (a.dhdl_elec_mean() + b.dhdl_elec_mean()) * dlambda_elec +
        0.5 * (a.dhdl_nb_mean() + b.dhdl_nb_mean()) * dlambda_nb;
}

[[nodiscard]] double ti_coupling_delta_g(
    const std::vector<AlchemicalWindowStats>& windows) {
    double coupling = 0.0;
    for (std::size_t i = 1; i < windows.size(); ++i) {
        const auto& a = windows[i - 1U];
        const auto& b = windows[i];
        coupling += ti_interval_coupling_delta_g(a, b);
    }
    return coupling;
}

[[nodiscard]] double ti_decouple_delta_g(
    std::vector<AlchemicalWindowStats> windows) {
    sort_alchemical_windows(windows);
    return -ti_coupling_delta_g(windows);
}

[[nodiscard]] double sample_stderr(const std::vector<double>& values) {
    if (values.size() <= 1U) {
        return 0.0;
    }
    const double mean =
        std::accumulate(values.begin(), values.end(), 0.0) / static_cast<double>(values.size());
    double variance = 0.0;
    for (const double value : values) {
        const double delta = value - mean;
        variance += delta * delta;
    }
    variance /= static_cast<double>(values.size() - 1U);
    return std::sqrt(variance / static_cast<double>(values.size()));
}

[[nodiscard]] UncertaintyEstimate uncertainty_from_values(
    const std::vector<double>& values,
    std::string ok_status,
    std::string insufficient_status) {
    UncertaintyEstimate estimate;
    estimate.samples = values.size();
    if (values.size() >= 2U) {
        estimate.stderr_kjmol = sample_stderr(values);
        estimate.status = std::move(ok_status);
    } else {
        estimate.status = std::move(insufficient_status);
    }
    return estimate;
}

[[nodiscard]] AlchemicalFeDataset collect_alchemical_fe_dataset(
    const hpcmd::core::Model& model,
    const std::filesystem::path& manifest_path,
    const AnalysisOptions& options,
    std::string label) {
    const auto manifest = hpcmd::remd::read_remd_manifest(manifest_path, model);
    std::map<std::size_t, AlchemicalWindowStats> by_lambda;
    std::map<std::size_t, std::map<std::size_t, AlchemicalWindowStats>> by_replica_lambda;
    AlchemicalFeDataset dataset;
    dataset.label = std::move(label);
    dataset.manifest_path = manifest_path;
    dataset.replicas = manifest.replicas;
    std::vector<hpcmd::io::PstatReducedPotentialMatrixBlock> matrix_blocks;

    for (const auto& record : manifest.replica_records) {
        const std::filesystem::path stat_path =
            resolve_manifest_relative_path(manifest, record.statistics);
        if (!std::filesystem::exists(stat_path)) {
            continue;
        }
        hpcmd::io::for_each_pstat_alchemical_sample(
            stat_path,
            [&](const hpcmd::io::PstatAlchemicalSample& sample) {
                if (sample.phase != hpcmd::md::ThermoPhase::kProduction) {
                    return;
                }
                if (sample.time_ps + kTimeEpsilon < options.begin_time_ps) {
                    return;
                }
                if (options.end_time_ps >= 0.0 && sample.time_ps - kTimeEpsilon > options.end_time_ps) {
                    return;
                }
                AlchemicalWindowStats& stats = by_lambda[sample.lambda_index];
                ++dataset.total_samples;
                accumulate_alchemical_sample(stats, sample);
                accumulate_alchemical_sample(
                    by_replica_lambda[sample.replica_slot][sample.lambda_index],
                    sample);
            });
        hpcmd::io::for_each_pstat_reduced_potential_matrix_block(
            stat_path,
            [&](const hpcmd::io::PstatReducedPotentialMatrixBlock& block) {
                if (block.time_ps + kTimeEpsilon < options.begin_time_ps) {
                    return;
                }
                if (options.end_time_ps >= 0.0 && block.time_ps - kTimeEpsilon > options.end_time_ps) {
                    return;
                }
                matrix_blocks.push_back(block);
            });
    }

    dataset.windows.reserve(by_lambda.size());
    for (const auto& [unused, stats] : by_lambda) {
        (void)unused;
        dataset.windows.push_back(stats);
        dataset.mean_restraint_kjmol += stats.restraint_sum;
    }
    sort_alchemical_windows(dataset.windows);
    if (dataset.total_samples > 0U) {
        dataset.mean_restraint_kjmol /= static_cast<double>(dataset.total_samples);
    }

    const double coupling = ti_coupling_delta_g(dataset.windows);
    dataset.coupling_delta_g_kjmol = coupling;
    dataset.decouple_delta_g_kjmol = -coupling;
    for (const auto& [replica, lambda_map] : by_replica_lambda) {
        (void)replica;
        std::vector<AlchemicalWindowStats> replica_windows;
        replica_windows.reserve(lambda_map.size());
        for (const auto& [lambda_index, stats] : lambda_map) {
            (void)lambda_index;
            replica_windows.push_back(stats);
        }
        if (replica_windows.size() >= 2U) {
            dataset.independent_decouple_delta_g_kjmol.push_back(
                ti_decouple_delta_g(std::move(replica_windows)));
        }
    }

    dataset.matrix_blocks = matrix_blocks.size();
    if (!matrix_blocks.empty()) {
        std::map<MatrixStateKey, std::size_t> state_index;
        for (const auto& block : matrix_blocks) {
            for (std::size_t target = 0; target < block.reduced_potential.size(); ++target) {
                add_matrix_state_if_needed(
                    MatrixStateKey{
                        block.target_temperature_index[target],
                        block.target_lambda_index[target],
                        block.target_hamiltonian_state_id[target],
                    },
                    block.target_temperature_k[target],
                    block.target_lambda[target],
                    block.beta_mol_per_kj[target],
                    state_index,
                    dataset.matrix_input);
            }
        }

        for (const auto& block : matrix_blocks) {
            const MatrixStateKey sampled_key{
                block.temperature_index,
                block.lambda_index,
                block.hamiltonian_state_id,
            };
            const auto sampled = state_index.find(sampled_key);
            if (sampled == state_index.end()) {
                continue;
            }
            MbarMatrixSample sample;
            sample.sampled_state = sampled->second;
            sample.reduced_potential_by_state.assign(
                dataset.matrix_input.states.size(),
                std::numeric_limits<double>::quiet_NaN());
            for (std::size_t target = 0; target < block.reduced_potential.size(); ++target) {
                const MatrixStateKey key{
                    block.target_temperature_index[target],
                    block.target_lambda_index[target],
                    block.target_hamiltonian_state_id[target],
                };
                const auto mapped = state_index.find(key);
                if (mapped != state_index.end()) {
                    sample.reduced_potential_by_state[mapped->second] = block.reduced_potential[target];
                }
            }
            const bool complete = std::all_of(
                sample.reduced_potential_by_state.begin(),
                sample.reduced_potential_by_state.end(),
                [](double value) { return std::isfinite(value); });
            if (complete) {
                dataset.matrix_input.samples.push_back(std::move(sample));
            }
        }
        if (dataset.matrix_input.states.size() >= 2U && !dataset.matrix_input.samples.empty()) {
            dataset.matrix_mbar = run_mbar_matrix(dataset.matrix_input, options.mbar);
            dataset.has_matrix_mbar =
                dataset.matrix_mbar.finite &&
                dataset.matrix_mbar.converged;
            if (dataset.has_matrix_mbar) {
                dataset.decouple_delta_g_kjmol = decouple_delta_g_from_matrix_mbar(dataset);
                dataset.coupling_delta_g_kjmol = -dataset.decouple_delta_g_kjmol;
            }
        }
    }
    return dataset;
}

void write_alchemical_lambda_csv(
    const std::filesystem::path& path,
    const std::vector<AlchemicalFeDataset>& datasets) {
    std::ofstream output(path, std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open lambda_free_energy.csv for writing.");
    }
    output << "dataset,lambda_index,lambda_elec,lambda_nb,samples,mean_dhdl_elec_kjmol,"
              "mean_dhdl_nb_kjmol,mean_dhdl_kjmol,"
              "stderr_dhdl_kjmol,mean_potential_kjmol,mean_restraint_kjmol\n";
    for (const auto& dataset : datasets) {
        for (const auto& window : dataset.windows) {
            output << dataset.label << ','
                   << window.lambda_index << ','
                   << std::setprecision(17) << window.lambda_elec_mean() << ','
                   << std::setprecision(17) << window.lambda_nb_mean() << ','
                   << window.samples << ','
                   << std::setprecision(17) << window.dhdl_elec_mean() << ','
                   << std::setprecision(17) << window.dhdl_nb_mean() << ','
                   << std::setprecision(17) << window.dhdl_mean() << ','
                   << std::setprecision(17) << window.dhdl_stderr() << ','
                   << std::setprecision(17) << window.potential_mean() << ','
                   << std::setprecision(17) << window.restraint_mean() << '\n';
        }
    }
}

void write_ti_diagnostics(
    const std::filesystem::path& path,
    const std::vector<AlchemicalFeDataset>& datasets) {
    std::ofstream output(path, std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open ti_diagnostics.csv for writing.");
    }
    output << "dataset,lower_lambda_index,upper_lambda_index,lower_lambda_elec,upper_lambda_elec,"
              "lower_lambda_nb,upper_lambda_nb,delta_lambda_elec,delta_lambda_nb,"
              "interval_elec_coupling_delta_g_kjmol,interval_nb_coupling_delta_g_kjmol,"
              "interval_coupling_delta_g_kjmol\n";
    for (const auto& dataset : datasets) {
        for (std::size_t i = 1; i < dataset.windows.size(); ++i) {
            const auto& a = dataset.windows[i - 1U];
            const auto& b = dataset.windows[i];
            const double dlambda_elec = b.lambda_elec_mean() - a.lambda_elec_mean();
            const double dlambda_nb = b.lambda_nb_mean() - a.lambda_nb_mean();
            const double elec_interval =
                0.5 * (a.dhdl_elec_mean() + b.dhdl_elec_mean()) * dlambda_elec;
            const double nb_interval =
                0.5 * (a.dhdl_nb_mean() + b.dhdl_nb_mean()) * dlambda_nb;
            output << dataset.label << ','
                   << a.lambda_index << ','
                   << b.lambda_index << ','
                   << std::setprecision(17) << a.lambda_elec_mean() << ','
                   << std::setprecision(17) << b.lambda_elec_mean() << ','
                   << std::setprecision(17) << a.lambda_nb_mean() << ','
                   << std::setprecision(17) << b.lambda_nb_mean() << ','
                   << std::setprecision(17) << dlambda_elec << ','
                   << std::setprecision(17) << dlambda_nb << ','
                   << std::setprecision(17) << elec_interval << ','
                   << std::setprecision(17) << nb_interval << ','
                   << std::setprecision(17) << elec_interval + nb_interval << '\n';
        }
    }
}

[[nodiscard]] double inverse_one_plus_exp(double value) noexcept {
    if (value > 50.0) {
        return std::exp(-value);
    }
    if (value < -50.0) {
        return 1.0;
    }
    return 1.0 / (1.0 + std::exp(value));
}

struct BarAdjacentResult {
    bool ok = false;
    std::string status{"requires_reduced_potential_matrix"};
    double delta_f = 0.0;
    double delta_g_kjmol = 0.0;
    std::size_t lower_samples = 0;
    std::size_t upper_samples = 0;
    std::size_t iterations = 0;
    double residual = 0.0;
};

[[nodiscard]] double bar_equation_value(
    const std::vector<double>& forward_work,
    const std::vector<double>& reverse_work,
    double delta_f,
    double count_log_ratio) noexcept {
    double forward_sum = 0.0;
    for (const double value : forward_work) {
        forward_sum += inverse_one_plus_exp(value - delta_f - count_log_ratio);
    }
    double reverse_sum = 0.0;
    for (const double value : reverse_work) {
        reverse_sum += inverse_one_plus_exp(value + delta_f + count_log_ratio);
    }
    return forward_sum - reverse_sum;
}

[[nodiscard]] BarAdjacentResult solve_adjacent_bar(
    const AlchemicalFeDataset& dataset,
    std::size_t lower_state,
    std::size_t upper_state) {
    BarAdjacentResult result;
    if (!dataset.has_matrix_mbar ||
        lower_state >= dataset.matrix_input.states.size() ||
        upper_state >= dataset.matrix_input.states.size()) {
        result.status = "requires_reduced_potential_matrix";
        return result;
    }

    std::vector<double> forward_work;
    std::vector<double> reverse_work;
    for (const auto& sample : dataset.matrix_input.samples) {
        if (lower_state >= sample.reduced_potential_by_state.size() ||
            upper_state >= sample.reduced_potential_by_state.size()) {
            continue;
        }
        const double lower_u = sample.reduced_potential_by_state[lower_state];
        const double upper_u = sample.reduced_potential_by_state[upper_state];
        if (!std::isfinite(lower_u) || !std::isfinite(upper_u)) {
            continue;
        }
        if (sample.sampled_state == lower_state) {
            forward_work.push_back(upper_u - lower_u);
        } else if (sample.sampled_state == upper_state) {
            reverse_work.push_back(lower_u - upper_u);
        }
    }

    result.lower_samples = forward_work.size();
    result.upper_samples = reverse_work.size();
    if (forward_work.empty() || reverse_work.empty()) {
        result.status = "insufficient_adjacent_samples";
        return result;
    }

    const double count_log_ratio =
        std::log(static_cast<double>(reverse_work.size()) / static_cast<double>(forward_work.size()));
    double lower = -1000.0;
    double upper = 1000.0;
    double f_lower = bar_equation_value(forward_work, reverse_work, lower, count_log_ratio);
    double f_upper = bar_equation_value(forward_work, reverse_work, upper, count_log_ratio);
    for (std::size_t expand = 0; expand < 8U && f_lower * f_upper > 0.0; ++expand) {
        lower *= 2.0;
        upper *= 2.0;
        f_lower = bar_equation_value(forward_work, reverse_work, lower, count_log_ratio);
        f_upper = bar_equation_value(forward_work, reverse_work, upper, count_log_ratio);
    }
    if (f_lower * f_upper > 0.0) {
        result.status = "bar_bracket_failed";
        result.residual = std::min(std::abs(f_lower), std::abs(f_upper));
        return result;
    }

    constexpr std::size_t kMaxIterations = 200;
    constexpr double kTolerance = 1.0e-10;
    double midpoint = 0.0;
    double f_mid = 0.0;
    for (std::size_t iteration = 0; iteration < kMaxIterations; ++iteration) {
        midpoint = 0.5 * (lower + upper);
        f_mid = bar_equation_value(forward_work, reverse_work, midpoint, count_log_ratio);
        result.iterations = iteration + 1U;
        if (std::abs(f_mid) < kTolerance || std::abs(upper - lower) < kTolerance) {
            break;
        }
        if (f_lower * f_mid <= 0.0) {
            upper = midpoint;
            f_upper = f_mid;
        } else {
            lower = midpoint;
            f_lower = f_mid;
        }
    }

    double beta = dataset.matrix_input.states[upper_state].beta_mol_per_kj;
    if (beta <= 0.0 && dataset.matrix_input.states[upper_state].temperature_k > 0.0) {
        beta = 1.0 / (hpcmd::remd::kGasConstantKjMolK *
                      dataset.matrix_input.states[upper_state].temperature_k);
    }
    result.ok = beta > 0.0;
    result.status = result.ok ? "bar_matrix_adjacent" : "bar_missing_beta";
    result.delta_f = midpoint;
    result.delta_g_kjmol = beta > 0.0 ? midpoint / beta : 0.0;
    result.residual = std::abs(f_mid);
    return result;
}

void write_bar_diagnostics(
    const std::filesystem::path& path,
    const std::vector<AlchemicalFeDataset>& datasets) {
    std::ofstream output(path, std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open bar_diagnostics.csv for writing.");
    }
    output << "dataset,lower_lambda_index,upper_lambda_index,lower_samples,upper_samples,"
              "ti_interval_kjmol,mbar_interval_delta_g_kjmol,bar_delta_g_kjmol,"
              "bar_delta_f,overlap,bar_iterations,bar_residual,bar_status\n";
    for (const auto& dataset : datasets) {
        for (std::size_t i = 1; i < dataset.windows.size(); ++i) {
            const auto& a = dataset.windows[i - 1U];
            const auto& b = dataset.windows[i];
            double mbar_interval = 0.0;
            double overlap = 0.0;
            std::string status = "requires_reduced_potential_matrix";
            BarAdjacentResult bar;
            const auto lower_state_index = matrix_state_for_lambda_index(dataset, a.lambda_index);
            const auto upper_state_index = matrix_state_for_lambda_index(dataset, b.lambda_index);
            if (lower_state_index.has_value() && upper_state_index.has_value()) {
                const auto& upper_state = dataset.matrix_input.states[*upper_state_index];
                double beta = upper_state.beta_mol_per_kj;
                if (beta <= 0.0 && upper_state.temperature_k > 0.0) {
                    beta = 1.0 / (hpcmd::remd::kGasConstantKjMolK * upper_state.temperature_k);
                }
                if (beta > 0.0) {
                    mbar_interval =
                        (dataset.matrix_mbar.reduced_free_energies[*upper_state_index] -
                         dataset.matrix_mbar.reduced_free_energies[*lower_state_index]) / beta;
                }
                if (*lower_state_index < dataset.matrix_mbar.overlap_matrix.size() &&
                    *upper_state_index < dataset.matrix_mbar.overlap_matrix[*lower_state_index].size()) {
                    overlap = dataset.matrix_mbar.overlap_matrix[*lower_state_index][*upper_state_index];
                }
                bar = solve_adjacent_bar(dataset, *lower_state_index, *upper_state_index);
                status = bar.status;
            }
            output << dataset.label << ','
                   << a.lambda_index << ','
                   << b.lambda_index << ','
                   << (bar.lower_samples == 0U ? a.samples : bar.lower_samples) << ','
                   << (bar.upper_samples == 0U ? b.samples : bar.upper_samples) << ','
                   << std::setprecision(17) << ti_interval_coupling_delta_g(a, b) << ','
                   << std::setprecision(17) << mbar_interval << ','
                   << std::setprecision(17) << bar.delta_g_kjmol << ','
                   << std::setprecision(17) << bar.delta_f << ','
                   << std::setprecision(17) << overlap << ','
                   << bar.iterations << ','
                   << std::setprecision(17) << bar.residual << ','
                   << status << '\n';
        }
    }
}

void write_mbar_free_energy_csv(
    const std::filesystem::path& path,
    const std::vector<AlchemicalFeDataset>& datasets) {
    std::ofstream output(path, std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open mbar_free_energy.csv for writing.");
    }
    output << "dataset,state_index,temperature_index,lambda_index,hamiltonian_state_id,"
              "temperature_k,lambda,samples,reduced_free_energy,delta_f_from_state0,"
              "delta_g_from_state0_kjmol,ess\n";
    for (const auto& dataset : datasets) {
        if (!dataset.has_matrix_mbar) {
            continue;
        }
        for (std::size_t state = 0; state < dataset.matrix_input.states.size(); ++state) {
            const auto& meta = dataset.matrix_input.states[state];
            const std::size_t samples =
                state < dataset.matrix_mbar.sample_counts.size()
                    ? dataset.matrix_mbar.sample_counts[state]
                    : 0U;
            const double ess =
                state < dataset.matrix_mbar.ess.size() ? dataset.matrix_mbar.ess[state] : 0.0;
            output << dataset.label << ','
                   << state << ','
                   << meta.temperature_index << ','
                   << meta.lambda_index << ','
                   << meta.hamiltonian_state_id << ','
                   << std::setprecision(17) << meta.temperature_k << ','
                   << std::setprecision(17) << meta.lambda << ','
                   << samples << ','
                   << std::setprecision(17) << dataset.matrix_mbar.reduced_free_energies[state] << ','
                   << std::setprecision(17) << dataset.matrix_mbar.delta_f_from_state0[state] << ','
                   << std::setprecision(17) << dataset.matrix_mbar.delta_g_from_state0_kjmol[state] << ','
                   << std::setprecision(17) << ess << '\n';
        }
    }
}

void write_overlap_matrix(
    const std::filesystem::path& path,
    const AlchemicalFeDataset& dataset) {
    std::ofstream output(path, std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open overlap_matrix.csv for writing.");
    }
    if (dataset.has_matrix_mbar) {
        output << "state_index";
        for (std::size_t state = 0; state < dataset.matrix_input.states.size(); ++state) {
            output << ",state_" << state;
        }
        output << '\n';
        for (std::size_t i = 0; i < dataset.matrix_mbar.overlap_matrix.size(); ++i) {
            output << i;
            for (double value : dataset.matrix_mbar.overlap_matrix[i]) {
                output << ',' << std::setprecision(17) << value;
            }
            output << '\n';
        }
        return;
    }

    output << "lambda_index";
    for (const auto& window : dataset.windows) {
        output << ",lambda_" << window.lambda_index;
    }
    output << '\n';
    for (std::size_t i = 0; i < dataset.windows.size(); ++i) {
        output << dataset.windows[i].lambda_index;
        for (std::size_t j = 0; j < dataset.windows.size(); ++j) {
            double overlap = i == j ? 1.0 : 0.0;
            if ((i + 1U == j || j + 1U == i) &&
                dataset.windows[i].samples > 0U &&
                dataset.windows[j].samples > 0U) {
                const double balance =
                    static_cast<double>(std::min(dataset.windows[i].samples, dataset.windows[j].samples)) /
                    static_cast<double>(std::max(dataset.windows[i].samples, dataset.windows[j].samples));
                overlap = 0.5 * balance;
            }
            output << ',' << std::setprecision(17) << overlap;
        }
        output << '\n';
    }
}

[[nodiscard]] bool matrix_input_has_all_state_samples(const MbarMatrixInput& input) {
    if (input.states.empty() || input.samples.empty()) {
        return false;
    }
    std::vector<std::size_t> counts(input.states.size(), 0U);
    for (const auto& sample : input.samples) {
        if (sample.sampled_state >= counts.size()) {
            return false;
        }
        ++counts[sample.sampled_state];
    }
    return std::all_of(counts.begin(), counts.end(), [](std::size_t count) {
        return count > 0U;
    });
}

[[nodiscard]] std::optional<double> matrix_decouple_delta_g_estimate(
    const MbarMatrixInput& input,
    const MbarOptions& options) {
    if (input.states.size() < 2U || !matrix_input_has_all_state_samples(input)) {
        return std::nullopt;
    }
    MbarOptions local_options = options;
    local_options.bootstraps = 0;
    local_options.write_trace = false;
    AlchemicalFeDataset temp;
    temp.matrix_input = input;
    temp.matrix_mbar = run_mbar_matrix(temp.matrix_input, local_options);
    temp.has_matrix_mbar =
        temp.matrix_mbar.finite &&
        temp.matrix_mbar.converged &&
        temp.matrix_mbar.reduced_free_energies.size() == input.states.size();
    if (!temp.has_matrix_mbar) {
        return std::nullopt;
    }
    return decouple_delta_g_from_matrix_mbar(temp);
}

void add_dhdl_value_to_window(
    AlchemicalWindowStats& target,
    const AlchemicalWindowStats& source,
    AlchemicalWindowStats::DhdlSample dhdl) {
    target.lambda_index = source.lambda_index;
    ++target.samples;
    target.lambda_elec_sum += source.lambda_elec_mean();
    target.lambda_nb_sum += source.lambda_nb_mean();
    const double total_dhdl = dhdl.elec_kjmol + dhdl.nb_kjmol;
    target.dhdl_sum += total_dhdl;
    target.dhdl_sq_sum += total_dhdl * total_dhdl;
    target.dhdl_elec_sum += dhdl.elec_kjmol;
    target.dhdl_nb_sum += dhdl.nb_kjmol;
    target.dhdl_samples.push_back(dhdl);
}

[[nodiscard]] std::vector<double> ti_block_estimates(
    const AlchemicalFeDataset& dataset,
    std::size_t requested_blocks) {
    if (dataset.windows.size() < 2U) {
        return {};
    }
    std::size_t min_window_samples = std::numeric_limits<std::size_t>::max();
    for (const auto& window : dataset.windows) {
        min_window_samples = std::min(min_window_samples, window.dhdl_samples.size());
    }
    if (min_window_samples < 2U) {
        return {};
    }
    const std::size_t block_count =
        std::min<std::size_t>(std::max<std::size_t>(2U, requested_blocks), min_window_samples);
    std::vector<double> estimates;
    estimates.reserve(block_count);
    for (std::size_t block = 0; block < block_count; ++block) {
        std::vector<AlchemicalWindowStats> block_windows;
        block_windows.reserve(dataset.windows.size());
        for (const auto& window : dataset.windows) {
            const std::size_t begin = block * window.dhdl_samples.size() / block_count;
            const std::size_t end = (block + 1U) * window.dhdl_samples.size() / block_count;
            AlchemicalWindowStats block_window;
            for (std::size_t index = begin; index < end; ++index) {
                add_dhdl_value_to_window(block_window, window, window.dhdl_samples[index]);
            }
            if (block_window.samples == 0U) {
                block_windows.clear();
                break;
            }
            block_windows.push_back(std::move(block_window));
        }
        if (block_windows.size() == dataset.windows.size()) {
            estimates.push_back(ti_decouple_delta_g(std::move(block_windows)));
        }
    }
    return estimates;
}

[[nodiscard]] std::vector<double> matrix_block_estimates(
    const AlchemicalFeDataset& dataset,
    const MbarOptions& options,
    std::size_t requested_blocks) {
    if (!dataset.has_matrix_mbar || dataset.matrix_input.states.size() < 2U) {
        return {};
    }
    std::vector<std::vector<MbarMatrixSample>> by_state(dataset.matrix_input.states.size());
    for (const auto& sample : dataset.matrix_input.samples) {
        if (sample.sampled_state < by_state.size()) {
            by_state[sample.sampled_state].push_back(sample);
        }
    }
    std::size_t min_state_samples = std::numeric_limits<std::size_t>::max();
    for (const auto& samples : by_state) {
        if (samples.empty()) {
            return {};
        }
        min_state_samples = std::min(min_state_samples, samples.size());
    }
    if (min_state_samples < 2U) {
        return {};
    }
    const std::size_t block_count =
        std::min<std::size_t>(std::max<std::size_t>(2U, requested_blocks), min_state_samples);
    std::vector<double> estimates;
    estimates.reserve(block_count);
    for (std::size_t block = 0; block < block_count; ++block) {
        MbarMatrixInput input;
        input.states = dataset.matrix_input.states;
        for (const auto& samples : by_state) {
            const std::size_t begin = block * samples.size() / block_count;
            const std::size_t end = (block + 1U) * samples.size() / block_count;
            for (std::size_t index = begin; index < end; ++index) {
                input.samples.push_back(samples[index]);
            }
        }
        try {
            const auto estimate = matrix_decouple_delta_g_estimate(input, options);
            if (estimate.has_value()) {
                estimates.push_back(*estimate);
            }
        } catch (const std::exception&) {
        }
    }
    return estimates;
}

[[nodiscard]] std::vector<double> ti_bootstrap_estimates(
    const AlchemicalFeDataset& dataset,
    std::size_t bootstrap_count,
    std::mt19937_64& rng) {
    if (bootstrap_count == 0U || dataset.windows.size() < 2U) {
        return {};
    }
    for (const auto& window : dataset.windows) {
        if (window.dhdl_samples.empty()) {
            return {};
        }
    }
    std::vector<double> estimates;
    estimates.reserve(bootstrap_count);
    for (std::size_t replicate = 0; replicate < bootstrap_count; ++replicate) {
        std::vector<AlchemicalWindowStats> sample_windows;
        sample_windows.reserve(dataset.windows.size());
        for (const auto& window : dataset.windows) {
            std::uniform_int_distribution<std::size_t> pick(0U, window.dhdl_samples.size() - 1U);
            AlchemicalWindowStats sampled_window;
            for (std::size_t index = 0; index < window.dhdl_samples.size(); ++index) {
                add_dhdl_value_to_window(sampled_window, window, window.dhdl_samples[pick(rng)]);
            }
            sample_windows.push_back(std::move(sampled_window));
        }
        estimates.push_back(ti_decouple_delta_g(std::move(sample_windows)));
    }
    return estimates;
}

[[nodiscard]] std::vector<double> matrix_bootstrap_estimates(
    const AlchemicalFeDataset& dataset,
    const MbarOptions& options,
    std::size_t bootstrap_count,
    std::mt19937_64& rng) {
    if (bootstrap_count == 0U || !dataset.has_matrix_mbar || dataset.matrix_input.states.size() < 2U) {
        return {};
    }
    std::vector<std::vector<MbarMatrixSample>> by_state(dataset.matrix_input.states.size());
    for (const auto& sample : dataset.matrix_input.samples) {
        if (sample.sampled_state < by_state.size()) {
            by_state[sample.sampled_state].push_back(sample);
        }
    }
    for (const auto& samples : by_state) {
        if (samples.empty()) {
            return {};
        }
    }

    std::vector<double> estimates;
    estimates.reserve(bootstrap_count);
    for (std::size_t replicate = 0; replicate < bootstrap_count; ++replicate) {
        MbarMatrixInput input;
        input.states = dataset.matrix_input.states;
        for (const auto& samples : by_state) {
            std::uniform_int_distribution<std::size_t> pick(0U, samples.size() - 1U);
            for (std::size_t index = 0; index < samples.size(); ++index) {
                input.samples.push_back(samples[pick(rng)]);
            }
        }
        try {
            const auto estimate = matrix_decouple_delta_g_estimate(input, options);
            if (estimate.has_value()) {
                estimates.push_back(*estimate);
            }
        } catch (const std::exception&) {
        }
    }
    return estimates;
}

[[nodiscard]] DatasetUncertainty estimate_dataset_uncertainty(
    const AlchemicalFeDataset& dataset,
    const AnalysisOptions& options,
    std::uint64_t seed_offset) {
    DatasetUncertainty uncertainty;
    const std::size_t requested_blocks = std::max<std::size_t>(2U, options.cv_blocks);
    std::vector<double> block_values = matrix_block_estimates(dataset, options.mbar, requested_blocks);
    if (block_values.size() < 2U) {
        block_values = ti_block_estimates(dataset, requested_blocks);
    }
    uncertainty.block = uncertainty_from_values(
        block_values,
        "fixed_block",
        "insufficient_block_coverage");

    if (options.mbar.bootstraps > 0U) {
        std::mt19937_64 rng(kAlchemicalBootstrapSeed + seed_offset);
        std::vector<double> bootstrap_values =
            matrix_bootstrap_estimates(dataset, options.mbar, options.mbar.bootstraps, rng);
        if (bootstrap_values.size() < 2U) {
            bootstrap_values =
                ti_bootstrap_estimates(dataset, options.mbar.bootstraps, rng);
        }
        uncertainty.bootstrap = uncertainty_from_values(
            bootstrap_values,
            "deterministic_bootstrap",
            "insufficient_bootstrap_coverage");
    } else {
        uncertainty.bootstrap.status = "disabled";
    }

    uncertainty.independent = uncertainty_from_values(
        dataset.independent_decouple_delta_g_kjmol,
        "independent_replica_ti",
        "insufficient_independent_replicas");
    return uncertainty;
}

[[nodiscard]] double combined_stderr(
    const UncertaintyEstimate& dense,
    const UncertaintyEstimate& dilute) {
    if (dense.samples < 2U || dilute.samples < 2U) {
        return 0.0;
    }
    return std::sqrt(
        dense.stderr_kjmol * dense.stderr_kjmol +
        dilute.stderr_kjmol * dilute.stderr_kjmol);
}

[[nodiscard]] std::filesystem::path resolve_fe_spec_path(
    const std::filesystem::path& spec_path,
    const std::string& raw_path) {
    const std::filesystem::path path(raw_path);
    if (path.empty() || path.is_absolute()) {
        return path;
    }
    return spec_path.parent_path() / path;
}

[[nodiscard]] double reference_temperature_k(
    const std::vector<AlchemicalFeDataset>& datasets) {
    for (const auto& dataset : datasets) {
        for (const auto& state : dataset.matrix_input.states) {
            if (state.temperature_k > 0.0 && std::isfinite(state.temperature_k)) {
                return state.temperature_k;
            }
        }
    }
    return 300.0;
}

[[nodiscard]] double restraint_cross_section_area_nm2(
    const hpcmd::core::Model& model,
    char axis) {
    const auto lengths = hpcmd::core::orthorhombic_box_lengths(model.box);
    if (lengths.x <= 0.0 || lengths.y <= 0.0 || lengths.z <= 0.0) {
        throw std::runtime_error("Alchemical standard-state correction requires a positive orthorhombic box.");
    }
    switch (axis) {
        case 'x':
            return lengths.y * lengths.z;
        case 'y':
            return lengths.x * lengths.z;
        default:
            return lengths.x * lengths.y;
    }
}

[[nodiscard]] AlchemicalCorrectionSummary make_correction_summary(
    const hpcmd::core::Model& model,
    const std::vector<AlchemicalFeDataset>& datasets,
    const hpcmd::fe::AlchemicalCorrectionConfig& config,
    const std::filesystem::path& spec_path) {
    const AlchemicalFeDataset* dense = datasets.empty() ? nullptr : &datasets.front();
    const AlchemicalFeDataset* dilute = datasets.size() > 1U ? &datasets[1] : nullptr;
    if (dilute == nullptr) {
        throw std::runtime_error(
            "Alchemical dense-to-dilute analysis requires a dilute manifest from -dilute-manifest or transfer.pfespec.");
    }
    AlchemicalCorrectionSummary summary;
    summary.config = config;
    summary.spec_path = spec_path;
    summary.reference_temperature_k = reference_temperature_k(datasets);
    summary.standard_state_number_density_nm3 =
        config.standard_state_molar * kMolarToNumberDensityNm3;
    summary.restraint_volume_nm3 =
        restraint_cross_section_area_nm2(model, config.phase_axis) *
        (2.0 * config.restraint_half_width_nm);
    if (summary.restraint_volume_nm3 <= 0.0 ||
        summary.standard_state_number_density_nm3 <= 0.0) {
        throw std::runtime_error("Alchemical correction volume and standard-state concentration must be positive.");
    }
    summary.dense_mean_restraint_kjmol = dense == nullptr ? 0.0 : dense->mean_restraint_kjmol;
    summary.dilute_mean_restraint_kjmol = dilute->mean_restraint_kjmol;
    summary.restraint_correction_kjmol =
        summary.dilute_mean_restraint_kjmol - summary.dense_mean_restraint_kjmol;
    summary.standard_state_correction_kjmol =
        kBoltzmannKjMolK * summary.reference_temperature_k *
        std::log(summary.standard_state_number_density_nm3 * summary.restraint_volume_nm3);
    summary.total_correction_kjmol =
        summary.restraint_correction_kjmol + summary.standard_state_correction_kjmol;
    return summary;
}

[[nodiscard]] std::vector<std::string> collect_alchemical_warnings(
    const std::vector<AlchemicalFeDataset>& datasets) {
    std::vector<std::string> warnings;
    for (const auto& dataset : datasets) {
        if (dataset.windows.size() < 2U) {
            warnings.push_back(dataset.label + ": insufficient endpoint coverage");
        }
        std::size_t min_samples = dataset.windows.empty()
            ? 0U
            : std::numeric_limits<std::size_t>::max();
        for (const auto& window : dataset.windows) {
            min_samples = std::min(min_samples, window.samples);
        }
        if (min_samples < 2U) {
            warnings.push_back(dataset.label + ": low per-window sample count");
        }
        if (dataset.matrix_blocks > 0U && dataset.matrix_input.samples.empty()) {
            warnings.push_back(dataset.label + ": matrix blocks present but incomplete for MBAR");
        } else if (!dataset.matrix_input.samples.empty() && !dataset.matrix_mbar.finite) {
            warnings.push_back(dataset.label + ": matrix MBAR produced a non-finite solver state; TI fallback used");
        } else if (!dataset.matrix_input.samples.empty() && !dataset.matrix_mbar.converged) {
            warnings.push_back(dataset.label + ": matrix MBAR did not satisfy the residual criterion; TI fallback used");
        }
        if (dataset.has_matrix_mbar &&
            (dataset.matrix_mbar.insufficient_overlap || dataset.matrix_mbar.min_adjacent_overlap < 1.0e-8)) {
            warnings.push_back(dataset.label + ": insufficient adjacent MBAR overlap");
        }
    }
    return warnings;
}

void write_phase_correction_summary(
    const std::filesystem::path& output_dir,
    const AlchemicalCorrectionSummary& corrections) {
    std::ofstream output(output_dir / "phase_correction_summary.json", std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open phase_correction_summary.json for writing.");
    }
    output << "{\n";
    output << "  \"format\": \"PROMETHEUS_ALCHEMICAL_PHASE_CORRECTIONS\",\n";
    output << "  \"spec_path\": \"" << json_escape(corrections.spec_path.string()) << "\",\n";
    output << "  \"phase_axis\": \"" << corrections.config.phase_axis << "\",\n";
    output << "  \"dense_center_nm\": " << std::setprecision(17) << corrections.config.dense_center_nm << ",\n";
    output << "  \"dilute_center_nm\": " << std::setprecision(17) << corrections.config.dilute_center_nm << ",\n";
    output << "  \"restraint_type\": \"com-flat-bottom\",\n";
    output << "  \"restraint_k_kjmol_nm2\": " << std::setprecision(17) << corrections.config.restraint_k_kjmol_nm2 << ",\n";
    output << "  \"restraint_half_width_nm\": " << std::setprecision(17) << corrections.config.restraint_half_width_nm << ",\n";
    output << "  \"standard_state_molar\": " << std::setprecision(17) << corrections.config.standard_state_molar << ",\n";
    output << "  \"standard_state_number_density_nm3\": " << std::setprecision(17) << corrections.standard_state_number_density_nm3 << ",\n";
    output << "  \"reference_temperature_k\": " << std::setprecision(17) << corrections.reference_temperature_k << ",\n";
    output << "  \"restraint_volume_nm3\": " << std::setprecision(17) << corrections.restraint_volume_nm3 << ",\n";
    output << "  \"dense_mean_restraint_kjmol\": " << std::setprecision(17) << corrections.dense_mean_restraint_kjmol << ",\n";
    output << "  \"dilute_mean_restraint_kjmol\": " << std::setprecision(17) << corrections.dilute_mean_restraint_kjmol << ",\n";
    output << "  \"restraint_correction_kjmol\": " << std::setprecision(17) << corrections.restraint_correction_kjmol << ",\n";
    output << "  \"standard_state_correction_kjmol\": " << std::setprecision(17) << corrections.standard_state_correction_kjmol << ",\n";
    output << "  \"total_correction_kjmol\": " << std::setprecision(17) << corrections.total_correction_kjmol << "\n";
    output << "}\n";
}

void write_alchemical_summary_outputs(
    const std::filesystem::path& output_dir,
    const std::vector<AlchemicalFeDataset>& datasets,
    const AnalysisOptions& options,
    const AlchemicalCorrectionSummary& corrections,
    const std::vector<DatasetUncertainty>& uncertainties,
    const std::vector<std::string>& warnings) {
    const bool any_matrix_mbar = std::any_of(
        datasets.begin(),
        datasets.end(),
        [](const AlchemicalFeDataset& dataset) { return dataset.has_matrix_mbar; });
    const bool any_matrix_attempted = std::any_of(
        datasets.begin(),
        datasets.end(),
        [](const AlchemicalFeDataset& dataset) {
            return !dataset.matrix_input.samples.empty();
        });
    const AlchemicalFeDataset* dense = datasets.empty() ? nullptr : &datasets.front();
    const AlchemicalFeDataset* dilute = datasets.size() > 1U ? &datasets[1] : nullptr;
    const double dense_decouple = dense == nullptr ? 0.0 : dense->decouple_delta_g_kjmol;
    const double dilute_decouple = dilute == nullptr ? 0.0 : dilute->decouple_delta_g_kjmol;
    const double restraint_correction = corrections.restraint_correction_kjmol;
    const double standard_state_correction = corrections.standard_state_correction_kjmol;
    const double transfer_delta =
        dilute == nullptr
            ? dense_decouple
            : dense_decouple - dilute_decouple + restraint_correction + standard_state_correction;
    const double dense_block_stderr =
        uncertainties.empty() ? 0.0 : uncertainties.front().block.stderr_kjmol;
    const double dilute_block_stderr =
        uncertainties.size() > 1U ? uncertainties[1].block.stderr_kjmol : 0.0;
    const double dense_bootstrap_stderr =
        uncertainties.empty() ? 0.0 : uncertainties.front().bootstrap.stderr_kjmol;
    const double dilute_bootstrap_stderr =
        uncertainties.size() > 1U ? uncertainties[1].bootstrap.stderr_kjmol : 0.0;
    const double dense_independent_stderr =
        uncertainties.empty() ? 0.0 : uncertainties.front().independent.stderr_kjmol;
    const double dilute_independent_stderr =
        uncertainties.size() > 1U ? uncertainties[1].independent.stderr_kjmol : 0.0;
    const double transfer_block_stderr =
        uncertainties.size() > 1U ? combined_stderr(uncertainties[0].block, uncertainties[1].block) : dense_block_stderr;
    const double transfer_bootstrap_stderr =
        uncertainties.size() > 1U ? combined_stderr(uncertainties[0].bootstrap, uncertainties[1].bootstrap) : dense_bootstrap_stderr;
    const double transfer_independent_stderr =
        uncertainties.size() > 1U ? combined_stderr(uncertainties[0].independent, uncertainties[1].independent) : dense_independent_stderr;

    std::ofstream json(output_dir / "free_energy_summary.json", std::ios::out | std::ios::trunc);
    if (!json.is_open()) {
        throw std::runtime_error("Unable to open free_energy_summary.json for writing.");
    }
    json << "{\n";
    json << "  \"format\": \"PROMETHEUS_ALCHEMICAL_FE_SUMMARY\",\n";
    json << "  \"estimator_primary\": \""
         << (any_matrix_mbar ? "mbar_reduced_potential_matrix" : "ti_from_dhdl")
         << "\",\n";
    json << "  \"phase_mode\": \"" << json_escape(options.phase_mode.empty() ? "separate_or_manifest" : options.phase_mode) << "\",\n";
    json << "  \"dense_decouple_delta_g_kjmol\": " << std::setprecision(17) << dense_decouple << ",\n";
    json << "  \"dilute_decouple_delta_g_kjmol\": " << std::setprecision(17) << dilute_decouple << ",\n";
    json << "  \"restraint_correction_kjmol\": " << restraint_correction << ",\n";
    json << "  \"standard_state_correction_kjmol\": " << standard_state_correction << ",\n";
    json << "  \"total_correction_kjmol\": " << std::setprecision(17) << corrections.total_correction_kjmol << ",\n";
    json << "  \"dense_to_dilute_delta_g_kjmol\": " << std::setprecision(17) << transfer_delta << ",\n";
    json << "  \"dense_binding_delta_g_kjmol\": " << std::setprecision(17) << -transfer_delta << ",\n";
    json << "  \"dense_decouple_block_stderr_kjmol\": " << std::setprecision(17) << dense_block_stderr << ",\n";
    json << "  \"dilute_decouple_block_stderr_kjmol\": " << std::setprecision(17) << dilute_block_stderr << ",\n";
    json << "  \"dense_to_dilute_block_stderr_kjmol\": " << std::setprecision(17) << transfer_block_stderr << ",\n";
    json << "  \"dense_binding_block_stderr_kjmol\": " << std::setprecision(17) << transfer_block_stderr << ",\n";
    json << "  \"dense_decouple_bootstrap_stderr_kjmol\": " << std::setprecision(17) << dense_bootstrap_stderr << ",\n";
    json << "  \"dilute_decouple_bootstrap_stderr_kjmol\": " << std::setprecision(17) << dilute_bootstrap_stderr << ",\n";
    json << "  \"dense_to_dilute_bootstrap_stderr_kjmol\": " << std::setprecision(17) << transfer_bootstrap_stderr << ",\n";
    json << "  \"dense_binding_bootstrap_stderr_kjmol\": " << std::setprecision(17) << transfer_bootstrap_stderr << ",\n";
    json << "  \"dense_decouple_independent_stderr_kjmol\": " << std::setprecision(17) << dense_independent_stderr << ",\n";
    json << "  \"dilute_decouple_independent_stderr_kjmol\": " << std::setprecision(17) << dilute_independent_stderr << ",\n";
    json << "  \"dense_to_dilute_independent_stderr_kjmol\": " << std::setprecision(17) << transfer_independent_stderr << ",\n";
    json << "  \"dense_binding_independent_stderr_kjmol\": " << std::setprecision(17) << transfer_independent_stderr << ",\n";
    json << "  \"sign_convention\": \"dense_to_dilute_delta_g = dense_decouple - dilute_decouple + corrections; positive means dense-to-dilute transfer is unfavorable\",\n";
    json << "  \"bar_status\": \""
         << (any_matrix_mbar ? "matrix_overlap_diagnostic" : "diagnostic_requires_reduced_potential_matrix")
         << "\",\n";
    json << "  \"mbar_status\": \""
         << (any_matrix_mbar
                 ? "ok"
                 : (any_matrix_attempted
                        ? "ti_fallback_matrix_mbar_not_converged"
                        : "requires_reduced_potential_matrix_blocks"))
         << "\",\n";
    json << "  \"warnings\": [";
    for (std::size_t i = 0; i < warnings.size(); ++i) {
        if (i > 0U) {
            json << ", ";
        }
        json << "\"" << json_escape(warnings[i]) << "\"";
    }
    json << "],\n";
    json << "  \"datasets\": [\n";
    for (std::size_t i = 0; i < datasets.size(); ++i) {
        const auto& dataset = datasets[i];
        json << "    {\"label\": \"" << json_escape(dataset.label)
             << "\", \"manifest\": \"" << json_escape(dataset.manifest_path.string())
             << "\", \"replicas\": " << dataset.replicas
             << ", \"samples\": " << dataset.total_samples
             << ", \"windows\": " << dataset.windows.size()
             << ", \"matrix_blocks\": " << dataset.matrix_blocks
             << ", \"matrix_samples\": " << dataset.matrix_input.samples.size()
             << ", \"mbar_finite\": " << (dataset.matrix_mbar.finite ? "true" : "false")
             << ", \"mbar_converged\": " << (dataset.matrix_mbar.converged ? "true" : "false")
             << ", \"mbar_solver_mode\": \"" << json_escape(dataset.matrix_mbar.solver_mode) << "\""
             << ", \"mbar_residual_definition\": \"max_abs_Nk_minus_sum_Wnk_over_total_samples\""
             << ", \"mbar_residual\": " << std::setprecision(17) << dataset.matrix_mbar.residual
             << ", \"coupling_delta_g_kjmol\": " << std::setprecision(17) << dataset.coupling_delta_g_kjmol
             << ", \"decouple_delta_g_kjmol\": " << std::setprecision(17) << dataset.decouple_delta_g_kjmol
             << "}";
        json << (i + 1U == datasets.size() ? "\n" : ",\n");
    }
    json << "  ]\n";
    json << "}\n";

    std::ofstream csv(output_dir / "free_energy_summary.csv", std::ios::out | std::ios::trunc);
    if (!csv.is_open()) {
        throw std::runtime_error("Unable to open free_energy_summary.csv for writing.");
    }
    csv << "quantity,value_kjmol\n"
        << "dense_decouple_delta_g," << std::setprecision(17) << dense_decouple << '\n'
        << "dilute_decouple_delta_g," << std::setprecision(17) << dilute_decouple << '\n'
        << "restraint_correction," << restraint_correction << '\n'
        << "standard_state_correction," << standard_state_correction << '\n'
        << "total_correction," << std::setprecision(17) << corrections.total_correction_kjmol << '\n'
        << "dense_to_dilute_delta_g," << std::setprecision(17) << transfer_delta << '\n'
        << "dense_binding_delta_g," << std::setprecision(17) << -transfer_delta << '\n';
}

void write_free_energy_uncertainty_csv(
    const std::filesystem::path& output_dir,
    const std::vector<AlchemicalFeDataset>& datasets,
    const std::vector<DatasetUncertainty>& uncertainties,
    double transfer_delta) {
    std::ofstream output(output_dir / "free_energy_uncertainty.csv", std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open free_energy_uncertainty.csv for writing.");
    }
    output << "quantity,method,estimate_kjmol,stderr_kjmol,samples,status\n";
    for (std::size_t i = 0; i < datasets.size(); ++i) {
        const auto& dataset = datasets[i];
        const auto& uncertainty = uncertainties.at(i);
        const std::string quantity = dataset.label + "_decouple_delta_g";
        const std::array<std::pair<std::string, const UncertaintyEstimate*>, 3U> rows{{
            {"fixed_block", &uncertainty.block},
            {"bootstrap", &uncertainty.bootstrap},
            {"independent_replica", &uncertainty.independent},
        }};
        for (const auto& [method, estimate] : rows) {
            output << quantity << ',' << method << ','
                   << std::setprecision(17) << dataset.decouple_delta_g_kjmol << ','
                   << std::setprecision(17) << estimate->stderr_kjmol << ','
                   << estimate->samples << ','
                   << estimate->status << '\n';
        }
    }
    if (datasets.size() >= 2U && uncertainties.size() >= 2U) {
        struct TransferUncertaintyRow {
            std::string method{};
            double stderr_kjmol = 0.0;
            std::size_t samples = 0;
            std::string status{};
        };
        const std::array<TransferUncertaintyRow, 3U> transfer_rows{{
            TransferUncertaintyRow{
                "fixed_block",
                combined_stderr(uncertainties[0].block, uncertainties[1].block),
                std::min(uncertainties[0].block.samples, uncertainties[1].block.samples),
                uncertainties[0].block.samples >= 2U && uncertainties[1].block.samples >= 2U
                    ? "combined_fixed_block"
                    : "insufficient_block_coverage",
            },
            TransferUncertaintyRow{
                "bootstrap",
                combined_stderr(uncertainties[0].bootstrap, uncertainties[1].bootstrap),
                std::min(uncertainties[0].bootstrap.samples, uncertainties[1].bootstrap.samples),
                uncertainties[0].bootstrap.samples >= 2U && uncertainties[1].bootstrap.samples >= 2U
                    ? "combined_bootstrap"
                    : "insufficient_bootstrap_coverage",
            },
            TransferUncertaintyRow{
                "independent_replica",
                combined_stderr(uncertainties[0].independent, uncertainties[1].independent),
                std::min(uncertainties[0].independent.samples, uncertainties[1].independent.samples),
                uncertainties[0].independent.samples >= 2U && uncertainties[1].independent.samples >= 2U
                    ? "combined_independent_replica"
                    : "insufficient_independent_replicas",
            },
        }};
        for (const auto& row : transfer_rows) {
            output << "dense_to_dilute_delta_g," << row.method << ','
                   << std::setprecision(17) << transfer_delta << ','
                   << std::setprecision(17) << row.stderr_kjmol << ','
                   << row.samples << ','
                   << row.status << '\n';
            output << "dense_binding_delta_g," << row.method << ','
                   << std::setprecision(17) << -transfer_delta << ','
                   << std::setprecision(17) << row.stderr_kjmol << ','
                   << row.samples << ','
                   << row.status << '\n';
        }
    }
}

void write_alchemical_methods_report(
    const std::filesystem::path& output_dir,
    const std::vector<AlchemicalFeDataset>& datasets,
    const AlchemicalCorrectionSummary& corrections,
    const std::vector<std::string>& warnings) {
    const auto write_report = [&](const std::filesystem::path& path) {
        std::ofstream output(path, std::ios::out | std::ios::trunc);
        if (!output.is_open()) {
            throw std::runtime_error("Unable to open alchemical methods report for writing.");
        }
        output << "# PROMETHEUS Alchemical Free Energy Report\n\n";
        output << "PROMETHEUS read native `ALCHEMICAL_SAMPLE` records and, when present, "
                  "`REDUCED_POTENTIAL_MATRIX_BLOCK` records from slot `.pstat` files. Matrix MBAR is used as the primary "
                  "estimator when every sampled configuration has a complete vector of reduced potentials; otherwise the "
                  "report falls back to trapezoid TI from mean `dU/dlambda`. BAR is reported as an adjacent-window "
                  "diagnostic when matrix coverage is available.\n\n";
        output << "The transfer sign convention is `dense_to_dilute_delta_g = dense_decouple - dilute_decouple + corrections`. "
                  "Positive values mean transfer from dense to dilute is unfavorable, and `dense_binding_delta_g` is the negative "
                  "of that transfer free energy.\n\n";
        output << "Correction terms are active calculations: the restraint correction is the sampled dilute-minus-dense mean "
                  "flat-bottom restraint energy, and the standard-state correction is `RT ln(C_standard * V_restraint)` using "
                  "the configured molarity and the flat-bottom slab volume.\n\n";
        output << "| dataset | replicas | samples | windows | matrix samples | MBAR converged | decouple dG (kJ/mol) |\n";
        output << "| --- | ---: | ---: | ---: | ---: | :---: | ---: |\n";
        for (const auto& dataset : datasets) {
            output << "| " << dataset.label << " | "
                   << dataset.replicas << " | "
                   << dataset.total_samples << " | "
                   << dataset.windows.size() << " | "
                   << dataset.matrix_input.samples.size() << " | "
                   << (dataset.has_matrix_mbar && dataset.matrix_mbar.converged ? "yes" : "no") << " | "
                   << std::setprecision(8) << dataset.decouple_delta_g_kjmol << " |\n";
        }
        output << "\n| correction | value (kJ/mol) |\n";
        output << "| --- | ---: |\n";
        output << "| restraint | " << std::setprecision(8) << corrections.restraint_correction_kjmol << " |\n";
        output << "| standard state | " << std::setprecision(8) << corrections.standard_state_correction_kjmol << " |\n";
        output << "| total | " << std::setprecision(8) << corrections.total_correction_kjmol << " |\n";
        if (!warnings.empty()) {
            output << "\n## Warnings\n\n";
            for (const auto& warning : warnings) {
                output << "- " << warning << "\n";
            }
        }
    };
    write_report(output_dir / "methods_report.md");
    write_report(output_dir / "free_energy_methods_report.md");
}

void write_alchemical_convergence(
    const std::filesystem::path& output_dir,
    const std::vector<AlchemicalFeDataset>& datasets) {
    std::ofstream output(output_dir / "convergence.json", std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open convergence.json for writing.");
    }
    output << "{\n";
    output << "  \"format\": \"PROMETHEUS_ALCHEMICAL_CONVERGENCE\",\n";
    output << "  \"datasets\": [\n";
    for (std::size_t i = 0; i < datasets.size(); ++i) {
        const auto& dataset = datasets[i];
        std::size_t min_samples = dataset.windows.empty()
            ? 0U
            : std::numeric_limits<std::size_t>::max();
        for (const auto& window : dataset.windows) {
            min_samples = std::min(min_samples, window.samples);
        }
        output << "    {\"label\": \"" << json_escape(dataset.label)
               << "\", \"windows\": " << dataset.windows.size()
               << ", \"total_samples\": " << dataset.total_samples
               << ", \"min_window_samples\": " << min_samples
               << ", \"matrix_blocks\": " << dataset.matrix_blocks
               << ", \"matrix_samples\": " << dataset.matrix_input.samples.size()
               << ", \"mbar_finite\": " << (dataset.matrix_mbar.finite ? "true" : "false")
               << ", \"mbar_converged\": " << (dataset.matrix_mbar.converged ? "true" : "false")
               << ", \"mbar_solver_mode\": \"" << json_escape(dataset.matrix_mbar.solver_mode) << "\""
               << ", \"mbar_residual_definition\": \"max_abs_Nk_minus_sum_Wnk_over_total_samples\""
               << ", \"mbar_iterations\": " << dataset.matrix_mbar.iterations
               << ", \"mbar_max_iterations\": " << dataset.matrix_mbar.max_iterations
               << ", \"mbar_tolerance\": " << std::setprecision(17) << dataset.matrix_mbar.tolerance
               << ", \"mbar_residual\": " << std::setprecision(17) << dataset.matrix_mbar.residual
               << ", \"mbar_fixed_point_step\": " << std::setprecision(17)
               << dataset.matrix_mbar.fixed_point_step
               << ", \"min_adjacent_overlap\": " << std::setprecision(17)
               << dataset.matrix_mbar.min_adjacent_overlap
               << ", \"complete_endpoint_coverage\": "
               << (dataset.windows.size() >= 2U ? "true" : "false") << "}";
        output << (i + 1U == datasets.size() ? "\n" : ",\n");
    }
    output << "  ]\n";
    output << "}\n";
}

[[nodiscard]] AnalysisResult analyze_alchemical_free_energy(
    const hpcmd::core::Model& model,
    const std::filesystem::path& manifest_path,
    const std::filesystem::path& output_dir,
    const AnalysisOptions& options) {
    if (options.fe_spec_path.empty()) {
        throw std::runtime_error(
            "analyze -suite alchemical-fe requires -fe-spec transfer.pfespec so correction terms are explicit.");
    }
    const auto alchemical_config = hpcmd::fe::read_alchemical_spec(options.fe_spec_path);
    const auto correction_config =
        hpcmd::fe::make_alchemical_correction_config(alchemical_config, true);
    std::filesystem::path dilute_manifest_path = options.dilute_manifest_path;
    if (dilute_manifest_path.empty()) {
        dilute_manifest_path =
            resolve_fe_spec_path(options.fe_spec_path, correction_config.dilute_manifest_path);
    }
    if (dilute_manifest_path.empty()) {
        throw std::runtime_error(
            "Alchemical dense-to-dilute analysis requires a dilute manifest in -dilute-manifest or transfer.pfespec.");
    }

    std::filesystem::create_directories(output_dir);
    std::vector<AlchemicalFeDataset> datasets;
    datasets.push_back(collect_alchemical_fe_dataset(model, manifest_path, options, "dense"));
    datasets.push_back(
        collect_alchemical_fe_dataset(model, dilute_manifest_path, options, "dilute"));
    const auto corrections =
        make_correction_summary(model, datasets, correction_config, options.fe_spec_path);
    std::vector<DatasetUncertainty> uncertainties;
    uncertainties.reserve(datasets.size());
    for (std::size_t i = 0; i < datasets.size(); ++i) {
        uncertainties.push_back(
            estimate_dataset_uncertainty(datasets[i], options, static_cast<std::uint64_t>(i * 8191U)));
    }
    const auto warnings = collect_alchemical_warnings(datasets);

    write_alchemical_lambda_csv(output_dir / "lambda_free_energy.csv", datasets);
    write_mbar_free_energy_csv(output_dir / "mbar_free_energy.csv", datasets);
    write_ti_diagnostics(output_dir / "ti_diagnostics.csv", datasets);
    write_bar_diagnostics(output_dir / "bar_diagnostics.csv", datasets);
    if (!datasets.empty()) {
        write_overlap_matrix(output_dir / "overlap_matrix.csv", datasets.front());
    }
    write_phase_correction_summary(output_dir, corrections);
    write_alchemical_summary_outputs(output_dir, datasets, options, corrections, uncertainties, warnings);
    write_free_energy_uncertainty_csv(
        output_dir,
        datasets,
        uncertainties,
        datasets.front().decouple_delta_g_kjmol - datasets[1].decouple_delta_g_kjmol +
            corrections.total_correction_kjmol);
    write_alchemical_convergence(output_dir, datasets);
    write_alchemical_methods_report(output_dir, datasets, corrections, warnings);
    std::vector<CvTimeseriesSource> cv_sources;
    const auto append_cv_sources = [&](const std::filesystem::path& path, const std::string& prefix) {
        const auto manifest = hpcmd::remd::read_remd_manifest(path, model);
        for (const auto& record : manifest.replica_records) {
            const std::filesystem::path statistics_path =
                record.statistics.is_absolute()
                    ? record.statistics
                    : manifest.base_directory / record.statistics;
            cv_sources.push_back(
                CvTimeseriesSource{
                    statistics_path,
                    prefix + "_replica_" + std::to_string(record.replica_index),
                });
        }
    };
    append_cv_sources(manifest_path, "dense");
    append_cv_sources(dilute_manifest_path, "dilute");
    write_cv_timeseries_if_available(output_dir, cv_sources);

    AnalysisResult result;
    result.remd = true;
    for (const auto& dataset : datasets) {
        result.frames += dataset.total_samples;
        result.replicas += dataset.replicas;
        if (dataset.total_samples == 0U) {
            ++result.warnings;
        }
    }
    result.warnings += warnings.size();
    result.wrote_mbar = std::any_of(
        datasets.begin(),
        datasets.end(),
        [](const AlchemicalFeDataset& dataset) { return dataset.has_matrix_mbar; });
    return result;
}

}  // namespace

std::vector<FrameIndexRecord> read_frame_index_csv(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input.is_open()) {
        throw std::runtime_error("Unable to open frame index CSV: " + path.string());
    }

    std::vector<FrameIndexRecord> records;
    std::string line;
    bool first_line = true;
    while (std::getline(input, line)) {
        if (first_line) {
            first_line = false;
            continue;
        }
        const auto fields = split_csv(line);
        if (fields.size() < 5U) {
            continue;
        }
        records.push_back(FrameIndexRecord{
            static_cast<std::size_t>(std::stoull(fields[0])),
            fields[1],
            static_cast<std::size_t>(std::stoull(fields[2])),
            static_cast<std::size_t>(std::stoull(fields[3])),
            std::stod(fields[4]),
        });
    }
    return records;
}

AnalysisResult analyze_single_trajectory(
    const hpcmd::core::Model& model,
    const std::filesystem::path& trajectory_path,
    const std::filesystem::path& output_dir,
    const AnalysisOptions& options) {
    if (!hpcmd::core::is_orthorhombic_box(model.box)) {
        throw std::runtime_error("analyze currently supports orthorhombic/cubic boxes only.");
    }
    if (is_abf_suite(options) && !options.abf_window_manifest_path.empty()) {
        return analyze_abf_pmf_window_manifest(model, output_dir, options.abf_window_manifest_path);
    }

    std::filesystem::create_directories(output_dir);
    ModelCache cache = build_model_cache(model);
    AnalysisDiagnostics diagnostics;
    record_ptraj_inspection(model, trajectory_path, diagnostics);

    const auto statistics_path =
        !options.statistics_path.empty()
            ? options.statistics_path
            : (trajectory_path.parent_path() / hpcmd::io::kDefaultPstatName);
    if (!options.statistics_path.empty() || std::filesystem::exists(statistics_path)) {
        record_pstat_inspection(model, statistics_path, "statistics", diagnostics);
    }
    if (is_abf_suite(options)) {
        if (statistics_path.empty() || !std::filesystem::exists(statistics_path)) {
            throw std::runtime_error("analyze -suite abf-pmf requires native .pstat statistics.");
        }
        return analyze_abf_pmf_from_sources(
            output_dir,
            std::vector<CvTimeseriesSource>{{statistics_path, "statistics"}},
            false);
    }

    const auto box_lengths = hpcmd::core::orthorhombic_box_lengths(model.box);
    DensityAccumulator density{
        std::max<std::size_t>(1U, options.density_bins),
        AxisDensityAccumulator{
            box_lengths.x,
            box_lengths.y * box_lengths.z,
            std::vector<double>(std::max<std::size_t>(1U, options.density_bins), 0.0),
        },
        AxisDensityAccumulator{
            box_lengths.y,
            box_lengths.x * box_lengths.z,
            std::vector<double>(std::max<std::size_t>(1U, options.density_bins), 0.0),
        },
        AxisDensityAccumulator{
            box_lengths.z,
            box_lengths.x * box_lengths.y,
            std::vector<double>(std::max<std::size_t>(1U, options.density_bins), 0.0),
        },
        0U,
    };

    std::ofstream cluster_file(output_dir / "cluster_timeseries.csv", std::ios::out | std::ios::trunc);
    if (!cluster_file.is_open()) {
        throw std::runtime_error("Unable to open cluster_timeseries.csv for writing.");
    }
    write_cluster_headers(cluster_file, false, false);

    std::vector<ChainRgStats> chain_rg_stats(model.chain_count);
    std::vector<std::size_t> chain_contact_counts(cache.pair_count, 0U);
    std::vector<ContactLifetimeStats> contact_lifetimes(cache.pair_count);
    std::map<std::pair<std::size_t, std::size_t>, std::size_t> cluster_histogram;
    SummaryMetrics summary{};
    MetricScratch scratch;
    const bool enable_scientific_observables =
        scientific_observables_requested(options.suite, options.observables) ||
        !options.distance_probes.empty();
    if (enable_scientific_observables &&
        options.pbc_mode != hpcmd::core::PbcMode::kWholeWrap) {
        throw std::runtime_error(
            "Scientific coexistence/diffusion observables require -pbc whole-wrap so chain COM motion is not recentered.");
    }
    std::unique_ptr<ScientificObservables> scientific;
    if (enable_scientific_observables) {
        scientific = std::make_unique<ScientificObservables>(
            model,
            options.density_bins,
            options.distance_probes,
            options.diffusion_max_lag_frames);
    }
    std::unique_ptr<hpcmd::exec::JThreadExecutor> executor;
    if (options.worker_threads > 1U) {
        executor = std::make_unique<hpcmd::exec::JThreadExecutor>(options.worker_threads);
    }
    std::vector<FrameIndexRecord> frame_index;
    if (!hpcmd::io::is_ptraj_path(trajectory_path)) {
        const auto frame_index_path = guess_frame_index_path(trajectory_path);
        if (std::filesystem::exists(frame_index_path)) {
            frame_index = read_frame_index_csv(frame_index_path);
        }
    }

    auto trajectory_begin = std::chrono::steady_clock::now();
    for_each_selected_trajectory_frame(
        trajectory_path,
        &frame_index,
        options,
        diagnostics,
        [&](const TrajectoryFrameContext& context,
            const std::vector<float>& x,
            const std::vector<float>& y,
            const std::vector<float>& z) {
            const auto metric_begin = std::chrono::steady_clock::now();
            const FrameMetrics metrics =
                compute_frame_metrics(
                    model,
                    cache,
                    scratch,
                    x,
                    y,
                    z,
                    options.pbc_mode,
                    density,
                    executor.get(),
                    scientific.get(),
                    context.time_ps);
            diagnostics.metric_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - metric_begin).count();
            write_cluster_row(cluster_file, metrics, context);
            update_summary(summary, metrics);
            update_chain_rg_stats(chain_rg_stats, metrics.chain_rg_nm);
            update_contact_counts(chain_contact_counts, metrics.pair_flags);
            update_contact_lifetimes(contact_lifetimes, metrics.pair_flags, context.time_ps);
            accumulate_cluster_histogram(cluster_histogram, metrics.cluster_histogram_entries);
        });
    diagnostics.trajectory_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - trajectory_begin).count();

    normalize_summary(summary, diagnostics.selected_frames);
    finalize_contact_lifetimes(contact_lifetimes);
    write_chain_rg_summary(output_dir / "chain_rg_summary.csv", chain_rg_stats);
    write_chain_contact_probability(
        output_dir / "chain_contact_probability.csv",
        model.chain_count,
        chain_contact_counts,
        diagnostics.selected_frames);
    write_contact_lifetime_summary(
        output_dir / "contact_lifetime_summary.csv",
        model.chain_count,
        contact_lifetimes);
    write_cluster_size_histogram(
        output_dir / "cluster_size_histogram.csv",
        cluster_histogram,
        diagnostics.selected_frames);
    write_density_file(output_dir / "density_x.csv", density.x, density.bins, density.frames);
    write_density_file(output_dir / "density_y.csv", density.y, density.bins, density.frames);
    write_density_file(output_dir / "density_z.csv", density.z, density.bins, density.frames);
    if (scientific != nullptr) {
        scientific->write_outputs(output_dir);
    }

    if (!statistics_path.empty()) {
        write_single_thermo_outputs(statistics_path, output_dir, options, diagnostics, summary);
        write_cv_timeseries_if_available(
            output_dir,
            std::vector<CvTimeseriesSource>{{statistics_path, "statistics"}});
    }

    AnalysisResult result;
    result.remd = false;
    result.frames = diagnostics.selected_frames;
    result.replicas = 1U;
    result.warnings = diagnostics.warnings.size();
    write_summary_json(output_dir / "analysis_summary.json", result, summary);
    write_analysis_manifest(output_dir / "analysis_manifest.json", model, result, options, diagnostics);
    write_methods_report(
        output_dir / "methods_report.json",
        output_dir / "methods_report.md",
        model,
        result,
        options,
        summary);
    write_convergence_summary(output_dir / "convergence_summary.csv", result, summary, diagnostics);
    write_uncertainty_summary(output_dir / "uncertainty_summary.csv", result, summary);
    write_analysis_diagnostics(
        output_dir / "analysis_diagnostics.json",
        result,
        options,
        diagnostics,
        cache.ptraj_fingerprint);
    return result;
}

AnalysisResult analyze_remd_manifest(
    const hpcmd::core::Model& model,
    const std::filesystem::path& manifest_path,
    const std::filesystem::path& output_dir,
    const AnalysisOptions& options) {
    if (scientific_observables_requested(options.suite, options.observables) ||
        !options.distance_probes.empty()) {
        throw std::runtime_error(
            "Scientific species/contact/diffusion observables currently require a single temperature-slot trajectory; analyze each REMD slot separately.");
    }
    if (is_alchemical_suite(options)) {
        return analyze_alchemical_free_energy(model, manifest_path, output_dir, options);
    }
    if (is_abf_suite(options) && !options.abf_window_manifest_path.empty()) {
        return analyze_abf_pmf_window_manifest(model, output_dir, options.abf_window_manifest_path);
    }
    if (is_abf_suite(options)) {
        const auto manifest = hpcmd::remd::read_remd_manifest(manifest_path, model);
        if (manifest.statistics_format != "pstat") {
            throw std::runtime_error("analyze -suite abf-pmf requires native .pstat slot statistics.");
        }
        std::vector<CvTimeseriesSource> sources;
        sources.reserve(manifest.replica_records.size());
        for (const auto& record : manifest.replica_records) {
            const std::filesystem::path statistics_path =
                manifest.base_directory / record.statistics;
            sources.push_back(
                CvTimeseriesSource{
                    statistics_path,
                    "replica_" + std::to_string(record.replica_index),
                });
        }
        return analyze_abf_pmf_from_sources(output_dir, sources, true);
    }
    if (options.thermo_only) {
        return analyze_remd_thermo_only(model, manifest_path, output_dir, options);
    }
    if (!hpcmd::core::is_orthorhombic_box(model.box)) {
        throw std::runtime_error("analyze currently supports orthorhombic/cubic boxes only.");
    }

    std::filesystem::create_directories(output_dir);
    ModelCache cache = build_model_cache(model);
    AnalysisDiagnostics diagnostics;
    const auto manifest = hpcmd::remd::read_remd_manifest(manifest_path, model);
    if (manifest.statistics_format != "pstat" || manifest.files.global_statistics.empty()) {
        throw std::runtime_error("REMD analyze requires a manifest with native .pstat statistics.");
    }
    diagnostics.statistics_available = true;
    std::vector<CvTimeseriesSource> cv_sources;

    const auto box_lengths = hpcmd::core::orthorhombic_box_lengths(model.box);
    DensityAccumulator density{
        std::max<std::size_t>(1U, options.density_bins),
        AxisDensityAccumulator{
            box_lengths.x,
            box_lengths.y * box_lengths.z,
            std::vector<double>(std::max<std::size_t>(1U, options.density_bins), 0.0),
        },
        AxisDensityAccumulator{
            box_lengths.y,
            box_lengths.x * box_lengths.z,
            std::vector<double>(std::max<std::size_t>(1U, options.density_bins), 0.0),
        },
        AxisDensityAccumulator{
            box_lengths.z,
            box_lengths.x * box_lengths.y,
            std::vector<double>(std::max<std::size_t>(1U, options.density_bins), 0.0),
        },
        0U,
    };

    std::ofstream cluster_file(output_dir / "cluster_timeseries.csv", std::ios::out | std::ios::trunc);
    std::ofstream cold_file(output_dir / "cold_trace_cluster_timeseries.csv", std::ios::out | std::ios::trunc);
    std::ofstream replica_file(output_dir / "replica_summary.csv", std::ios::out | std::ios::trunc);
    std::ofstream walker_trace_file(output_dir / "walker_trace.csv", std::ios::out | std::ios::trunc);
    std::ofstream walker_cluster_file(output_dir / "walker_cluster_timeseries.csv", std::ios::out | std::ios::trunc);
    std::ofstream walker_summary_file(output_dir / "walker_summary.csv", std::ios::out | std::ios::trunc);
    std::ofstream exchange_pair_file(output_dir / "exchange_pair_summary.csv", std::ios::out | std::ios::trunc);
    std::ofstream cold_thermo_file(output_dir / "cold_thermo_timeseries.csv", std::ios::out | std::ios::trunc);
    if (!cluster_file.is_open() || !cold_file.is_open() || !replica_file.is_open() ||
        !walker_trace_file.is_open() || !walker_cluster_file.is_open() ||
        !walker_summary_file.is_open() || !exchange_pair_file.is_open() ||
        !cold_thermo_file.is_open()) {
        throw std::runtime_error("Unable to open REMD analysis outputs.");
    }

    write_cluster_headers(cluster_file, true, false);
    write_cluster_headers(cold_file, true, false);
    write_cluster_headers(walker_cluster_file, true, true);
    replica_file << "replica,frames,mean_cluster_count,mean_largest_cluster_fraction\n";
    walker_trace_file << "walker_id,phase,iteration,step,time_ps,replica,temperature_index,target_temperature_k,"
                         "potential_kjmol,total_kjmol,temperature_k\n";
    walker_summary_file << "walker_id,trace_samples,cluster_samples,mean_slot_index,min_slot_index,max_slot_index,"
                           "unique_slots_visited,mean_target_temperature_k,mean_potential_kjmol,"
                           "mean_total_kjmol,mean_cluster_count,mean_largest_cluster_fraction\n";
    exchange_pair_file << "lower_temperature_index,upper_temperature_index,lower_temperature_k,upper_temperature_k,"
                          "attempts,accepted,acceptance_fraction\n";
    write_thermo_header(cold_thermo_file);

    std::vector<WalkerSummaryStats> walker_stats(manifest.replicas);
    std::vector<std::vector<std::size_t>> slot_visit_matrix(
        manifest.replicas,
        std::vector<std::size_t>(manifest.replicas, 0U));
    std::vector<WalkerRoundtripStats> roundtrip_stats(manifest.replicas);
    std::vector<ChainRgStats> cold_chain_rg_stats(model.chain_count);
    std::vector<std::size_t> cold_contact_counts(cache.pair_count, 0U);
    std::vector<ContactLifetimeStats> cold_contact_lifetimes(cache.pair_count);
    std::map<std::pair<std::size_t, std::size_t>, std::size_t> cluster_histogram;
    std::map<std::pair<std::size_t, std::size_t>, ExchangePairStats> exchange_pair_stats;
    std::map<ExchangeWindowKey, ExchangeWindowStats> exchange_window_stats;
    std::vector<MbarStateData> mbar_states(manifest.replicas);
    std::vector<std::size_t> mbar_seen_counts(manifest.replicas, 0U);
    SummaryMetrics summary{};
    MetricScratch scratch;
    std::unique_ptr<hpcmd::exec::JThreadExecutor> executor;
    if (options.worker_threads > 1U) {
        executor = std::make_unique<hpcmd::exec::JThreadExecutor>(options.worker_threads);
    }

    const auto global_statistics_path =
        manifest.files.global_statistics.is_absolute()
            ? manifest.files.global_statistics
            : manifest.base_directory / manifest.files.global_statistics;
    record_pstat_inspection(model, global_statistics_path, "remd_global_statistics", diagnostics);

    auto global_statistics_begin = std::chrono::steady_clock::now();
    hpcmd::io::for_each_pstat_exchange_attempt(
        global_statistics_path,
        [&](const hpcmd::remd::ExchangeAttempt& attempt) {
            ++diagnostics.exchange_attempts_scanned;
            auto& pair_stats = exchange_pair_stats[{attempt.lower_temperature_index, attempt.upper_temperature_index}];
            pair_stats.lower_temperature_k = attempt.lower_temperature_k;
            pair_stats.upper_temperature_k = attempt.upper_temperature_k;
            ++pair_stats.attempts;
            if (attempt.decision.accepted) {
                ++pair_stats.accepted;
            }

            const ExchangeWindowKey window_key{
                attempt.lower_temperature_index,
                attempt.upper_temperature_index,
                roundtrip_window_start(attempt.iteration),
            };
            auto& window_stats = exchange_window_stats[window_key];
            window_stats.lower_temperature_k = attempt.lower_temperature_k;
            window_stats.upper_temperature_k = attempt.upper_temperature_k;
            ++window_stats.attempts;
            if (attempt.decision.accepted) {
                ++window_stats.accepted;
            }

            if (attempt.decision.accepted) {
                const auto lower_after = attempt.lower_walker_id_after;
                const auto upper_after = attempt.upper_walker_id_after;
                if (lower_after < manifest.replicas) {
                    if (attempt.lower_temperature_index == 0U) {
                        roundtrip_stats[lower_after].seen_cold = true;
                        if (roundtrip_stats[lower_after].reached_hot_since_cold) {
                            ++roundtrip_stats[lower_after].roundtrips;
                            roundtrip_stats[lower_after].reached_hot_since_cold = false;
                        }
                    }
                    if (attempt.lower_temperature_index + 1U == manifest.replicas) {
                        ++roundtrip_stats[lower_after].hot_visits;
                        if (roundtrip_stats[lower_after].seen_cold) {
                            roundtrip_stats[lower_after].reached_hot_since_cold = true;
                        }
                    }
                }
                if (upper_after < manifest.replicas) {
                    if (attempt.upper_temperature_index == 0U) {
                        roundtrip_stats[upper_after].seen_cold = true;
                        if (roundtrip_stats[upper_after].reached_hot_since_cold) {
                            ++roundtrip_stats[upper_after].roundtrips;
                            roundtrip_stats[upper_after].reached_hot_since_cold = false;
                        }
                    }
                    if (attempt.upper_temperature_index + 1U == manifest.replicas) {
                        ++roundtrip_stats[upper_after].hot_visits;
                        if (roundtrip_stats[upper_after].seen_cold) {
                            roundtrip_stats[upper_after].reached_hot_since_cold = true;
                        }
                    }
                }
            }
        });
    diagnostics.statistics_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - global_statistics_begin).count();

    std::optional<ResourceSummary> global_resource_summary;
    hpcmd::io::for_each_pstat_resource_report(
        global_statistics_path,
        [&](const hpcmd::io::PstatResourceReportRecord& report) {
            global_resource_summary = parse_resource_summary(report.json);
        });
    if (global_resource_summary.has_value()) {
        write_resource_summary(output_dir / "resource_summary.json", *global_resource_summary);
        diagnostics.wrote_resource_summary = true;
    }

    std::size_t cold_frame_index = 0U;
    std::size_t total_frames = 0U;

    for (const auto& record : manifest.replica_records) {
        const std::size_t replica_index = record.replica_index;
        const std::filesystem::path trajectory_path =
            record.trajectory.is_absolute()
                ? record.trajectory
                : manifest.base_directory / record.trajectory;
        const std::filesystem::path statistics_path =
            record.statistics.is_absolute()
                ? record.statistics
                : manifest.base_directory / record.statistics;
        cv_sources.push_back(
            CvTimeseriesSource{
                statistics_path,
                "replica_" + std::to_string(record.replica_index),
            });

        record_ptraj_inspection(model, trajectory_path, diagnostics);
        record_pstat_inspection(model, statistics_path, "replica_statistics", diagnostics);

        std::unordered_map<std::uint64_t, ThermoLite> thermo_by_key;
        FrameWindowState thermo_window{
            options.begin_time_ps,
            options.end_time_ps,
            options.dt_ps,
            false,
            0.0,
        };
        auto slot_stat_begin = std::chrono::steady_clock::now();
        hpcmd::io::for_each_pstat_thermo_sample(
            statistics_path,
            [&](const hpcmd::io::PstatThermoSample& sample) {
                ++diagnostics.thermo_samples_scanned;
                const ThermoLite row = make_thermo_lite(sample);
                if (!thermo_window.accept(row.time_ps)) {
                    return;
                }
                ++diagnostics.thermo_samples_selected;
                thermo_by_key[thermo_key(row.iteration, row.step)] = row;
                walker_trace_file << row.walker_id << ','
                                  << row.phase << ','
                                  << row.iteration << ','
                                  << row.step << ','
                                  << std::setprecision(17) << row.time_ps << ','
                                  << row.replica_slot << ','
                                  << row.temperature_index << ','
                                  << std::setprecision(17) << row.target_temperature_k << ','
                                  << std::setprecision(17) << row.potential_kjmol << ','
                                  << std::setprecision(17) << row.total_kjmol << ','
                                  << std::setprecision(17) << row.temperature_k << '\n';
                if (row.walker_id < manifest.replicas) {
                    WalkerSummaryStats& stats = walker_stats[row.walker_id];
                    ++stats.trace_samples;
                    stats.slot_sum += static_cast<double>(row.replica_slot);
                    stats.target_temperature_sum += row.target_temperature_k;
                    stats.potential_sum += row.potential_kjmol;
                    stats.total_energy_sum += row.total_kjmol;
                    stats.min_slot = std::min(stats.min_slot, row.replica_slot);
                    stats.max_slot = std::max(stats.max_slot, row.replica_slot);
                    ++slot_visit_matrix[row.walker_id][row.replica_slot];
                }
                accumulate_thermo_summary(summary, row);
                if (replica_index == 0U) {
                    write_thermo_row(cold_thermo_file, row);
                }
                if (row.temperature_index < mbar_states.size()) {
                    mbar_states[row.temperature_index].temperature_k = row.target_temperature_k;
                    if (row.phase == "production" &&
                        row.time_ps + kTimeEpsilon >= options.mbar.start_time_ps &&
                        (options.mbar.end_time_ps < 0.0 || row.time_ps - kTimeEpsilon <= options.mbar.end_time_ps)) {
                        const std::size_t seen = mbar_seen_counts[row.temperature_index]++;
                        if ((seen % std::max<std::size_t>(1U, options.mbar.stride)) == 0U) {
                            mbar_states[row.temperature_index].energies_kjmol.push_back(row.total_kjmol);
                        }
                    }
                }
            });
        diagnostics.statistics_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - slot_stat_begin).count();

        std::vector<FrameIndexRecord> frame_index;
        const bool slot_is_ptraj = hpcmd::io::is_ptraj_path(trajectory_path);
        if (!hpcmd::io::is_ptraj_path(trajectory_path)) {
            const auto frame_index_path =
                record.frame_index.empty()
                    ? guess_frame_index_path(trajectory_path)
                    : (record.frame_index.is_absolute()
                           ? record.frame_index
                           : manifest.base_directory / record.frame_index);
            if (std::filesystem::exists(frame_index_path)) {
                frame_index = read_frame_index_csv(frame_index_path);
            }
        }

        std::size_t replica_frames = 0U;
        double replica_cluster_count = 0.0;
        double replica_largest_fraction = 0.0;
        auto trajectory_begin = std::chrono::steady_clock::now();
        for_each_selected_trajectory_frame(
            trajectory_path,
            &frame_index,
            options,
            diagnostics,
            [&](const TrajectoryFrameContext& context,
                const std::vector<float>& x,
                const std::vector<float>& y,
                const std::vector<float>& z) {
                const auto metric_begin = std::chrono::steady_clock::now();
                FrameMetrics metrics =
                    compute_frame_metrics(
                        model,
                        cache,
                        scratch,
                        x,
                        y,
                        z,
                        options.pbc_mode,
                        density,
                        executor.get());
                diagnostics.metric_seconds +=
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - metric_begin).count();

                write_cluster_row(cluster_file, metrics, context, replica_index, std::nullopt, context.frame_index);
                ++replica_frames;
                ++total_frames;
                replica_cluster_count += static_cast<double>(metrics.cluster_count);
                replica_largest_fraction += metrics.largest_cluster_fraction;
                update_summary(summary, metrics);
                accumulate_cluster_histogram(cluster_histogram, metrics.cluster_histogram_entries);

                const auto thermo_it = thermo_by_key.find(thermo_key(context.iteration, context.step));
                if (thermo_it != thermo_by_key.end()) {
                    const ThermoLite& row = thermo_it->second;
                    if (slot_is_ptraj &&
                        (row.walker_id != context.walker_id ||
                         row.temperature_index != context.temperature_index ||
                         std::abs(row.target_temperature_k - context.target_temperature_k) > 1.0e-6)) {
                        ++diagnostics.unmatched_trajectory_frames;
                    }
                    if (row.walker_id < manifest.replicas) {
                        write_cluster_row(
                            walker_cluster_file,
                            metrics,
                            context,
                            replica_index,
                            row.walker_id,
                            walker_stats[row.walker_id].cluster_samples);
                        WalkerSummaryStats& stats = walker_stats[row.walker_id];
                        ++stats.cluster_samples;
                        stats.cluster_count_sum += static_cast<double>(metrics.cluster_count);
                        stats.largest_cluster_fraction_sum += metrics.largest_cluster_fraction;
                    }
                } else {
                    ++diagnostics.unmatched_trajectory_frames;
                }

                if (replica_index == 0U) {
                    write_cluster_row(cold_file, metrics, context, replica_index, std::nullopt, cold_frame_index++);
                    update_chain_rg_stats(cold_chain_rg_stats, metrics.chain_rg_nm);
                    update_contact_counts(cold_contact_counts, metrics.pair_flags);
                    update_contact_lifetimes(cold_contact_lifetimes, metrics.pair_flags, context.time_ps);
                }
            });
        diagnostics.trajectory_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - trajectory_begin).count();

        replica_file << replica_index << ','
                     << replica_frames << ','
                     << std::setprecision(17)
                     << (replica_frames == 0U
                             ? 0.0
                             : replica_cluster_count / static_cast<double>(replica_frames))
                     << ','
                     << std::setprecision(17)
                     << (replica_frames == 0U
                             ? 0.0
                             : replica_largest_fraction / static_cast<double>(replica_frames))
                     << '\n';
    }

    finalize_contact_lifetimes(cold_contact_lifetimes);
    normalize_summary(summary, total_frames);
    normalize_thermo_summary(summary);
    write_chain_rg_summary(output_dir / "chain_rg_summary.csv", cold_chain_rg_stats);
    write_chain_contact_probability(
        output_dir / "chain_contact_probability.csv",
        model.chain_count,
        cold_contact_counts,
        cold_frame_index);
    write_contact_lifetime_summary(
        output_dir / "contact_lifetime_summary.csv",
        model.chain_count,
        cold_contact_lifetimes);
    write_cluster_size_histogram(
        output_dir / "cluster_size_histogram.csv",
        cluster_histogram,
        total_frames);
    write_density_file(output_dir / "density_x.csv", density.x, density.bins, density.frames);
    write_density_file(output_dir / "density_y.csv", density.y, density.bins, density.frames);
    write_density_file(output_dir / "density_z.csv", density.z, density.bins, density.frames);

    for (std::size_t walker_id = 0; walker_id < walker_stats.size(); ++walker_id) {
        const WalkerSummaryStats& stats = walker_stats[walker_id];
        std::size_t unique_slots = 0U;
        for (const std::size_t visits : slot_visit_matrix[walker_id]) {
            if (visits > 0U) {
                ++unique_slots;
            }
        }
        walker_summary_file << walker_id << ','
                            << stats.trace_samples << ','
                            << stats.cluster_samples << ','
                            << std::setprecision(17)
                            << (stats.trace_samples == 0U
                                    ? 0.0
                                    : stats.slot_sum / static_cast<double>(stats.trace_samples))
                            << ','
                            << (stats.trace_samples == 0U ? 0U : stats.min_slot) << ','
                            << (stats.trace_samples == 0U ? 0U : stats.max_slot) << ','
                            << unique_slots << ','
                            << std::setprecision(17)
                            << (stats.trace_samples == 0U
                                    ? 0.0
                                    : stats.target_temperature_sum / static_cast<double>(stats.trace_samples))
                            << ','
                            << std::setprecision(17)
                            << (stats.trace_samples == 0U
                                    ? 0.0
                                    : stats.potential_sum / static_cast<double>(stats.trace_samples))
                            << ','
                            << std::setprecision(17)
                            << (stats.trace_samples == 0U
                                    ? 0.0
                                    : stats.total_energy_sum / static_cast<double>(stats.trace_samples))
                            << ','
                            << std::setprecision(17)
                            << (stats.cluster_samples == 0U
                                    ? 0.0
                                    : stats.cluster_count_sum / static_cast<double>(stats.cluster_samples))
                            << ','
                            << std::setprecision(17)
                            << (stats.cluster_samples == 0U
                                    ? 0.0
                                    : stats.largest_cluster_fraction_sum / static_cast<double>(stats.cluster_samples))
                            << '\n';
    }

    std::ofstream slot_visit_file(output_dir / "slot_visit_matrix.csv", std::ios::out | std::ios::trunc);
    if (!slot_visit_file.is_open()) {
        throw std::runtime_error("Unable to open slot_visit_matrix.csv for writing.");
    }
    slot_visit_file << "walker_id";
    for (std::size_t slot = 0; slot < manifest.replicas; ++slot) {
        slot_visit_file << ",slot_" << std::setw(3) << std::setfill('0') << slot;
    }
    slot_visit_file << '\n';
    for (std::size_t walker_id = 0; walker_id < slot_visit_matrix.size(); ++walker_id) {
        slot_visit_file << walker_id;
        for (const std::size_t visits : slot_visit_matrix[walker_id]) {
            slot_visit_file << ',' << visits;
        }
        slot_visit_file << '\n';
    }

    std::ofstream roundtrip_file(output_dir / "walker_roundtrip_summary.csv", std::ios::out | std::ios::trunc);
    if (!roundtrip_file.is_open()) {
        throw std::runtime_error("Unable to open walker_roundtrip_summary.csv for writing.");
    }
    roundtrip_file << "walker_id,hot_visits,roundtrips\n";
    for (std::size_t walker_id = 0; walker_id < roundtrip_stats.size(); ++walker_id) {
        roundtrip_file << walker_id << ','
                       << roundtrip_stats[walker_id].hot_visits << ','
                       << roundtrip_stats[walker_id].roundtrips << '\n';
    }

    std::ofstream exchange_window_file(output_dir / "exchange_acceptance_window.csv", std::ios::out | std::ios::trunc);
    if (!exchange_window_file.is_open()) {
        throw std::runtime_error("Unable to open exchange_acceptance_window.csv for writing.");
    }
    exchange_window_file << "window_start_iteration,window_end_iteration,lower_temperature_index,upper_temperature_index,"
                            "lower_temperature_k,upper_temperature_k,attempts,accepted,acceptance_fraction\n";
    for (const auto& [key, stats] : exchange_window_stats) {
        exchange_window_file << key.start_iteration << ','
                             << (key.start_iteration + kExchangeWindowIterations - 1U) << ','
                             << key.lower << ','
                             << key.upper << ','
                             << std::setprecision(17) << stats.lower_temperature_k << ','
                             << std::setprecision(17) << stats.upper_temperature_k << ','
                             << stats.attempts << ','
                             << stats.accepted << ','
                             << std::setprecision(17)
                             << (stats.attempts == 0U
                                     ? 0.0
                                     : static_cast<double>(stats.accepted) / static_cast<double>(stats.attempts))
                             << '\n';
    }

    for (const auto& [key, stats] : exchange_pair_stats) {
        exchange_pair_file << key.first << ','
                           << key.second << ','
                           << std::setprecision(17) << stats.lower_temperature_k << ','
                           << std::setprecision(17) << stats.upper_temperature_k << ','
                           << stats.attempts << ','
                           << stats.accepted << ','
                           << std::setprecision(17)
                           << (stats.attempts == 0U
                                   ? 0.0
                                   : static_cast<double>(stats.accepted) / static_cast<double>(stats.attempts))
                           << '\n';
    }

    AnalysisResult result;
    result.remd = true;
    result.frames = total_frames;
    result.replicas = manifest.replica_records.size();

    bool can_run_mbar = true;
    for (const auto& state : mbar_states) {
        if (state.temperature_k <= 0.0 || state.energies_kjmol.empty()) {
            can_run_mbar = false;
            break;
        }
    }
    if (can_run_mbar) {
        const auto mbar_begin = std::chrono::steady_clock::now();
        const auto mbar_result = run_mbar(mbar_states, options.mbar);
        write_mbar_outputs(output_dir, mbar_result);
        diagnostics.mbar_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - mbar_begin).count();
        result.wrote_mbar = true;
    } else {
        append_warning(
            diagnostics,
            "MBAR output was skipped because at least one temperature state had no selected production energies.");
    }

    result.warnings = diagnostics.warnings.size();
    write_summary_json(output_dir / "analysis_summary.json", result, summary);
    write_analysis_manifest(output_dir / "analysis_manifest.json", model, result, options, diagnostics);
    write_methods_report(
        output_dir / "methods_report.json",
        output_dir / "methods_report.md",
        model,
        result,
        options,
        summary);
    write_convergence_summary(output_dir / "convergence_summary.csv", result, summary, diagnostics);
    write_uncertainty_summary(output_dir / "uncertainty_summary.csv", result, summary);
    write_cv_timeseries_if_available(output_dir, cv_sources);
    write_analysis_diagnostics(
        output_dir / "analysis_diagnostics.json",
        result,
        options,
        diagnostics,
        cache.ptraj_fingerprint);
    return result;
}

}  // namespace hpcmd::analysis
