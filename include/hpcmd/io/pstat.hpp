#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "hpcmd/app/resource_tracker.hpp"
#include "hpcmd/core/model.hpp"
#include "hpcmd/core/run_config.hpp"
#include "hpcmd/md/thermo_sample.hpp"
#include "hpcmd/remd/exchange.hpp"

namespace hpcmd::io {

inline constexpr const char* kDefaultPstatName = "stat.pstat";
inline constexpr const char* kDefaultRemdGlobalPstatName = "remd_global.pstat";
inline constexpr std::uint32_t kPstatLegacyVersion = 1U;
inline constexpr std::uint32_t kPstatVersion = 2U;
inline constexpr std::uint32_t kPstatPayloadAlignmentBytes = 4096U;
inline constexpr std::uint32_t kPstatRecordAlignmentBytes = 64U;

enum class PstatRole {
    kSingle,
    kRemdSlot,
    kRemdGlobal,
};

enum class PstatCommitKind : std::uint32_t {
    kPeriodic = 1U,
    kFinalClose = 2U,
};

struct PstatStorageOptions {
    hpcmd::core::PstatFormatPreference format = hpcmd::core::PstatFormatPreference::kV2;
    hpcmd::core::PstatCompressionCodec compression = hpcmd::core::PstatCompressionCodec::kAuto;
    std::size_t abf_window_id = 0;
    std::size_t abf_window_count = 1;
    std::string abf_window_label{};
};

struct PstatHeader {
    std::uint32_t version = kPstatVersion;
    std::uint64_t header_region_bytes = 0;
    std::uint32_t payload_alignment_bytes = kPstatPayloadAlignmentBytes;
    std::uint32_t record_alignment_bytes = kPstatRecordAlignmentBytes;
    PstatStorageOptions storage{};
    PstatRole role = PstatRole::kSingle;
    std::optional<std::size_t> slot_index{};
    std::string model_name{};
    std::uint64_t model_fingerprint_u64 = 0;
    // Headers without this key predate forcefield ids (legacy HPS era).
    std::string forcefield_id{"hps_urry_legacy"};
    std::string forcefield_hash{};
    std::string forcefield_source{};
    std::string build{};
    std::string command{};
    double timestep_fs = 0.0;
    std::size_t checkpoint_interval_steps = 0;
    std::size_t thermo_sample_interval = 1;
    std::size_t replicas = 0;
    std::vector<double> temperatures_k{};
    std::string exchange_mode{};
    std::string created_at_utc{};
    std::string raw_json{};
};

struct PstatThermoSample {
    std::size_t replica_slot = 0;
    std::size_t temperature_index = 0;
    std::size_t walker_id = 0;
    double target_temperature_k = 0.0;
    hpcmd::md::ThermoSample sample{};
    std::size_t lambda_index = 0;
    std::size_t hamiltonian_state_id = 0;
    double lambda = 1.0;
};

struct PstatReducedPotentialSample {
    std::size_t iteration = 0;
    std::size_t sweep = 0;
    std::size_t configuration_slot = 0;
    std::size_t configuration_walker_id = 0;
    std::size_t target_slot = 0;
    std::size_t target_temperature_index = 0;
    std::size_t target_lambda_index = 0;
    std::size_t target_hamiltonian_state_id = 0;
    hpcmd::remd::ExchangeAxis axis = hpcmd::remd::ExchangeAxis::kTemperature;
    double target_temperature_k = 0.0;
    double target_lambda = 1.0;
    double beta_mol_per_kj = 0.0;
    double potential_kjmol = 0.0;
    double reduced_potential = 0.0;
    bool swapped_configuration = false;
};

struct PstatReducedPotentialMatrixBlock {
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

struct PstatForceTermSample {
    std::size_t replica_slot = 0;
    std::size_t temperature_index = 0;
    std::size_t walker_id = 0;
    std::size_t step = 0;
    std::size_t iteration = 0;
    std::size_t hamiltonian_state_id = 0;
    double time_ps = 0.0;
    double target_temperature_k = 0.0;
    double lambda = 1.0;
    double bond_potential_kjmol = 0.0;
    double angle_potential_kjmol = 0.0;
    double dihedral_potential_kjmol = 0.0;
    double hps_potential_kjmol = 0.0;
    double debye_potential_kjmol = 0.0;
    double potential_energy_kjmol = 0.0;
    double max_force_norm = 0.0;
    double pair_task_imbalance_ratio = 1.0;
    double dense_pair_fraction = 0.0;
    std::size_t hps_pairs = 0;
    std::size_t debye_pairs = 0;
    std::size_t neighbor_tile_pairs = 0;
    std::size_t neighbor_particle_pairs = 0;
    std::size_t pair_dynamic_chunks = 0;
    double pairlist_seconds = 0.0;
    double bond_force_seconds = 0.0;
    double nonbonded_force_seconds = 0.0;
    double hps_force_seconds = 0.0;
    double debye_force_seconds = 0.0;
    double force_reduce_seconds = 0.0;
    double force_total_seconds = 0.0;
    double pairs_per_second = 0.0;
    std::size_t local_force_buffer_bytes = 0;
    hpcmd::md::ThermoPhase phase = hpcmd::md::ThermoPhase::kInitial;
    bool neighbor_list_rebuilt = false;
};

struct PstatAlchemicalSample {
    std::size_t replica_slot = 0;
    std::size_t temperature_index = 0;
    std::size_t walker_id = 0;
    std::size_t step = 0;
    std::size_t iteration = 0;
    std::size_t lambda_index = 0;
    std::size_t hamiltonian_state_id = 0;
    double time_ps = 0.0;
    double target_temperature_k = 0.0;
    double lambda_elec = 1.0;
    double lambda_nb = 1.0;
    double potential_energy_kjmol = 0.0;
    double hps_potential_kjmol = 0.0;
    double debye_potential_kjmol = 0.0;
    double restraint_potential_kjmol = 0.0;
    double dhdl_elec_kjmol = 0.0;
    double dhdl_nb_kjmol = 0.0;
    std::size_t tagged_particles = 0;
    hpcmd::md::ThermoPhase phase = hpcmd::md::ThermoPhase::kInitial;
};

struct PstatCvSample {
    std::size_t replica_slot = 0;
    std::size_t temperature_index = 0;
    std::size_t walker_id = 0;
    std::size_t step = 0;
    std::size_t iteration = 0;
    std::size_t lambda_index = 0;
    std::size_t hamiltonian_state_id = 0;
    double time_ps = 0.0;
    double target_temperature_k = 0.0;
    double lambda = 1.0;
    hpcmd::core::RuntimeCvKind cv_kind = hpcmd::core::RuntimeCvKind::kOff;
    hpcmd::core::BiasKind bias_kind = hpcmd::core::BiasKind::kOff;
    std::size_t chain = 0;
    char axis = 'z';
    double cv_center_nm = 0.0;
    double value_nm = 0.0;
    double bias_center_nm = 0.0;
    double bias_half_width_nm = 0.0;
    double bias_k_kjmol_nm2 = 0.0;
    double bias_energy_kjmol = 0.0;
    double bias_force_kjmol_per_nm = 0.0;
    hpcmd::md::ThermoPhase phase = hpcmd::md::ThermoPhase::kInitial;
};

struct PstatBiasState {
    std::size_t replica_slot = 0;
    std::size_t temperature_index = 0;
    std::size_t walker_id = 0;
    std::size_t step = 0;
    std::size_t iteration = 0;
    std::size_t lambda_index = 0;
    std::size_t hamiltonian_state_id = 0;
    double time_ps = 0.0;
    double target_temperature_k = 0.0;
    double lambda = 1.0;
    hpcmd::core::RuntimeCvKind cv_kind = hpcmd::core::RuntimeCvKind::kOff;
    hpcmd::core::BiasKind bias_kind = hpcmd::core::BiasKind::kOff;
    std::size_t chain = 0;
    char axis = 'z';
    double cv_center_nm = 0.0;
    double bias_center_nm = 0.0;
    double bias_half_width_nm = 0.0;
    double bias_k_kjmol_nm2 = 0.0;
    double bias_energy_kjmol = 0.0;
    double bias_force_kjmol_per_nm = 0.0;
    std::size_t histogram_bins = 0;
    std::size_t histogram_samples = 0;
    double histogram_min_nm = 0.0;
    double histogram_max_nm = 0.0;
    hpcmd::md::ThermoPhase phase = hpcmd::md::ThermoPhase::kInitial;
};

struct PstatAbfBinState {
    std::size_t replica_slot = 0;
    std::size_t temperature_index = 0;
    std::size_t walker_id = 0;
    std::size_t step = 0;
    std::size_t iteration = 0;
    std::size_t lambda_index = 0;
    std::size_t hamiltonian_state_id = 0;
    double time_ps = 0.0;
    double target_temperature_k = 0.0;
    double lambda = 1.0;
    hpcmd::core::RuntimeCvKind cv_kind = hpcmd::core::RuntimeCvKind::kOff;
    hpcmd::core::BiasKind bias_kind = hpcmd::core::BiasKind::kOff;
    std::size_t chain = 0;
    char axis = 'z';
    std::size_t bin_index = 0;
    std::size_t bin_samples = 0;
    std::size_t total_samples = 0;
    std::size_t out_of_range_samples = 0;
    std::size_t histogram_bins = 0;
    std::size_t window_id = 0;
    std::size_t window_count = 1;
    double cv_center_nm = 0.0;
    double range_min_nm = 0.0;
    double range_max_nm = 0.0;
    double bin_width_nm = 0.0;
    double bin_center_nm = 0.0;
    double bin_min_nm = 0.0;
    double bin_max_nm = 0.0;
    double mean_force_kjmol_per_nm = 0.0;
    double force_m2 = 0.0;
    double applied_bias_force_kjmol_per_nm = 0.0;
    hpcmd::md::ThermoPhase phase = hpcmd::md::ThermoPhase::kInitial;
};

struct PstatCommitMetadata {
    std::size_t commit_index = 0;
    std::size_t thermo_samples_committed = 0;
    std::size_t exchange_attempts_committed = 0;
    std::size_t resource_reports_committed = 0;
    std::size_t warmup_steps_completed = 0;
    std::size_t production_steps_completed = 0;
    std::size_t iterations_completed = 0;
    double time_ps = 0.0;
    std::size_t replica_slot = 0;
    std::size_t temperature_index = 0;
    std::size_t walker_id = 0;
    double target_temperature_k = 0.0;
    std::uint64_t previous_commit_offset = 0;
    PstatCommitKind commit_kind = PstatCommitKind::kPeriodic;
    std::uint64_t record_offset = 0;
    std::uint64_t record_total_bytes = 0;
    std::size_t reduced_potentials_committed = 0;
    std::size_t reduced_potential_matrix_blocks_committed = 0;
    std::size_t force_term_samples_committed = 0;
    std::size_t alchemical_samples_committed = 0;
    std::size_t cv_samples_committed = 0;
    std::size_t bias_states_committed = 0;
    std::size_t abf_bin_states_committed = 0;
    std::size_t chunks_committed = 0;
    std::uint64_t chunk_uncompressed_bytes_committed = 0;
    std::uint64_t chunk_stored_bytes_committed = 0;
};

struct PstatResumeExpectation {
    std::size_t warmup_steps_completed = 0;
    std::size_t production_steps_completed = 0;
    std::size_t iterations_completed = 0;
    double time_ps = 0.0;
    std::size_t replica_slot = 0;
    std::size_t temperature_index = 0;
    std::size_t walker_id = 0;
    double target_temperature_k = 0.0;
};

struct PstatInspectionResult {
    bool exists = false;
    std::uint64_t file_size_bytes = 0;
    std::uint64_t payload_begin_offset = 0;
    std::uint64_t last_valid_record_end_offset = 0;
    std::uint64_t dirty_tail_bytes = 0;
    bool recoverable = false;
    bool clean_close = false;
    PstatHeader header{};
    std::optional<PstatCommitMetadata> last_commit{};
    std::size_t chunk_count = 0;
    std::uint64_t chunk_uncompressed_bytes = 0;
    std::uint64_t chunk_stored_bytes = 0;
};

struct PstatRecoveryAction {
    PstatInspectionResult inspection{};
    bool truncated = false;
    std::uint64_t truncate_to_offset = 0;
    std::size_t next_thermo_sample_index = 0;
    std::size_t next_exchange_attempt_index = 0;
    std::size_t next_resource_report_index = 0;
    std::size_t next_reduced_potential_index = 0;
    std::size_t next_reduced_potential_matrix_block_index = 0;
    std::size_t next_force_term_sample_index = 0;
    std::size_t next_alchemical_sample_index = 0;
    std::size_t next_cv_sample_index = 0;
    std::size_t next_bias_state_index = 0;
    std::size_t next_abf_bin_state_index = 0;
    std::size_t next_chunk_index = 0;
    std::uint64_t next_chunk_uncompressed_bytes = 0;
    std::uint64_t next_chunk_stored_bytes = 0;
    std::size_t next_commit_index = 0;
    std::uint64_t previous_commit_offset = 0;
    // Step of the newest thermo, force-term, alchemical, CV, bias or ABF record kept
    // (not searched in the REMD global file, which holds none). A resume must not write
    // that step again; see PtrajRecoveryAction::last_frame_step.
    std::optional<std::size_t> last_sample_step{};
};

struct PstatResourceReportRecord {
    std::size_t sequence_index = 0;
    std::string json{};
};

using PstatThermoSampleCallback = std::function<void(const PstatThermoSample&)>;
using PstatExchangeAttemptCallback = std::function<void(const hpcmd::remd::ExchangeAttempt&)>;
using PstatReducedPotentialCallback = std::function<void(const PstatReducedPotentialSample&)>;
using PstatReducedPotentialMatrixBlockCallback =
    std::function<void(const PstatReducedPotentialMatrixBlock&)>;
using PstatForceTermSampleCallback = std::function<void(const PstatForceTermSample&)>;
using PstatAlchemicalSampleCallback = std::function<void(const PstatAlchemicalSample&)>;
using PstatCvSampleCallback = std::function<void(const PstatCvSample&)>;
using PstatBiasStateCallback = std::function<void(const PstatBiasState&)>;
using PstatAbfBinStateCallback = std::function<void(const PstatAbfBinState&)>;
using PstatResourceReportCallback = std::function<void(const PstatResourceReportRecord&)>;

[[nodiscard]] bool is_pstat_path(const std::filesystem::path& path);

[[nodiscard]] std::uint64_t compute_pstat_model_fingerprint(
    const hpcmd::core::Model& model);

[[nodiscard]] PstatHeader make_pstat_header(
    const hpcmd::core::Model& model,
    PstatRole role,
    std::optional<std::size_t> slot_index,
    const std::string& command,
    double timestep_fs,
    std::size_t checkpoint_interval_steps,
    std::size_t thermo_sample_interval,
    const std::string& build,
    std::size_t replicas = 0,
    const std::vector<double>& temperatures_k = {},
    const std::string& exchange_mode = {},
    PstatStorageOptions storage = {});

class PstatWriter {
public:
    PstatWriter(
        std::filesystem::path path,
        PstatHeader header,
        bool append_existing = false,
        std::size_t next_thermo_sample_index = 0,
        std::size_t next_exchange_attempt_index = 0,
        std::size_t next_resource_report_index = 0,
        std::size_t next_commit_index = 0,
        std::uint64_t previous_commit_offset = 0,
        std::size_t next_reduced_potential_index = 0,
        std::size_t next_force_term_sample_index = 0,
        std::size_t next_alchemical_sample_index = 0,
        std::size_t next_reduced_potential_matrix_block_index = 0,
        std::size_t next_chunk_index = 0,
        std::uint64_t next_chunk_uncompressed_bytes = 0,
        std::uint64_t next_chunk_stored_bytes = 0,
        std::size_t next_cv_sample_index = 0,
        std::size_t next_bias_state_index = 0,
        std::size_t next_abf_bin_state_index = 0);

    PstatWriter(const PstatWriter&) = delete;
    PstatWriter& operator=(const PstatWriter&) = delete;
    PstatWriter(PstatWriter&&) = delete;
    PstatWriter& operator=(PstatWriter&&) = delete;

    ~PstatWriter();

    void write_thermo_sample(const PstatThermoSample& sample);
    void write_exchange_attempt(const hpcmd::remd::ExchangeAttempt& attempt);
    void write_reduced_potential_sample(const PstatReducedPotentialSample& sample);
    void write_reduced_potential_samples(const hpcmd::remd::ExchangeAttempt& attempt);
    void write_reduced_potential_matrix_block(const PstatReducedPotentialMatrixBlock& block);
    void write_force_term_sample(const PstatForceTermSample& sample);
    void write_alchemical_sample(const PstatAlchemicalSample& sample);
    void write_cv_sample(const PstatCvSample& sample);
    void write_bias_state(const PstatBiasState& state);
    void write_abf_bin_state(const PstatAbfBinState& state);
    void write_resource_report(const hpcmd::app::ResourceReport& report);

    PstatCommitMetadata write_commit(
        const PstatCommitMetadata& metadata,
        bool durable_flush);

    void close() noexcept;

    [[nodiscard]] const PstatHeader& header() const noexcept;
    [[nodiscard]] const std::filesystem::path& path() const noexcept;
    [[nodiscard]] std::size_t thermo_sample_count() const noexcept;
    [[nodiscard]] std::size_t exchange_attempt_count() const noexcept;
    [[nodiscard]] std::size_t reduced_potential_count() const noexcept;
    [[nodiscard]] std::size_t reduced_potential_matrix_block_count() const noexcept;
    [[nodiscard]] std::size_t force_term_sample_count() const noexcept;
    [[nodiscard]] std::size_t alchemical_sample_count() const noexcept;
    [[nodiscard]] std::size_t cv_sample_count() const noexcept;
    [[nodiscard]] std::size_t bias_state_count() const noexcept;
    [[nodiscard]] std::size_t abf_bin_state_count() const noexcept;
    [[nodiscard]] std::size_t resource_report_count() const noexcept;
    [[nodiscard]] std::size_t commit_count() const noexcept;
    [[nodiscard]] std::uint64_t previous_commit_offset() const noexcept;

private:
    std::filesystem::path path_{};
    PstatHeader header_{};
    void* file_ = nullptr;
    bool closed_ = false;
    std::size_t next_thermo_sample_index_ = 0;
    std::size_t next_exchange_attempt_index_ = 0;
    std::size_t next_resource_report_index_ = 0;
    std::size_t next_reduced_potential_index_ = 0;
    std::size_t next_reduced_potential_matrix_block_index_ = 0;
    std::size_t next_force_term_sample_index_ = 0;
    std::size_t next_alchemical_sample_index_ = 0;
    std::size_t next_cv_sample_index_ = 0;
    std::size_t next_bias_state_index_ = 0;
    std::size_t next_abf_bin_state_index_ = 0;
    std::size_t next_commit_index_ = 0;
    std::uint64_t previous_commit_offset_ = 0;
    std::size_t next_chunk_index_ = 0;
    std::uint64_t chunk_uncompressed_bytes_committed_ = 0;
    std::uint64_t chunk_stored_bytes_committed_ = 0;

    struct ChunkBuffer {
        std::uint32_t logical_record_type = 0;
        std::vector<char> bytes{};
        std::size_t record_count = 0;
        std::uint64_t first_sequence_id = 0;
        std::uint64_t last_sequence_id = 0;
    };

    ChunkBuffer reduced_potential_chunk_{};
    ChunkBuffer reduced_potential_matrix_block_chunk_{};
    ChunkBuffer force_term_sample_chunk_{};
    ChunkBuffer alchemical_sample_chunk_{};
    ChunkBuffer cv_sample_chunk_{};
    ChunkBuffer bias_state_chunk_{};
    ChunkBuffer abf_bin_state_chunk_{};

    void write_record_or_buffer(
        std::uint32_t record_type,
        std::uint64_t sequence_id,
        const void* payload,
        std::size_t payload_bytes);
    void flush_chunks();
    void flush_chunk(ChunkBuffer& buffer);
    [[nodiscard]] ChunkBuffer* chunk_buffer_for_record(std::uint32_t record_type) noexcept;
};

[[nodiscard]] PstatInspectionResult inspect_pstat(
    const std::filesystem::path& path);

[[nodiscard]] PstatRecoveryAction prepare_pstat_for_resume(
    const std::filesystem::path& path,
    const PstatResumeExpectation& expected);

[[nodiscard]] std::vector<PstatThermoSample> read_pstat_thermo_samples(
    const std::filesystem::path& path);

[[nodiscard]] std::vector<hpcmd::remd::ExchangeAttempt> read_pstat_exchange_attempts(
    const std::filesystem::path& path);

[[nodiscard]] std::vector<PstatReducedPotentialSample> read_pstat_reduced_potentials(
    const std::filesystem::path& path);

[[nodiscard]] std::vector<PstatReducedPotentialMatrixBlock> read_pstat_reduced_potential_matrix_blocks(
    const std::filesystem::path& path);

[[nodiscard]] std::vector<PstatForceTermSample> read_pstat_force_term_samples(
    const std::filesystem::path& path);

[[nodiscard]] std::vector<PstatAlchemicalSample> read_pstat_alchemical_samples(
    const std::filesystem::path& path);

[[nodiscard]] std::vector<PstatCvSample> read_pstat_cv_samples(
    const std::filesystem::path& path);

[[nodiscard]] std::vector<PstatBiasState> read_pstat_bias_states(
    const std::filesystem::path& path);

[[nodiscard]] std::vector<PstatAbfBinState> read_pstat_abf_bin_states(
    const std::filesystem::path& path);

void for_each_pstat_thermo_sample(
    const std::filesystem::path& path,
    const PstatThermoSampleCallback& on_sample);

void for_each_pstat_exchange_attempt(
    const std::filesystem::path& path,
    const PstatExchangeAttemptCallback& on_attempt);

void for_each_pstat_reduced_potential(
    const std::filesystem::path& path,
    const PstatReducedPotentialCallback& on_sample);

void for_each_pstat_reduced_potential_matrix_block(
    const std::filesystem::path& path,
    const PstatReducedPotentialMatrixBlockCallback& on_block);

void for_each_pstat_force_term_sample(
    const std::filesystem::path& path,
    const PstatForceTermSampleCallback& on_sample);

void for_each_pstat_alchemical_sample(
    const std::filesystem::path& path,
    const PstatAlchemicalSampleCallback& on_sample);

void for_each_pstat_cv_sample(
    const std::filesystem::path& path,
    const PstatCvSampleCallback& on_sample);

void for_each_pstat_bias_state(
    const std::filesystem::path& path,
    const PstatBiasStateCallback& on_state);

void for_each_pstat_abf_bin_state(
    const std::filesystem::path& path,
    const PstatAbfBinStateCallback& on_state);

void for_each_pstat_resource_report(
    const std::filesystem::path& path,
    const PstatResourceReportCallback& on_report);

}  // namespace hpcmd::io
