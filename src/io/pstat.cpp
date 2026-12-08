#include "hpcmd/io/pstat.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <type_traits>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#include "hpcmd/io/ptraj.hpp"

#include "lz4.h"

namespace hpcmd::io {
namespace {

inline constexpr std::array<char, 8> kRecordMagic = {'P', 'S', 'T', 'A', 'T', 'R', 'E', 'C'};
inline constexpr std::uint32_t kRecordTypeThermoSample = 1U;
inline constexpr std::uint32_t kRecordTypeExchangeAttempt = 2U;
inline constexpr std::uint32_t kRecordTypeResourceReport = 3U;
inline constexpr std::uint32_t kRecordTypeCommit = 4U;
inline constexpr std::uint32_t kRecordTypeReducedPotential = 5U;
inline constexpr std::uint32_t kRecordTypeForceTermSample = 6U;
inline constexpr std::uint32_t kRecordTypeAlchemicalSample = 7U;
inline constexpr std::uint32_t kRecordTypeReducedPotentialMatrixBlock = 8U;
inline constexpr std::uint32_t kRecordTypeChunk = 9U;
inline constexpr std::uint32_t kRecordTypeCvSample = 10U;
inline constexpr std::uint32_t kRecordTypeBiasState = 11U;
inline constexpr std::uint32_t kRecordTypeAbfBinState = 12U;
inline constexpr std::array<char, 8> kChunkMagic = {'P', 'S', 'T', 'A', 'T', 'C', 'H', 'K'};
inline constexpr std::uint32_t kChunkCodecRaw = 0U;
inline constexpr std::uint32_t kChunkCodecLz4 = 1U;
inline constexpr std::size_t kChunkFlushUncompressedBytes = 1024U * 1024U;
inline constexpr std::size_t kChunkFlushRecordCount = 4096U;

struct PstatRecordPrefix {
    char magic[8];
    std::uint32_t record_type = 0;
    std::uint32_t flags = 0;
    std::uint64_t total_bytes = 0;
    std::uint64_t payload_bytes = 0;
    std::uint64_t sequence_id = 0;
    std::uint64_t payload_crc64 = 0;
    std::uint32_t header_crc32 = 0;
    std::uint32_t reserved0 = 0;
    std::uint64_t reserved1 = 0;
};
static_assert(sizeof(PstatRecordPrefix) == 64U);

struct PstatRecordTrailer {
    char magic[8];
    std::uint32_t record_type = 0;
    std::uint32_t reserved0 = 0;
    std::uint64_t total_bytes = 0;
    std::uint64_t payload_crc64 = 0;
    std::uint64_t reserved1[4]{};
};
static_assert(sizeof(PstatRecordTrailer) == 64U);

struct PstatThermoPayload {
    std::uint64_t replica_slot = 0;
    std::uint64_t temperature_index = 0;
    std::uint64_t walker_id = 0;
    std::uint64_t iteration = 0;
    std::uint64_t step = 0;
    double time_ps = 0.0;
    double target_temperature_k = 0.0;
    double bond_potential_kjmol = 0.0;
    double hps_potential_kjmol = 0.0;
    double debye_potential_kjmol = 0.0;
    double potential_energy_kjmol = 0.0;
    double kinetic_energy_kjmol = 0.0;
    double total_energy_kjmol = 0.0;
    double temperature_k = 0.0;
    double max_force_norm = 0.0;
    std::uint64_t neighbor_tile_pairs = 0;
    std::uint64_t neighbor_particle_pairs = 0;
    std::uint32_t phase_code = 0;
    std::uint32_t neighbor_list_rebuilt = 0;
    std::uint64_t reserved[6]{};
};
static_assert(sizeof(PstatThermoPayload) == 192U);

struct PstatExchangePayload {
    std::uint64_t iteration = 0;
    std::uint64_t sweep = 0;
    std::uint64_t lower_temperature_index = 0;
    std::uint64_t upper_temperature_index = 0;
    std::uint64_t lower_replica_index = 0;
    std::uint64_t upper_replica_index = 0;
    std::uint64_t lower_walker_id_before = 0;
    std::uint64_t upper_walker_id_before = 0;
    std::uint64_t lower_walker_id_after = 0;
    std::uint64_t upper_walker_id_after = 0;
    double lower_temperature_k = 0.0;
    double upper_temperature_k = 0.0;
    double lower_potential_kjmol = 0.0;
    double upper_potential_kjmol = 0.0;
    double lower_velocity_scale = 1.0;
    double upper_velocity_scale = 1.0;
    double exponent = 0.0;
    double probability = 0.0;
    double random_unit = 0.0;
    std::uint32_t parity_code = 0;
    std::uint32_t accepted = 0;
    std::uint64_t reserved[4]{};
};
static_assert(sizeof(PstatExchangePayload) == 192U);

struct PstatReducedPotentialPayload {
    std::uint64_t iteration = 0;
    std::uint64_t sweep = 0;
    std::uint64_t configuration_slot = 0;
    std::uint64_t configuration_walker_id = 0;
    std::uint64_t target_slot = 0;
    std::uint64_t target_temperature_index = 0;
    std::uint64_t target_lambda_index = 0;
    std::uint64_t target_hamiltonian_state_id = 0;
    double target_temperature_k = 0.0;
    double target_lambda = 1.0;
    double beta_mol_per_kj = 0.0;
    double potential_kjmol = 0.0;
    double reduced_potential = 0.0;
    std::uint32_t axis_code = 0;
    std::uint32_t swapped_configuration = 0;
    std::uint64_t reserved[10]{};
};
static_assert(sizeof(PstatReducedPotentialPayload) == 192U);

struct PstatReducedPotentialMatrixHeaderPayload {
    std::uint64_t step = 0;
    std::uint64_t iteration = 0;
    std::uint64_t sweep = 0;
    std::uint64_t configuration_slot = 0;
    std::uint64_t configuration_walker_id = 0;
    std::uint64_t temperature_index = 0;
    std::uint64_t lambda_index = 0;
    std::uint64_t hamiltonian_state_id = 0;
    std::uint64_t target_state_count = 0;
    double time_ps = 0.0;
    double sampled_temperature_k = 0.0;
    double sampled_lambda = 1.0;
    std::uint64_t reserved[4]{};
};
static_assert(sizeof(PstatReducedPotentialMatrixHeaderPayload) == 128U);

struct PstatReducedPotentialMatrixEntryPayload {
    std::uint64_t target_temperature_index = 0;
    std::uint64_t target_lambda_index = 0;
    std::uint64_t target_hamiltonian_state_id = 0;
    double target_temperature_k = 0.0;
    double target_lambda = 1.0;
    double beta_mol_per_kj = 0.0;
    double potential_kjmol = 0.0;
    double reduced_potential = 0.0;
};
static_assert(sizeof(PstatReducedPotentialMatrixEntryPayload) == 64U);

struct PstatForceTermPayload {
    std::uint64_t replica_slot = 0;
    std::uint64_t temperature_index = 0;
    std::uint64_t walker_id = 0;
    std::uint64_t step = 0;
    std::uint64_t iteration = 0;
    std::uint64_t hamiltonian_state_id = 0;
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
    std::uint64_t hps_pairs = 0;
    std::uint64_t debye_pairs = 0;
    std::uint64_t neighbor_tile_pairs = 0;
    std::uint64_t neighbor_particle_pairs = 0;
    std::uint64_t pair_dynamic_chunks = 0;
    std::uint32_t phase_code = 0;
    std::uint32_t neighbor_list_rebuilt = 0;
    double pairlist_seconds = 0.0;
    double bond_force_seconds = 0.0;
    double nonbonded_force_seconds = 0.0;
    double hps_force_seconds = 0.0;
    double debye_force_seconds = 0.0;
    double force_reduce_seconds = 0.0;
    double force_total_seconds = 0.0;
    double pairs_per_second = 0.0;
    std::uint64_t local_force_buffer_bytes = 0;
    std::uint64_t reserved[7]{};
};
static_assert(sizeof(PstatForceTermPayload) == 320U);
inline constexpr std::uint64_t kPstatForceTermPayloadV1Bytes = 192U;

struct PstatAlchemicalPayload {
    std::uint64_t replica_slot = 0;
    std::uint64_t temperature_index = 0;
    std::uint64_t walker_id = 0;
    std::uint64_t step = 0;
    std::uint64_t iteration = 0;
    std::uint64_t lambda_index = 0;
    std::uint64_t hamiltonian_state_id = 0;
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
    std::uint64_t tagged_particles = 0;
    std::uint32_t phase_code = 0;
    std::uint32_t reserved0 = 0;
    std::uint64_t reserved[5]{};
};
static_assert(sizeof(PstatAlchemicalPayload) == 192U);

struct PstatCvSamplePayload {
    std::uint64_t replica_slot = 0;
    std::uint64_t temperature_index = 0;
    std::uint64_t walker_id = 0;
    std::uint64_t step = 0;
    std::uint64_t iteration = 0;
    std::uint64_t lambda_index = 0;
    std::uint64_t hamiltonian_state_id = 0;
    double time_ps = 0.0;
    double target_temperature_k = 0.0;
    double lambda = 1.0;
    std::uint32_t cv_kind = 0;
    std::uint32_t bias_kind = 0;
    std::uint32_t axis_code = 2;
    std::uint32_t reserved0 = 0;
    std::uint64_t chain = 0;
    double cv_center_nm = 0.0;
    double value_nm = 0.0;
    double bias_center_nm = 0.0;
    double bias_half_width_nm = 0.0;
    double bias_k_kjmol_nm2 = 0.0;
    double bias_energy_kjmol = 0.0;
    double bias_force_kjmol_per_nm = 0.0;
    std::uint32_t phase_code = 0;
    std::uint32_t reserved1 = 0;
    std::uint64_t reserved[11]{};
};
static_assert(sizeof(PstatCvSamplePayload) == 256U);

struct PstatBiasStatePayload {
    std::uint64_t replica_slot = 0;
    std::uint64_t temperature_index = 0;
    std::uint64_t walker_id = 0;
    std::uint64_t step = 0;
    std::uint64_t iteration = 0;
    std::uint64_t lambda_index = 0;
    std::uint64_t hamiltonian_state_id = 0;
    double time_ps = 0.0;
    double target_temperature_k = 0.0;
    double lambda = 1.0;
    std::uint32_t cv_kind = 0;
    std::uint32_t bias_kind = 0;
    std::uint32_t axis_code = 2;
    std::uint32_t reserved0 = 0;
    std::uint64_t chain = 0;
    std::uint64_t histogram_bins = 0;
    std::uint64_t histogram_samples = 0;
    double cv_center_nm = 0.0;
    double bias_center_nm = 0.0;
    double bias_half_width_nm = 0.0;
    double bias_k_kjmol_nm2 = 0.0;
    double bias_energy_kjmol = 0.0;
    double bias_force_kjmol_per_nm = 0.0;
    double histogram_min_nm = 0.0;
    double histogram_max_nm = 0.0;
    std::uint32_t phase_code = 0;
    std::uint32_t reserved1 = 0;
    std::uint64_t reserved[8]{};
};
static_assert(sizeof(PstatBiasStatePayload) == 256U);

struct PstatAbfBinStatePayload {
    std::uint64_t replica_slot = 0;
    std::uint64_t temperature_index = 0;
    std::uint64_t walker_id = 0;
    std::uint64_t step = 0;
    std::uint64_t iteration = 0;
    std::uint64_t lambda_index = 0;
    std::uint64_t hamiltonian_state_id = 0;
    double time_ps = 0.0;
    double target_temperature_k = 0.0;
    double lambda = 1.0;
    std::uint32_t cv_kind = 0;
    std::uint32_t bias_kind = 0;
    std::uint32_t axis_code = 2;
    std::uint32_t reserved0 = 0;
    std::uint64_t chain = 0;
    std::uint64_t bin_index = 0;
    std::uint64_t bin_samples = 0;
    std::uint64_t total_samples = 0;
    std::uint64_t out_of_range_samples = 0;
    std::uint64_t histogram_bins = 0;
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
    std::uint32_t phase_code = 0;
    std::uint32_t reserved1 = 0;
    std::uint64_t reserved[3]{};
};
static_assert(sizeof(PstatAbfBinStatePayload) == 256U);

struct PstatCommitPayload {
    std::uint64_t commit_index = 0;
    std::uint64_t thermo_samples_committed = 0;
    std::uint64_t exchange_attempts_committed = 0;
    std::uint64_t resource_reports_committed = 0;
    std::uint64_t warmup_steps_completed = 0;
    std::uint64_t production_steps_completed = 0;
    std::uint64_t iterations_completed = 0;
    double time_ps = 0.0;
    std::uint64_t replica_slot = 0;
    std::uint64_t temperature_index = 0;
    std::uint64_t walker_id = 0;
    double target_temperature_k = 0.0;
    std::uint64_t previous_commit_offset = 0;
    std::uint32_t commit_kind = 0;
    std::uint32_t reserved0 = 0;
    std::uint64_t reserved[2]{};
};
static_assert(sizeof(PstatCommitPayload) == 128U);

struct PstatCommitPayloadV2 {
    std::uint64_t payload_version = 2U;
    std::uint64_t commit_index = 0;
    std::uint64_t thermo_samples_committed = 0;
    std::uint64_t exchange_attempts_committed = 0;
    std::uint64_t resource_reports_committed = 0;
    std::uint64_t reduced_potentials_committed = 0;
    std::uint64_t reduced_potential_matrix_blocks_committed = 0;
    std::uint64_t force_term_samples_committed = 0;
    std::uint64_t alchemical_samples_committed = 0;
    std::uint64_t cv_samples_committed = 0;
    std::uint64_t bias_states_committed = 0;
    std::uint64_t abf_bin_states_committed = 0;
    std::uint64_t chunks_committed = 0;
    std::uint64_t chunk_uncompressed_bytes_committed = 0;
    std::uint64_t chunk_stored_bytes_committed = 0;
    std::uint64_t warmup_steps_completed = 0;
    std::uint64_t production_steps_completed = 0;
    std::uint64_t iterations_completed = 0;
    double time_ps = 0.0;
    std::uint64_t replica_slot = 0;
    std::uint64_t temperature_index = 0;
    std::uint64_t walker_id = 0;
    double target_temperature_k = 0.0;
    std::uint64_t previous_commit_offset = 0;
    std::uint32_t commit_kind = 0;
    std::uint32_t reserved0 = 0;
    std::uint64_t reserved[7]{};
};
static_assert(sizeof(PstatCommitPayloadV2) == 256U);

struct PstatChunkPayloadHeader {
    char magic[8];
    std::uint32_t logical_record_type = 0;
    std::uint32_t codec = 0;
    std::uint64_t chunk_id = 0;
    std::uint64_t record_count = 0;
    std::uint64_t first_sequence_id = 0;
    std::uint64_t last_sequence_id = 0;
    std::uint64_t uncompressed_bytes = 0;
    std::uint64_t stored_bytes = 0;
    std::uint64_t uncompressed_crc64 = 0;
    std::uint64_t stored_crc64 = 0;
    std::uint64_t reserved[6]{};
};
static_assert(sizeof(PstatChunkPayloadHeader) == 128U);

[[nodiscard]] constexpr std::uint64_t round_up_u64(
    std::uint64_t value,
    std::uint64_t alignment) noexcept {
    return alignment == 0U ? value : ((value + alignment - 1U) / alignment) * alignment;
}

[[nodiscard]] std::string lowercase(std::string value) {
    std::transform(
        value.begin(),
        value.end(),
        value.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

[[nodiscard]] std::string trim(std::string text) {
    auto not_space = [](unsigned char c) { return std::isspace(c) == 0; };
    text.erase(text.begin(), std::find_if(text.begin(), text.end(), not_space));
    text.erase(std::find_if(text.rbegin(), text.rend(), not_space).base(), text.end());
    return text;
}

[[nodiscard]] std::string trim_trailing_spaces(std::string text) {
    while (!text.empty() &&
           (text.back() == ' ' || text.back() == '\0' || text.back() == '\n' ||
            text.back() == '\r' || text.back() == '\t')) {
        text.pop_back();
    }
    return text;
}

[[nodiscard]] std::uint32_t phase_code_from_value(hpcmd::md::ThermoPhase phase) noexcept {
    switch (phase) {
        case hpcmd::md::ThermoPhase::kWarmup:
            return 1U;
        case hpcmd::md::ThermoPhase::kProduction:
            return 2U;
        case hpcmd::md::ThermoPhase::kInitial:
        default:
            return 0U;
    }
}

[[nodiscard]] hpcmd::md::ThermoPhase phase_value_from_code(std::uint32_t phase_code) {
    switch (phase_code) {
        case 0U:
            return hpcmd::md::ThermoPhase::kInitial;
        case 1U:
            return hpcmd::md::ThermoPhase::kWarmup;
        case 2U:
            return hpcmd::md::ThermoPhase::kProduction;
        default:
            throw std::runtime_error("Unsupported PSTAT thermo phase code: " + std::to_string(phase_code));
    }
}

[[nodiscard]] std::uint32_t axis_code_from_char(char axis) noexcept {
    if (axis == 'x') {
        return 0U;
    }
    if (axis == 'y') {
        return 1U;
    }
    return 2U;
}

[[nodiscard]] char axis_char_from_code(std::uint32_t code) {
    switch (code) {
        case 0U:
            return 'x';
        case 1U:
            return 'y';
        case 2U:
            return 'z';
        default:
            throw std::runtime_error("Unsupported PSTAT CV axis code: " + std::to_string(code));
    }
}

[[nodiscard]] hpcmd::core::RuntimeCvKind cv_kind_from_code(std::uint32_t code) {
    switch (code) {
        case static_cast<std::uint32_t>(hpcmd::core::RuntimeCvKind::kOff):
            return hpcmd::core::RuntimeCvKind::kOff;
        case static_cast<std::uint32_t>(hpcmd::core::RuntimeCvKind::kChainComAxis):
            return hpcmd::core::RuntimeCvKind::kChainComAxis;
        case static_cast<std::uint32_t>(hpcmd::core::RuntimeCvKind::kChainDistanceSlabCenter):
            return hpcmd::core::RuntimeCvKind::kChainDistanceSlabCenter;
        case static_cast<std::uint32_t>(hpcmd::core::RuntimeCvKind::kChainDistanceClusterCom):
            return hpcmd::core::RuntimeCvKind::kChainDistanceClusterCom;
        case static_cast<std::uint32_t>(hpcmd::core::RuntimeCvKind::kChainContacts):
            return hpcmd::core::RuntimeCvKind::kChainContacts;
        case static_cast<std::uint32_t>(hpcmd::core::RuntimeCvKind::kChainRg):
            return hpcmd::core::RuntimeCvKind::kChainRg;
        default:
            throw std::runtime_error("Unsupported PSTAT CV kind code: " + std::to_string(code));
    }
}

[[nodiscard]] hpcmd::core::BiasKind bias_kind_from_code(std::uint32_t code) {
    switch (code) {
        case static_cast<std::uint32_t>(hpcmd::core::BiasKind::kOff):
            return hpcmd::core::BiasKind::kOff;
        case static_cast<std::uint32_t>(hpcmd::core::BiasKind::kHarmonic):
            return hpcmd::core::BiasKind::kHarmonic;
        case static_cast<std::uint32_t>(hpcmd::core::BiasKind::kFlatBottom):
            return hpcmd::core::BiasKind::kFlatBottom;
        case static_cast<std::uint32_t>(hpcmd::core::BiasKind::kAbf):
            return hpcmd::core::BiasKind::kAbf;
        default:
            throw std::runtime_error("Unsupported PSTAT bias kind code: " + std::to_string(code));
    }
}

[[nodiscard]] std::string role_name(PstatRole role) {
    switch (role) {
        case PstatRole::kRemdSlot:
            return "remd_slot";
        case PstatRole::kRemdGlobal:
            return "remd_global";
        case PstatRole::kSingle:
        default:
            return "single";
    }
}

[[nodiscard]] PstatRole role_from_name(const std::string& value) {
    const std::string lowered = lowercase(value);
    if (lowered == "remd_slot") {
        return PstatRole::kRemdSlot;
    }
    if (lowered == "remd_global") {
        return PstatRole::kRemdGlobal;
    }
    if (lowered == "single") {
        return PstatRole::kSingle;
    }
    throw std::runtime_error("Unsupported PSTAT role: " + value);
}

[[nodiscard]] const char* pstat_format_name(hpcmd::core::PstatFormatPreference format) noexcept {
    switch (format) {
        case hpcmd::core::PstatFormatPreference::kV1:
            return "v1";
        case hpcmd::core::PstatFormatPreference::kV2:
        default:
            return "v2";
    }
}

[[nodiscard]] hpcmd::core::PstatFormatPreference pstat_format_from_name(const std::string& value) {
    const std::string lowered = lowercase(value);
    if (lowered == "v1" || lowered == "1") {
        return hpcmd::core::PstatFormatPreference::kV1;
    }
    if (lowered == "v2" || lowered == "2") {
        return hpcmd::core::PstatFormatPreference::kV2;
    }
    throw std::runtime_error("Unsupported PSTAT format mode: " + value);
}

[[nodiscard]] const char* pstat_compression_name(hpcmd::core::PstatCompressionCodec codec) noexcept {
    switch (codec) {
        case hpcmd::core::PstatCompressionCodec::kOff:
            return "off";
        case hpcmd::core::PstatCompressionCodec::kLz4:
            return "lz4";
        case hpcmd::core::PstatCompressionCodec::kAuto:
        default:
            return "auto";
    }
}

[[nodiscard]] hpcmd::core::PstatCompressionCodec pstat_compression_from_name(
    const std::string& value) {
    const std::string lowered = lowercase(value);
    if (lowered == "off" || lowered == "none" || lowered == "raw") {
        return hpcmd::core::PstatCompressionCodec::kOff;
    }
    if (lowered == "auto") {
        return hpcmd::core::PstatCompressionCodec::kAuto;
    }
    if (lowered == "lz4") {
        return hpcmd::core::PstatCompressionCodec::kLz4;
    }
    throw std::runtime_error("Unsupported PSTAT compression mode: " + value);
}

[[nodiscard]] bool known_commit_kind(std::uint32_t value) noexcept {
    return value == static_cast<std::uint32_t>(PstatCommitKind::kPeriodic) ||
           value == static_cast<std::uint32_t>(PstatCommitKind::kFinalClose);
}

[[nodiscard]] PstatCommitKind commit_kind_from_u32(std::uint32_t value) {
    switch (value) {
        case static_cast<std::uint32_t>(PstatCommitKind::kPeriodic):
            return PstatCommitKind::kPeriodic;
        case static_cast<std::uint32_t>(PstatCommitKind::kFinalClose):
            return PstatCommitKind::kFinalClose;
        default:
            throw std::runtime_error("Unsupported PSTAT commit kind: " + std::to_string(value));
    }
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

[[nodiscard]] std::string timestamp_utc_now() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t now_time = std::chrono::system_clock::to_time_t(now);
    std::tm utc{};
#ifdef _WIN32
    gmtime_s(&utc, &now_time);
#else
    gmtime_r(&now_time, &utc);
#endif
    std::ostringstream stream;
    stream << std::put_time(&utc, "%Y-%m-%dT%H:%M:%SZ");
    return stream.str();
}

[[nodiscard]] std::array<std::uint32_t, 256> make_crc32_table() {
    std::array<std::uint32_t, 256> table{};
    for (std::uint32_t i = 0; i < table.size(); ++i) {
        std::uint32_t value = i;
        for (std::size_t bit = 0; bit < 8; ++bit) {
            value = (value & 1U) != 0U ? (0xEDB88320U ^ (value >> 1U)) : (value >> 1U);
        }
        table[i] = value;
    }
    return table;
}

[[nodiscard]] std::array<std::uint64_t, 256> make_crc64_table() {
    std::array<std::uint64_t, 256> table{};
    constexpr std::uint64_t polynomial = 0xC96C5795D7870F42ULL;
    for (std::uint64_t i = 0; i < table.size(); ++i) {
        std::uint64_t value = i;
        for (std::size_t bit = 0; bit < 8; ++bit) {
            value = (value & 1ULL) != 0ULL ? (polynomial ^ (value >> 1ULL)) : (value >> 1ULL);
        }
        table[static_cast<std::size_t>(i)] = value;
    }
    return table;
}

[[nodiscard]] std::uint32_t crc32_update_raw(
    std::uint32_t state,
    const void* data,
    std::size_t size) {
    static const auto table = make_crc32_table();
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < size; ++i) {
        state = table[(state ^ bytes[i]) & 0xFFU] ^ (state >> 8U);
    }
    return state;
}

[[nodiscard]] std::uint64_t crc64_update_raw(
    std::uint64_t state,
    const void* data,
    std::size_t size) {
    static const auto table = make_crc64_table();
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < size; ++i) {
        state = table[(state ^ bytes[i]) & 0xFFU] ^ (state >> 8U);
    }
    return state;
}

[[nodiscard]] std::uint32_t crc32_compute(const void* data, std::size_t size) {
    return ~crc32_update_raw(0xFFFFFFFFU, data, size);
}

[[nodiscard]] std::uint64_t crc64_compute(const void* data, std::size_t size) {
    return ~crc64_update_raw(0xFFFFFFFFFFFFFFFFULL, data, size);
}

template <typename T>
[[nodiscard]] T parse_numeric_value(const std::string& text, const std::string& key) {
    const std::string needle = "\"" + key + "\"";
    const auto key_pos = text.find(needle);
    if (key_pos == std::string::npos) {
        throw std::runtime_error("PSTAT header is missing key: " + key);
    }
    const auto colon = text.find(':', key_pos + needle.size());
    if (colon == std::string::npos) {
        throw std::runtime_error("PSTAT header key has no value: " + key);
    }
    std::size_t begin = colon + 1;
    while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin])) != 0) {
        ++begin;
    }
    std::size_t end = begin;
    while (end < text.size()) {
        const char ch = text[end];
        if (std::isdigit(static_cast<unsigned char>(ch)) == 0 &&
            ch != '-' &&
            ch != '+' &&
            ch != '.' &&
            ch != 'e' &&
            ch != 'E') {
            break;
        }
        ++end;
    }
    const std::string token = trim(text.substr(begin, end - begin));
    if constexpr (std::is_same_v<T, std::uint64_t> || std::is_same_v<T, std::size_t>) {
        return static_cast<T>(std::stoull(token));
    } else if constexpr (std::is_same_v<T, std::uint32_t>) {
        return static_cast<T>(std::stoul(token));
    } else {
        return static_cast<T>(std::stod(token));
    }
}

[[nodiscard]] bool has_json_key(const std::string& text, const std::string& key) {
    return text.find("\"" + key + "\"") != std::string::npos;
}

[[nodiscard]] std::string parse_string_value(const std::string& text, const std::string& key) {
    const std::string needle = "\"" + key + "\"";
    const auto key_pos = text.find(needle);
    if (key_pos == std::string::npos) {
        throw std::runtime_error("PSTAT header is missing key: " + key);
    }
    const auto colon = text.find(':', key_pos + needle.size());
    if (colon == std::string::npos) {
        throw std::runtime_error("PSTAT header key has no value: " + key);
    }
    const auto first_quote = text.find('"', colon + 1);
    if (first_quote == std::string::npos) {
        throw std::runtime_error("PSTAT header key is not a string: " + key);
    }
    std::string value;
    bool escaping = false;
    for (std::size_t i = first_quote + 1; i < text.size(); ++i) {
        const char ch = text[i];
        if (escaping) {
            switch (ch) {
                case '\\':
                case '"':
                case '/':
                    value += ch;
                    break;
                case 'n':
                    value += '\n';
                    break;
                case 'r':
                    value += '\r';
                    break;
                case 't':
                    value += '\t';
                    break;
                default:
                    value += ch;
                    break;
            }
            escaping = false;
            continue;
        }
        if (ch == '\\') {
            escaping = true;
            continue;
        }
        if (ch == '"') {
            return value;
        }
        value += ch;
    }
    throw std::runtime_error("PSTAT header string is unterminated: " + key);
}

[[nodiscard]] std::string extract_array_value(const std::string& text, const std::string& key) {
    const std::string needle = "\"" + key + "\"";
    const auto key_pos = text.find(needle);
    if (key_pos == std::string::npos) {
        throw std::runtime_error("PSTAT header is missing key: " + key);
    }
    const auto array_begin = text.find('[', key_pos + needle.size());
    if (array_begin == std::string::npos) {
        throw std::runtime_error("PSTAT header array is malformed: " + key);
    }
    std::size_t depth = 0;
    for (std::size_t i = array_begin; i < text.size(); ++i) {
        if (text[i] == '[') {
            ++depth;
        } else if (text[i] == ']') {
            --depth;
            if (depth == 0) {
                return text.substr(array_begin, i - array_begin + 1);
            }
        }
    }
    throw std::runtime_error("PSTAT header array is unterminated: " + key);
}

[[nodiscard]] std::vector<double> parse_double_array_value(
    const std::string& text,
    const std::string& key) {
    const std::string array_text = extract_array_value(text, key);
    std::vector<double> values;
    std::size_t pos = 1;
    while (pos + 1 < array_text.size()) {
        while (pos < array_text.size() &&
               std::isspace(static_cast<unsigned char>(array_text[pos])) != 0) {
            ++pos;
        }
        if (pos >= array_text.size() || array_text[pos] == ']') {
            break;
        }
        std::size_t end = pos;
        while (end < array_text.size()) {
            const char ch = array_text[end];
            if ((ch >= '0' && ch <= '9') || ch == '-' || ch == '+' ||
                ch == '.' || ch == 'e' || ch == 'E') {
                ++end;
                continue;
            }
            break;
        }
        values.push_back(std::stod(array_text.substr(pos, end - pos)));
        pos = end;
        while (pos < array_text.size() &&
               (std::isspace(static_cast<unsigned char>(array_text[pos])) != 0 ||
                array_text[pos] == ',')) {
            ++pos;
        }
    }
    return values;
}

[[nodiscard]] std::string build_header_json(
    const PstatHeader& header,
    std::uint64_t header_region_bytes) {
    std::ostringstream output;
    output << "{\n";
    output << "  \"format\": \"PROMETHEUS_STATISTICS\",\n";
    output << "  \"version\": " << header.version << ",\n";
    output << "  \"endianness\": \"little\",\n";
    output << "  \"header_region_bytes\": " << header_region_bytes << ",\n";
    output << "  \"payload_alignment_bytes\": " << header.payload_alignment_bytes << ",\n";
    output << "  \"record_alignment_bytes\": " << header.record_alignment_bytes << ",\n";
    output << "  \"pstat_format\": \"" << pstat_format_name(header.storage.format) << "\",\n";
    output << "  \"pstat_compression\": \"" << pstat_compression_name(header.storage.compression) << "\",\n";
    output << "  \"abf_window_id\": " << header.storage.abf_window_id << ",\n";
    output << "  \"abf_window_count\": " << header.storage.abf_window_count << ",\n";
    output << "  \"abf_window_label\": \"" << json_escape(header.storage.abf_window_label) << "\",\n";
    output << "  \"role\": \"" << role_name(header.role) << "\",\n";
    if (header.slot_index.has_value()) {
        output << "  \"slot_index\": " << *header.slot_index << ",\n";
    }
    output << "  \"model_name\": \"" << json_escape(header.model_name) << "\",\n";
    output << "  \"model_fingerprint_u64\": " << header.model_fingerprint_u64 << ",\n";
    output << "  \"forcefield_id\": \"" << json_escape(header.forcefield_id) << "\",\n";
    output << "  \"forcefield_hash\": \"" << json_escape(header.forcefield_hash) << "\",\n";
    output << "  \"forcefield_source\": \"" << json_escape(header.forcefield_source) << "\",\n";
    output << "  \"build\": \"" << json_escape(header.build) << "\",\n";
    output << "  \"command\": \"" << json_escape(header.command) << "\",\n";
    output << "  \"timestep_fs\": " << std::setprecision(17) << header.timestep_fs << ",\n";
    output << "  \"checkpoint_interval_steps\": " << header.checkpoint_interval_steps << ",\n";
    output << "  \"thermo_sample_interval\": " << header.thermo_sample_interval << ",\n";
    output << "  \"replicas\": " << header.replicas << ",\n";
    output << "  \"temperatures_k\": [";
    for (std::size_t i = 0; i < header.temperatures_k.size(); ++i) {
        if (i != 0) {
            output << ", ";
        }
        output << std::setprecision(17) << header.temperatures_k[i];
    }
    output << "],\n";
    output << "  \"exchange_mode\": \"" << json_escape(header.exchange_mode) << "\",\n";
    output << "  \"created_at_utc\": \"" << json_escape(header.created_at_utc) << "\"\n";
    output << "}\n";
    return output.str();
}

[[nodiscard]] PstatHeader finalize_header_region(PstatHeader header) {
    std::uint64_t header_region_bytes = 0;
    for (;;) {
        const std::string json = build_header_json(header, header_region_bytes);
        const std::uint64_t padded_total =
            round_up_u64(8U + static_cast<std::uint64_t>(json.size()), kPstatPayloadAlignmentBytes);
        const std::uint64_t next_header_region = padded_total - 8U;
        if (next_header_region == header_region_bytes && json.size() <= next_header_region) {
            header.header_region_bytes = header_region_bytes;
            header.raw_json = json;
            return header;
        }
        header_region_bytes = next_header_region;
    }
}

[[nodiscard]] PstatHeader parse_pstat_header_text(
    const std::string& json_text,
    std::uint64_t header_region_bytes) {
    PstatHeader header;
    header.version = parse_numeric_value<std::uint32_t>(json_text, "version");
    header.header_region_bytes = header_region_bytes;
    header.payload_alignment_bytes =
        parse_numeric_value<std::uint32_t>(json_text, "payload_alignment_bytes");
    header.record_alignment_bytes =
        parse_numeric_value<std::uint32_t>(json_text, "record_alignment_bytes");
    if (has_json_key(json_text, "pstat_format")) {
        header.storage.format = pstat_format_from_name(parse_string_value(json_text, "pstat_format"));
    } else {
        header.storage.format = header.version >= kPstatVersion
            ? hpcmd::core::PstatFormatPreference::kV2
            : hpcmd::core::PstatFormatPreference::kV1;
    }
    if (has_json_key(json_text, "pstat_compression")) {
        header.storage.compression =
            pstat_compression_from_name(parse_string_value(json_text, "pstat_compression"));
    } else {
        header.storage.compression = hpcmd::core::PstatCompressionCodec::kOff;
    }
    if (has_json_key(json_text, "abf_window_id")) {
        header.storage.abf_window_id = parse_numeric_value<std::size_t>(json_text, "abf_window_id");
    }
    if (has_json_key(json_text, "abf_window_count")) {
        header.storage.abf_window_count = parse_numeric_value<std::size_t>(json_text, "abf_window_count");
    }
    if (header.storage.abf_window_count == 0U) {
        header.storage.abf_window_count = 1U;
    }
    if (has_json_key(json_text, "abf_window_label")) {
        header.storage.abf_window_label = parse_string_value(json_text, "abf_window_label");
    }
    header.role = role_from_name(parse_string_value(json_text, "role"));
    if (has_json_key(json_text, "slot_index")) {
        header.slot_index = parse_numeric_value<std::size_t>(json_text, "slot_index");
    }
    header.model_name = parse_string_value(json_text, "model_name");
    header.model_fingerprint_u64 =
        parse_numeric_value<std::uint64_t>(json_text, "model_fingerprint_u64");
    if (has_json_key(json_text, "forcefield_id")) {
        header.forcefield_id = parse_string_value(json_text, "forcefield_id");
    }
    if (has_json_key(json_text, "forcefield_hash")) {
        header.forcefield_hash = parse_string_value(json_text, "forcefield_hash");
    }
    if (has_json_key(json_text, "forcefield_source")) {
        header.forcefield_source = parse_string_value(json_text, "forcefield_source");
    }
    header.build = parse_string_value(json_text, "build");
    header.command = parse_string_value(json_text, "command");
    header.timestep_fs = parse_numeric_value<double>(json_text, "timestep_fs");
    header.checkpoint_interval_steps =
        parse_numeric_value<std::size_t>(json_text, "checkpoint_interval_steps");
    header.thermo_sample_interval =
        parse_numeric_value<std::size_t>(json_text, "thermo_sample_interval");
    header.replicas = parse_numeric_value<std::size_t>(json_text, "replicas");
    header.temperatures_k = parse_double_array_value(json_text, "temperatures_k");
    header.exchange_mode = parse_string_value(json_text, "exchange_mode");
    header.created_at_utc = parse_string_value(json_text, "created_at_utc");
    header.raw_json = json_text;
    return header;
}

template <typename T>
void read_pod_at(
    std::ifstream& input,
    std::uint64_t offset,
    T& value,
    const std::filesystem::path& path) {
    input.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    input.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!input) {
        throw std::runtime_error("Failed while reading PSTAT file: " + path.string());
    }
}

[[nodiscard]] std::uint64_t file_size_bytes(const std::filesystem::path& path) {
    return std::filesystem::exists(path)
        ? static_cast<std::uint64_t>(std::filesystem::file_size(path))
        : 0U;
}

[[nodiscard]] FILE* open_binary_file(const std::filesystem::path& path, bool append_existing) {
#ifdef _WIN32
    const wchar_t* mode = append_existing ? L"r+b" : L"w+b";
    return _wfopen(path.c_str(), mode);
#else
    return std::fopen(path.c_str(), append_existing ? "r+b" : "w+b");
#endif
}

void file_write_exact(
    FILE* file,
    const void* data,
    std::size_t size,
    const std::filesystem::path& path) {
    if (size == 0U) {
        return;
    }
    if (std::fwrite(data, 1U, size, file) != size) {
        throw std::runtime_error("Failed while writing PSTAT file: " + path.string());
    }
}

[[nodiscard]] std::uint64_t file_tell(FILE* file, const std::filesystem::path& path) {
#ifdef _WIN32
    const auto position = _ftelli64(file);
#else
    const auto position = ftello(file);
#endif
    if (position < 0) {
        throw std::runtime_error("Failed while querying PSTAT position: " + path.string());
    }
    return static_cast<std::uint64_t>(position);
}

void file_seek(
    FILE* file,
    std::uint64_t offset,
    int origin,
    const std::filesystem::path& path) {
#ifdef _WIN32
    const int rc = _fseeki64(file, static_cast<__int64>(offset), origin);
#else
    const int rc = fseeko(file, static_cast<off_t>(offset), origin);
#endif
    if (rc != 0) {
        throw std::runtime_error("Failed while seeking PSTAT file: " + path.string());
    }
}

void file_flush(FILE* file, const std::filesystem::path& path) {
    if (std::fflush(file) != 0) {
        throw std::runtime_error("Failed while flushing PSTAT file: " + path.string());
    }
}

void file_flush_durable(FILE* file, const std::filesystem::path& path) {
    file_flush(file, path);
#ifdef _WIN32
    const int fd = _fileno(file);
    if (fd < 0 || _commit(fd) != 0) {
        throw std::runtime_error("Failed while durably flushing PSTAT file: " + path.string());
    }
#else
    const int fd = fileno(file);
    if (fd < 0 || fsync(fd) != 0) {
        throw std::runtime_error("Failed while durably flushing PSTAT file: " + path.string());
    }
#endif
}

void resize_file_to(const std::filesystem::path& path, std::uint64_t size_bytes) {
    std::error_code error;
    std::filesystem::resize_file(path, size_bytes, error);
    if (error) {
        throw std::runtime_error(
            "Failed to resize PSTAT file: " + path.string() + " (" + error.message() + ")");
    }
}

[[nodiscard]] PstatRecordPrefix make_prefix(
    std::uint32_t record_type,
    std::uint32_t flags,
    std::uint64_t total_bytes,
    std::uint64_t payload_bytes,
    std::uint64_t sequence_id,
    std::uint64_t payload_crc64) {
    PstatRecordPrefix prefix{};
    std::memcpy(prefix.magic, kRecordMagic.data(), kRecordMagic.size());
    prefix.record_type = record_type;
    prefix.flags = flags;
    prefix.total_bytes = total_bytes;
    prefix.payload_bytes = payload_bytes;
    prefix.sequence_id = sequence_id;
    prefix.payload_crc64 = payload_crc64;
    prefix.header_crc32 = 0U;
    prefix.header_crc32 = crc32_compute(&prefix, sizeof(prefix));
    return prefix;
}

[[nodiscard]] PstatRecordTrailer make_trailer(
    std::uint32_t record_type,
    std::uint64_t total_bytes,
    std::uint64_t payload_crc64) {
    PstatRecordTrailer trailer{};
    std::memcpy(trailer.magic, kRecordMagic.data(), kRecordMagic.size());
    trailer.record_type = record_type;
    trailer.total_bytes = total_bytes;
    trailer.payload_crc64 = payload_crc64;
    return trailer;
}

[[nodiscard]] bool magic_matches(const char* value) {
    return std::memcmp(value, kRecordMagic.data(), kRecordMagic.size()) == 0;
}

[[nodiscard]] bool verify_prefix_crc(const PstatRecordPrefix& prefix) {
    PstatRecordPrefix copy = prefix;
    const std::uint32_t expected = copy.header_crc32;
    copy.header_crc32 = 0U;
    return crc32_compute(&copy, sizeof(copy)) == expected;
}

// Absolute 1e-9 near zero, relative 1e-12 above 1000: a time of 1e9 ps (1 ms) has a double
// resolution of about 1e-7 ps, finer than any absolute tolerance could follow.
[[nodiscard]] bool nearly_equal(double lhs, double rhs) {
    return std::abs(lhs - rhs) <= std::max(1.0e-9, 1.0e-12 * std::max(std::abs(lhs), std::abs(rhs)));
}

[[nodiscard]] std::uint32_t exchange_parity_code(hpcmd::remd::ExchangeParity parity) noexcept {
    return parity == hpcmd::remd::ExchangeParity::kOdd ? 1U : 0U;
}

[[nodiscard]] hpcmd::remd::ExchangeParity exchange_parity_from_code(std::uint32_t code) {
    switch (code) {
        case 0U:
            return hpcmd::remd::ExchangeParity::kEven;
        case 1U:
            return hpcmd::remd::ExchangeParity::kOdd;
        default:
            throw std::runtime_error("Unsupported PSTAT exchange parity code: " + std::to_string(code));
    }
}

[[nodiscard]] std::uint64_t exchange_axis_code(hpcmd::remd::ExchangeAxis axis) noexcept {
    return axis == hpcmd::remd::ExchangeAxis::kHamiltonian ? 1ULL : 0ULL;
}

[[nodiscard]] hpcmd::remd::ExchangeAxis exchange_axis_from_code(std::uint64_t code) noexcept {
    return code == 1ULL ? hpcmd::remd::ExchangeAxis::kHamiltonian
                        : hpcmd::remd::ExchangeAxis::kTemperature;
}

[[nodiscard]] PstatHeader read_pstat_header_internal(
    const std::filesystem::path& path,
    std::uint64_t* payload_begin_offset = nullptr) {
    const std::uint64_t file_size = file_size_bytes(path);
    if (file_size < 8U) {
        throw std::runtime_error("PSTAT file is too small: " + path.string());
    }
    std::ifstream input(path, std::ios::binary);
    if (!input.is_open()) {
        throw std::runtime_error("Unable to open PSTAT file: " + path.string());
    }
    std::uint64_t header_region_bytes = 0;
    read_pod_at(input, 0, header_region_bytes, path);
    if (file_size < 8U + header_region_bytes) {
        throw std::runtime_error("PSTAT header region is truncated: " + path.string());
    }
    std::string header_region(static_cast<std::size_t>(header_region_bytes), '\0');
    input.seekg(8, std::ios::beg);
    input.read(header_region.data(), static_cast<std::streamsize>(header_region.size()));
    if (!input) {
        throw std::runtime_error("Failed while reading PSTAT header region: " + path.string());
    }
    const std::string json_text = trim_trailing_spaces(header_region);
    if (parse_string_value(json_text, "format") != "PROMETHEUS_STATISTICS") {
        throw std::runtime_error("Input file is not a PROMETHEUS statistics file: " + path.string());
    }
    PstatHeader header = parse_pstat_header_text(json_text, header_region_bytes);
    if (payload_begin_offset != nullptr) {
        *payload_begin_offset = 8U + header_region_bytes;
    }
    return header;
}

void write_header_region(FILE* file, const PstatHeader& header, const std::filesystem::path& path) {
    const std::uint64_t header_region_bytes = header.header_region_bytes;
    file_write_exact(file, &header_region_bytes, sizeof(header_region_bytes), path);
    std::string padded = header.raw_json;
    padded.resize(static_cast<std::size_t>(header_region_bytes), ' ');
    file_write_exact(file, padded.data(), padded.size(), path);
    file_flush(file, path);
}

[[nodiscard]] std::string build_resource_report_json(const hpcmd::app::ResourceReport& report) {
    std::ostringstream output;
    output << "{\n";
    output << "  \"started_at\": \"" << json_escape(report.started_at) << "\",\n";
    output << "  \"finished_at\": \"" << json_escape(report.finished_at) << "\",\n";
    output << "  \"command\": \"" << json_escape(report.command) << "\",\n";
    output << "  \"status\": \"" << json_escape(report.status) << "\",\n";
    output << "  \"exit_code\": " << report.exit_code << ",\n";
    output << "  \"process_id\": " << report.process_id << ",\n";
    output << "  \"model_source\": \"" << json_escape(report.model_source) << "\",\n";
    output << "  \"output_directory\": \"" << json_escape(report.output_directory) << "\",\n";
    output << "  \"note\": \"" << json_escape(report.note) << "\",\n";
    output << "  \"particle_count\": " << report.particle_count << ",\n";
    output << "  \"chain_count\": " << report.chain_count << ",\n";
    output << "  \"bond_count\": " << report.bond_count << ",\n";
    output << "  \"replicas\": " << report.replicas << ",\n";
    output << "  \"iterations\": " << report.iterations << ",\n";
    output << "  \"warmup_steps\": " << report.warmup_steps << ",\n";
    output << "  \"minimize_steps\": " << report.minimize_steps << ",\n";
    output << "  \"worker_threads\": " << report.worker_threads << ",\n";
    output << "  \"threads_per_replica\": " << report.threads_per_replica << ",\n";
    output << "  \"team_threads\": " << report.team_threads << ",\n";
    output << "  \"active_replicas\": " << report.active_replicas << ",\n";
    output << "  \"waves\": " << report.waves << ",\n";
    output << "  \"logical_cores\": " << report.logical_cores << ",\n";
    output << "  \"numa_domains\": " << report.numa_domains << ",\n";
    output << "  \"numa_supported\": " << (report.numa_supported ? "true" : "false") << ",\n";
    output << "  \"affinity_supported\": " << (report.affinity_supported ? "true" : "false") << ",\n";
    output << "  \"wall_seconds\": " << std::setprecision(17) << report.wall_seconds << ",\n";
    output << "  \"cpu_seconds\": " << std::setprecision(17) << report.cpu_seconds << ",\n";
    output << "  \"average_cpu_cores\": " << std::setprecision(17) << report.average_cpu_cores << ",\n";
    output << "  \"rss_start_mb\": " << std::setprecision(17) << report.rss_start_mb << ",\n";
    output << "  \"rss_end_mb\": " << std::setprecision(17) << report.rss_end_mb << ",\n";
    output << "  \"rss_peak_mb\": " << std::setprecision(17) << report.rss_peak_mb << ",\n";
    output << "  \"simulated_ns\": " << std::setprecision(17) << report.simulated_ns << ",\n";
    output << "  \"ns_per_day\": " << std::setprecision(17) << report.ns_per_day << ",\n";
    output << "  \"force_total_seconds\": " << std::setprecision(17) << report.force_total_seconds << ",\n";
    output << "  \"force_core_seconds\": " << std::setprecision(17) << report.force_core_seconds << ",\n";
    output << "  \"pairlist_seconds\": " << std::setprecision(17) << report.pairlist_seconds << ",\n";
    output << "  \"pairlist_window_seconds\": " << std::setprecision(17) << report.pairlist_window_seconds << ",\n";
    output << "  \"pairlist_max_seconds\": " << std::setprecision(17) << report.pairlist_max_seconds << ",\n";
    output << "  \"pairlist_rebuilds\": " << report.pairlist_rebuilds << ",\n";
    output << "  \"pairlist_check_seconds\": " << std::setprecision(17) << report.pairlist_check_seconds << ",\n";
    output << "  \"pairlist_rebuild_seconds\": " << std::setprecision(17) << report.pairlist_rebuild_seconds << ",\n";
    output << "  \"pairlist_cell_seconds\": " << std::setprecision(17) << report.pairlist_cell_seconds << ",\n";
    output << "  \"pairlist_scan_seconds\": " << std::setprecision(17) << report.pairlist_scan_seconds << ",\n";
    output << "  \"pairlist_finalize_seconds\": " << std::setprecision(17) << report.pairlist_finalize_seconds << ",\n";
    output << "  \"pairlist_sort_seconds\": " << std::setprecision(17) << report.pairlist_sort_seconds << ",\n";
    output << "  \"pairlist_max_displacement_nm\": " << std::setprecision(17) << report.pairlist_max_displacement_nm << ",\n";
    output << "  \"pairlist_skin_nm\": " << std::setprecision(17) << report.pairlist_skin_nm << ",\n";
    output << "  \"bond_force_seconds\": " << std::setprecision(17) << report.bond_force_seconds << ",\n";
    output << "  \"nonbonded_force_seconds\": " << std::setprecision(17) << report.nonbonded_force_seconds << ",\n";
    output << "  \"hps_force_seconds\": " << std::setprecision(17) << report.hps_force_seconds << ",\n";
    output << "  \"debye_force_seconds\": " << std::setprecision(17) << report.debye_force_seconds << ",\n";
    output << "  \"force_reduce_seconds\": " << std::setprecision(17) << report.force_reduce_seconds << ",\n";
    output << "  \"integrator_seconds\": " << std::setprecision(17) << report.integrator_seconds << ",\n";
    output << "  \"thermostat_seconds\": " << std::setprecision(17) << report.thermostat_seconds << ",\n";
    output << "  \"force_prepare_seconds\": " << std::setprecision(17) << report.force_prepare_seconds << ",\n";
    output << "  \"force_zero_seconds\": " << std::setprecision(17) << report.force_zero_seconds << ",\n";
    output << "  \"barrier_seconds\": " << std::setprecision(17) << report.barrier_seconds << ",\n";
    output << "  \"finite_check_seconds\": " << std::setprecision(17) << report.finite_check_seconds << ",\n";
    output << "  \"energy_refresh_seconds\": " << std::setprecision(17) << report.energy_refresh_seconds << ",\n";
    output << "  \"pairs_per_second\": " << std::setprecision(17) << report.pairs_per_second << ",\n";
    output << "  \"avg_pair_task_imbalance_ratio\": " << std::setprecision(17)
           << report.avg_pair_task_imbalance_ratio << ",\n";
    output << "  \"max_pair_task_imbalance_ratio\": " << std::setprecision(17)
           << report.max_pair_task_imbalance_ratio << ",\n";
    output << "  \"max_dense_pair_fraction\": " << std::setprecision(17)
           << report.max_dense_pair_fraction << ",\n";
    output << "  \"local_force_buffer_mb\": " << std::setprecision(17)
           << report.local_force_buffer_mb << ",\n";
    output << "  \"force_samples\": " << report.force_samples << ",\n";
    output << "  \"evaluated_pairs\": " << report.evaluated_pairs << ",\n";
    output << "  \"remd_segment_wall_seconds\": " << std::setprecision(17)
           << report.remd_segment_wall_seconds << ",\n";
    output << "  \"remd_replica_work_seconds\": " << std::setprecision(17)
           << report.remd_replica_work_seconds << ",\n";
    output << "  \"remd_wave_idle_seconds\": " << std::setprecision(17)
           << report.remd_wave_idle_seconds << ",\n";
    output << "  \"remd_wave_idle_fraction\": " << std::setprecision(17)
           << report.remd_wave_idle_fraction << ",\n";
    output << "  \"remd_exchange_wall_seconds\": " << std::setprecision(17)
           << report.remd_exchange_wall_seconds << ",\n";
    output << "  \"remd_exchange_energy_only_seconds\": " << std::setprecision(17)
           << report.remd_exchange_energy_only_seconds << ",\n";
    output << "  \"remd_matrix_wall_seconds\": " << std::setprecision(17)
           << report.remd_matrix_wall_seconds << ",\n";
    output << "  \"remd_matrix_energy_only_seconds\": " << std::setprecision(17)
           << report.remd_matrix_energy_only_seconds << ",\n";
    output << "  \"remd_exchange_energy_evaluations\": "
           << report.remd_exchange_energy_evaluations << ",\n";
    output << "  \"remd_matrix_energy_evaluations\": "
           << report.remd_matrix_energy_evaluations << ",\n";
    output << "  \"remd_matrix_blocks\": " << report.remd_matrix_blocks << "\n";
    output << "}\n";
    return output.str();
}

void write_blob_record(
    FILE* file,
    const std::filesystem::path& path,
    std::uint32_t record_type,
    std::uint32_t flags,
    std::uint64_t sequence_id,
    const void* payload,
    std::size_t payload_bytes) {
    const std::uint64_t payload_crc = crc64_compute(payload, payload_bytes);
    const std::uint64_t total_bytes = round_up_u64(
        sizeof(PstatRecordPrefix) + static_cast<std::uint64_t>(payload_bytes) + sizeof(PstatRecordTrailer),
        kPstatRecordAlignmentBytes);
    const std::uint64_t padding_bytes =
        total_bytes - sizeof(PstatRecordPrefix) - static_cast<std::uint64_t>(payload_bytes) - sizeof(PstatRecordTrailer);
    const PstatRecordPrefix prefix =
        make_prefix(record_type, flags, total_bytes, payload_bytes, sequence_id, payload_crc);
    const PstatRecordTrailer trailer = make_trailer(record_type, total_bytes, payload_crc);
    file_write_exact(file, &prefix, sizeof(prefix), path);
    file_write_exact(file, payload, payload_bytes, path);
    if (padding_bytes > 0U) {
        std::vector<char> padding(static_cast<std::size_t>(padding_bytes), '\0');
        file_write_exact(file, padding.data(), padding.size(), path);
    }
    file_write_exact(file, &trailer, sizeof(trailer), path);
}

void append_blob_record_to_vector(
    std::vector<char>& output,
    std::uint32_t record_type,
    std::uint32_t flags,
    std::uint64_t sequence_id,
    const void* payload,
    std::size_t payload_bytes) {
    const std::uint64_t payload_crc = crc64_compute(payload, payload_bytes);
    const std::uint64_t total_bytes = round_up_u64(
        sizeof(PstatRecordPrefix) + static_cast<std::uint64_t>(payload_bytes) + sizeof(PstatRecordTrailer),
        kPstatRecordAlignmentBytes);
    const std::uint64_t padding_bytes =
        total_bytes - sizeof(PstatRecordPrefix) - static_cast<std::uint64_t>(payload_bytes) - sizeof(PstatRecordTrailer);
    const PstatRecordPrefix prefix =
        make_prefix(record_type, flags, total_bytes, payload_bytes, sequence_id, payload_crc);
    const PstatRecordTrailer trailer = make_trailer(record_type, total_bytes, payload_crc);

    const std::size_t begin = output.size();
    output.resize(begin + static_cast<std::size_t>(total_bytes), '\0');
    char* cursor = output.data() + begin;
    std::memcpy(cursor, &prefix, sizeof(prefix));
    cursor += sizeof(prefix);
    if (payload_bytes > 0U) {
        std::memcpy(cursor, payload, payload_bytes);
    }
    cursor += payload_bytes + static_cast<std::size_t>(padding_bytes);
    std::memcpy(cursor, &trailer, sizeof(trailer));
}

[[nodiscard]] std::vector<char> read_record_payload(
    std::ifstream& input,
    const std::filesystem::path& path,
    std::uint64_t offset,
    const PstatRecordPrefix& prefix) {
    if (prefix.total_bytes <
        sizeof(PstatRecordPrefix) + prefix.payload_bytes + sizeof(PstatRecordTrailer)) {
        throw std::runtime_error("PSTAT record size is invalid: " + path.string());
    }
    std::vector<char> payload(static_cast<std::size_t>(prefix.payload_bytes), '\0');
    input.seekg(static_cast<std::streamoff>(offset + sizeof(PstatRecordPrefix)), std::ios::beg);
    input.read(payload.data(), static_cast<std::streamsize>(payload.size()));
    if (!input) {
        throw std::runtime_error("PSTAT payload is truncated: " + path.string());
    }
    if (crc64_compute(payload.data(), payload.size()) != prefix.payload_crc64) {
        throw std::runtime_error("PSTAT payload CRC mismatch: " + path.string());
    }

    PstatRecordTrailer trailer{};
    read_pod_at(input, offset + prefix.total_bytes - sizeof(PstatRecordTrailer), trailer, path);
    if (!magic_matches(trailer.magic) ||
        trailer.record_type != prefix.record_type ||
        trailer.total_bytes != prefix.total_bytes ||
        trailer.payload_crc64 != prefix.payload_crc64) {
        throw std::runtime_error("PSTAT trailer mismatch: " + path.string());
    }
    return payload;
}

[[nodiscard]] bool chunk_magic_matches(const char* value) {
    return std::memcmp(value, kChunkMagic.data(), kChunkMagic.size()) == 0;
}

[[nodiscard]] std::vector<char> decode_chunk_uncompressed_payload(
    const PstatChunkPayloadHeader& header,
    const char* stored,
    const std::filesystem::path& path) {
    if (!chunk_magic_matches(header.magic)) {
        throw std::runtime_error("PSTAT chunk header magic mismatch: " + path.string());
    }
    const auto stored_size = static_cast<std::size_t>(header.stored_bytes);
    if (crc64_compute(stored, stored_size) != header.stored_crc64) {
        throw std::runtime_error("PSTAT chunk stored payload CRC mismatch: " + path.string());
    }

    std::vector<char> uncompressed(static_cast<std::size_t>(header.uncompressed_bytes), '\0');
    if (header.codec == kChunkCodecRaw) {
        if (header.stored_bytes != header.uncompressed_bytes) {
            throw std::runtime_error("PSTAT raw chunk byte counts disagree: " + path.string());
        }
        std::memcpy(uncompressed.data(), stored, uncompressed.size());
    } else if (header.codec == kChunkCodecLz4) {
        if (header.uncompressed_bytes > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) ||
            header.stored_bytes > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error("PSTAT LZ4 chunk is too large for decoder: " + path.string());
        }
        const int decoded = LZ4_decompress_safe(
            stored,
            uncompressed.data(),
            static_cast<int>(header.stored_bytes),
            static_cast<int>(header.uncompressed_bytes));
        if (decoded < 0 || static_cast<std::uint64_t>(decoded) != header.uncompressed_bytes) {
            throw std::runtime_error("PSTAT LZ4 chunk decompression failed: " + path.string());
        }
    } else {
        throw std::runtime_error("Unsupported PSTAT chunk codec: " + std::to_string(header.codec));
    }
    if (crc64_compute(uncompressed.data(), uncompressed.size()) != header.uncompressed_crc64) {
        throw std::runtime_error("PSTAT chunk uncompressed CRC mismatch: " + path.string());
    }
    return uncompressed;
}

[[nodiscard]] std::optional<PstatCommitMetadata> read_commit_record_at(
    const std::filesystem::path& path,
    std::uint64_t record_offset,
    std::uint64_t payload_begin_offset) {
    const std::uint64_t file_size = file_size_bytes(path);
    if (record_offset < payload_begin_offset ||
        record_offset + sizeof(PstatRecordPrefix) + sizeof(PstatCommitPayload) + sizeof(PstatRecordTrailer) > file_size) {
        return std::nullopt;
    }

    std::ifstream input(path, std::ios::binary);
    if (!input.is_open()) {
        throw std::runtime_error("Unable to open PSTAT file: " + path.string());
    }

    PstatRecordPrefix prefix{};
    read_pod_at(input, record_offset, prefix, path);
    if (!magic_matches(prefix.magic) ||
        prefix.record_type != kRecordTypeCommit ||
        (prefix.payload_bytes != sizeof(PstatCommitPayload) &&
         prefix.payload_bytes != sizeof(PstatCommitPayloadV2)) ||
        prefix.total_bytes < sizeof(PstatRecordPrefix) + prefix.payload_bytes + sizeof(PstatRecordTrailer) ||
        record_offset + prefix.total_bytes > file_size ||
        !verify_prefix_crc(prefix)) {
        return std::nullopt;
    }

    std::vector<char> payload_bytes(static_cast<std::size_t>(prefix.payload_bytes), '\0');
    input.seekg(static_cast<std::streamoff>(record_offset + sizeof(PstatRecordPrefix)), std::ios::beg);
    input.read(payload_bytes.data(), static_cast<std::streamsize>(payload_bytes.size()));
    if (!input || crc64_compute(payload_bytes.data(), payload_bytes.size()) != prefix.payload_crc64) {
        return std::nullopt;
    }

    PstatRecordTrailer trailer{};
    read_pod_at(
        input,
        record_offset + prefix.total_bytes - sizeof(PstatRecordTrailer),
        trailer,
        path);
    if (!magic_matches(trailer.magic) ||
        trailer.record_type != prefix.record_type ||
        trailer.total_bytes != prefix.total_bytes ||
        trailer.payload_crc64 != prefix.payload_crc64) {
        return std::nullopt;
    }

    PstatCommitMetadata commit{};
    if (prefix.payload_bytes == sizeof(PstatCommitPayloadV2)) {
        PstatCommitPayloadV2 payload{};
        std::memcpy(&payload, payload_bytes.data(), sizeof(payload));
        if (payload.payload_version != 2U) {
            return std::nullopt;
        }
        commit.commit_index = static_cast<std::size_t>(payload.commit_index);
        commit.thermo_samples_committed = static_cast<std::size_t>(payload.thermo_samples_committed);
        commit.exchange_attempts_committed = static_cast<std::size_t>(payload.exchange_attempts_committed);
        commit.resource_reports_committed = static_cast<std::size_t>(payload.resource_reports_committed);
        commit.reduced_potentials_committed = static_cast<std::size_t>(payload.reduced_potentials_committed);
        commit.reduced_potential_matrix_blocks_committed =
            static_cast<std::size_t>(payload.reduced_potential_matrix_blocks_committed);
        commit.force_term_samples_committed = static_cast<std::size_t>(payload.force_term_samples_committed);
        commit.alchemical_samples_committed = static_cast<std::size_t>(payload.alchemical_samples_committed);
        commit.cv_samples_committed = static_cast<std::size_t>(payload.cv_samples_committed);
        commit.bias_states_committed = static_cast<std::size_t>(payload.bias_states_committed);
        commit.abf_bin_states_committed = static_cast<std::size_t>(payload.abf_bin_states_committed);
        commit.chunks_committed = static_cast<std::size_t>(payload.chunks_committed);
        commit.chunk_uncompressed_bytes_committed = payload.chunk_uncompressed_bytes_committed;
        commit.chunk_stored_bytes_committed = payload.chunk_stored_bytes_committed;
        commit.warmup_steps_completed = static_cast<std::size_t>(payload.warmup_steps_completed);
        commit.production_steps_completed = static_cast<std::size_t>(payload.production_steps_completed);
        commit.iterations_completed = static_cast<std::size_t>(payload.iterations_completed);
        commit.time_ps = payload.time_ps;
        commit.replica_slot = static_cast<std::size_t>(payload.replica_slot);
        commit.temperature_index = static_cast<std::size_t>(payload.temperature_index);
        commit.walker_id = static_cast<std::size_t>(payload.walker_id);
        commit.target_temperature_k = payload.target_temperature_k;
        commit.previous_commit_offset = payload.previous_commit_offset;
        if (!known_commit_kind(payload.commit_kind)) {
            return std::nullopt;  // a kind this build does not know cannot be resumed from
        }
        commit.commit_kind = commit_kind_from_u32(payload.commit_kind);
    } else {
        PstatCommitPayload payload{};
        std::memcpy(&payload, payload_bytes.data(), sizeof(payload));
        commit.commit_index = static_cast<std::size_t>(payload.commit_index);
        commit.thermo_samples_committed = static_cast<std::size_t>(payload.thermo_samples_committed);
        commit.exchange_attempts_committed = static_cast<std::size_t>(payload.exchange_attempts_committed);
        commit.resource_reports_committed = static_cast<std::size_t>(payload.resource_reports_committed);
        commit.reduced_potentials_committed = static_cast<std::size_t>(payload.reserved[0]);
        commit.force_term_samples_committed = static_cast<std::size_t>(payload.reserved[1]);
        commit.warmup_steps_completed = static_cast<std::size_t>(payload.warmup_steps_completed);
        commit.production_steps_completed = static_cast<std::size_t>(payload.production_steps_completed);
        commit.iterations_completed = static_cast<std::size_t>(payload.iterations_completed);
        commit.time_ps = payload.time_ps;
        commit.replica_slot = static_cast<std::size_t>(payload.replica_slot);
        commit.temperature_index = static_cast<std::size_t>(payload.temperature_index);
        commit.walker_id = static_cast<std::size_t>(payload.walker_id);
        commit.target_temperature_k = payload.target_temperature_k;
        commit.previous_commit_offset = payload.previous_commit_offset;
        if (!known_commit_kind(payload.commit_kind)) {
            return std::nullopt;
        }
        commit.commit_kind = commit_kind_from_u32(payload.commit_kind);
    }
    commit.record_offset = record_offset;
    commit.record_total_bytes = prefix.total_bytes;
    return commit;
}

[[nodiscard]] bool commit_matches_expected(
    const PstatCommitMetadata& commit,
    const PstatResumeExpectation& expected) {
    return
        commit.warmup_steps_completed == expected.warmup_steps_completed &&
        commit.production_steps_completed == expected.production_steps_completed &&
        commit.iterations_completed == expected.iterations_completed &&
        nearly_equal(commit.time_ps, expected.time_ps) &&
        commit.replica_slot == expected.replica_slot &&
        commit.temperature_index == expected.temperature_index &&
        commit.walker_id == expected.walker_id &&
        nearly_equal(commit.target_temperature_k, expected.target_temperature_k);
}

// Offset of the step field in the records a thermo sample callback writes.
[[nodiscard]] std::optional<std::size_t> sample_step_offset(std::uint32_t record_type) noexcept {
    switch (record_type) {
        case kRecordTypeThermoSample:
            return offsetof(PstatThermoPayload, step);
        case kRecordTypeForceTermSample:
            return offsetof(PstatForceTermPayload, step);
        case kRecordTypeAlchemicalSample:
            return offsetof(PstatAlchemicalPayload, step);
        case kRecordTypeCvSample:
            return offsetof(PstatCvSamplePayload, step);
        case kRecordTypeBiasState:
            return offsetof(PstatBiasStatePayload, step);
        case kRecordTypeAbfBinState:
            return offsetof(PstatAbfBinStatePayload, step);
        default:
            return std::nullopt;
    }
}

[[nodiscard]] std::size_t read_sample_step(
    const char* payload,
    std::uint64_t payload_bytes,
    std::size_t step_offset,
    const std::filesystem::path& path) {
    if (payload_bytes < step_offset + sizeof(std::uint64_t)) {
        throw std::runtime_error("PSTAT sample payload is truncated: " + path.string());
    }
    std::uint64_t step = 0U;
    std::memcpy(&step, payload + step_offset, sizeof(step));
    return static_cast<std::size_t>(step);
}

// Walks back from record_end to the newest directly written sample record. Chunks passed
// on the way were flushed after it and may hold later samples, so they are decoded too;
// anything written before that record has an earlier or equal step.
[[nodiscard]] std::optional<std::size_t> last_sample_step_before(
    const std::filesystem::path& path,
    std::uint64_t record_end,
    std::uint64_t payload_begin_offset) {
    std::ifstream input(path, std::ios::binary);
    if (!input.is_open()) {
        throw std::runtime_error("Unable to open PSTAT file: " + path.string());
    }
    std::optional<std::size_t> newest;
    const auto observe = [&newest](std::size_t step) {
        if (!newest.has_value() || step > *newest) {
            newest = step;
        }
    };
    while (record_end >= payload_begin_offset + sizeof(PstatRecordPrefix) + sizeof(PstatRecordTrailer)) {
        PstatRecordTrailer trailer{};
        read_pod_at(input, record_end - sizeof(PstatRecordTrailer), trailer, path);
        if (!magic_matches(trailer.magic) ||
            trailer.total_bytes < sizeof(PstatRecordPrefix) + sizeof(PstatRecordTrailer) ||
            trailer.total_bytes > record_end - payload_begin_offset) {
            throw std::runtime_error("PSTAT record trailer is corrupted: " + path.string());
        }
        const std::uint64_t record_offset = record_end - trailer.total_bytes;
        record_end = record_offset;
        PstatRecordPrefix prefix{};
        read_pod_at(input, record_offset, prefix, path);
        if (!magic_matches(prefix.magic) ||
            !verify_prefix_crc(prefix) ||
            prefix.record_type != trailer.record_type ||
            prefix.total_bytes != trailer.total_bytes) {
            throw std::runtime_error("PSTAT record prefix is corrupted: " + path.string());
        }

        if (prefix.record_type == kRecordTypeChunk) {
            PstatChunkPayloadHeader chunk_header{};
            read_pod_at(input, record_offset + sizeof(PstatRecordPrefix), chunk_header, path);
            const auto step_offset = sample_step_offset(chunk_header.logical_record_type);
            if (!step_offset.has_value()) {
                continue;
            }
            const std::vector<char> payload = read_record_payload(input, path, record_offset, prefix);
            if (payload.size() != sizeof(PstatChunkPayloadHeader) + chunk_header.stored_bytes) {
                throw std::runtime_error("PSTAT chunk payload size is invalid: " + path.string());
            }
            const std::vector<char> records = decode_chunk_uncompressed_payload(
                chunk_header,
                payload.data() + sizeof(PstatChunkPayloadHeader),
                path);
            for (std::uint64_t offset = 0U;
                 offset + sizeof(PstatRecordPrefix) + sizeof(PstatRecordTrailer) <= records.size();) {
                PstatRecordPrefix nested{};
                std::memcpy(&nested, records.data() + offset, sizeof(nested));
                if (nested.total_bytes < sizeof(PstatRecordPrefix) + nested.payload_bytes + sizeof(PstatRecordTrailer) ||
                    offset + nested.total_bytes > records.size()) {
                    throw std::runtime_error("PSTAT chunk nested record bounds are invalid: " + path.string());
                }
                observe(read_sample_step(
                    records.data() + offset + sizeof(PstatRecordPrefix),
                    nested.payload_bytes,
                    *step_offset,
                    path));
                offset += nested.total_bytes;
            }
            continue;
        }

        const auto step_offset = sample_step_offset(prefix.record_type);
        if (step_offset.has_value()) {
            const std::vector<char> payload = read_record_payload(input, path, record_offset, prefix);
            observe(read_sample_step(payload.data(), payload.size(), *step_offset, path));
            return newest;
        }
    }
    return newest;
}

}  // namespace

bool is_pstat_path(const std::filesystem::path& path) {
    return lowercase(path.extension().string()) == ".pstat";
}

std::uint64_t compute_pstat_model_fingerprint(const hpcmd::core::Model& model) {
    return compute_ptraj_model_fingerprint(model);
}

PstatHeader make_pstat_header(
    const hpcmd::core::Model& model,
    PstatRole role,
    std::optional<std::size_t> slot_index,
    const std::string& command,
    double timestep_fs,
    std::size_t checkpoint_interval_steps,
    std::size_t thermo_sample_interval,
    const std::string& build,
    std::size_t replicas,
    const std::vector<double>& temperatures_k,
    const std::string& exchange_mode,
    PstatStorageOptions storage) {
    PstatHeader header;
    header.storage = storage;
    if (header.storage.format == hpcmd::core::PstatFormatPreference::kV1) {
        header.version = kPstatLegacyVersion;
        header.storage.compression = hpcmd::core::PstatCompressionCodec::kOff;
    } else {
        header.version = kPstatVersion;
    }
    header.role = role;
    header.slot_index = slot_index;
    header.model_name = model.name;
    header.model_fingerprint_u64 = compute_pstat_model_fingerprint(model);
    header.forcefield_id = model.forcefield.id;
    header.forcefield_hash = model.forcefield.hash;
    header.forcefield_source = model.forcefield.source_path;
    header.build = build;
    header.command = command;
    header.timestep_fs = timestep_fs;
    header.checkpoint_interval_steps = checkpoint_interval_steps;
    header.thermo_sample_interval = std::max<std::size_t>(1, thermo_sample_interval);
    header.replicas = replicas;
    header.temperatures_k = temperatures_k;
    header.exchange_mode = exchange_mode;
    header.created_at_utc = timestamp_utc_now();
    return finalize_header_region(std::move(header));
}

PstatWriter::PstatWriter(
    std::filesystem::path path,
    PstatHeader header,
    bool append_existing,
    std::size_t next_thermo_sample_index,
    std::size_t next_exchange_attempt_index,
    std::size_t next_resource_report_index,
    std::size_t next_commit_index,
    std::uint64_t previous_commit_offset,
    std::size_t next_reduced_potential_index,
    std::size_t next_force_term_sample_index,
    std::size_t next_alchemical_sample_index,
    std::size_t next_reduced_potential_matrix_block_index,
    std::size_t next_chunk_index,
    std::uint64_t next_chunk_uncompressed_bytes,
    std::uint64_t next_chunk_stored_bytes,
    std::size_t next_cv_sample_index,
    std::size_t next_bias_state_index,
    std::size_t next_abf_bin_state_index)
    : path_(std::move(path)),
      header_(std::move(header)),
      next_thermo_sample_index_(next_thermo_sample_index),
      next_exchange_attempt_index_(next_exchange_attempt_index),
      next_resource_report_index_(next_resource_report_index),
      next_reduced_potential_index_(next_reduced_potential_index),
      next_reduced_potential_matrix_block_index_(next_reduced_potential_matrix_block_index),
      next_force_term_sample_index_(next_force_term_sample_index),
      next_alchemical_sample_index_(next_alchemical_sample_index),
      next_cv_sample_index_(next_cv_sample_index),
      next_bias_state_index_(next_bias_state_index),
      next_abf_bin_state_index_(next_abf_bin_state_index),
      next_commit_index_(next_commit_index),
      previous_commit_offset_(previous_commit_offset),
      next_chunk_index_(next_chunk_index),
      chunk_uncompressed_bytes_committed_(next_chunk_uncompressed_bytes),
      chunk_stored_bytes_committed_(next_chunk_stored_bytes) {
    if (header_.storage.format == hpcmd::core::PstatFormatPreference::kV1 ||
        header_.version <= kPstatLegacyVersion) {
        header_.version = kPstatLegacyVersion;
        header_.storage.format = hpcmd::core::PstatFormatPreference::kV1;
        header_.storage.compression = hpcmd::core::PstatCompressionCodec::kOff;
    } else {
        header_.version = kPstatVersion;
        header_.storage.format = hpcmd::core::PstatFormatPreference::kV2;
    }
    reduced_potential_chunk_.logical_record_type = kRecordTypeReducedPotential;
    reduced_potential_matrix_block_chunk_.logical_record_type =
        kRecordTypeReducedPotentialMatrixBlock;
    force_term_sample_chunk_.logical_record_type = kRecordTypeForceTermSample;
    alchemical_sample_chunk_.logical_record_type = kRecordTypeAlchemicalSample;
    cv_sample_chunk_.logical_record_type = kRecordTypeCvSample;
    bias_state_chunk_.logical_record_type = kRecordTypeBiasState;
    abf_bin_state_chunk_.logical_record_type = kRecordTypeAbfBinState;

    const auto parent = path_.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent);
    }

    file_ = open_binary_file(path_, append_existing);
    if (file_ == nullptr) {
        throw std::runtime_error("Unable to open PSTAT file: " + path_.string());
    }
    if (!append_existing) {
        write_header_region(static_cast<FILE*>(file_), header_, path_);
    } else {
        file_seek(static_cast<FILE*>(file_), 0U, SEEK_END, path_);
    }
}

PstatWriter::~PstatWriter() {
    close();
}

void PstatWriter::write_thermo_sample(const PstatThermoSample& sample) {
    if (closed_) {
        throw std::runtime_error("Cannot write to a closed PSTAT statistics file.");
    }
    PstatThermoPayload payload{};
    payload.replica_slot = sample.replica_slot;
    payload.temperature_index = sample.temperature_index;
    payload.walker_id = sample.walker_id;
    payload.iteration = sample.sample.iteration;
    payload.step = sample.sample.step;
    payload.time_ps = sample.sample.time_ps;
    payload.target_temperature_k = sample.target_temperature_k;
    payload.bond_potential_kjmol = sample.sample.bond_potential_kjmol;
    payload.hps_potential_kjmol = sample.sample.hps_potential_kjmol;
    payload.debye_potential_kjmol = sample.sample.debye_potential_kjmol;
    payload.potential_energy_kjmol = sample.sample.potential_energy_kjmol;
    payload.kinetic_energy_kjmol = sample.sample.kinetic_energy_kjmol;
    payload.total_energy_kjmol = sample.sample.total_energy_kjmol;
    payload.temperature_k = sample.sample.temperature_k;
    payload.max_force_norm = sample.sample.max_force_norm;
    payload.neighbor_tile_pairs = sample.sample.neighbor_tile_pairs;
    payload.neighbor_particle_pairs = sample.sample.neighbor_particle_pairs;
    payload.phase_code = phase_code_from_value(sample.sample.phase);
    payload.neighbor_list_rebuilt = sample.sample.neighbor_list_rebuilt ? 1U : 0U;
    payload.reserved[0] = sample.lambda_index;
    payload.reserved[1] = sample.hamiltonian_state_id;
    payload.reserved[2] = std::bit_cast<std::uint64_t>(sample.lambda);
    write_blob_record(
        static_cast<FILE*>(file_),
        path_,
        kRecordTypeThermoSample,
        0U,
        next_thermo_sample_index_,
        &payload,
        sizeof(payload));
    ++next_thermo_sample_index_;
}

void PstatWriter::write_exchange_attempt(const hpcmd::remd::ExchangeAttempt& attempt) {
    if (closed_) {
        throw std::runtime_error("Cannot write to a closed PSTAT statistics file.");
    }
    PstatExchangePayload payload{};
    payload.iteration = attempt.iteration;
    payload.sweep = attempt.sweep;
    payload.lower_temperature_index = attempt.lower_temperature_index;
    payload.upper_temperature_index = attempt.upper_temperature_index;
    payload.lower_replica_index = attempt.lower_replica_index;
    payload.upper_replica_index = attempt.upper_replica_index;
    payload.lower_walker_id_before = attempt.lower_walker_id_before;
    payload.upper_walker_id_before = attempt.upper_walker_id_before;
    payload.lower_walker_id_after = attempt.lower_walker_id_after;
    payload.upper_walker_id_after = attempt.upper_walker_id_after;
    payload.lower_temperature_k = attempt.lower_temperature_k;
    payload.upper_temperature_k = attempt.upper_temperature_k;
    payload.lower_potential_kjmol = attempt.lower_potential_kjmol;
    payload.upper_potential_kjmol = attempt.upper_potential_kjmol;
    payload.lower_velocity_scale = attempt.lower_velocity_scale;
    payload.upper_velocity_scale = attempt.upper_velocity_scale;
    payload.exponent = attempt.decision.exponent;
    payload.probability = attempt.decision.probability;
    payload.random_unit = attempt.decision.random_unit;
    payload.parity_code = exchange_parity_code(attempt.parity);
    payload.accepted = attempt.decision.accepted ? 1U : 0U;
    payload.reserved[0] = exchange_axis_code(attempt.axis);
    payload.reserved[1] = attempt.lower_slot_temperature_index;
    payload.reserved[2] = attempt.upper_slot_temperature_index;
    write_blob_record(
        static_cast<FILE*>(file_),
        path_,
        kRecordTypeExchangeAttempt,
        0U,
        next_exchange_attempt_index_,
        &payload,
        sizeof(payload));
    ++next_exchange_attempt_index_;
}

void PstatWriter::write_reduced_potential_sample(const PstatReducedPotentialSample& sample) {
    if (closed_) {
        throw std::runtime_error("Cannot write to a closed PSTAT statistics file.");
    }
    PstatReducedPotentialPayload payload{};
    payload.iteration = sample.iteration;
    payload.sweep = sample.sweep;
    payload.configuration_slot = sample.configuration_slot;
    payload.configuration_walker_id = sample.configuration_walker_id;
    payload.target_slot = sample.target_slot;
    payload.target_temperature_index = sample.target_temperature_index;
    payload.target_lambda_index = sample.target_lambda_index;
    payload.target_hamiltonian_state_id = sample.target_hamiltonian_state_id;
    payload.target_temperature_k = sample.target_temperature_k;
    payload.target_lambda = sample.target_lambda;
    payload.beta_mol_per_kj = sample.beta_mol_per_kj;
    payload.potential_kjmol = sample.potential_kjmol;
    payload.reduced_potential = sample.reduced_potential;
    payload.axis_code = static_cast<std::uint32_t>(exchange_axis_code(sample.axis));
    payload.swapped_configuration = sample.swapped_configuration ? 1U : 0U;
    write_record_or_buffer(
        kRecordTypeReducedPotential,
        next_reduced_potential_index_,
        &payload,
        sizeof(payload));
    ++next_reduced_potential_index_;
}

void PstatWriter::write_reduced_potential_samples(
    const hpcmd::remd::ExchangeAttempt& attempt) {
    auto beta = [](double temperature_k) {
        return temperature_k > 0.0
            ? 1.0 / (hpcmd::remd::kGasConstantKjMolK * temperature_k)
            : 0.0;
    };
    const double beta_lower = beta(attempt.lower_temperature_k);
    const double beta_upper = beta(attempt.upper_temperature_k);
    auto write_one = [&](std::size_t configuration_slot,
                         std::size_t configuration_walker_id,
                         std::size_t target_slot,
                         std::size_t target_temperature_index,
                         std::size_t target_lambda_index,
                         std::size_t target_hamiltonian_state_id,
                         double target_temperature_k,
                         double target_lambda,
                         double beta_mol_per_kj,
                         double potential_kjmol,
                         bool swapped_configuration) {
        write_reduced_potential_sample(PstatReducedPotentialSample{
            attempt.iteration,
            attempt.sweep,
            configuration_slot,
            configuration_walker_id,
            target_slot,
            target_temperature_index,
            target_lambda_index,
            target_hamiltonian_state_id,
            attempt.axis,
            target_temperature_k,
            target_lambda,
            beta_mol_per_kj,
            potential_kjmol,
            beta_mol_per_kj * potential_kjmol,
            swapped_configuration});
    };

    write_one(
        attempt.lower_temperature_index,
        attempt.lower_walker_id_before,
        attempt.lower_temperature_index,
        attempt.lower_slot_temperature_index,
        attempt.lower_lambda_index,
        attempt.lower_hamiltonian_state_id,
        attempt.lower_temperature_k,
        attempt.lower_lambda,
        beta_lower,
        attempt.cross_energies.lower_state_at_lower_slot_kjmol,
        false);
    write_one(
        attempt.upper_temperature_index,
        attempt.upper_walker_id_before,
        attempt.upper_temperature_index,
        attempt.upper_slot_temperature_index,
        attempt.upper_lambda_index,
        attempt.upper_hamiltonian_state_id,
        attempt.upper_temperature_k,
        attempt.upper_lambda,
        beta_upper,
        attempt.cross_energies.upper_state_at_upper_slot_kjmol,
        false);
    write_one(
        attempt.upper_temperature_index,
        attempt.upper_walker_id_before,
        attempt.lower_temperature_index,
        attempt.lower_slot_temperature_index,
        attempt.lower_lambda_index,
        attempt.lower_hamiltonian_state_id,
        attempt.lower_temperature_k,
        attempt.lower_lambda,
        beta_lower,
        attempt.cross_energies.upper_state_at_lower_slot_kjmol,
        true);
    write_one(
        attempt.lower_temperature_index,
        attempt.lower_walker_id_before,
        attempt.upper_temperature_index,
        attempt.upper_slot_temperature_index,
        attempt.upper_lambda_index,
        attempt.upper_hamiltonian_state_id,
        attempt.upper_temperature_k,
        attempt.upper_lambda,
        beta_upper,
        attempt.cross_energies.lower_state_at_upper_slot_kjmol,
        true);
}

void PstatWriter::write_reduced_potential_matrix_block(
    const PstatReducedPotentialMatrixBlock& block) {
    if (closed_) {
        throw std::runtime_error("Cannot write to a closed PSTAT statistics file.");
    }
    const std::size_t target_count = block.reduced_potential.size();
    if (block.target_temperature_index.size() != target_count ||
        block.target_lambda_index.size() != target_count ||
        block.target_hamiltonian_state_id.size() != target_count ||
        block.target_temperature_k.size() != target_count ||
        block.target_lambda.size() != target_count ||
        block.beta_mol_per_kj.size() != target_count ||
        block.potential_kjmol.size() != target_count) {
        throw std::runtime_error("PSTAT reduced-potential matrix block vectors have inconsistent sizes.");
    }

    PstatReducedPotentialMatrixHeaderPayload header{};
    header.step = block.step;
    header.iteration = block.iteration;
    header.sweep = block.sweep;
    header.configuration_slot = block.configuration_slot;
    header.configuration_walker_id = block.configuration_walker_id;
    header.temperature_index = block.temperature_index;
    header.lambda_index = block.lambda_index;
    header.hamiltonian_state_id = block.hamiltonian_state_id;
    header.target_state_count = target_count;
    header.time_ps = block.time_ps;
    header.sampled_temperature_k = block.sampled_temperature_k;
    header.sampled_lambda = block.sampled_lambda;

    std::vector<char> payload(
        sizeof(PstatReducedPotentialMatrixHeaderPayload) +
        target_count * sizeof(PstatReducedPotentialMatrixEntryPayload),
        '\0');
    std::memcpy(payload.data(), &header, sizeof(header));
    for (std::size_t index = 0; index < target_count; ++index) {
        PstatReducedPotentialMatrixEntryPayload entry{};
        entry.target_temperature_index = block.target_temperature_index[index];
        entry.target_lambda_index = block.target_lambda_index[index];
        entry.target_hamiltonian_state_id = block.target_hamiltonian_state_id[index];
        entry.target_temperature_k = block.target_temperature_k[index];
        entry.target_lambda = block.target_lambda[index];
        entry.beta_mol_per_kj = block.beta_mol_per_kj[index];
        entry.potential_kjmol = block.potential_kjmol[index];
        entry.reduced_potential = block.reduced_potential[index];
        std::memcpy(
            payload.data() + sizeof(PstatReducedPotentialMatrixHeaderPayload) +
                index * sizeof(PstatReducedPotentialMatrixEntryPayload),
            &entry,
            sizeof(entry));
    }

    write_record_or_buffer(
        kRecordTypeReducedPotentialMatrixBlock,
        next_reduced_potential_matrix_block_index_,
        payload.data(),
        payload.size());
    ++next_reduced_potential_matrix_block_index_;
}

void PstatWriter::write_force_term_sample(const PstatForceTermSample& sample) {
    if (closed_) {
        throw std::runtime_error("Cannot write to a closed PSTAT statistics file.");
    }
    PstatForceTermPayload payload{};
    payload.replica_slot = sample.replica_slot;
    payload.temperature_index = sample.temperature_index;
    payload.walker_id = sample.walker_id;
    payload.step = sample.step;
    payload.iteration = sample.iteration;
    payload.hamiltonian_state_id = sample.hamiltonian_state_id;
    payload.time_ps = sample.time_ps;
    payload.target_temperature_k = sample.target_temperature_k;
    payload.lambda = sample.lambda;
    payload.bond_potential_kjmol = sample.bond_potential_kjmol;
    payload.angle_potential_kjmol = sample.angle_potential_kjmol;
    payload.dihedral_potential_kjmol = sample.dihedral_potential_kjmol;
    payload.hps_potential_kjmol = sample.hps_potential_kjmol;
    payload.debye_potential_kjmol = sample.debye_potential_kjmol;
    payload.potential_energy_kjmol = sample.potential_energy_kjmol;
    payload.max_force_norm = sample.max_force_norm;
    payload.pair_task_imbalance_ratio = sample.pair_task_imbalance_ratio;
    payload.dense_pair_fraction = sample.dense_pair_fraction;
    payload.hps_pairs = sample.hps_pairs;
    payload.debye_pairs = sample.debye_pairs;
    payload.neighbor_tile_pairs = sample.neighbor_tile_pairs;
    payload.neighbor_particle_pairs = sample.neighbor_particle_pairs;
    payload.pair_dynamic_chunks = sample.pair_dynamic_chunks;
    payload.phase_code = phase_code_from_value(sample.phase);
    payload.neighbor_list_rebuilt = sample.neighbor_list_rebuilt ? 1U : 0U;
    payload.pairlist_seconds = sample.pairlist_seconds;
    payload.bond_force_seconds = sample.bond_force_seconds;
    payload.nonbonded_force_seconds = sample.nonbonded_force_seconds;
    payload.hps_force_seconds = sample.hps_force_seconds;
    payload.debye_force_seconds = sample.debye_force_seconds;
    payload.force_reduce_seconds = sample.force_reduce_seconds;
    payload.force_total_seconds = sample.force_total_seconds;
    payload.pairs_per_second = sample.pairs_per_second;
    payload.local_force_buffer_bytes = sample.local_force_buffer_bytes;
    write_record_or_buffer(
        kRecordTypeForceTermSample,
        next_force_term_sample_index_,
        &payload,
        sizeof(payload));
    ++next_force_term_sample_index_;
}

void PstatWriter::write_alchemical_sample(const PstatAlchemicalSample& sample) {
    if (closed_) {
        throw std::runtime_error("Cannot write to a closed PSTAT statistics file.");
    }
    PstatAlchemicalPayload payload{};
    payload.replica_slot = sample.replica_slot;
    payload.temperature_index = sample.temperature_index;
    payload.walker_id = sample.walker_id;
    payload.step = sample.step;
    payload.iteration = sample.iteration;
    payload.lambda_index = sample.lambda_index;
    payload.hamiltonian_state_id = sample.hamiltonian_state_id;
    payload.time_ps = sample.time_ps;
    payload.target_temperature_k = sample.target_temperature_k;
    payload.lambda_elec = sample.lambda_elec;
    payload.lambda_nb = sample.lambda_nb;
    payload.potential_energy_kjmol = sample.potential_energy_kjmol;
    payload.hps_potential_kjmol = sample.hps_potential_kjmol;
    payload.debye_potential_kjmol = sample.debye_potential_kjmol;
    payload.restraint_potential_kjmol = sample.restraint_potential_kjmol;
    payload.dhdl_elec_kjmol = sample.dhdl_elec_kjmol;
    payload.dhdl_nb_kjmol = sample.dhdl_nb_kjmol;
    payload.tagged_particles = sample.tagged_particles;
    payload.phase_code = phase_code_from_value(sample.phase);
    write_record_or_buffer(
        kRecordTypeAlchemicalSample,
        next_alchemical_sample_index_,
        &payload,
        sizeof(payload));
    ++next_alchemical_sample_index_;
}

void PstatWriter::write_cv_sample(const PstatCvSample& sample) {
    if (closed_) {
        throw std::runtime_error("Cannot write to a closed PSTAT statistics file.");
    }
    PstatCvSamplePayload payload{};
    payload.replica_slot = sample.replica_slot;
    payload.temperature_index = sample.temperature_index;
    payload.walker_id = sample.walker_id;
    payload.step = sample.step;
    payload.iteration = sample.iteration;
    payload.lambda_index = sample.lambda_index;
    payload.hamiltonian_state_id = sample.hamiltonian_state_id;
    payload.time_ps = sample.time_ps;
    payload.target_temperature_k = sample.target_temperature_k;
    payload.lambda = sample.lambda;
    payload.cv_kind = static_cast<std::uint32_t>(sample.cv_kind);
    payload.bias_kind = static_cast<std::uint32_t>(sample.bias_kind);
    payload.axis_code = axis_code_from_char(sample.axis);
    payload.chain = sample.chain;
    payload.cv_center_nm = sample.cv_center_nm;
    payload.value_nm = sample.value_nm;
    payload.bias_center_nm = sample.bias_center_nm;
    payload.bias_half_width_nm = sample.bias_half_width_nm;
    payload.bias_k_kjmol_nm2 = sample.bias_k_kjmol_nm2;
    payload.bias_energy_kjmol = sample.bias_energy_kjmol;
    payload.bias_force_kjmol_per_nm = sample.bias_force_kjmol_per_nm;
    payload.phase_code = phase_code_from_value(sample.phase);
    write_record_or_buffer(
        kRecordTypeCvSample,
        next_cv_sample_index_,
        &payload,
        sizeof(payload));
    ++next_cv_sample_index_;
}

void PstatWriter::write_bias_state(const PstatBiasState& state) {
    if (closed_) {
        throw std::runtime_error("Cannot write to a closed PSTAT statistics file.");
    }
    PstatBiasStatePayload payload{};
    payload.replica_slot = state.replica_slot;
    payload.temperature_index = state.temperature_index;
    payload.walker_id = state.walker_id;
    payload.step = state.step;
    payload.iteration = state.iteration;
    payload.lambda_index = state.lambda_index;
    payload.hamiltonian_state_id = state.hamiltonian_state_id;
    payload.time_ps = state.time_ps;
    payload.target_temperature_k = state.target_temperature_k;
    payload.lambda = state.lambda;
    payload.cv_kind = static_cast<std::uint32_t>(state.cv_kind);
    payload.bias_kind = static_cast<std::uint32_t>(state.bias_kind);
    payload.axis_code = axis_code_from_char(state.axis);
    payload.chain = state.chain;
    payload.histogram_bins = state.histogram_bins;
    payload.histogram_samples = state.histogram_samples;
    payload.cv_center_nm = state.cv_center_nm;
    payload.bias_center_nm = state.bias_center_nm;
    payload.bias_half_width_nm = state.bias_half_width_nm;
    payload.bias_k_kjmol_nm2 = state.bias_k_kjmol_nm2;
    payload.bias_energy_kjmol = state.bias_energy_kjmol;
    payload.bias_force_kjmol_per_nm = state.bias_force_kjmol_per_nm;
    payload.histogram_min_nm = state.histogram_min_nm;
    payload.histogram_max_nm = state.histogram_max_nm;
    payload.phase_code = phase_code_from_value(state.phase);
    write_record_or_buffer(
        kRecordTypeBiasState,
        next_bias_state_index_,
        &payload,
        sizeof(payload));
    ++next_bias_state_index_;
}

void PstatWriter::write_abf_bin_state(const PstatAbfBinState& state) {
    if (closed_) {
        throw std::runtime_error("Cannot write to a closed PSTAT statistics file.");
    }
    PstatAbfBinStatePayload payload{};
    payload.replica_slot = state.replica_slot;
    payload.temperature_index = state.temperature_index;
    payload.walker_id = state.walker_id;
    payload.step = state.step;
    payload.iteration = state.iteration;
    payload.lambda_index = state.lambda_index;
    payload.hamiltonian_state_id = state.hamiltonian_state_id;
    payload.time_ps = state.time_ps;
    payload.target_temperature_k = state.target_temperature_k;
    payload.lambda = state.lambda;
    payload.cv_kind = static_cast<std::uint32_t>(state.cv_kind);
    payload.bias_kind = static_cast<std::uint32_t>(state.bias_kind);
    payload.axis_code = axis_code_from_char(state.axis);
    payload.chain = state.chain;
    payload.bin_index = state.bin_index;
    payload.bin_samples = state.bin_samples;
    payload.total_samples = state.total_samples;
    payload.out_of_range_samples = state.out_of_range_samples;
    payload.histogram_bins = state.histogram_bins;
    payload.reserved[0] = state.window_id;
    payload.reserved[1] = state.window_count;
    payload.cv_center_nm = state.cv_center_nm;
    payload.range_min_nm = state.range_min_nm;
    payload.range_max_nm = state.range_max_nm;
    payload.bin_width_nm = state.bin_width_nm;
    payload.bin_center_nm = state.bin_center_nm;
    payload.bin_min_nm = state.bin_min_nm;
    payload.bin_max_nm = state.bin_max_nm;
    payload.mean_force_kjmol_per_nm = state.mean_force_kjmol_per_nm;
    payload.force_m2 = state.force_m2;
    payload.applied_bias_force_kjmol_per_nm = state.applied_bias_force_kjmol_per_nm;
    payload.phase_code = phase_code_from_value(state.phase);
    write_record_or_buffer(
        kRecordTypeAbfBinState,
        next_abf_bin_state_index_,
        &payload,
        sizeof(payload));
    ++next_abf_bin_state_index_;
}

void PstatWriter::write_resource_report(const hpcmd::app::ResourceReport& report) {
    if (closed_) {
        throw std::runtime_error("Cannot write to a closed PSTAT statistics file.");
    }
    const std::string json = build_resource_report_json(report);
    write_blob_record(
        static_cast<FILE*>(file_),
        path_,
        kRecordTypeResourceReport,
        0U,
        next_resource_report_index_,
        json.data(),
        json.size());
    ++next_resource_report_index_;
}

PstatWriter::ChunkBuffer* PstatWriter::chunk_buffer_for_record(
    std::uint32_t record_type) noexcept {
    if (record_type == kRecordTypeReducedPotential) {
        return &reduced_potential_chunk_;
    }
    if (record_type == kRecordTypeReducedPotentialMatrixBlock) {
        return &reduced_potential_matrix_block_chunk_;
    }
    if (record_type == kRecordTypeForceTermSample) {
        return &force_term_sample_chunk_;
    }
    if (record_type == kRecordTypeAlchemicalSample) {
        return &alchemical_sample_chunk_;
    }
    if (record_type == kRecordTypeCvSample) {
        return &cv_sample_chunk_;
    }
    if (record_type == kRecordTypeBiasState) {
        return &bias_state_chunk_;
    }
    if (record_type == kRecordTypeAbfBinState) {
        return &abf_bin_state_chunk_;
    }
    return nullptr;
}

void PstatWriter::write_record_or_buffer(
    std::uint32_t record_type,
    std::uint64_t sequence_id,
    const void* payload,
    std::size_t payload_bytes) {
    ChunkBuffer* buffer = chunk_buffer_for_record(record_type);
    if (header_.storage.format != hpcmd::core::PstatFormatPreference::kV2 || buffer == nullptr) {
        write_blob_record(
            static_cast<FILE*>(file_),
            path_,
            record_type,
            0U,
            sequence_id,
            payload,
            payload_bytes);
        return;
    }

    if (buffer->record_count == 0U) {
        buffer->first_sequence_id = sequence_id;
    }
    buffer->last_sequence_id = sequence_id;
    append_blob_record_to_vector(buffer->bytes, record_type, 0U, sequence_id, payload, payload_bytes);
    ++buffer->record_count;
    if (buffer->bytes.size() >= kChunkFlushUncompressedBytes ||
        buffer->record_count >= kChunkFlushRecordCount) {
        flush_chunk(*buffer);
    }
}

void PstatWriter::flush_chunks() {
    flush_chunk(reduced_potential_chunk_);
    flush_chunk(reduced_potential_matrix_block_chunk_);
    flush_chunk(force_term_sample_chunk_);
    flush_chunk(alchemical_sample_chunk_);
    flush_chunk(cv_sample_chunk_);
    flush_chunk(bias_state_chunk_);
    flush_chunk(abf_bin_state_chunk_);
}

void PstatWriter::flush_chunk(ChunkBuffer& buffer) {
    if (buffer.record_count == 0U) {
        return;
    }

    std::vector<char> stored = buffer.bytes;
    std::uint32_t codec = kChunkCodecRaw;
    const auto requested = header_.storage.compression;
    if (requested != hpcmd::core::PstatCompressionCodec::kOff &&
        !buffer.bytes.empty() &&
        buffer.bytes.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        const int bound = LZ4_compressBound(static_cast<int>(buffer.bytes.size()));
        if (bound > 0) {
            std::vector<char> compressed(static_cast<std::size_t>(bound), '\0');
            const int compressed_bytes = LZ4_compress_default(
                buffer.bytes.data(),
                compressed.data(),
                static_cast<int>(buffer.bytes.size()),
                bound);
            const bool use_lz4 =
                compressed_bytes > 0 &&
                (requested == hpcmd::core::PstatCompressionCodec::kLz4 ||
                 static_cast<std::size_t>(compressed_bytes) < buffer.bytes.size());
            if (use_lz4) {
                compressed.resize(static_cast<std::size_t>(compressed_bytes));
                stored = std::move(compressed);
                codec = kChunkCodecLz4;
            }
        }
    }

    PstatChunkPayloadHeader header{};
    std::memcpy(header.magic, kChunkMagic.data(), kChunkMagic.size());
    header.logical_record_type = buffer.logical_record_type;
    header.codec = codec;
    header.chunk_id = next_chunk_index_;
    header.record_count = static_cast<std::uint64_t>(buffer.record_count);
    header.first_sequence_id = buffer.first_sequence_id;
    header.last_sequence_id = buffer.last_sequence_id;
    header.uncompressed_bytes = static_cast<std::uint64_t>(buffer.bytes.size());
    header.stored_bytes = static_cast<std::uint64_t>(stored.size());
    header.uncompressed_crc64 = crc64_compute(buffer.bytes.data(), buffer.bytes.size());
    header.stored_crc64 = crc64_compute(stored.data(), stored.size());

    std::vector<char> payload(sizeof(PstatChunkPayloadHeader) + stored.size(), '\0');
    std::memcpy(payload.data(), &header, sizeof(header));
    std::memcpy(payload.data() + sizeof(header), stored.data(), stored.size());
    write_blob_record(
        static_cast<FILE*>(file_),
        path_,
        kRecordTypeChunk,
        0U,
        next_chunk_index_,
        payload.data(),
        payload.size());

    ++next_chunk_index_;
    chunk_uncompressed_bytes_committed_ += header.uncompressed_bytes;
    chunk_stored_bytes_committed_ += header.stored_bytes;
    buffer.bytes.clear();
    buffer.record_count = 0U;
    buffer.first_sequence_id = 0U;
    buffer.last_sequence_id = 0U;
}

PstatCommitMetadata PstatWriter::write_commit(
    const PstatCommitMetadata& metadata,
    bool durable_flush) {
    if (closed_) {
        throw std::runtime_error("Cannot write COMMIT to a closed PSTAT statistics file.");
    }
    flush_chunks();
    const std::uint64_t record_offset = file_tell(static_cast<FILE*>(file_), path_);
    std::size_t commit_payload_bytes = sizeof(PstatCommitPayload);
    if (header_.storage.format == hpcmd::core::PstatFormatPreference::kV2) {
        PstatCommitPayloadV2 payload{};
        payload.payload_version = 2U;
        payload.commit_index = next_commit_index_;
        payload.thermo_samples_committed = next_thermo_sample_index_;
        payload.exchange_attempts_committed = next_exchange_attempt_index_;
        payload.resource_reports_committed = next_resource_report_index_;
        payload.reduced_potentials_committed = next_reduced_potential_index_;
        payload.reduced_potential_matrix_blocks_committed =
            next_reduced_potential_matrix_block_index_;
        payload.force_term_samples_committed = next_force_term_sample_index_;
        payload.alchemical_samples_committed = next_alchemical_sample_index_;
        payload.cv_samples_committed = next_cv_sample_index_;
        payload.bias_states_committed = next_bias_state_index_;
        payload.abf_bin_states_committed = next_abf_bin_state_index_;
        payload.chunks_committed = next_chunk_index_;
        payload.chunk_uncompressed_bytes_committed = chunk_uncompressed_bytes_committed_;
        payload.chunk_stored_bytes_committed = chunk_stored_bytes_committed_;
        payload.warmup_steps_completed = metadata.warmup_steps_completed;
        payload.production_steps_completed = metadata.production_steps_completed;
        payload.iterations_completed = metadata.iterations_completed;
        payload.time_ps = metadata.time_ps;
        payload.replica_slot = metadata.replica_slot;
        payload.temperature_index = metadata.temperature_index;
        payload.walker_id = metadata.walker_id;
        payload.target_temperature_k = metadata.target_temperature_k;
        payload.previous_commit_offset = previous_commit_offset_;
        payload.commit_kind = static_cast<std::uint32_t>(metadata.commit_kind);
        commit_payload_bytes = sizeof(payload);
        write_blob_record(
            static_cast<FILE*>(file_),
            path_,
            kRecordTypeCommit,
            0U,
            next_commit_index_,
            &payload,
            sizeof(payload));
    } else {
        PstatCommitPayload payload{};
        payload.commit_index = next_commit_index_;
        payload.thermo_samples_committed = next_thermo_sample_index_;
        payload.exchange_attempts_committed = next_exchange_attempt_index_;
        payload.resource_reports_committed = next_resource_report_index_;
        payload.warmup_steps_completed = metadata.warmup_steps_completed;
        payload.production_steps_completed = metadata.production_steps_completed;
        payload.iterations_completed = metadata.iterations_completed;
        payload.time_ps = metadata.time_ps;
        payload.replica_slot = metadata.replica_slot;
        payload.temperature_index = metadata.temperature_index;
        payload.walker_id = metadata.walker_id;
        payload.target_temperature_k = metadata.target_temperature_k;
        payload.previous_commit_offset = previous_commit_offset_;
        payload.commit_kind = static_cast<std::uint32_t>(metadata.commit_kind);
        payload.reserved[0] = next_reduced_potential_index_;
        payload.reserved[1] = next_force_term_sample_index_;
        write_blob_record(
            static_cast<FILE*>(file_),
            path_,
            kRecordTypeCommit,
            0U,
            next_commit_index_,
            &payload,
            sizeof(payload));
    }

    if (durable_flush) {
        file_flush_durable(static_cast<FILE*>(file_), path_);
    } else {
        file_flush(static_cast<FILE*>(file_), path_);
    }

    PstatCommitMetadata commit = metadata;
    commit.commit_index = next_commit_index_;
    commit.thermo_samples_committed = next_thermo_sample_index_;
    commit.exchange_attempts_committed = next_exchange_attempt_index_;
    commit.resource_reports_committed = next_resource_report_index_;
    commit.reduced_potentials_committed = next_reduced_potential_index_;
    commit.reduced_potential_matrix_blocks_committed =
        next_reduced_potential_matrix_block_index_;
    commit.force_term_samples_committed = next_force_term_sample_index_;
    commit.alchemical_samples_committed = next_alchemical_sample_index_;
    commit.cv_samples_committed = next_cv_sample_index_;
    commit.bias_states_committed = next_bias_state_index_;
    commit.abf_bin_states_committed = next_abf_bin_state_index_;
    commit.chunks_committed = next_chunk_index_;
    commit.chunk_uncompressed_bytes_committed = chunk_uncompressed_bytes_committed_;
    commit.chunk_stored_bytes_committed = chunk_stored_bytes_committed_;
    commit.previous_commit_offset = previous_commit_offset_;
    commit.record_offset = record_offset;
    commit.record_total_bytes =
        round_up_u64(
            sizeof(PstatRecordPrefix) + static_cast<std::uint64_t>(commit_payload_bytes) +
                sizeof(PstatRecordTrailer),
            kPstatRecordAlignmentBytes);

    previous_commit_offset_ = record_offset;
    ++next_commit_index_;
    return commit;
}

void PstatWriter::close() noexcept {
    if (closed_) {
        return;
    }
    closed_ = true;
    if (file_ != nullptr) {
        try {
            flush_chunks();
            file_flush(static_cast<FILE*>(file_), path_);
        } catch (...) {
        }
        std::fclose(static_cast<FILE*>(file_));
        file_ = nullptr;
    }
}

const PstatHeader& PstatWriter::header() const noexcept {
    return header_;
}

const std::filesystem::path& PstatWriter::path() const noexcept {
    return path_;
}

std::size_t PstatWriter::thermo_sample_count() const noexcept {
    return next_thermo_sample_index_;
}

std::size_t PstatWriter::exchange_attempt_count() const noexcept {
    return next_exchange_attempt_index_;
}

std::size_t PstatWriter::reduced_potential_count() const noexcept {
    return next_reduced_potential_index_;
}

std::size_t PstatWriter::reduced_potential_matrix_block_count() const noexcept {
    return next_reduced_potential_matrix_block_index_;
}

std::size_t PstatWriter::force_term_sample_count() const noexcept {
    return next_force_term_sample_index_;
}

std::size_t PstatWriter::alchemical_sample_count() const noexcept {
    return next_alchemical_sample_index_;
}

std::size_t PstatWriter::cv_sample_count() const noexcept {
    return next_cv_sample_index_;
}

std::size_t PstatWriter::bias_state_count() const noexcept {
    return next_bias_state_index_;
}

std::size_t PstatWriter::abf_bin_state_count() const noexcept {
    return next_abf_bin_state_index_;
}

std::size_t PstatWriter::resource_report_count() const noexcept {
    return next_resource_report_index_;
}

std::size_t PstatWriter::commit_count() const noexcept {
    return next_commit_index_;
}

std::uint64_t PstatWriter::previous_commit_offset() const noexcept {
    return previous_commit_offset_;
}

void populate_pstat_chunk_stats(
    const std::filesystem::path& path,
    PstatInspectionResult& result) {
    if (result.last_valid_record_end_offset <= result.payload_begin_offset) {
        return;
    }
    std::ifstream input(path, std::ios::binary);
    if (!input.is_open()) {
        throw std::runtime_error("Unable to open PSTAT file: " + path.string());
    }
    for (std::uint64_t offset = result.payload_begin_offset;
         offset + sizeof(PstatRecordPrefix) + sizeof(PstatRecordTrailer) <=
             result.last_valid_record_end_offset;) {
        PstatRecordPrefix prefix{};
        read_pod_at(input, offset, prefix, path);
        if (!magic_matches(prefix.magic) || !verify_prefix_crc(prefix)) {
            throw std::runtime_error("PSTAT record prefix is corrupted: " + path.string());
        }
        if (prefix.total_bytes == 0U || offset + prefix.total_bytes > result.last_valid_record_end_offset) {
            throw std::runtime_error("PSTAT record overruns committed extent: " + path.string());
        }
        if (prefix.record_type == kRecordTypeChunk) {
            const std::vector<char> payload = read_record_payload(input, path, offset, prefix);
            if (payload.size() < sizeof(PstatChunkPayloadHeader)) {
                throw std::runtime_error("PSTAT chunk payload is truncated: " + path.string());
            }
            PstatChunkPayloadHeader chunk_header{};
            std::memcpy(&chunk_header, payload.data(), sizeof(chunk_header));
            if (!chunk_magic_matches(chunk_header.magic) ||
                payload.size() != sizeof(PstatChunkPayloadHeader) +
                    static_cast<std::size_t>(chunk_header.stored_bytes)) {
                throw std::runtime_error("PSTAT chunk header is invalid: " + path.string());
            }
            ++result.chunk_count;
            result.chunk_uncompressed_bytes += chunk_header.uncompressed_bytes;
            result.chunk_stored_bytes += chunk_header.stored_bytes;
        }
        offset += prefix.total_bytes;
    }
}

namespace {

// collect_chunk_stats reads the whole committed file to total its chunks, which stat-info
// reports; resume and record readers only need the newest COMMIT and skip that pass.
PstatInspectionResult inspect_pstat_impl(const std::filesystem::path& path, bool collect_chunk_stats) {
    PstatInspectionResult result;
    result.exists = std::filesystem::exists(path);
    if (!result.exists) {
        return result;
    }

    result.file_size_bytes = file_size_bytes(path);
    result.header = read_pstat_header_internal(path, &result.payload_begin_offset);

    const std::uint64_t aligned_end =
        result.payload_begin_offset +
        ((result.file_size_bytes - result.payload_begin_offset) / kPstatRecordAlignmentBytes) *
            kPstatRecordAlignmentBytes;
    const std::uint64_t first_record_end = result.payload_begin_offset + sizeof(PstatRecordTrailer);
    const std::uint64_t commit_record_bytes =
        sizeof(PstatRecordPrefix) + sizeof(PstatCommitPayload) + sizeof(PstatRecordTrailer);
    std::ifstream input(path, std::ios::binary);
    if (!input.is_open()) {
        throw std::runtime_error("Unable to open PSTAT file: " + path.string());
    }
    // Walk back from the end to the newest COMMIT. Records are contiguous, so the trailer of a
    // complete record lets the walk jump over the whole record instead of probing every 64 bytes.
    std::uint64_t record_end = aligned_end;
    while (record_end >= first_record_end) {
        PstatRecordTrailer trailer{};
        read_pod_at(input, record_end - sizeof(PstatRecordTrailer), trailer, path);
        if (magic_matches(trailer.magic) &&
            trailer.total_bytes >= sizeof(PstatRecordPrefix) + sizeof(PstatRecordTrailer) &&
            trailer.total_bytes % kPstatRecordAlignmentBytes == 0U &&
            trailer.total_bytes <= record_end - result.payload_begin_offset) {
            if (trailer.record_type == kRecordTypeCommit) {
                if (trailer.total_bytes >= commit_record_bytes) {
                    const std::uint64_t record_offset = record_end - trailer.total_bytes;
                    const auto commit = read_commit_record_at(path, record_offset, result.payload_begin_offset);
                    if (commit.has_value()) {
                        result.last_commit = commit;
                        result.last_valid_record_end_offset = record_offset + commit->record_total_bytes;
                        break;
                    }
                }
            } else {
                // A prefix has the same magic, type and total_bytes fields as a trailer. When the file ends
                // inside a record, the prefix of that partial record sits 64 bytes past the end of the
                // previous one and would pass as a trailer, putting every later jump 64 bytes off the record
                // boundaries. Jump only when the record start holds a matching prefix.
                PstatRecordPrefix prefix{};
                read_pod_at(input, record_end - trailer.total_bytes, prefix, path);
                if (magic_matches(prefix.magic) && verify_prefix_crc(prefix) &&
                    prefix.record_type == trailer.record_type && prefix.total_bytes == trailer.total_bytes &&
                    prefix.payload_crc64 == trailer.payload_crc64) {
                    record_end -= trailer.total_bytes;
                    continue;
                }
            }
        }
        if (record_end < first_record_end + kPstatRecordAlignmentBytes) {
            break;
        }
        record_end -= kPstatRecordAlignmentBytes;
    }

    if (result.last_commit.has_value()) {
        if (collect_chunk_stats) {
            populate_pstat_chunk_stats(path, result);
        } else {
            result.chunk_count = static_cast<std::size_t>(result.last_commit->chunks_committed);
            result.chunk_uncompressed_bytes = result.last_commit->chunk_uncompressed_bytes_committed;
            result.chunk_stored_bytes = result.last_commit->chunk_stored_bytes_committed;
        }
        result.dirty_tail_bytes =
            result.file_size_bytes - result.last_valid_record_end_offset;
        result.recoverable = true;
        result.clean_close =
            result.dirty_tail_bytes == 0U &&
            result.last_commit->commit_kind == PstatCommitKind::kFinalClose;
    } else {
        result.last_valid_record_end_offset = result.payload_begin_offset;
        result.dirty_tail_bytes = result.file_size_bytes - result.payload_begin_offset;
        result.recoverable = true;
        result.clean_close = false;
    }
    return result;
}

}  // namespace

PstatInspectionResult inspect_pstat(const std::filesystem::path& path) {
    return inspect_pstat_impl(path, true);
}

PstatRecoveryAction prepare_pstat_for_resume(
    const std::filesystem::path& path,
    const PstatResumeExpectation& expected) {
    PstatRecoveryAction action;
    action.inspection = inspect_pstat_impl(path, false);
    const bool zero_progress =
        expected.warmup_steps_completed == 0U &&
        expected.production_steps_completed == 0U &&
        expected.iterations_completed == 0U &&
        nearly_equal(expected.time_ps, 0.0);
    if (!action.inspection.exists) {
        // A new file would start empty and silently lose everything before the restart step.
        if (!zero_progress) {
            throw std::runtime_error(
                "PSTAT file is missing, but the run resumes after step " +
                std::to_string(expected.warmup_steps_completed + expected.production_steps_completed) +
                ": " + path.string() + ". Restore it, or start a new run in an empty directory.");
        }
        return action;
    }

    if (!action.inspection.last_commit.has_value()) {
        if (zero_progress) {
            action.truncate_to_offset = action.inspection.payload_begin_offset;
            action.next_thermo_sample_index = 0U;
            action.next_exchange_attempt_index = 0U;
            action.next_resource_report_index = 0U;
            action.next_reduced_potential_index = 0U;
            action.next_reduced_potential_matrix_block_index = 0U;
            action.next_force_term_sample_index = 0U;
            action.next_alchemical_sample_index = 0U;
            action.next_cv_sample_index = 0U;
            action.next_bias_state_index = 0U;
            action.next_abf_bin_state_index = 0U;
            action.next_chunk_index = 0U;
            action.next_chunk_uncompressed_bytes = 0U;
            action.next_chunk_stored_bytes = 0U;
            action.next_commit_index = 0U;
            action.previous_commit_offset = 0U;
            if (action.inspection.file_size_bytes != action.truncate_to_offset) {
                resize_file_to(path, action.truncate_to_offset);
                action.truncated = true;
                action.inspection.file_size_bytes = action.truncate_to_offset;
                action.inspection.dirty_tail_bytes = 0U;
            }
            return action;
        }
        throw std::runtime_error(
            "PSTAT file has no valid COMMIT to match resume progress: " + path.string());
    }

    std::optional<PstatCommitMetadata> matched = action.inspection.last_commit;
    while (matched.has_value() && !commit_matches_expected(*matched, expected)) {
        if (matched->previous_commit_offset == 0U) {
            matched.reset();
            break;
        }
        matched = read_commit_record_at(
            path,
            matched->previous_commit_offset,
            action.inspection.payload_begin_offset);
    }
    if (!matched.has_value()) {
        throw std::runtime_error(
            "No matching PSTAT COMMIT was found for the requested restart progress: " + path.string());
    }

    action.truncate_to_offset = matched->record_offset + matched->record_total_bytes;
    action.next_thermo_sample_index = matched->thermo_samples_committed;
    action.next_exchange_attempt_index = matched->exchange_attempts_committed;
    action.next_resource_report_index = matched->resource_reports_committed;
    action.next_reduced_potential_index = matched->reduced_potentials_committed;
    action.next_reduced_potential_matrix_block_index =
        matched->reduced_potential_matrix_blocks_committed;
    action.next_force_term_sample_index = matched->force_term_samples_committed;
    action.next_alchemical_sample_index = matched->alchemical_samples_committed;
    action.next_cv_sample_index = matched->cv_samples_committed;
    action.next_bias_state_index = matched->bias_states_committed;
    action.next_abf_bin_state_index = matched->abf_bin_states_committed;
    action.next_chunk_index = matched->chunks_committed;
    action.next_chunk_uncompressed_bytes = matched->chunk_uncompressed_bytes_committed;
    action.next_chunk_stored_bytes = matched->chunk_stored_bytes_committed;
    action.next_commit_index = matched->commit_index + 1U;
    action.previous_commit_offset = matched->record_offset;
    if (action.inspection.header.role != PstatRole::kRemdGlobal) {
        action.last_sample_step = last_sample_step_before(
            path,
            matched->record_offset,
            action.inspection.payload_begin_offset);
    }
    if (action.inspection.file_size_bytes != action.truncate_to_offset) {
        resize_file_to(path, action.truncate_to_offset);
        action.truncated = true;
    }
    action.inspection.file_size_bytes = action.truncate_to_offset;
    action.inspection.last_valid_record_end_offset = action.truncate_to_offset;
    action.inspection.dirty_tail_bytes = 0U;
    action.inspection.last_commit = matched;
    action.inspection.clean_close = matched->commit_kind == PstatCommitKind::kFinalClose;
    return action;
}

template <typename Callback>
void for_each_pstat_record(
    const std::filesystem::path& path,
    const Callback& on_record) {
    const PstatInspectionResult inspection = inspect_pstat_impl(path, false);
    if (!inspection.exists) {
        throw std::runtime_error("PSTAT file does not exist: " + path.string());
    }

    const std::uint64_t read_limit =
        inspection.last_commit.has_value()
            ? inspection.last_commit->record_offset + inspection.last_commit->record_total_bytes
            : inspection.file_size_bytes;

    std::ifstream input(path, std::ios::binary);
    if (!input.is_open()) {
        throw std::runtime_error("Unable to open PSTAT file: " + path.string());
    }

    auto emit_nested_records =
        [&](const std::vector<char>& uncompressed, const PstatChunkPayloadHeader& chunk_header) {
            std::size_t emitted = 0U;
            for (std::uint64_t nested_offset = 0U;
                 nested_offset + sizeof(PstatRecordPrefix) + sizeof(PstatRecordTrailer) <=
                     uncompressed.size();) {
                PstatRecordPrefix nested_prefix{};
                std::memcpy(
                    &nested_prefix,
                    uncompressed.data() + static_cast<std::size_t>(nested_offset),
                    sizeof(nested_prefix));
                if (!magic_matches(nested_prefix.magic) || !verify_prefix_crc(nested_prefix)) {
                    throw std::runtime_error("PSTAT chunk nested record prefix is corrupted: " + path.string());
                }
                if (nested_prefix.record_type != chunk_header.logical_record_type ||
                    nested_prefix.total_bytes == 0U ||
                    nested_offset + nested_prefix.total_bytes > uncompressed.size() ||
                    nested_prefix.total_bytes <
                        sizeof(PstatRecordPrefix) + nested_prefix.payload_bytes + sizeof(PstatRecordTrailer)) {
                    throw std::runtime_error("PSTAT chunk nested record bounds are invalid: " + path.string());
                }
                std::vector<char> nested_payload(
                    static_cast<std::size_t>(nested_prefix.payload_bytes),
                    '\0');
                std::memcpy(
                    nested_payload.data(),
                    uncompressed.data() + static_cast<std::size_t>(nested_offset) +
                        sizeof(PstatRecordPrefix),
                    nested_payload.size());
                if (crc64_compute(nested_payload.data(), nested_payload.size()) !=
                    nested_prefix.payload_crc64) {
                    throw std::runtime_error("PSTAT chunk nested payload CRC mismatch: " + path.string());
                }
                PstatRecordTrailer nested_trailer{};
                std::memcpy(
                    &nested_trailer,
                    uncompressed.data() + static_cast<std::size_t>(
                        nested_offset + nested_prefix.total_bytes - sizeof(PstatRecordTrailer)),
                    sizeof(nested_trailer));
                if (!magic_matches(nested_trailer.magic) ||
                    nested_trailer.record_type != nested_prefix.record_type ||
                    nested_trailer.total_bytes != nested_prefix.total_bytes ||
                    nested_trailer.payload_crc64 != nested_prefix.payload_crc64) {
                    throw std::runtime_error("PSTAT chunk nested trailer mismatch: " + path.string());
                }
                on_record(nested_prefix, nested_payload, path);
                nested_offset += nested_prefix.total_bytes;
                ++emitted;
            }
            if (emitted != static_cast<std::size_t>(chunk_header.record_count)) {
                throw std::runtime_error("PSTAT chunk record count mismatch: " + path.string());
            }
        };

    for (std::uint64_t offset = inspection.payload_begin_offset;
         offset + sizeof(PstatRecordPrefix) + sizeof(PstatRecordTrailer) <= read_limit;) {
        PstatRecordPrefix prefix{};
        read_pod_at(input, offset, prefix, path);
        if (!magic_matches(prefix.magic) || !verify_prefix_crc(prefix)) {
            throw std::runtime_error("PSTAT record prefix is corrupted: " + path.string());
        }
        if (prefix.total_bytes == 0U || offset + prefix.total_bytes > read_limit) {
            throw std::runtime_error("PSTAT record overruns committed extent: " + path.string());
        }
        const std::uint64_t record_offset = offset;
        offset += prefix.total_bytes;
        if (prefix.record_type == kRecordTypeChunk) {
            const std::vector<char> payload = read_record_payload(input, path, record_offset, prefix);
            if (payload.size() < sizeof(PstatChunkPayloadHeader)) {
                throw std::runtime_error("PSTAT chunk payload is truncated: " + path.string());
            }
            PstatChunkPayloadHeader chunk_header{};
            std::memcpy(&chunk_header, payload.data(), sizeof(chunk_header));
            if (payload.size() != sizeof(PstatChunkPayloadHeader) +
                    static_cast<std::size_t>(chunk_header.stored_bytes)) {
                throw std::runtime_error("PSTAT chunk payload size is invalid: " + path.string());
            }
            const std::vector<char> uncompressed = decode_chunk_uncompressed_payload(
                chunk_header,
                payload.data() + sizeof(PstatChunkPayloadHeader),
                path);
            emit_nested_records(uncompressed, chunk_header);
        } else {
            const std::vector<char> payload = read_record_payload(input, path, record_offset, prefix);
            on_record(prefix, payload, path);
        }
    }
}

void for_each_pstat_thermo_sample(
    const std::filesystem::path& path,
    const PstatThermoSampleCallback& on_sample) {
    for_each_pstat_record(
        path,
        [&](const PstatRecordPrefix& prefix,
            const std::vector<char>& payload_bytes,
            const std::filesystem::path& record_path) {
            if (prefix.record_type != kRecordTypeThermoSample) {
                return;
            }
            if (payload_bytes.size() != sizeof(PstatThermoPayload)) {
                throw std::runtime_error("PSTAT thermo payload size is invalid: " + record_path.string());
            }
            PstatThermoPayload payload{};
            std::memcpy(&payload, payload_bytes.data(), sizeof(payload));

            PstatThermoSample sample{};
            sample.replica_slot = static_cast<std::size_t>(payload.replica_slot);
            sample.temperature_index = static_cast<std::size_t>(payload.temperature_index);
            sample.walker_id = static_cast<std::size_t>(payload.walker_id);
            sample.target_temperature_k = payload.target_temperature_k;
            sample.lambda_index = static_cast<std::size_t>(payload.reserved[0]);
            sample.hamiltonian_state_id = static_cast<std::size_t>(payload.reserved[1]);
            sample.lambda =
                (payload.reserved[0] == 0U && payload.reserved[1] == 0U && payload.reserved[2] == 0U)
                    ? 1.0
                    : std::bit_cast<double>(payload.reserved[2]);
            sample.sample.phase = phase_value_from_code(payload.phase_code);
            sample.sample.iteration = static_cast<std::size_t>(payload.iteration);
            sample.sample.step = static_cast<std::size_t>(payload.step);
            sample.sample.time_ps = payload.time_ps;
            sample.sample.bond_potential_kjmol = payload.bond_potential_kjmol;
            sample.sample.hps_potential_kjmol = payload.hps_potential_kjmol;
            sample.sample.debye_potential_kjmol = payload.debye_potential_kjmol;
            sample.sample.potential_energy_kjmol = payload.potential_energy_kjmol;
            sample.sample.kinetic_energy_kjmol = payload.kinetic_energy_kjmol;
            sample.sample.total_energy_kjmol = payload.total_energy_kjmol;
            sample.sample.temperature_k = payload.temperature_k;
            sample.sample.max_force_norm = payload.max_force_norm;
            sample.sample.neighbor_tile_pairs = static_cast<std::size_t>(payload.neighbor_tile_pairs);
            sample.sample.neighbor_particle_pairs = static_cast<std::size_t>(payload.neighbor_particle_pairs);
            sample.sample.neighbor_list_rebuilt = payload.neighbor_list_rebuilt != 0U;
            if (on_sample) {
                on_sample(sample);
            }
        });
}

void for_each_pstat_exchange_attempt(
    const std::filesystem::path& path,
    const PstatExchangeAttemptCallback& on_attempt) {
    for_each_pstat_record(
        path,
        [&](const PstatRecordPrefix& prefix,
            const std::vector<char>& payload_bytes,
            const std::filesystem::path& record_path) {
        if (prefix.record_type == kRecordTypeExchangeAttempt) {
            if (payload_bytes.size() != sizeof(PstatExchangePayload)) {
                throw std::runtime_error("PSTAT exchange payload size is invalid: " + record_path.string());
            }
            PstatExchangePayload payload{};
            std::memcpy(&payload, payload_bytes.data(), sizeof(payload));

            hpcmd::remd::ExchangeAttempt attempt{};
            attempt.iteration = static_cast<std::size_t>(payload.iteration);
            attempt.sweep = static_cast<std::size_t>(payload.sweep);
            attempt.parity = exchange_parity_from_code(payload.parity_code);
            attempt.axis = exchange_axis_from_code(payload.reserved[0]);
            attempt.lower_temperature_index = static_cast<std::size_t>(payload.lower_temperature_index);
            attempt.upper_temperature_index = static_cast<std::size_t>(payload.upper_temperature_index);
            attempt.lower_replica_index = static_cast<std::size_t>(payload.lower_replica_index);
            attempt.upper_replica_index = static_cast<std::size_t>(payload.upper_replica_index);
            attempt.lower_slot_temperature_index = static_cast<std::size_t>(payload.reserved[1]);
            attempt.upper_slot_temperature_index = static_cast<std::size_t>(payload.reserved[2]);
            attempt.lower_walker_id_before = static_cast<std::size_t>(payload.lower_walker_id_before);
            attempt.upper_walker_id_before = static_cast<std::size_t>(payload.upper_walker_id_before);
            attempt.lower_walker_id_after = static_cast<std::size_t>(payload.lower_walker_id_after);
            attempt.upper_walker_id_after = static_cast<std::size_t>(payload.upper_walker_id_after);
            attempt.lower_temperature_k = payload.lower_temperature_k;
            attempt.upper_temperature_k = payload.upper_temperature_k;
            attempt.lower_potential_kjmol = payload.lower_potential_kjmol;
            attempt.upper_potential_kjmol = payload.upper_potential_kjmol;
            attempt.lower_velocity_scale = payload.lower_velocity_scale;
            attempt.upper_velocity_scale = payload.upper_velocity_scale;
            attempt.decision.exponent = payload.exponent;
            attempt.decision.probability = payload.probability;
            attempt.decision.random_unit = payload.random_unit;
            attempt.decision.accepted = payload.accepted != 0U;
            if (on_attempt) {
                on_attempt(attempt);
            }
        }
        });
}

void for_each_pstat_reduced_potential(
    const std::filesystem::path& path,
    const PstatReducedPotentialCallback& on_sample) {
    for_each_pstat_record(
        path,
        [&](const PstatRecordPrefix& prefix,
            const std::vector<char>& payload_bytes,
            const std::filesystem::path& record_path) {
            if (prefix.record_type != kRecordTypeReducedPotential) {
                return;
            }
            if (payload_bytes.size() != sizeof(PstatReducedPotentialPayload)) {
                throw std::runtime_error("PSTAT reduced-potential payload size is invalid: " + record_path.string());
            }
            PstatReducedPotentialPayload payload{};
            std::memcpy(&payload, payload_bytes.data(), sizeof(payload));

            PstatReducedPotentialSample sample{};
            sample.iteration = static_cast<std::size_t>(payload.iteration);
            sample.sweep = static_cast<std::size_t>(payload.sweep);
            sample.configuration_slot = static_cast<std::size_t>(payload.configuration_slot);
            sample.configuration_walker_id = static_cast<std::size_t>(payload.configuration_walker_id);
            sample.target_slot = static_cast<std::size_t>(payload.target_slot);
            sample.target_temperature_index = static_cast<std::size_t>(payload.target_temperature_index);
            sample.target_lambda_index = static_cast<std::size_t>(payload.target_lambda_index);
            sample.target_hamiltonian_state_id = static_cast<std::size_t>(payload.target_hamiltonian_state_id);
            sample.axis = exchange_axis_from_code(payload.axis_code);
            sample.target_temperature_k = payload.target_temperature_k;
            sample.target_lambda = payload.target_lambda;
            sample.beta_mol_per_kj = payload.beta_mol_per_kj;
            sample.potential_kjmol = payload.potential_kjmol;
            sample.reduced_potential = payload.reduced_potential;
            sample.swapped_configuration = payload.swapped_configuration != 0U;
            if (on_sample) {
                on_sample(sample);
            }
        });
}

void for_each_pstat_reduced_potential_matrix_block(
    const std::filesystem::path& path,
    const PstatReducedPotentialMatrixBlockCallback& on_block) {
    for_each_pstat_record(
        path,
        [&](const PstatRecordPrefix& prefix,
            const std::vector<char>& payload,
            const std::filesystem::path& record_path) {
            if (prefix.record_type != kRecordTypeReducedPotentialMatrixBlock) {
                return;
            }
            if (payload.size() < sizeof(PstatReducedPotentialMatrixHeaderPayload)) {
                throw std::runtime_error(
                    "PSTAT reduced-potential matrix payload size is invalid: " +
                    record_path.string());
            }

            PstatReducedPotentialMatrixHeaderPayload header{};
            std::memcpy(&header, payload.data(), sizeof(header));
            const std::size_t target_count = static_cast<std::size_t>(header.target_state_count);
            const std::size_t expected_bytes =
                sizeof(PstatReducedPotentialMatrixHeaderPayload) +
                target_count * sizeof(PstatReducedPotentialMatrixEntryPayload);
            if (payload.size() != expected_bytes) {
                throw std::runtime_error(
                    "PSTAT reduced-potential matrix target count disagrees with payload size: " +
                    record_path.string());
            }

            PstatReducedPotentialMatrixBlock block{};
            block.step = static_cast<std::size_t>(header.step);
            block.iteration = static_cast<std::size_t>(header.iteration);
            block.sweep = static_cast<std::size_t>(header.sweep);
            block.configuration_slot = static_cast<std::size_t>(header.configuration_slot);
            block.configuration_walker_id = static_cast<std::size_t>(header.configuration_walker_id);
            block.temperature_index = static_cast<std::size_t>(header.temperature_index);
            block.lambda_index = static_cast<std::size_t>(header.lambda_index);
            block.hamiltonian_state_id = static_cast<std::size_t>(header.hamiltonian_state_id);
            block.time_ps = header.time_ps;
            block.sampled_temperature_k = header.sampled_temperature_k;
            block.sampled_lambda = header.sampled_lambda;
            block.target_temperature_index.reserve(target_count);
            block.target_lambda_index.reserve(target_count);
            block.target_hamiltonian_state_id.reserve(target_count);
            block.target_temperature_k.reserve(target_count);
            block.target_lambda.reserve(target_count);
            block.beta_mol_per_kj.reserve(target_count);
            block.potential_kjmol.reserve(target_count);
            block.reduced_potential.reserve(target_count);

            for (std::size_t index = 0; index < target_count; ++index) {
                PstatReducedPotentialMatrixEntryPayload entry{};
                std::memcpy(
                    &entry,
                    payload.data() + sizeof(PstatReducedPotentialMatrixHeaderPayload) +
                        index * sizeof(PstatReducedPotentialMatrixEntryPayload),
                    sizeof(entry));
                block.target_temperature_index.push_back(
                    static_cast<std::size_t>(entry.target_temperature_index));
                block.target_lambda_index.push_back(static_cast<std::size_t>(entry.target_lambda_index));
                block.target_hamiltonian_state_id.push_back(
                    static_cast<std::size_t>(entry.target_hamiltonian_state_id));
                block.target_temperature_k.push_back(entry.target_temperature_k);
                block.target_lambda.push_back(entry.target_lambda);
                block.beta_mol_per_kj.push_back(entry.beta_mol_per_kj);
                block.potential_kjmol.push_back(entry.potential_kjmol);
                block.reduced_potential.push_back(entry.reduced_potential);
            }
            if (on_block) {
                on_block(block);
            }
        });
}

void for_each_pstat_force_term_sample(
    const std::filesystem::path& path,
    const PstatForceTermSampleCallback& on_sample) {
    for_each_pstat_record(
        path,
        [&](const PstatRecordPrefix& prefix,
            const std::vector<char>& payload_bytes,
            const std::filesystem::path& record_path) {
            if (prefix.record_type != kRecordTypeForceTermSample) {
                return;
            }
            if (payload_bytes.size() != kPstatForceTermPayloadV1Bytes &&
                payload_bytes.size() != sizeof(PstatForceTermPayload)) {
                throw std::runtime_error("PSTAT force-term payload size is invalid: " + record_path.string());
            }
            PstatForceTermPayload payload{};
            std::memcpy(
                &payload,
                payload_bytes.data(),
                std::min<std::size_t>(payload_bytes.size(), sizeof(payload)));

            PstatForceTermSample sample{};
            sample.replica_slot = static_cast<std::size_t>(payload.replica_slot);
            sample.temperature_index = static_cast<std::size_t>(payload.temperature_index);
            sample.walker_id = static_cast<std::size_t>(payload.walker_id);
            sample.step = static_cast<std::size_t>(payload.step);
            sample.iteration = static_cast<std::size_t>(payload.iteration);
            sample.hamiltonian_state_id = static_cast<std::size_t>(payload.hamiltonian_state_id);
            sample.time_ps = payload.time_ps;
            sample.target_temperature_k = payload.target_temperature_k;
            sample.lambda = payload.lambda;
            sample.bond_potential_kjmol = payload.bond_potential_kjmol;
            sample.angle_potential_kjmol = payload.angle_potential_kjmol;
            sample.dihedral_potential_kjmol = payload.dihedral_potential_kjmol;
            sample.hps_potential_kjmol = payload.hps_potential_kjmol;
            sample.debye_potential_kjmol = payload.debye_potential_kjmol;
            sample.potential_energy_kjmol = payload.potential_energy_kjmol;
            sample.max_force_norm = payload.max_force_norm;
            sample.pair_task_imbalance_ratio = payload.pair_task_imbalance_ratio;
            sample.dense_pair_fraction = payload.dense_pair_fraction;
            sample.hps_pairs = static_cast<std::size_t>(payload.hps_pairs);
            sample.debye_pairs = static_cast<std::size_t>(payload.debye_pairs);
            sample.neighbor_tile_pairs = static_cast<std::size_t>(payload.neighbor_tile_pairs);
            sample.neighbor_particle_pairs = static_cast<std::size_t>(payload.neighbor_particle_pairs);
            sample.pair_dynamic_chunks = static_cast<std::size_t>(payload.pair_dynamic_chunks);
            sample.pairlist_seconds = payload.pairlist_seconds;
            sample.bond_force_seconds = payload.bond_force_seconds;
            sample.nonbonded_force_seconds = payload.nonbonded_force_seconds;
            sample.hps_force_seconds = payload.hps_force_seconds;
            sample.debye_force_seconds = payload.debye_force_seconds;
            sample.force_reduce_seconds = payload.force_reduce_seconds;
            sample.force_total_seconds = payload.force_total_seconds;
            sample.pairs_per_second = payload.pairs_per_second;
            sample.local_force_buffer_bytes = static_cast<std::size_t>(payload.local_force_buffer_bytes);
            sample.phase = phase_value_from_code(payload.phase_code);
            sample.neighbor_list_rebuilt = payload.neighbor_list_rebuilt != 0U;
            if (on_sample) {
                on_sample(sample);
            }
        });
}

void for_each_pstat_alchemical_sample(
    const std::filesystem::path& path,
    const PstatAlchemicalSampleCallback& on_sample) {
    for_each_pstat_record(
        path,
        [&](const PstatRecordPrefix& prefix,
            const std::vector<char>& payload_bytes,
            const std::filesystem::path& record_path) {
            if (prefix.record_type != kRecordTypeAlchemicalSample) {
                return;
            }
            if (payload_bytes.size() != sizeof(PstatAlchemicalPayload)) {
                throw std::runtime_error("PSTAT alchemical payload size is invalid: " + record_path.string());
            }
            PstatAlchemicalPayload payload{};
            std::memcpy(&payload, payload_bytes.data(), sizeof(payload));

            PstatAlchemicalSample sample{};
            sample.replica_slot = static_cast<std::size_t>(payload.replica_slot);
            sample.temperature_index = static_cast<std::size_t>(payload.temperature_index);
            sample.walker_id = static_cast<std::size_t>(payload.walker_id);
            sample.step = static_cast<std::size_t>(payload.step);
            sample.iteration = static_cast<std::size_t>(payload.iteration);
            sample.lambda_index = static_cast<std::size_t>(payload.lambda_index);
            sample.hamiltonian_state_id = static_cast<std::size_t>(payload.hamiltonian_state_id);
            sample.time_ps = payload.time_ps;
            sample.target_temperature_k = payload.target_temperature_k;
            sample.lambda_elec = payload.lambda_elec;
            sample.lambda_nb = payload.lambda_nb;
            sample.potential_energy_kjmol = payload.potential_energy_kjmol;
            sample.hps_potential_kjmol = payload.hps_potential_kjmol;
            sample.debye_potential_kjmol = payload.debye_potential_kjmol;
            sample.restraint_potential_kjmol = payload.restraint_potential_kjmol;
            sample.dhdl_elec_kjmol = payload.dhdl_elec_kjmol;
            sample.dhdl_nb_kjmol = payload.dhdl_nb_kjmol;
            sample.tagged_particles = static_cast<std::size_t>(payload.tagged_particles);
            sample.phase = phase_value_from_code(payload.phase_code);
            if (on_sample) {
                on_sample(sample);
            }
        });
}

void for_each_pstat_cv_sample(
    const std::filesystem::path& path,
    const PstatCvSampleCallback& on_sample) {
    for_each_pstat_record(
        path,
        [&](const PstatRecordPrefix& prefix,
            const std::vector<char>& payload_bytes,
            const std::filesystem::path& record_path) {
            if (prefix.record_type != kRecordTypeCvSample) {
                return;
            }
            if (payload_bytes.size() != sizeof(PstatCvSamplePayload)) {
                throw std::runtime_error("PSTAT CV sample payload size is invalid: " + record_path.string());
            }
            PstatCvSamplePayload payload{};
            std::memcpy(&payload, payload_bytes.data(), sizeof(payload));

            PstatCvSample sample{};
            sample.replica_slot = static_cast<std::size_t>(payload.replica_slot);
            sample.temperature_index = static_cast<std::size_t>(payload.temperature_index);
            sample.walker_id = static_cast<std::size_t>(payload.walker_id);
            sample.step = static_cast<std::size_t>(payload.step);
            sample.iteration = static_cast<std::size_t>(payload.iteration);
            sample.lambda_index = static_cast<std::size_t>(payload.lambda_index);
            sample.hamiltonian_state_id = static_cast<std::size_t>(payload.hamiltonian_state_id);
            sample.time_ps = payload.time_ps;
            sample.target_temperature_k = payload.target_temperature_k;
            sample.lambda = payload.lambda;
            sample.cv_kind = cv_kind_from_code(payload.cv_kind);
            sample.bias_kind = bias_kind_from_code(payload.bias_kind);
            sample.chain = static_cast<std::size_t>(payload.chain);
            sample.axis = axis_char_from_code(payload.axis_code);
            sample.cv_center_nm = payload.cv_center_nm;
            sample.value_nm = payload.value_nm;
            sample.bias_center_nm = payload.bias_center_nm;
            sample.bias_half_width_nm = payload.bias_half_width_nm;
            sample.bias_k_kjmol_nm2 = payload.bias_k_kjmol_nm2;
            sample.bias_energy_kjmol = payload.bias_energy_kjmol;
            sample.bias_force_kjmol_per_nm = payload.bias_force_kjmol_per_nm;
            sample.phase = phase_value_from_code(payload.phase_code);
            if (on_sample) {
                on_sample(sample);
            }
        });
}

void for_each_pstat_bias_state(
    const std::filesystem::path& path,
    const PstatBiasStateCallback& on_state) {
    for_each_pstat_record(
        path,
        [&](const PstatRecordPrefix& prefix,
            const std::vector<char>& payload_bytes,
            const std::filesystem::path& record_path) {
            if (prefix.record_type != kRecordTypeBiasState) {
                return;
            }
            if (payload_bytes.size() != sizeof(PstatBiasStatePayload)) {
                throw std::runtime_error("PSTAT bias-state payload size is invalid: " + record_path.string());
            }
            PstatBiasStatePayload payload{};
            std::memcpy(&payload, payload_bytes.data(), sizeof(payload));

            PstatBiasState state{};
            state.replica_slot = static_cast<std::size_t>(payload.replica_slot);
            state.temperature_index = static_cast<std::size_t>(payload.temperature_index);
            state.walker_id = static_cast<std::size_t>(payload.walker_id);
            state.step = static_cast<std::size_t>(payload.step);
            state.iteration = static_cast<std::size_t>(payload.iteration);
            state.lambda_index = static_cast<std::size_t>(payload.lambda_index);
            state.hamiltonian_state_id = static_cast<std::size_t>(payload.hamiltonian_state_id);
            state.time_ps = payload.time_ps;
            state.target_temperature_k = payload.target_temperature_k;
            state.lambda = payload.lambda;
            state.cv_kind = cv_kind_from_code(payload.cv_kind);
            state.bias_kind = bias_kind_from_code(payload.bias_kind);
            state.chain = static_cast<std::size_t>(payload.chain);
            state.axis = axis_char_from_code(payload.axis_code);
            state.cv_center_nm = payload.cv_center_nm;
            state.bias_center_nm = payload.bias_center_nm;
            state.bias_half_width_nm = payload.bias_half_width_nm;
            state.bias_k_kjmol_nm2 = payload.bias_k_kjmol_nm2;
            state.bias_energy_kjmol = payload.bias_energy_kjmol;
            state.bias_force_kjmol_per_nm = payload.bias_force_kjmol_per_nm;
            state.histogram_bins = static_cast<std::size_t>(payload.histogram_bins);
            state.histogram_samples = static_cast<std::size_t>(payload.histogram_samples);
            state.histogram_min_nm = payload.histogram_min_nm;
            state.histogram_max_nm = payload.histogram_max_nm;
            state.phase = phase_value_from_code(payload.phase_code);
            if (on_state) {
                on_state(state);
            }
        });
}

void for_each_pstat_abf_bin_state(
    const std::filesystem::path& path,
    const PstatAbfBinStateCallback& on_state) {
    for_each_pstat_record(
        path,
        [&](const PstatRecordPrefix& prefix,
            const std::vector<char>& payload_bytes,
            const std::filesystem::path& record_path) {
            if (prefix.record_type != kRecordTypeAbfBinState) {
                return;
            }
            if (payload_bytes.size() != sizeof(PstatAbfBinStatePayload)) {
                throw std::runtime_error("PSTAT ABF bin-state payload size is invalid: " + record_path.string());
            }
            PstatAbfBinStatePayload payload{};
            std::memcpy(&payload, payload_bytes.data(), sizeof(payload));

            PstatAbfBinState state{};
            state.replica_slot = static_cast<std::size_t>(payload.replica_slot);
            state.temperature_index = static_cast<std::size_t>(payload.temperature_index);
            state.walker_id = static_cast<std::size_t>(payload.walker_id);
            state.step = static_cast<std::size_t>(payload.step);
            state.iteration = static_cast<std::size_t>(payload.iteration);
            state.lambda_index = static_cast<std::size_t>(payload.lambda_index);
            state.hamiltonian_state_id = static_cast<std::size_t>(payload.hamiltonian_state_id);
            state.time_ps = payload.time_ps;
            state.target_temperature_k = payload.target_temperature_k;
            state.lambda = payload.lambda;
            state.cv_kind = cv_kind_from_code(payload.cv_kind);
            state.bias_kind = bias_kind_from_code(payload.bias_kind);
            state.chain = static_cast<std::size_t>(payload.chain);
            state.axis = axis_char_from_code(payload.axis_code);
            state.bin_index = static_cast<std::size_t>(payload.bin_index);
            state.bin_samples = static_cast<std::size_t>(payload.bin_samples);
            state.total_samples = static_cast<std::size_t>(payload.total_samples);
            state.out_of_range_samples = static_cast<std::size_t>(payload.out_of_range_samples);
            state.histogram_bins = static_cast<std::size_t>(payload.histogram_bins);
            state.window_id = static_cast<std::size_t>(payload.reserved[0]);
            state.window_count = payload.reserved[1] == 0U
                ? 1U
                : static_cast<std::size_t>(payload.reserved[1]);
            state.cv_center_nm = payload.cv_center_nm;
            state.range_min_nm = payload.range_min_nm;
            state.range_max_nm = payload.range_max_nm;
            state.bin_width_nm = payload.bin_width_nm;
            state.bin_center_nm = payload.bin_center_nm;
            state.bin_min_nm = payload.bin_min_nm;
            state.bin_max_nm = payload.bin_max_nm;
            state.mean_force_kjmol_per_nm = payload.mean_force_kjmol_per_nm;
            state.force_m2 = payload.force_m2;
            state.applied_bias_force_kjmol_per_nm = payload.applied_bias_force_kjmol_per_nm;
            state.phase = phase_value_from_code(payload.phase_code);
            if (on_state) {
                on_state(state);
            }
        });
}

void for_each_pstat_resource_report(
    const std::filesystem::path& path,
    const PstatResourceReportCallback& on_report) {
    for_each_pstat_record(
        path,
        [&](const PstatRecordPrefix& prefix,
            const std::vector<char>& payload,
            const std::filesystem::path& record_path) {
            (void)record_path;
            if (prefix.record_type != kRecordTypeResourceReport) {
                return;
            }
            if (on_report) {
                on_report(PstatResourceReportRecord{
                    static_cast<std::size_t>(prefix.sequence_id),
                    std::string(payload.begin(), payload.end()),
                });
            }
        });
}

std::vector<PstatThermoSample> read_pstat_thermo_samples(const std::filesystem::path& path) {
    std::vector<PstatThermoSample> samples;
    for_each_pstat_thermo_sample(
        path,
        [&](const PstatThermoSample& sample) {
            samples.push_back(sample);
        });
    return samples;
}

std::vector<hpcmd::remd::ExchangeAttempt> read_pstat_exchange_attempts(
    const std::filesystem::path& path) {
    std::vector<hpcmd::remd::ExchangeAttempt> attempts;
    for_each_pstat_exchange_attempt(
        path,
        [&](const hpcmd::remd::ExchangeAttempt& attempt) {
            attempts.push_back(attempt);
        });
    return attempts;
}

std::vector<PstatReducedPotentialSample> read_pstat_reduced_potentials(
    const std::filesystem::path& path) {
    std::vector<PstatReducedPotentialSample> samples;
    for_each_pstat_reduced_potential(
        path,
        [&](const PstatReducedPotentialSample& sample) {
            samples.push_back(sample);
        });
    return samples;
}

std::vector<PstatReducedPotentialMatrixBlock> read_pstat_reduced_potential_matrix_blocks(
    const std::filesystem::path& path) {
    std::vector<PstatReducedPotentialMatrixBlock> blocks;
    for_each_pstat_reduced_potential_matrix_block(
        path,
        [&](const PstatReducedPotentialMatrixBlock& block) {
            blocks.push_back(block);
        });
    return blocks;
}

std::vector<PstatForceTermSample> read_pstat_force_term_samples(
    const std::filesystem::path& path) {
    std::vector<PstatForceTermSample> samples;
    for_each_pstat_force_term_sample(
        path,
        [&](const PstatForceTermSample& sample) {
            samples.push_back(sample);
        });
    return samples;
}

std::vector<PstatAlchemicalSample> read_pstat_alchemical_samples(
    const std::filesystem::path& path) {
    std::vector<PstatAlchemicalSample> samples;
    for_each_pstat_alchemical_sample(
        path,
        [&](const PstatAlchemicalSample& sample) {
            samples.push_back(sample);
        });
    return samples;
}

std::vector<PstatCvSample> read_pstat_cv_samples(
    const std::filesystem::path& path) {
    std::vector<PstatCvSample> samples;
    for_each_pstat_cv_sample(
        path,
        [&](const PstatCvSample& sample) {
            samples.push_back(sample);
        });
    return samples;
}

std::vector<PstatBiasState> read_pstat_bias_states(
    const std::filesystem::path& path) {
    std::vector<PstatBiasState> states;
    for_each_pstat_bias_state(
        path,
        [&](const PstatBiasState& state) {
            states.push_back(state);
        });
    return states;
}

std::vector<PstatAbfBinState> read_pstat_abf_bin_states(
    const std::filesystem::path& path) {
    std::vector<PstatAbfBinState> states;
    for_each_pstat_abf_bin_state(
        path,
        [&](const PstatAbfBinState& state) {
            states.push_back(state);
        });
    return states;
}

}  // namespace hpcmd::io
