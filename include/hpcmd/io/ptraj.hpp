#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "hpcmd/core/model.hpp"
#include "hpcmd/core/soa_state.hpp"

namespace hpcmd::io {

inline constexpr const char* kDefaultPtrajName = "traj.ptraj";
// Version 1 frames carry x, y, z, vx, vy, vz planes; version 2 frames carry x, y, z only, so
// a reader that predates version 2 fails on the CRC instead of reading velocities that are not there.
inline constexpr std::uint32_t kPtrajVersion = 1U;
inline constexpr std::uint32_t kPtrajVersionPositionsOnly = 2U;
inline constexpr std::uint32_t kPtrajPayloadAlignmentBytes = 4096U;
inline constexpr std::uint32_t kPtrajRecordAlignmentBytes = 64U;

enum class PtrajRole {
    kSingle,
    kRemdSlot,
};

enum class PtrajCommitKind : std::uint32_t {
    kPeriodic = 1U,
    kFinalClose = 2U,
};

struct PtrajHeader {
    std::uint32_t version = kPtrajVersion;
    std::uint64_t header_region_bytes = 0;
    std::uint32_t payload_alignment_bytes = kPtrajPayloadAlignmentBytes;
    std::uint32_t record_alignment_bytes = kPtrajRecordAlignmentBytes;
    std::size_t particle_count = 0;
    std::size_t chain_count = 0;
    std::size_t plane_stride_floats = 0;
    std::size_t plane_stride_bytes = 0;
    std::size_t frame_payload_bytes = 0;
    std::size_t frame_record_total_bytes = 0;
    bool has_velocities = true;
    PtrajRole trajectory_role = PtrajRole::kSingle;
    std::optional<std::size_t> slot_index{};
    std::string model_name{};
    std::uint64_t model_fingerprint_u64 = 0;
    // Headers without this key predate forcefield ids (legacy HPS era).
    std::string forcefield_id{"hps_urry_legacy"};
    std::string forcefield_hash{};
    std::string forcefield_source{};
    hpcmd::core::Box box{};
    double timestep_fs = 0.0;
    std::size_t save_interval_steps = 1;
    std::string build{};
    std::string created_at_utc{};
    std::string raw_json{};
};

struct PtrajFrameMetadata {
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

struct PtrajCommitMetadata {
    std::size_t commit_index = 0;
    std::size_t committed_frame_count = 0;
    std::size_t warmup_steps_completed = 0;
    std::size_t production_steps_completed = 0;
    std::size_t iterations_completed = 0;
    double time_ps = 0.0;
    std::size_t replica_slot = 0;
    std::size_t temperature_index = 0;
    std::size_t walker_id = 0;
    double target_temperature_k = 0.0;
    std::uint64_t previous_commit_offset = 0;
    PtrajCommitKind commit_kind = PtrajCommitKind::kPeriodic;
    std::uint64_t record_offset = 0;
    std::uint64_t record_total_bytes = 0;
};

struct PtrajResumeExpectation {
    std::size_t warmup_steps_completed = 0;
    std::size_t production_steps_completed = 0;
    std::size_t iterations_completed = 0;
    double time_ps = 0.0;
    std::size_t replica_slot = 0;
    std::size_t temperature_index = 0;
    std::size_t walker_id = 0;
    double target_temperature_k = 0.0;
};

struct PtrajInspectionResult {
    bool exists = false;
    std::uint64_t file_size_bytes = 0;
    std::uint64_t payload_begin_offset = 0;
    std::uint64_t last_valid_record_end_offset = 0;
    std::uint64_t dirty_tail_bytes = 0;
    bool recoverable = false;
    bool clean_close = false;
    PtrajHeader header{};
    std::optional<PtrajCommitMetadata> last_commit{};
};

struct PtrajRecoveryAction {
    PtrajInspectionResult inspection{};
    bool truncated = false;
    std::uint64_t truncate_to_offset = 0;
    std::size_t next_frame_index = 0;
    std::size_t next_commit_index = 0;
    std::uint64_t previous_commit_offset = 0;
    // Step of the newest frame kept. A final_close COMMIT, and REMD's iteration-end
    // COMMIT, follow the frame of their own step, so a resume must not write it again.
    std::optional<std::size_t> last_frame_step{};
};

// vx, vy and vz are empty for trajectories written without velocities.
using PtrajFrameCallback = std::function<void(
    const PtrajFrameMetadata& metadata,
    const std::vector<float>& x,
    const std::vector<float>& y,
    const std::vector<float>& z,
    const std::vector<float>& vx,
    const std::vector<float>& vy,
    const std::vector<float>& vz)>;

[[nodiscard]] bool is_ptraj_path(const std::filesystem::path& path);

[[nodiscard]] std::uint64_t compute_ptraj_model_fingerprint(
    const hpcmd::core::Model& model);

[[nodiscard]] PtrajHeader make_ptraj_header(
    const hpcmd::core::Model& model,
    PtrajRole role,
    std::optional<std::size_t> slot_index,
    double timestep_fs,
    std::size_t save_interval_steps,
    const std::string& build,
    bool include_velocities = true);

class PtrajWriter {
public:
    PtrajWriter(
        std::filesystem::path path,
        PtrajHeader header,
        bool append_existing = false,
        std::size_t next_frame_index = 0,
        std::size_t next_commit_index = 0,
        std::uint64_t previous_commit_offset = 0);

    PtrajWriter(const PtrajWriter&) = delete;
    PtrajWriter& operator=(const PtrajWriter&) = delete;
    PtrajWriter(PtrajWriter&&) = delete;
    PtrajWriter& operator=(PtrajWriter&&) = delete;

    ~PtrajWriter();

    void write_frame(
        const hpcmd::core::SoAState& state,
        const PtrajFrameMetadata& metadata);

    PtrajCommitMetadata write_commit(
        const PtrajCommitMetadata& metadata,
        bool durable_flush);

    void close() noexcept;

    [[nodiscard]] const PtrajHeader& header() const noexcept;
    [[nodiscard]] const std::filesystem::path& path() const noexcept;
    [[nodiscard]] std::size_t frame_count() const noexcept;
    [[nodiscard]] std::size_t commit_count() const noexcept;
    [[nodiscard]] std::uint64_t previous_commit_offset() const noexcept;

private:
    std::filesystem::path path_{};
    PtrajHeader header_{};
    std::vector<float> plane_buffer_{};
    void* file_ = nullptr;
    bool closed_ = false;
    std::size_t next_frame_index_ = 0;
    std::size_t next_commit_index_ = 0;
    std::uint64_t previous_commit_offset_ = 0;
};

[[nodiscard]] PtrajInspectionResult inspect_ptraj(
    const std::filesystem::path& path);

// Cuts the file back to the COMMIT that matches the restart progress. Throws when the file is
// missing or has no matching COMMIT although the run resumes after step 0, or when the frame just
// before that COMMIT fails its CRC.
[[nodiscard]] PtrajRecoveryAction prepare_ptraj_for_resume(
    const std::filesystem::path& path,
    const PtrajResumeExpectation& expected);

// Frames up to the newest COMMIT, in file order, each checked against its CRC. A file without a
// COMMIT (still being written, or cut before its first checkpoint) is read up to its last
// complete record.
void read_ptraj_frames(
    const std::filesystem::path& path,
    const PtrajFrameCallback& on_frame);

}  // namespace hpcmd::io
