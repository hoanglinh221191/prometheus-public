#pragma once

#include <cstddef>
#include <cstdint>
#include <exception>
#include <vector>

#include "hpcmd/core/model.hpp"
#include "hpcmd/core/run_config.hpp"
#include "hpcmd/core/version.hpp"

namespace hpcmd::md {

inline constexpr std::size_t kPairTileWidth = hpcmd::core::kAvx2DoubleLaneCount;
inline constexpr std::size_t kMaxPairTileWidth = hpcmd::core::kAvx512DoubleLaneCount;
inline constexpr double kHpsCutoffNm = 2.0;
inline constexpr double kDebyeCutoffNm = 2.5;
inline constexpr double kDefaultNeighborSkinNm = 0.3;

enum class PairlistBuildKind : std::uint8_t {
    kOptimized = 0,
    kLegacy = 1,
    kLegacyFallback = 2,
    kOptimizedMultiCutoff = 3,
};

[[nodiscard]] const char* pairlist_build_kind_name(PairlistBuildKind kind) noexcept;

struct TilePair {
    std::uint32_t tile_i = 0;
    std::uint32_t tile_j = 0;
    std::uint64_t lane_mask = 0;
    std::uint64_t hps_lane_mask = 0;
};

using TilePairList = std::vector<TilePair>;

struct PairListMetrics {
    bool rebuilt = false;
    std::size_t tile_count = 0;
    std::size_t tile_pairs = 0;
    std::size_t particle_pairs = 0;
    std::size_t hps_particle_pairs = 0;
    std::size_t debye_particle_pairs = 0;
    std::size_t dense_tile_pairs = 0;
    std::size_t max_tile_particle_pairs = 0;
    double dense_tile_fraction = 0.0;
    bool weight_balanced_order = false;
    double search_cutoff_nm = 0.0;
    double skin_nm = 0.0;
    double max_displacement_since_rebuild_nm = 0.0;
    double check_seconds = 0.0;
    double rebuild_seconds = 0.0;
    double cell_seconds = 0.0;
    double scan_seconds = 0.0;
    double finalize_seconds = 0.0;
    double sort_seconds = 0.0;
    std::size_t total_rebuilds = 0;
    PairlistBuildKind build_kind = PairlistBuildKind::kOptimized;
    bool multi_cutoff = false;
};

// Barrier used by PairTileEnumerator::tile_pairs_team(): wait() returns once every worker
// of the team has called it.
class PairlistTeamSync {
public:
    virtual ~PairlistTeamSync() = default;
    virtual void wait() noexcept = 0;
};

class PairTileEnumerator {
public:
    explicit PairTileEnumerator(
        double search_cutoff_nm = kDebyeCutoffNm,
        double skin_nm = kDefaultNeighborSkinNm,
        std::size_t tile_width = kPairTileWidth,
        hpcmd::core::PairlistMode mode = hpcmd::core::PairlistMode::kAuto,
        bool enable_sparse_hps_debye = false);

    [[nodiscard]] const TilePairList& tile_pairs(
        const hpcmd::core::Model& model,
        const hpcmd::core::SoAState& state);

    // tile_pairs() for a thread team: every one of `workers` callers passes the same model,
    // state and sync, and a periodic rebuild is split across them. The list, its order and the
    // metrics equal tile_pairs(). Only worker 0 may use the result before the next team barrier;
    // an exception is rethrown on worker 0 only.
    [[nodiscard]] const TilePairList& tile_pairs_team(
        const hpcmd::core::Model& model,
        const hpcmd::core::SoAState& state,
        std::size_t worker,
        std::size_t workers,
        PairlistTeamSync& sync);

    [[nodiscard]] bool has_cached_tile_pairs() const noexcept;
    [[nodiscard]] const TilePairList& cached_tile_pairs() const;
    [[nodiscard]] const PairListMetrics& metrics() const noexcept;
    [[nodiscard]] std::size_t tile_width() const noexcept;

    void invalidate() noexcept;

private:
    struct RebuildPlan {
        double box_x = 0.0;
        double box_y = 0.0;
        double box_z = 0.0;
        bool periodic = false;
        bool multi_cutoff = false;
        double maximum_radius_nm = 0.0;
        double primary_radius_nm = 0.0;
    };

    struct CellGridDims {
        std::size_t nx = 1;
        std::size_t ny = 1;
        std::size_t nz = 1;
        double cell_x = 1.0;
        double cell_y = 1.0;
        double cell_z = 1.0;
    };

    // Shared state of a team rebuild. Worker 0 writes it before a team barrier and the other
    // workers read it after, so plain members suffice; only next_block is claimed atomically.
    struct TeamRebuildState {
        bool rebuild = false;
        bool parallel = false;
        bool abort = false;
        RebuildPlan plan{};
        std::size_t tile_count = 0;
        std::size_t block_tiles = 1;
        std::size_t block_count = 0;
        std::size_t next_block = 0;
        std::size_t buckets = 1;
        bool weight_balanced = false;
        double rebuild_begin_seconds = 0.0;
        double scan_begin_seconds = 0.0;
        double finalize_begin_seconds = 0.0;
        std::vector<TilePairList> block_pairs;
        std::vector<std::size_t> block_primary_pairs;
        std::vector<std::size_t> block_debye_pairs;
        std::vector<std::size_t> block_long_debye_pairs;
        std::vector<std::size_t> block_dense_tiles;
        std::vector<std::size_t> block_max_lane_pairs;
        // block_count x buckets popcount histogram, turned into output offsets before scatter.
        std::vector<std::size_t> block_bucket_counts;
        std::vector<std::size_t> block_offsets;
        std::vector<std::vector<std::uint64_t>> lane_masks;
        std::vector<std::vector<std::uint64_t>> hps_lane_masks;
        std::vector<std::vector<std::uint32_t>> touched_tiles;
        std::vector<std::exception_ptr> worker_errors;
        std::exception_ptr error;
    };

    [[nodiscard]] bool check_rebuild_required(
        const hpcmd::core::Model& model,
        const hpcmd::core::SoAState& state);
    void begin_rebuild(
        const hpcmd::core::Model& model,
        const hpcmd::core::SoAState& state);
    [[nodiscard]] bool can_rebuild_in_team(const hpcmd::core::Model& model) const noexcept;
    [[nodiscard]] RebuildPlan plan_optimized_rebuild(const hpcmd::core::Model& model);
    void build_cell_list(
        const hpcmd::core::Model& model,
        const hpcmd::core::SoAState& state,
        const RebuildPlan& plan);
    void build_charged_cell_list(
        const hpcmd::core::SoAState& state,
        const RebuildPlan& plan);
    void setup_team_rebuild(
        const hpcmd::core::Model& model,
        const hpcmd::core::SoAState& state,
        std::size_t workers);
    void scan_team_blocks(
        const hpcmd::core::Model& model,
        const hpcmd::core::SoAState& state,
        std::size_t worker);
    void order_team_blocks();
    void scatter_team_blocks(std::size_t worker, std::size_t workers);
    void finish_team_rebuild(const hpcmd::core::Model& model);

    void rebuild(
        const hpcmd::core::Model& model,
        const hpcmd::core::SoAState& state);
    void rebuild_legacy(
        const hpcmd::core::Model& model,
        const hpcmd::core::SoAState& state);
    void rebuild_optimized(
        const hpcmd::core::Model& model,
        const hpcmd::core::SoAState& state);
    void apply_explicit_exclusions(const hpcmd::core::Model& model);
    void capture_reference_positions(const hpcmd::core::SoAState& state);
    void ensure_chain_ids(const hpcmd::core::Model& model);
    [[nodiscard]] std::uint64_t compute_chain_offsets_hash(const hpcmd::core::Model& model) const;
    [[nodiscard]] double compute_max_displacement_squared_nm(
        const hpcmd::core::Model& model,
        const hpcmd::core::SoAState& state) const;
    void reset_tile_mask_table(std::size_t expected_entries);
    void grow_tile_mask_table(std::size_t requested_capacity);
    void insert_tile_mask(
        std::uint64_t key,
        std::uint64_t lane_mask,
        std::uint64_t hps_lane_mask);
    void finalize_tile_pairs_from_table();

    double search_cutoff_nm_ = kDebyeCutoffNm;
    double skin_nm_ = kDefaultNeighborSkinNm;
    double rebuild_threshold_sq_nm_ = 0.5 * kDefaultNeighborSkinNm * 0.5 * kDefaultNeighborSkinNm;
    std::size_t tile_width_ = kPairTileWidth;
    hpcmd::core::PairlistMode mode_ = hpcmd::core::PairlistMode::kAuto;
    bool enable_sparse_hps_debye_ = false;
    std::size_t particle_count_ = 0;
    std::uint64_t chain_offsets_hash_ = 0;
    hpcmd::core::Box reference_box_{};
    std::vector<double> reference_x_;
    std::vector<double> reference_y_;
    std::vector<double> reference_z_;
    std::vector<std::uint32_t> chain_ids_;
    std::vector<std::uint32_t> particle_cell_indices_;
    std::vector<std::uint32_t> cell_counts_;
    std::vector<std::uint32_t> cell_offsets_;
    std::vector<std::uint32_t> cell_cursor_;
    std::vector<std::uint32_t> cell_particles_;
    std::vector<std::uint32_t> neighbor_counts_;
    std::vector<std::uint32_t> neighbor_cells_;
    std::vector<std::uint64_t> tile_mask_keys_;
    std::vector<std::uint64_t> tile_mask_values_;
    std::vector<std::uint64_t> tile_mask_hps_values_;
    std::vector<std::uint8_t> tile_mask_used_;
    std::vector<std::uint32_t> charged_particles_;
    // Cell list over charged particles only, for the long Debye shell of multi-cutoff builds.
    std::vector<std::uint32_t> charged_cell_offsets_;
    std::vector<std::uint32_t> charged_cell_cursor_;
    std::vector<std::uint32_t> charged_cell_particles_;
    std::vector<std::uint32_t> charged_particle_cells_;
    CellGridDims cell_grid_{};
    CellGridDims charged_grid_{};
    TeamRebuildState team_{};
    std::size_t tile_mask_entries_ = 0;
    std::size_t rebuild_count_ = 0;
    TilePairList tile_pairs_;
    PairListMetrics metrics_{};
    bool valid_ = false;
};

}  // namespace hpcmd::md
