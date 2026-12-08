#include "hpcmd/md/pair_enumerator.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <immintrin.h>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hpcmd::md {
namespace {

using SteadyClock = std::chrono::steady_clock;

[[nodiscard]] double seconds_between(
    SteadyClock::time_point begin,
    SteadyClock::time_point end) noexcept {
    return std::chrono::duration<double>(end - begin).count();
}

[[nodiscard]] double steady_seconds() noexcept {
    return std::chrono::duration<double>(SteadyClock::now().time_since_epoch()).count();
}

struct BoxLengths {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

struct GridSpec {
    std::size_t nx = 1;
    std::size_t ny = 1;
    std::size_t nz = 1;
    double cell_x = 1.0;
    double cell_y = 1.0;
    double cell_z = 1.0;

    [[nodiscard]] std::size_t total_cells() const noexcept {
        return nx * ny * nz;
    }
};

struct CellCoord {
    std::size_t x = 0;
    std::size_t y = 0;
    std::size_t z = 0;
};

struct SparseDebyeCutoffPlan {
    bool eligible = false;
    double short_range_cutoff_nm = 0.0;
    double debye_cutoff_nm = 0.0;
};

[[nodiscard]] SparseDebyeCutoffPlan sparse_debye_cutoff_plan(
    const hpcmd::core::Model& model,
    double search_cutoff_nm) noexcept {
    if (!model.forcefield.pair_parameters.empty() ||
        !model.forcefield.pair_overrides.empty()) {
        return {};
    }

    double short_range_cutoff_nm = 0.0;
    double debye_cutoff_nm = 0.0;
    if (model.forcefield.nonbonded_terms.empty()) {
        short_range_cutoff_nm = kHpsCutoffNm;
        debye_cutoff_nm = kDebyeCutoffNm;
    } else {
        for (const auto& term : model.forcefield.nonbonded_terms) {
            if (term.scale == 0.0) {
                continue;
            }
            if (term.kind == "debye_huckel") {
                debye_cutoff_nm = std::max(
                    debye_cutoff_nm,
                    term.cutoff_nm > 0.0 ? term.cutoff_nm : kDebyeCutoffNm);
            } else {
                short_range_cutoff_nm = std::max(
                    short_range_cutoff_nm,
                    term.cutoff_nm > 0.0 ? term.cutoff_nm : kHpsCutoffNm);
            }
        }
    }

    constexpr double kTolerance = 1.0e-12;
    const double force_cutoff_nm = std::max(short_range_cutoff_nm, debye_cutoff_nm);
    return SparseDebyeCutoffPlan{
        debye_cutoff_nm > short_range_cutoff_nm + kTolerance &&
            std::abs(search_cutoff_nm - force_cutoff_nm) <= kTolerance,
        short_range_cutoff_nm,
        debye_cutoff_nm,
    };
}

[[nodiscard]] BoxLengths extract_box_lengths(const hpcmd::core::Box& box) noexcept {
    return BoxLengths{
        std::abs(box.a.x),
        std::abs(box.b.y),
        std::abs(box.c.z),
    };
}

[[nodiscard]] bool box_lengths_match(const BoxLengths& lhs, const BoxLengths& rhs) noexcept {
    constexpr double kTolerance = 1.0e-9;
    return
        std::abs(lhs.x - rhs.x) <= kTolerance &&
        std::abs(lhs.y - rhs.y) <= kTolerance &&
        std::abs(lhs.z - rhs.z) <= kTolerance;
}

[[nodiscard]] double minimum_image_delta(double delta, double box_length) noexcept {
    if (box_length <= 0.0) {
        return delta;
    }
    return delta - box_length * std::nearbyint(delta / box_length);
}

[[nodiscard]] __m256d minimum_image_delta(
    __m256d delta,
    double box_length) noexcept {
    if (box_length <= 0.0) {
        return delta;
    }
    const __m256d box = _mm256_set1_pd(box_length);
    const __m256d inv_box = _mm256_set1_pd(1.0 / box_length);
    const __m256d scaled = _mm256_mul_pd(delta, inv_box);
    const __m256d nearest =
        _mm256_round_pd(scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return _mm256_fnmadd_pd(box, nearest, delta);
}

[[nodiscard]] double wrap_position(double coordinate, double box_length) noexcept {
    if (box_length <= 0.0) {
        return coordinate;
    }

    double wrapped = std::fmod(coordinate, box_length);
    if (wrapped < 0.0) {
        wrapped += box_length;
    }
    return wrapped;
}

[[nodiscard]] std::size_t choose_cell_count(double box_length, double minimum_width) noexcept {
    if (box_length <= 0.0 || minimum_width <= 0.0) {
        return 1;
    }

    const double raw_count = std::floor(box_length / minimum_width);
    if (raw_count < 1.0) {
        return 1;
    }
    return static_cast<std::size_t>(raw_count);
}

[[nodiscard]] GridSpec build_grid(const BoxLengths& box, double minimum_width) noexcept {
    GridSpec grid;
    grid.nx = choose_cell_count(box.x, minimum_width);
    grid.ny = choose_cell_count(box.y, minimum_width);
    grid.nz = choose_cell_count(box.z, minimum_width);
    grid.cell_x = (box.x > 0.0) ? (box.x / static_cast<double>(grid.nx)) : minimum_width;
    grid.cell_y = (box.y > 0.0) ? (box.y / static_cast<double>(grid.ny)) : minimum_width;
    grid.cell_z = (box.z > 0.0) ? (box.z / static_cast<double>(grid.nz)) : minimum_width;
    return grid;
}

[[nodiscard]] std::size_t wrap_cell_index(
    std::size_t base,
    int offset,
    std::size_t count) noexcept {
    const auto count_i64 = static_cast<std::int64_t>(count);
    std::int64_t index =
        static_cast<std::int64_t>(base) + static_cast<std::int64_t>(offset);
    index %= count_i64;
    if (index < 0) {
        index += count_i64;
    }
    return static_cast<std::size_t>(index);
}

[[nodiscard]] std::size_t flatten_cell_index(
    const GridSpec& grid,
    const CellCoord& coord) noexcept {
    return (coord.z * grid.ny + coord.y) * grid.nx + coord.x;
}

// Charged-particle cells are at least radius / kChargedCellReach wide, so every partner
// within the radius lies within kChargedCellReach cells along each axis.
inline constexpr std::size_t kChargedCellReach = 2;

struct AxisStencil {
    std::array<std::size_t, 2U * kChargedCellReach + 1U> cells{};
    std::size_t count = 0;
};

// Periodic cells within kChargedCellReach of base along one axis, each listed once even
// when the axis has fewer cells than the stencil.
void fill_axis_stencil(std::size_t base, std::size_t count, AxisStencil& stencil) noexcept {
    constexpr std::size_t kWidth = 2U * kChargedCellReach + 1U;
    if (count <= kWidth) {
        for (std::size_t index = 0; index < count; ++index) {
            stencil.cells[index] = index;
        }
        stencil.count = count;
        return;
    }
    const int reach = static_cast<int>(kChargedCellReach);
    for (int offset = -reach; offset <= reach; ++offset) {
        stencil.cells[static_cast<std::size_t>(offset + reach)] =
            wrap_cell_index(base, offset, count);
    }
    stencil.count = kWidth;
}

[[nodiscard]] std::size_t coordinate_to_cell_index(
    double coordinate,
    double box_length,
    double cell_width,
    std::size_t cell_count) noexcept {
    if (cell_count <= 1 || cell_width <= 0.0) {
        return 0;
    }

    const double wrapped = wrap_position(coordinate, box_length);
    const double scaled = std::floor(wrapped / cell_width);
    const std::size_t cell_index = static_cast<std::size_t>(scaled);
    return std::min(cell_count - 1, cell_index);
}

[[nodiscard]] CellCoord locate_particle_cell(
    const hpcmd::core::SoAState& state,
    std::size_t particle_index,
    const BoxLengths& box,
    const GridSpec& grid) noexcept {
    return CellCoord{
        coordinate_to_cell_index(state.x[particle_index], box.x, grid.cell_x, grid.nx),
        coordinate_to_cell_index(state.y[particle_index], box.y, grid.cell_y, grid.ny),
        coordinate_to_cell_index(state.z[particle_index], box.z, grid.cell_z, grid.nz),
    };
}

[[nodiscard]] bool is_particle_pair_allowed(
    const std::vector<std::uint32_t>& chain_ids,
    std::size_t particle_i,
    std::size_t particle_j,
    hpcmd::core::NonbondedExclusionPolicy policy) noexcept {
    if (chain_ids[particle_i] != chain_ids[particle_j]) {
        return true;
    }
    const std::size_t minimum_separation =
        policy == hpcmd::core::NonbondedExclusionPolicy::kExclude12Only ? 2U : 3U;
    return particle_j >= particle_i + minimum_separation;
}

[[nodiscard]] double pair_distance_squared(
    const hpcmd::core::SoAState& state,
    std::size_t particle_i,
    std::size_t particle_j,
    const BoxLengths& box) noexcept {
    const double dx = minimum_image_delta(state.x[particle_j] - state.x[particle_i], box.x);
    const double dy = minimum_image_delta(state.y[particle_j] - state.y[particle_i], box.y);
    const double dz = minimum_image_delta(state.z[particle_j] - state.z[particle_i], box.z);
    return dx * dx + dy * dy + dz * dz;
}

[[nodiscard]] std::uint64_t tile_pair_key(
    std::uint32_t tile_i,
    std::uint32_t tile_j) noexcept {
    return (static_cast<std::uint64_t>(tile_i) << 32U) | static_cast<std::uint64_t>(tile_j);
}

[[nodiscard]] std::size_t next_power_of_two(std::size_t value) noexcept {
    std::size_t power = 1;
    while (power < value) {
        power <<= 1U;
    }
    return power;
}

[[nodiscard]] std::uint64_t mix_key(std::uint64_t value) noexcept {
    value ^= value >> 33U;
    value *= 0xff51afd7ed558ccdULL;
    value ^= value >> 33U;
    value *= 0xc4ceb9fe1a85ec53ULL;
    value ^= value >> 33U;
    return value;
}

[[nodiscard]] std::uint64_t tile_pair_mask_bit(
    std::size_t particle_i,
    std::size_t particle_j,
    std::size_t tile_width) noexcept {
    const auto lane_i = static_cast<unsigned>(particle_i % tile_width);
    const auto lane_j = static_cast<unsigned>(particle_j % tile_width);
    return 1ULL << (lane_i * tile_width + lane_j);
}

void finalize_tile_pairs(
    std::unordered_map<std::uint64_t, std::uint64_t>& tile_masks,
    TilePairList& tile_pairs,
    std::size_t tile_width,
    PairListMetrics& metrics) {
    tile_pairs.clear();
    tile_pairs.reserve(tile_masks.size());
    for (const auto& [key, lane_mask] : tile_masks) {
        tile_pairs.push_back(TilePair{
            static_cast<std::uint32_t>(key >> 32U),
            static_cast<std::uint32_t>(key & 0xFFFFFFFFULL),
            lane_mask,
            lane_mask,
        });
    }

    metrics.dense_tile_pairs = 0;
    metrics.max_tile_particle_pairs = 0;
    const std::size_t dense_threshold =
        std::max<std::size_t>(1, (tile_width * tile_width + 1U) / 2U);
    for (const TilePair& tile_pair : tile_pairs) {
        const auto lane_pairs = static_cast<std::size_t>(std::popcount(tile_pair.lane_mask));
        metrics.max_tile_particle_pairs = std::max(metrics.max_tile_particle_pairs, lane_pairs);
        if (lane_pairs >= dense_threshold) {
            ++metrics.dense_tile_pairs;
        }
    }
    metrics.dense_tile_fraction = tile_pairs.empty()
        ? 0.0
        : static_cast<double>(metrics.dense_tile_pairs) / static_cast<double>(tile_pairs.size());
    metrics.weight_balanced_order = tile_pairs.size() >= 128U && metrics.dense_tile_fraction > 0.15;
    if (metrics.weight_balanced_order) {
        std::sort(
            tile_pairs.begin(),
            tile_pairs.end(),
            [](const TilePair& lhs, const TilePair& rhs) {
                const auto lhs_pairs = static_cast<std::size_t>(std::popcount(lhs.lane_mask));
                const auto rhs_pairs = static_cast<std::size_t>(std::popcount(rhs.lane_mask));
                if (lhs_pairs != rhs_pairs) {
                    return lhs_pairs > rhs_pairs;
                }
                if (lhs.tile_i != rhs.tile_i) {
                    return lhs.tile_i < rhs.tile_i;
                }
                return lhs.tile_j < rhs.tile_j;
            });
    } else {
        std::sort(
            tile_pairs.begin(),
            tile_pairs.end(),
            [](const TilePair& lhs, const TilePair& rhs) {
                if (lhs.tile_i != rhs.tile_i) {
                    return lhs.tile_i < rhs.tile_i;
                }
                return lhs.tile_j < rhs.tile_j;
            });
    }
}

void build_tile_pairs_bruteforce(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    const BoxLengths& box,
    double search_radius_nm,
    const std::vector<std::uint32_t>& chain_ids,
    std::size_t tile_width,
    TilePairList& tile_pairs,
    PairListMetrics& metrics) {
    const double search_radius_sq = search_radius_nm * search_radius_nm;
    std::unordered_map<std::uint64_t, std::uint64_t> tile_masks;
    tile_masks.reserve(model.particle_count());
    std::size_t particle_pairs = 0;

    for (std::size_t particle_i = 0; particle_i < model.particle_count(); ++particle_i) {
        for (std::size_t particle_j = particle_i + 1; particle_j < model.particle_count(); ++particle_j) {
            if (!is_particle_pair_allowed(
                    chain_ids, particle_i, particle_j,
                    model.forcefield.nonbonded_exclusion_policy)) {
                continue;
            }
            if (pair_distance_squared(state, particle_i, particle_j, box) > search_radius_sq) {
                continue;
            }

            const auto tile_i = static_cast<std::uint32_t>(particle_i / tile_width);
            const auto tile_j = static_cast<std::uint32_t>(particle_j / tile_width);
            const auto key = tile_pair_key(tile_i, tile_j);
            tile_masks[key] =
                tile_masks[key] | tile_pair_mask_bit(particle_i, particle_j, tile_width);
            ++particle_pairs;
        }
    }

    finalize_tile_pairs(tile_masks, tile_pairs, tile_width, metrics);
    metrics.particle_pairs = particle_pairs;
    metrics.tile_pairs = tile_pairs.size();
}

void build_tile_pairs_via_cells(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    const BoxLengths& box,
    double search_radius_nm,
    const std::vector<std::uint32_t>& chain_ids,
    std::size_t tile_width,
    TilePairList& tile_pairs,
    PairListMetrics& metrics) {
    const GridSpec grid = build_grid(box, search_radius_nm);
    std::vector<std::vector<std::size_t>> cells(grid.total_cells());
    std::vector<CellCoord> particle_cells(model.particle_count());

    for (std::size_t particle = 0; particle < model.particle_count(); ++particle) {
        const CellCoord coord = locate_particle_cell(state, particle, box, grid);
        particle_cells[particle] = coord;
        cells[flatten_cell_index(grid, coord)].push_back(particle);
    }

    const double search_radius_sq = search_radius_nm * search_radius_nm;
    std::unordered_map<std::uint64_t, std::uint64_t> tile_masks;
    tile_masks.reserve(model.particle_count());
    std::size_t particle_pairs = 0;

    for (std::size_t particle_i = 0; particle_i < model.particle_count(); ++particle_i) {
        const CellCoord origin = particle_cells[particle_i];
        std::array<std::size_t, 27> neighbor_cells{};
        std::size_t neighbor_count = 0;

        for (int dz = -1; dz <= 1; ++dz) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const CellCoord neighbor{
                        wrap_cell_index(origin.x, dx, grid.nx),
                        wrap_cell_index(origin.y, dy, grid.ny),
                        wrap_cell_index(origin.z, dz, grid.nz),
                    };
                    const std::size_t flattened = flatten_cell_index(grid, neighbor);

                    bool seen = false;
                    for (std::size_t existing = 0; existing < neighbor_count; ++existing) {
                        if (neighbor_cells[existing] == flattened) {
                            seen = true;
                            break;
                        }
                    }

                    if (!seen) {
                        neighbor_cells[neighbor_count] = flattened;
                        ++neighbor_count;
                    }
                }
            }
        }

        for (std::size_t neighbor_index = 0; neighbor_index < neighbor_count; ++neighbor_index) {
            for (const std::size_t particle_j : cells[neighbor_cells[neighbor_index]]) {
                if (particle_j <= particle_i) {
                    continue;
                }
                if (!is_particle_pair_allowed(
                        chain_ids, particle_i, particle_j,
                        model.forcefield.nonbonded_exclusion_policy)) {
                    continue;
                }
                if (pair_distance_squared(state, particle_i, particle_j, box) > search_radius_sq) {
                    continue;
                }

                const auto tile_i = static_cast<std::uint32_t>(particle_i / tile_width);
                const auto tile_j = static_cast<std::uint32_t>(particle_j / tile_width);
                const auto key = tile_pair_key(tile_i, tile_j);
                tile_masks[key] =
                    tile_masks[key] | tile_pair_mask_bit(particle_i, particle_j, tile_width);
                ++particle_pairs;
            }
        }
    }

    finalize_tile_pairs(tile_masks, tile_pairs, tile_width, metrics);
    metrics.particle_pairs = particle_pairs;
    metrics.tile_pairs = tile_pairs.size();
}

[[nodiscard]] std::size_t tile_count_for_particles(
    std::size_t particle_count,
    std::size_t tile_width) noexcept {
    if (particle_count == 0) {
        return 0;
    }
    return (particle_count + tile_width - 1) / tile_width;
}

}  // namespace

const char* pairlist_build_kind_name(PairlistBuildKind kind) noexcept {
    switch (kind) {
    case PairlistBuildKind::kLegacy:
        return "legacy";
    case PairlistBuildKind::kLegacyFallback:
        return "legacy_fallback";
    case PairlistBuildKind::kOptimizedMultiCutoff:
        return "optimized_multicutoff";
    case PairlistBuildKind::kOptimized:
    default:
        return "optimized";
    }
}

PairTileEnumerator::PairTileEnumerator(
    double search_cutoff_nm,
    double skin_nm,
    std::size_t tile_width,
    hpcmd::core::PairlistMode mode,
    bool enable_sparse_hps_debye)
    : search_cutoff_nm_(search_cutoff_nm),
      skin_nm_(skin_nm),
      rebuild_threshold_sq_nm_(0.25 * skin_nm * skin_nm),
      tile_width_(std::clamp<std::size_t>(tile_width, 1, kMaxPairTileWidth)),
      mode_(mode),
      enable_sparse_hps_debye_(enable_sparse_hps_debye) {
    metrics_.search_cutoff_nm = search_cutoff_nm_;
    metrics_.skin_nm = skin_nm_;
    metrics_.build_kind =
        mode_ == hpcmd::core::PairlistMode::kLegacy
            ? PairlistBuildKind::kLegacy
            : PairlistBuildKind::kOptimized;
}

const TilePairList& PairTileEnumerator::tile_pairs(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state) {
    if (check_rebuild_required(model, state)) {
        rebuild(model, state);
        metrics_.rebuilt = true;
        metrics_.max_displacement_since_rebuild_nm = 0.0;
    } else {
        metrics_.rebuilt = false;
    }
    return tile_pairs_;
}

bool PairTileEnumerator::check_rebuild_required(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state) {
    metrics_.search_cutoff_nm = search_cutoff_nm_;
    metrics_.skin_nm = skin_nm_;
    metrics_.build_kind =
        mode_ == hpcmd::core::PairlistMode::kLegacy
            ? PairlistBuildKind::kLegacy
            : (metrics_.multi_cutoff
                   ? PairlistBuildKind::kOptimizedMultiCutoff
                   : PairlistBuildKind::kOptimized);
    metrics_.check_seconds = 0.0;
    metrics_.rebuild_seconds = 0.0;
    metrics_.cell_seconds = 0.0;
    metrics_.scan_seconds = 0.0;
    metrics_.finalize_seconds = 0.0;
    metrics_.sort_seconds = 0.0;

    const BoxLengths current_box = extract_box_lengths(model.box);
    const BoxLengths reference_box = extract_box_lengths(reference_box_);
    const bool topology_changed = chain_offsets_hash_ != compute_chain_offsets_hash(model);
    double max_displacement_sq = std::numeric_limits<double>::infinity();
    const auto check_begin = SteadyClock::now();
    if (valid_ &&
        particle_count_ == model.particle_count() &&
        box_lengths_match(current_box, reference_box)) {
        max_displacement_sq = compute_max_displacement_squared_nm(model, state);
    }
    metrics_.check_seconds = seconds_between(check_begin, SteadyClock::now());

    metrics_.max_displacement_since_rebuild_nm =
        std::isfinite(max_displacement_sq) ? std::sqrt(max_displacement_sq) : max_displacement_sq;
    return !valid_ ||
        topology_changed ||
        particle_count_ != model.particle_count() ||
        !box_lengths_match(current_box, reference_box) ||
        max_displacement_sq > rebuild_threshold_sq_nm_;
}

bool PairTileEnumerator::has_cached_tile_pairs() const noexcept {
    return valid_;
}

const TilePairList& PairTileEnumerator::cached_tile_pairs() const {
    if (!valid_) {
        throw std::runtime_error("Pair tile cache is not valid for energy-only evaluation.");
    }
    return tile_pairs_;
}

const PairListMetrics& PairTileEnumerator::metrics() const noexcept {
    return metrics_;
}

std::size_t PairTileEnumerator::tile_width() const noexcept {
    return tile_width_;
}

void PairTileEnumerator::invalidate() noexcept {
    valid_ = false;
    tile_pairs_.clear();
    metrics_.tile_pairs = 0;
    metrics_.particle_pairs = 0;
    metrics_.tile_count = 0;
    metrics_.dense_tile_pairs = 0;
    metrics_.max_tile_particle_pairs = 0;
    metrics_.dense_tile_fraction = 0.0;
    metrics_.weight_balanced_order = false;
    metrics_.hps_particle_pairs = 0;
    metrics_.debye_particle_pairs = 0;
    metrics_.multi_cutoff = false;
}

void PairTileEnumerator::begin_rebuild(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state) {
    particle_count_ = model.particle_count();
    reference_box_ = model.box;
    ensure_chain_ids(model);
    capture_reference_positions(state);
    ++rebuild_count_;

    metrics_.tile_count = tile_count_for_particles(model.particle_count(), tile_width_);
    metrics_.search_cutoff_nm = search_cutoff_nm_;
    metrics_.skin_nm = skin_nm_;
    metrics_.total_rebuilds = rebuild_count_;
}

void PairTileEnumerator::rebuild(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state) {
    const auto rebuild_begin = SteadyClock::now();
    begin_rebuild(model, state);

    if (model.particle_count() < 2 || model.chain_offsets.size() < 2) {
        tile_pairs_.clear();
        metrics_.tile_pairs = 0;
        metrics_.particle_pairs = 0;
        metrics_.hps_particle_pairs = 0;
        metrics_.debye_particle_pairs = 0;
        metrics_.dense_tile_pairs = 0;
        metrics_.max_tile_particle_pairs = 0;
        metrics_.dense_tile_fraction = 0.0;
        metrics_.weight_balanced_order = false;
        metrics_.multi_cutoff = false;
        metrics_.rebuild_seconds = seconds_between(rebuild_begin, SteadyClock::now());
        valid_ = true;
        return;
    }

    if (mode_ == hpcmd::core::PairlistMode::kLegacy) {
        rebuild_legacy(model, state);
    } else {
        rebuild_optimized(model, state);
    }
    apply_explicit_exclusions(model);

    metrics_.rebuild_seconds = seconds_between(rebuild_begin, SteadyClock::now());
    valid_ = true;
}

void PairTileEnumerator::rebuild_legacy(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state) {
    metrics_.build_kind = PairlistBuildKind::kLegacy;
    metrics_.multi_cutoff = false;
    metrics_.hps_particle_pairs = 0;
    metrics_.debye_particle_pairs = 0;

    const BoxLengths box = extract_box_lengths(model.box);
    const double search_radius_nm = search_cutoff_nm_ + skin_nm_;
    const bool has_periodic_box = box.x > 0.0 && box.y > 0.0 && box.z > 0.0;

    const auto scan_begin = SteadyClock::now();
    if (has_periodic_box) {
        build_tile_pairs_via_cells(
            model,
            state,
            box,
            search_radius_nm,
            chain_ids_,
            tile_width_,
            tile_pairs_,
            metrics_);
    } else {
        build_tile_pairs_bruteforce(
            model,
            state,
            box,
            search_radius_nm,
            chain_ids_,
            tile_width_,
            tile_pairs_,
            metrics_);
    }
    metrics_.scan_seconds = seconds_between(scan_begin, SteadyClock::now());
}

void PairTileEnumerator::apply_explicit_exclusions(const hpcmd::core::Model& model) {
    if (model.bond_kinds.size() != model.bonds.size() || tile_pairs_.empty()) {
        return;
    }
    std::unordered_map<std::uint64_t, std::uint64_t> exclusion_masks;
    exclusion_masks.reserve(model.bonds.size());
    for (std::size_t bond_index = 0; bond_index < model.bonds.size(); ++bond_index) {
        const auto kind = model.bond_kinds[bond_index];
        if (kind != hpcmd::core::BondKind::kElasticNetwork &&
            kind != hpcmd::core::BondKind::kAssemblyRestraint) {
            continue;
        }
        std::size_t particle_i = model.bonds[bond_index].i;
        std::size_t particle_j = model.bonds[bond_index].j;
        if (particle_i >= model.particle_count() || particle_j >= model.particle_count() ||
            particle_i == particle_j) {
            throw std::runtime_error("Explicit nonbonded exclusion references an invalid bond.");
        }
        if (particle_i > particle_j) {
            std::swap(particle_i, particle_j);
        }
        const auto tile_i = static_cast<std::uint32_t>(particle_i / tile_width_);
        const auto tile_j = static_cast<std::uint32_t>(particle_j / tile_width_);
        exclusion_masks[tile_pair_key(tile_i, tile_j)] |=
            tile_pair_mask_bit(particle_i, particle_j, tile_width_);
    }
    if (exclusion_masks.empty()) {
        return;
    }

    std::size_t particle_pairs = 0U;
    std::size_t hps_particle_pairs = 0U;
    std::size_t dense_tile_pairs = 0U;
    std::size_t max_tile_particle_pairs = 0U;
    std::size_t removed_debye_pairs = 0U;
    const std::size_t dense_threshold =
        std::max<std::size_t>(1U, (tile_width_ * tile_width_ + 1U) / 2U);
    auto output = tile_pairs_.begin();
    for (auto input = tile_pairs_.begin(); input != tile_pairs_.end(); ++input) {
        const auto found = exclusion_masks.find(tile_pair_key(input->tile_i, input->tile_j));
        if (found != exclusion_masks.end()) {
            std::uint64_t removed = input->lane_mask & found->second;
            while (removed != 0U) {
                const unsigned bit = std::countr_zero(removed);
                const std::size_t lane_i = static_cast<std::size_t>(bit) / tile_width_;
                const std::size_t lane_j = static_cast<std::size_t>(bit) % tile_width_;
                const std::size_t particle_i =
                    static_cast<std::size_t>(input->tile_i) * tile_width_ + lane_i;
                const std::size_t particle_j =
                    static_cast<std::size_t>(input->tile_j) * tile_width_ + lane_j;
                if (particle_i < model.particle_count() && particle_j < model.particle_count() &&
                    model.particles.charge[particle_i] != 0.0 &&
                    model.particles.charge[particle_j] != 0.0) {
                    ++removed_debye_pairs;
                }
                removed &= removed - 1U;
            }
            input->lane_mask &= ~found->second;
            input->hps_lane_mask &= ~found->second;
        }
        if (input->lane_mask == 0U) {
            continue;
        }
        if (output != input) {
            *output = *input;
        }
        const std::size_t lane_pairs = static_cast<std::size_t>(std::popcount(output->lane_mask));
        particle_pairs += lane_pairs;
        hps_particle_pairs += static_cast<std::size_t>(std::popcount(output->hps_lane_mask));
        max_tile_particle_pairs = std::max(max_tile_particle_pairs, lane_pairs);
        if (lane_pairs >= dense_threshold) {
            ++dense_tile_pairs;
        }
        ++output;
    }
    tile_pairs_.erase(output, tile_pairs_.end());
    metrics_.tile_pairs = tile_pairs_.size();
    metrics_.particle_pairs = particle_pairs;
    metrics_.hps_particle_pairs = metrics_.multi_cutoff ? hps_particle_pairs : 0U;
    if (metrics_.multi_cutoff) {
        metrics_.debye_particle_pairs =
            removed_debye_pairs > metrics_.debye_particle_pairs
                ? 0U
                : metrics_.debye_particle_pairs - removed_debye_pairs;
    }
    metrics_.dense_tile_pairs = dense_tile_pairs;
    metrics_.max_tile_particle_pairs = max_tile_particle_pairs;
    metrics_.dense_tile_fraction = tile_pairs_.empty()
        ? 0.0
        : static_cast<double>(dense_tile_pairs) / static_cast<double>(tile_pairs_.size());
    metrics_.weight_balanced_order =
        tile_pairs_.size() >= 128U && metrics_.dense_tile_fraction > 0.15;
}

void PairTileEnumerator::capture_reference_positions(const hpcmd::core::SoAState& state) {
    reference_x_.resize(particle_count_);
    reference_y_.resize(particle_count_);
    reference_z_.resize(particle_count_);
    const std::size_t bytes = particle_count_ * sizeof(double);
    std::memcpy(reference_x_.data(), state.x.data(), bytes);
    std::memcpy(reference_y_.data(), state.y.data(), bytes);
    std::memcpy(reference_z_.data(), state.z.data(), bytes);
}

PairTileEnumerator::RebuildPlan PairTileEnumerator::plan_optimized_rebuild(
    const hpcmd::core::Model& model) {
    metrics_.build_kind = PairlistBuildKind::kOptimized;
    const BoxLengths box = extract_box_lengths(model.box);
    RebuildPlan plan;
    plan.box_x = box.x;
    plan.box_y = box.y;
    plan.box_z = box.z;
    plan.maximum_radius_nm = search_cutoff_nm_ + skin_nm_;
    plan.periodic = box.x > 0.0 && box.y > 0.0 && box.z > 0.0;

    charged_particles_.clear();
    if (enable_sparse_hps_debye_) {
        charged_particles_.reserve(model.particle_count() / 16U + 8U);
        for (std::size_t particle = 0; particle < model.particle_count(); ++particle) {
            if (model.particles.charge[particle] != 0.0) {
                charged_particles_.push_back(static_cast<std::uint32_t>(particle));
            }
        }
    }
    const std::size_t charged_count = charged_particles_.size();
    const std::size_t charged_pair_capacity =
        charged_count < 2U ? 0U : charged_count * (charged_count - 1U) / 2U;
    const std::size_t sparse_charge_limit =
        std::max<std::size_t>(4096U, model.particle_count() * 16U);
    const SparseDebyeCutoffPlan cutoff_plan =
        sparse_debye_cutoff_plan(model, search_cutoff_nm_);
    // Periodic boxes find long charged pairs with a cell list; the charged-pair cap only
    // bounds the brute-force scan used without a periodic box.
    plan.multi_cutoff =
        enable_sparse_hps_debye_ &&
        cutoff_plan.eligible &&
        (plan.periodic || charged_pair_capacity <= sparse_charge_limit);
    plan.primary_radius_nm =
        plan.multi_cutoff
            ? cutoff_plan.short_range_cutoff_nm + skin_nm_
            : plan.maximum_radius_nm;

    metrics_.multi_cutoff = plan.multi_cutoff;
    metrics_.build_kind =
        plan.multi_cutoff
            ? PairlistBuildKind::kOptimizedMultiCutoff
            : PairlistBuildKind::kOptimized;
    metrics_.hps_particle_pairs = 0;
    metrics_.debye_particle_pairs = 0;
    return plan;
}

void PairTileEnumerator::rebuild_optimized(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state) {
    const RebuildPlan plan = plan_optimized_rebuild(model);
    const BoxLengths box{plan.box_x, plan.box_y, plan.box_z};
    const bool has_periodic_box = plan.periodic;
    const bool use_multi_cutoff = plan.multi_cutoff;
    const double maximum_search_radius_sq = plan.maximum_radius_nm * plan.maximum_radius_nm;
    const double primary_search_radius_sq = plan.primary_radius_nm * plan.primary_radius_nm;
    const std::size_t charged_count = charged_particles_.size();
    std::size_t primary_particle_pairs = 0;
    std::size_t debye_particle_pairs = 0;
    std::size_t long_debye_particle_pairs = 0;

    reset_tile_mask_table(std::max<std::size_t>(model.particle_count(), tile_pairs_.capacity()));

    const auto insert_pair = [&](std::size_t particle_i, std::size_t particle_j, bool hps_pair) {
        const auto tile_i = static_cast<std::uint32_t>(particle_i / tile_width_);
        const auto tile_j = static_cast<std::uint32_t>(particle_j / tile_width_);
        const std::uint64_t lane_mask =
            tile_pair_mask_bit(particle_i, particle_j, tile_width_);
        insert_tile_mask(
            tile_pair_key(tile_i, tile_j),
            lane_mask,
            hps_pair ? lane_mask : 0U);
    };

    // Expects particle_i < particle_j.
    const auto visit_charged_pair = [&](std::size_t particle_i, std::size_t particle_j) {
        if (!is_particle_pair_allowed(
                chain_ids_, particle_i, particle_j,
                model.forcefield.nonbonded_exclusion_policy)) {
            return;
        }
        const double distance_sq = pair_distance_squared(state, particle_i, particle_j, box);
        if (distance_sq > maximum_search_radius_sq) {
            return;
        }
        ++debye_particle_pairs;
        if (distance_sq <= primary_search_radius_sq) {
            return;
        }
        insert_pair(particle_i, particle_j, false);
        ++long_debye_particle_pairs;
    };

    const auto append_sparse_debye_pairs = [&]() {
        if (!use_multi_cutoff) {
            return;
        }
        if (!has_periodic_box) {
            for (std::size_t charged_i = 0; charged_i < charged_count; ++charged_i) {
                for (std::size_t charged_j = charged_i + 1U; charged_j < charged_count; ++charged_j) {
                    visit_charged_pair(charged_particles_[charged_i], charged_particles_[charged_j]);
                }
            }
            return;
        }

        // Bin charged particles on cells at least half the Debye search radius wide and scan
        // a 5x5x5 stencil, instead of testing every charged pair.
        build_charged_cell_list(state, plan);
        const GridSpec grid{
            charged_grid_.nx, charged_grid_.ny, charged_grid_.nz,
            charged_grid_.cell_x, charged_grid_.cell_y, charged_grid_.cell_z};

        AxisStencil stencil_x;
        AxisStencil stencil_y;
        AxisStencil stencil_z;
        for (std::size_t z = 0; z < grid.nz; ++z) {
            fill_axis_stencil(z, grid.nz, stencil_z);
            for (std::size_t y = 0; y < grid.ny; ++y) {
                fill_axis_stencil(y, grid.ny, stencil_y);
                for (std::size_t x = 0; x < grid.nx; ++x) {
                    const std::size_t cell = flatten_cell_index(grid, CellCoord{x, y, z});
                    const std::size_t begin = charged_cell_offsets_[cell];
                    const std::size_t end = charged_cell_offsets_[cell + 1U];
                    if (begin == end) {
                        continue;
                    }
                    fill_axis_stencil(x, grid.nx, stencil_x);
                    for (std::size_t iz = 0; iz < stencil_z.count; ++iz) {
                        for (std::size_t iy = 0; iy < stencil_y.count; ++iy) {
                            for (std::size_t ix = 0; ix < stencil_x.count; ++ix) {
                                const std::size_t neighbor = flatten_cell_index(
                                    grid,
                                    CellCoord{stencil_x.cells[ix], stencil_y.cells[iy], stencil_z.cells[iz]});
                                const std::size_t neighbor_begin = charged_cell_offsets_[neighbor];
                                const std::size_t neighbor_end = charged_cell_offsets_[neighbor + 1U];
                                for (std::size_t a = begin; a < end; ++a) {
                                    const std::size_t particle_i = charged_cell_particles_[a];
                                    for (std::size_t b = neighbor_begin; b < neighbor_end; ++b) {
                                        const std::size_t particle_j = charged_cell_particles_[b];
                                        if (particle_j > particle_i) {
                                            visit_charged_pair(particle_i, particle_j);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    };

    if (!has_periodic_box) {
        const auto scan_begin = SteadyClock::now();
        for (std::size_t particle_i = 0; particle_i < model.particle_count(); ++particle_i) {
            for (std::size_t particle_j = particle_i + 1U; particle_j < model.particle_count(); ++particle_j) {
                if (!is_particle_pair_allowed(
                        chain_ids_, particle_i, particle_j,
                        model.forcefield.nonbonded_exclusion_policy)) {
                    continue;
                }
                if (pair_distance_squared(state, particle_i, particle_j, box) >
                    primary_search_radius_sq) {
                    continue;
                }
                insert_pair(particle_i, particle_j, true);
                ++primary_particle_pairs;
            }
        }
        append_sparse_debye_pairs();
        metrics_.scan_seconds = seconds_between(scan_begin, SteadyClock::now());
        metrics_.cell_seconds = 0.0;
        metrics_.particle_pairs = primary_particle_pairs + long_debye_particle_pairs;
        metrics_.hps_particle_pairs = use_multi_cutoff ? primary_particle_pairs : 0U;
        metrics_.debye_particle_pairs = debye_particle_pairs;
        finalize_tile_pairs_from_table();
        return;
    }

    const auto cell_begin = SteadyClock::now();
    build_cell_list(model, state, plan);
    metrics_.cell_seconds = seconds_between(cell_begin, SteadyClock::now());

    const auto scan_begin = SteadyClock::now();
    for (std::size_t particle_i = 0; particle_i < model.particle_count(); ++particle_i) {
        const std::size_t origin_cell = particle_cell_indices_[particle_i];
        const std::size_t neighbor_count = neighbor_counts_[origin_cell];
        for (std::size_t neighbor_index = 0; neighbor_index < neighbor_count; ++neighbor_index) {
            const std::size_t cell = neighbor_cells_[origin_cell * 27U + neighbor_index];
            const std::size_t begin = cell_offsets_[cell];
            const std::size_t end = cell_offsets_[cell + 1U];
            for (std::size_t offset = begin; offset < end; ++offset) {
                const std::size_t particle_j = cell_particles_[offset];
                if (particle_j <= particle_i) {
                    continue;
                }
                if (!is_particle_pair_allowed(
                        chain_ids_, particle_i, particle_j,
                        model.forcefield.nonbonded_exclusion_policy)) {
                    continue;
                }
                if (pair_distance_squared(state, particle_i, particle_j, box) >
                    primary_search_radius_sq) {
                    continue;
                }
                insert_pair(particle_i, particle_j, true);
                ++primary_particle_pairs;
            }
        }
    }
    append_sparse_debye_pairs();
    metrics_.scan_seconds = seconds_between(scan_begin, SteadyClock::now());
    metrics_.particle_pairs = primary_particle_pairs + long_debye_particle_pairs;
    metrics_.hps_particle_pairs = use_multi_cutoff ? primary_particle_pairs : 0U;
    metrics_.debye_particle_pairs = debye_particle_pairs;
    finalize_tile_pairs_from_table();
}

void PairTileEnumerator::build_cell_list(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    const RebuildPlan& plan) {
    const BoxLengths box{plan.box_x, plan.box_y, plan.box_z};
    const GridSpec grid = build_grid(box, plan.primary_radius_nm);
    cell_grid_ = CellGridDims{grid.nx, grid.ny, grid.nz, grid.cell_x, grid.cell_y, grid.cell_z};
    const std::size_t total_cells = grid.total_cells();
    if (cell_counts_.size() != total_cells) {
        cell_counts_.assign(total_cells, 0U);
        cell_offsets_.assign(total_cells + 1U, 0U);
        cell_cursor_.assign(total_cells, 0U);
        neighbor_counts_.assign(total_cells, 0U);
        neighbor_cells_.assign(total_cells * 27U, 0U);
    } else {
        std::fill(cell_counts_.begin(), cell_counts_.end(), 0U);
    }
    if (particle_cell_indices_.size() != model.particle_count()) {
        particle_cell_indices_.resize(model.particle_count());
    }

    for (std::size_t cell = 0; cell < total_cells; ++cell) {
        const std::size_t z = cell / (grid.nx * grid.ny);
        const std::size_t rem = cell - z * grid.nx * grid.ny;
        const std::size_t y = rem / grid.nx;
        const std::size_t x = rem - y * grid.nx;
        std::array<std::size_t, 27> unique_cells{};
        std::size_t unique_count = 0;
        for (int dz = -1; dz <= 1; ++dz) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const CellCoord neighbor{
                        wrap_cell_index(x, dx, grid.nx),
                        wrap_cell_index(y, dy, grid.ny),
                        wrap_cell_index(z, dz, grid.nz),
                    };
                    const std::size_t flattened = flatten_cell_index(grid, neighbor);
                    bool seen = false;
                    for (std::size_t existing = 0; existing < unique_count; ++existing) {
                        if (unique_cells[existing] == flattened) {
                            seen = true;
                            break;
                        }
                    }
                    if (!seen) {
                        unique_cells[unique_count++] = flattened;
                    }
                }
            }
        }
        neighbor_counts_[cell] = static_cast<std::uint32_t>(unique_count);
        for (std::size_t index = 0; index < unique_count; ++index) {
            neighbor_cells_[cell * 27U + index] = static_cast<std::uint32_t>(unique_cells[index]);
        }
    }

    for (std::size_t particle = 0; particle < model.particle_count(); ++particle) {
        const CellCoord coord = locate_particle_cell(state, particle, box, grid);
        const std::size_t flattened = flatten_cell_index(grid, coord);
        particle_cell_indices_[particle] = static_cast<std::uint32_t>(flattened);
        ++cell_counts_[flattened];
    }

    cell_offsets_[0] = 0U;
    for (std::size_t cell = 0; cell < total_cells; ++cell) {
        cell_offsets_[cell + 1U] = cell_offsets_[cell] + cell_counts_[cell];
        cell_cursor_[cell] = cell_offsets_[cell];
    }
    if (cell_particles_.size() != model.particle_count()) {
        cell_particles_.resize(model.particle_count());
    }
    for (std::size_t particle = 0; particle < model.particle_count(); ++particle) {
        const std::size_t cell = particle_cell_indices_[particle];
        cell_particles_[cell_cursor_[cell]++] = static_cast<std::uint32_t>(particle);
    }
}

void PairTileEnumerator::build_charged_cell_list(
    const hpcmd::core::SoAState& state,
    const RebuildPlan& plan) {
    const BoxLengths box{plan.box_x, plan.box_y, plan.box_z};
    const GridSpec grid =
        build_grid(box, plan.maximum_radius_nm / static_cast<double>(kChargedCellReach));
    charged_grid_ = CellGridDims{grid.nx, grid.ny, grid.nz, grid.cell_x, grid.cell_y, grid.cell_z};
    const std::size_t total_cells = grid.total_cells();
    const std::size_t charged_count = charged_particles_.size();
    charged_cell_offsets_.assign(total_cells + 1U, 0U);
    charged_cell_cursor_.resize(total_cells);
    charged_particle_cells_.resize(charged_count);
    charged_cell_particles_.resize(charged_count);
    for (std::size_t charged = 0; charged < charged_count; ++charged) {
        const std::size_t cell = flatten_cell_index(
            grid, locate_particle_cell(state, charged_particles_[charged], box, grid));
        charged_particle_cells_[charged] = static_cast<std::uint32_t>(cell);
        ++charged_cell_offsets_[cell + 1U];
    }
    for (std::size_t cell = 0; cell < total_cells; ++cell) {
        charged_cell_offsets_[cell + 1U] += charged_cell_offsets_[cell];
        charged_cell_cursor_[cell] = charged_cell_offsets_[cell];
    }
    for (std::size_t charged = 0; charged < charged_count; ++charged) {
        charged_cell_particles_[charged_cell_cursor_[charged_particle_cells_[charged]]++] =
            charged_particles_[charged];
    }
}

bool PairTileEnumerator::can_rebuild_in_team(const hpcmd::core::Model& model) const noexcept {
    if (mode_ == hpcmd::core::PairlistMode::kLegacy ||
        model.particle_count() < 2U ||
        model.chain_offsets.size() < 2U) {
        return false;
    }
    const BoxLengths box = extract_box_lengths(model.box);
    return box.x > 0.0 && box.y > 0.0 && box.z > 0.0;
}

// Team rebuild of the periodic optimized list. Each worker claims blocks of consecutive
// tiles and, for every tile_i, collects the lane masks of all its (tile_i, tile_j) pairs in a
// dense per-worker array. Every key belongs to exactly one tile_i, so workers never share a
// key, and each block comes out ordered by (tile_i, tile_j). Concatenating the blocks gives
// the serial order; the weight-balanced order is a stable counting sort by lane popcount.
// Both equal what finalize_tile_pairs_from_table()'s std::sort produces, since the comparators
// are total orders over unique keys.
const TilePairList& PairTileEnumerator::tile_pairs_team(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    std::size_t worker,
    std::size_t workers,
    PairlistTeamSync& sync) {
    if (workers <= 1U) {
        return tile_pairs(model, state);
    }

    if (worker == 0U) {
        team_.rebuild = false;
        team_.parallel = false;
        team_.abort = false;
        team_.error = nullptr;
        try {
            if (check_rebuild_required(model, state)) {
                team_.rebuild = true;
                if (can_rebuild_in_team(model)) {
                    team_.parallel = true;
                    setup_team_rebuild(model, state, workers);
                } else {
                    rebuild(model, state);
                    metrics_.rebuilt = true;
                    metrics_.max_displacement_since_rebuild_nm = 0.0;
                }
            } else {
                metrics_.rebuilt = false;
            }
        } catch (...) {
            team_.error = std::current_exception();
            team_.abort = true;
            valid_ = false;
        }
    }
    sync.wait();
    if (!team_.parallel || team_.abort) {
        if (worker == 0U && team_.error) {
            std::rethrow_exception(std::exchange(team_.error, nullptr));
        }
        return tile_pairs_;
    }

    // Every worker reaches every barrier below even after an error, so the team cannot hang.
    try {
        scan_team_blocks(model, state, worker);
    } catch (...) {
        team_.worker_errors[worker] = std::current_exception();
    }
    sync.wait();
    if (worker == 0U) {
        for (std::exception_ptr& error : team_.worker_errors) {
            if (error) {
                if (!team_.error) {
                    team_.error = error;
                }
                team_.abort = true;
                error = nullptr;
            }
        }
        if (!team_.abort) {
            try {
                order_team_blocks();
            } catch (...) {
                team_.error = std::current_exception();
                team_.abort = true;
            }
        }
    }
    sync.wait();
    if (!team_.abort) {
        try {
            scatter_team_blocks(worker, workers);
        } catch (...) {
            team_.worker_errors[worker] = std::current_exception();
        }
    }
    sync.wait();
    if (worker == 0U) {
        for (std::exception_ptr& error : team_.worker_errors) {
            if (error) {
                if (!team_.error) {
                    team_.error = error;
                }
                team_.abort = true;
                error = nullptr;
            }
        }
        if (team_.abort) {
            valid_ = false;
            for (std::size_t index = 0; index < team_.lane_masks.size(); ++index) {
                std::fill(team_.lane_masks[index].begin(), team_.lane_masks[index].end(), 0U);
                std::fill(team_.hps_lane_masks[index].begin(), team_.hps_lane_masks[index].end(), 0U);
                team_.touched_tiles[index].clear();
            }
            std::rethrow_exception(std::exchange(team_.error, nullptr));
        }
        finish_team_rebuild(model);
    }
    return tile_pairs_;
}

void PairTileEnumerator::setup_team_rebuild(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    std::size_t workers) {
    team_.rebuild_begin_seconds = steady_seconds();
    begin_rebuild(model, state);
    team_.plan = plan_optimized_rebuild(model);

    const auto cell_begin = SteadyClock::now();
    build_cell_list(model, state, team_.plan);
    if (team_.plan.multi_cutoff) {
        build_charged_cell_list(state, team_.plan);
    }
    metrics_.cell_seconds = seconds_between(cell_begin, SteadyClock::now());

    // About 16 blocks per worker balances dense slab tiles against dilute ones.
    constexpr std::size_t kBlocksPerWorker = 16U;
    const std::size_t tiles = tile_count_for_particles(model.particle_count(), tile_width_);
    const std::size_t target_blocks = workers * kBlocksPerWorker;
    team_.tile_count = tiles;
    team_.block_tiles = std::max<std::size_t>(1U, (tiles + target_blocks - 1U) / target_blocks);
    team_.block_count = (tiles + team_.block_tiles - 1U) / team_.block_tiles;
    team_.buckets = tile_width_ * tile_width_ + 1U;
    team_.block_pairs.resize(team_.block_count);
    team_.block_primary_pairs.assign(team_.block_count, 0U);
    team_.block_debye_pairs.assign(team_.block_count, 0U);
    team_.block_long_debye_pairs.assign(team_.block_count, 0U);
    team_.block_dense_tiles.assign(team_.block_count, 0U);
    team_.block_max_lane_pairs.assign(team_.block_count, 0U);
    team_.block_bucket_counts.assign(team_.block_count * team_.buckets, 0U);
    team_.block_offsets.assign(team_.block_count, 0U);
    if (team_.lane_masks.size() < workers) {
        team_.lane_masks.resize(workers);
        team_.hps_lane_masks.resize(workers);
        team_.touched_tiles.resize(workers);
    }
    // The per-worker mask arrays are left all-zero after every tile, so they are only
    // (re)allocated when the tile count changes.
    for (std::size_t index = 0; index < workers; ++index) {
        if (team_.lane_masks[index].size() != tiles) {
            team_.lane_masks[index].assign(tiles, 0U);
            team_.hps_lane_masks[index].assign(tiles, 0U);
        }
        team_.touched_tiles[index].clear();
    }
    team_.worker_errors.assign(workers, nullptr);
    team_.next_block = 0U;
    team_.scan_begin_seconds = steady_seconds();
}

void PairTileEnumerator::scan_team_blocks(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    std::size_t worker) {
    const RebuildPlan& plan = team_.plan;
    const BoxLengths box{plan.box_x, plan.box_y, plan.box_z};
    const GridSpec charged_grid{
        charged_grid_.nx, charged_grid_.ny, charged_grid_.nz,
        charged_grid_.cell_x, charged_grid_.cell_y, charged_grid_.cell_z};
    const double primary_radius_sq = plan.primary_radius_nm * plan.primary_radius_nm;
    const double maximum_radius_sq = plan.maximum_radius_nm * plan.maximum_radius_nm;
    const std::size_t particle_count = model.particle_count();
    const std::size_t width = tile_width_;
    const auto policy = model.forcefield.nonbonded_exclusion_policy;
    const std::size_t dense_threshold = std::max<std::size_t>(1U, (width * width + 1U) / 2U);
    std::vector<std::uint64_t>& lane_masks = team_.lane_masks[worker];
    std::vector<std::uint64_t>& hps_lane_masks = team_.hps_lane_masks[worker];
    std::vector<std::uint32_t>& touched = team_.touched_tiles[worker];
    std::atomic_ref<std::size_t> next_block(team_.next_block);

    const auto mark_pair = [&](std::size_t particle_i, std::size_t particle_j, bool hps_pair) {
        const std::size_t tile_j = particle_j / width;
        const std::uint64_t bit = tile_pair_mask_bit(particle_i, particle_j, width);
        if (lane_masks[tile_j] == 0U) {
            touched.push_back(static_cast<std::uint32_t>(tile_j));
        }
        lane_masks[tile_j] |= bit;
        if (hps_pair) {
            hps_lane_masks[tile_j] |= bit;
        }
    };

    for (;;) {
        const std::size_t block = next_block.fetch_add(1U, std::memory_order_relaxed);
        if (block >= team_.block_count) {
            break;
        }
        TilePairList& output = team_.block_pairs[block];
        output.clear();
        std::size_t* bucket_counts = team_.block_bucket_counts.data() + block * team_.buckets;
        std::size_t primary_pairs = 0;
        std::size_t debye_pairs = 0;
        std::size_t long_debye_pairs = 0;
        std::size_t dense_tiles = 0;
        std::size_t max_lane_pairs = 0;
        const std::size_t tile_begin = block * team_.block_tiles;
        const std::size_t tile_end = std::min(team_.tile_count, tile_begin + team_.block_tiles);
        for (std::size_t tile = tile_begin; tile < tile_end; ++tile) {
            const std::size_t first = tile * width;
            const std::size_t last = std::min(particle_count, first + width);
            for (std::size_t particle_i = first; particle_i < last; ++particle_i) {
                const std::size_t origin_cell = particle_cell_indices_[particle_i];
                const std::size_t neighbor_count = neighbor_counts_[origin_cell];
                for (std::size_t neighbor_index = 0; neighbor_index < neighbor_count; ++neighbor_index) {
                    const std::size_t cell = neighbor_cells_[origin_cell * 27U + neighbor_index];
                    const std::size_t begin = cell_offsets_[cell];
                    const std::size_t end = cell_offsets_[cell + 1U];
                    for (std::size_t offset = begin; offset < end; ++offset) {
                        const std::size_t particle_j = cell_particles_[offset];
                        if (particle_j <= particle_i ||
                            !is_particle_pair_allowed(chain_ids_, particle_i, particle_j, policy) ||
                            pair_distance_squared(state, particle_i, particle_j, box) > primary_radius_sq) {
                            continue;
                        }
                        mark_pair(particle_i, particle_j, true);
                        ++primary_pairs;
                    }
                }
                if (!plan.multi_cutoff || model.particles.charge[particle_i] == 0.0) {
                    continue;
                }
                const CellCoord coord = locate_particle_cell(state, particle_i, box, charged_grid);
                AxisStencil stencil_x;
                AxisStencil stencil_y;
                AxisStencil stencil_z;
                fill_axis_stencil(coord.x, charged_grid.nx, stencil_x);
                fill_axis_stencil(coord.y, charged_grid.ny, stencil_y);
                fill_axis_stencil(coord.z, charged_grid.nz, stencil_z);
                for (std::size_t iz = 0; iz < stencil_z.count; ++iz) {
                    for (std::size_t iy = 0; iy < stencil_y.count; ++iy) {
                        for (std::size_t ix = 0; ix < stencil_x.count; ++ix) {
                            const std::size_t neighbor = flatten_cell_index(
                                charged_grid,
                                CellCoord{stencil_x.cells[ix], stencil_y.cells[iy], stencil_z.cells[iz]});
                            const std::size_t begin = charged_cell_offsets_[neighbor];
                            const std::size_t end = charged_cell_offsets_[neighbor + 1U];
                            for (std::size_t offset = begin; offset < end; ++offset) {
                                const std::size_t particle_j = charged_cell_particles_[offset];
                                if (particle_j <= particle_i ||
                                    !is_particle_pair_allowed(chain_ids_, particle_i, particle_j, policy)) {
                                    continue;
                                }
                                const double distance_sq =
                                    pair_distance_squared(state, particle_i, particle_j, box);
                                if (distance_sq > maximum_radius_sq) {
                                    continue;
                                }
                                ++debye_pairs;
                                if (distance_sq <= primary_radius_sq) {
                                    continue;
                                }
                                mark_pair(particle_i, particle_j, false);
                                ++long_debye_pairs;
                            }
                        }
                    }
                }
            }
            std::sort(touched.begin(), touched.end());
            for (const std::uint32_t tile_j : touched) {
                const std::uint64_t lane_mask = lane_masks[tile_j];
                output.push_back(TilePair{
                    static_cast<std::uint32_t>(tile),
                    tile_j,
                    lane_mask,
                    hps_lane_masks[tile_j],
                });
                const auto lane_pairs = static_cast<std::size_t>(std::popcount(lane_mask));
                max_lane_pairs = std::max(max_lane_pairs, lane_pairs);
                dense_tiles += lane_pairs >= dense_threshold ? 1U : 0U;
                ++bucket_counts[lane_pairs];
                lane_masks[tile_j] = 0U;
                hps_lane_masks[tile_j] = 0U;
            }
            touched.clear();
        }
        team_.block_primary_pairs[block] = primary_pairs;
        team_.block_debye_pairs[block] = debye_pairs;
        team_.block_long_debye_pairs[block] = long_debye_pairs;
        team_.block_dense_tiles[block] = dense_tiles;
        team_.block_max_lane_pairs[block] = max_lane_pairs;
    }
}

void PairTileEnumerator::order_team_blocks() {
    team_.finalize_begin_seconds = steady_seconds();
    metrics_.scan_seconds = team_.finalize_begin_seconds - team_.scan_begin_seconds;
    std::size_t primary_pairs = 0;
    std::size_t debye_pairs = 0;
    std::size_t long_debye_pairs = 0;
    std::size_t dense_tiles = 0;
    std::size_t max_lane_pairs = 0;
    std::size_t total_tiles = 0;
    for (std::size_t block = 0; block < team_.block_count; ++block) {
        primary_pairs += team_.block_primary_pairs[block];
        debye_pairs += team_.block_debye_pairs[block];
        long_debye_pairs += team_.block_long_debye_pairs[block];
        dense_tiles += team_.block_dense_tiles[block];
        max_lane_pairs = std::max(max_lane_pairs, team_.block_max_lane_pairs[block]);
        total_tiles += team_.block_pairs[block].size();
    }
    metrics_.particle_pairs = primary_pairs + long_debye_pairs;
    metrics_.hps_particle_pairs = team_.plan.multi_cutoff ? primary_pairs : 0U;
    metrics_.debye_particle_pairs = debye_pairs;
    metrics_.tile_pairs = total_tiles;
    metrics_.dense_tile_pairs = dense_tiles;
    metrics_.max_tile_particle_pairs = max_lane_pairs;
    metrics_.dense_tile_fraction = total_tiles == 0U
        ? 0.0
        : static_cast<double>(dense_tiles) / static_cast<double>(total_tiles);
    metrics_.weight_balanced_order = total_tiles >= 128U && metrics_.dense_tile_fraction > 0.15;
    team_.weight_balanced = metrics_.weight_balanced_order;

    const auto sort_begin = SteadyClock::now();
    // Resizing from the previous rebuild's size only initializes the difference.
    tile_pairs_.resize(total_tiles);
    std::size_t position = 0;
    if (team_.weight_balanced) {
        // Output slots, bucket-major from the highest popcount down, then block order.
        for (std::size_t bucket = team_.buckets; bucket-- > 0U;) {
            for (std::size_t block = 0; block < team_.block_count; ++block) {
                std::size_t& slot = team_.block_bucket_counts[block * team_.buckets + bucket];
                const std::size_t count = slot;
                slot = position;
                position += count;
            }
        }
    } else {
        for (std::size_t block = 0; block < team_.block_count; ++block) {
            team_.block_offsets[block] = position;
            position += team_.block_pairs[block].size();
        }
    }
    metrics_.sort_seconds = seconds_between(sort_begin, SteadyClock::now());
}

void PairTileEnumerator::scatter_team_blocks(std::size_t worker, std::size_t workers) {
    for (std::size_t block = worker; block < team_.block_count; block += workers) {
        const TilePairList& pairs = team_.block_pairs[block];
        if (team_.weight_balanced) {
            std::size_t* slots = team_.block_bucket_counts.data() + block * team_.buckets;
            for (const TilePair& pair : pairs) {
                tile_pairs_[slots[std::popcount(pair.lane_mask)]++] = pair;
            }
        } else {
            std::copy(
                pairs.begin(),
                pairs.end(),
                tile_pairs_.begin() + static_cast<std::ptrdiff_t>(team_.block_offsets[block]));
        }
    }
}

void PairTileEnumerator::finish_team_rebuild(const hpcmd::core::Model& model) {
    apply_explicit_exclusions(model);
    const double now = steady_seconds();
    metrics_.finalize_seconds = now - team_.finalize_begin_seconds;
    metrics_.rebuild_seconds = now - team_.rebuild_begin_seconds;
    metrics_.rebuilt = true;
    metrics_.max_displacement_since_rebuild_nm = 0.0;
    valid_ = true;
}

void PairTileEnumerator::ensure_chain_ids(const hpcmd::core::Model& model) {
    const std::uint64_t hash = compute_chain_offsets_hash(model);
    if (chain_ids_.size() == model.particle_count() && chain_offsets_hash_ == hash) {
        return;
    }
    chain_offsets_hash_ = hash;
    chain_ids_.assign(model.particle_count(), 0U);
    if (model.chain_offsets.size() < 2) {
        return;
    }

    for (std::size_t chain = 0; chain + 1 < model.chain_offsets.size(); ++chain) {
        const std::size_t begin = std::min(model.chain_offsets[chain], model.particle_count());
        const std::size_t end = std::min(model.chain_offsets[chain + 1], model.particle_count());
        for (std::size_t particle = begin; particle < end; ++particle) {
            chain_ids_[particle] = static_cast<std::uint32_t>(chain);
        }
    }
}

std::uint64_t PairTileEnumerator::compute_chain_offsets_hash(const hpcmd::core::Model& model) const {
    std::uint64_t hash = 1469598103934665603ULL;
    auto mix = [&](std::uint64_t value) {
        hash ^= value;
        hash *= 1099511628211ULL;
    };
    mix(static_cast<std::uint64_t>(model.particle_count()));
    mix(static_cast<std::uint64_t>(model.chain_offsets.size()));
    for (const std::size_t offset : model.chain_offsets) {
        mix(static_cast<std::uint64_t>(offset));
    }
    mix(static_cast<std::uint64_t>(model.forcefield.nonbonded_exclusion_policy));
    if (model.bond_kinds.size() == model.bonds.size()) {
        for (std::size_t bond_index = 0; bond_index < model.bonds.size(); ++bond_index) {
            const auto kind = model.bond_kinds[bond_index];
            if (kind != hpcmd::core::BondKind::kElasticNetwork &&
                kind != hpcmd::core::BondKind::kAssemblyRestraint) {
                continue;
            }
            mix(static_cast<std::uint64_t>(model.bonds[bond_index].i));
            mix(static_cast<std::uint64_t>(model.bonds[bond_index].j));
            mix(static_cast<std::uint64_t>(kind));
        }
    }
    return hash;
}

double PairTileEnumerator::compute_max_displacement_squared_nm(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state) const {
    const BoxLengths box = extract_box_lengths(model.box);
    double max_displacement_sq = 0.0;
    __m256d max_displacement_sq_vec = _mm256_setzero_pd();
    std::size_t particle = 0;
    for (; particle + 4U <= particle_count_; particle += 4U) {
        const __m256d dx = minimum_image_delta(
            _mm256_sub_pd(
                _mm256_load_pd(state.x.data() + particle),
                _mm256_loadu_pd(reference_x_.data() + particle)),
            box.x);
        const __m256d dy = minimum_image_delta(
            _mm256_sub_pd(
                _mm256_load_pd(state.y.data() + particle),
                _mm256_loadu_pd(reference_y_.data() + particle)),
            box.y);
        const __m256d dz = minimum_image_delta(
            _mm256_sub_pd(
                _mm256_load_pd(state.z.data() + particle),
                _mm256_loadu_pd(reference_z_.data() + particle)),
            box.z);
        const __m256d displacement_sq =
            _mm256_fmadd_pd(
                dx,
                dx,
                _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dz, dz)));
        max_displacement_sq_vec =
            _mm256_max_pd(max_displacement_sq_vec, displacement_sq);
    }
    alignas(32) std::array<double, 4> max_lanes{};
    _mm256_store_pd(max_lanes.data(), max_displacement_sq_vec);
    for (const double lane : max_lanes) {
        max_displacement_sq = std::max(max_displacement_sq, lane);
    }
    for (; particle < particle_count_; ++particle) {
        const double dx = minimum_image_delta(state.x[particle] - reference_x_[particle], box.x);
        const double dy = minimum_image_delta(state.y[particle] - reference_y_[particle], box.y);
        const double dz = minimum_image_delta(state.z[particle] - reference_z_[particle], box.z);
        max_displacement_sq = std::max(max_displacement_sq, dx * dx + dy * dy + dz * dz);
    }

    return max_displacement_sq;
}

void PairTileEnumerator::reset_tile_mask_table(std::size_t expected_entries) {
    const std::size_t capacity = next_power_of_two(std::max<std::size_t>(64U, expected_entries * 2U));
    if (tile_mask_used_.size() < capacity) {
        tile_mask_keys_.assign(capacity, 0U);
        tile_mask_values_.assign(capacity, 0U);
        tile_mask_hps_values_.assign(capacity, 0U);
        tile_mask_used_.assign(capacity, 0U);
    } else {
        std::fill(tile_mask_used_.begin(), tile_mask_used_.end(), 0U);
        std::fill(tile_mask_values_.begin(), tile_mask_values_.end(), 0U);
        std::fill(tile_mask_hps_values_.begin(), tile_mask_hps_values_.end(), 0U);
    }
    tile_mask_entries_ = 0;
}

void PairTileEnumerator::grow_tile_mask_table(std::size_t requested_capacity) {
    const std::vector<std::uint64_t> old_keys = tile_mask_keys_;
    const std::vector<std::uint64_t> old_values = tile_mask_values_;
    const std::vector<std::uint64_t> old_hps_values = tile_mask_hps_values_;
    const std::vector<std::uint8_t> old_used = tile_mask_used_;
    const std::size_t capacity = next_power_of_two(std::max<std::size_t>(64U, requested_capacity));
    tile_mask_keys_.assign(capacity, 0U);
    tile_mask_values_.assign(capacity, 0U);
    tile_mask_hps_values_.assign(capacity, 0U);
    tile_mask_used_.assign(capacity, 0U);
    tile_mask_entries_ = 0;
    for (std::size_t index = 0; index < old_used.size(); ++index) {
        if (old_used[index] != 0U) {
            insert_tile_mask(old_keys[index], old_values[index], old_hps_values[index]);
        }
    }
}

void PairTileEnumerator::insert_tile_mask(
    std::uint64_t key,
    std::uint64_t lane_mask,
    std::uint64_t hps_lane_mask) {
    if (tile_mask_used_.empty() ||
        (tile_mask_entries_ + 1U) * 4U >= tile_mask_used_.size() * 3U) {
        grow_tile_mask_table(tile_mask_used_.empty() ? 64U : tile_mask_used_.size() * 2U);
    }
    const std::size_t mask = tile_mask_used_.size() - 1U;
    std::size_t index = static_cast<std::size_t>(mix_key(key)) & mask;
    while (tile_mask_used_[index] != 0U) {
        if (tile_mask_keys_[index] == key) {
            tile_mask_values_[index] |= lane_mask;
            tile_mask_hps_values_[index] |= hps_lane_mask;
            return;
        }
        index = (index + 1U) & mask;
    }
    tile_mask_used_[index] = 1U;
    tile_mask_keys_[index] = key;
    tile_mask_values_[index] = lane_mask;
    tile_mask_hps_values_[index] = hps_lane_mask;
    ++tile_mask_entries_;
}

void PairTileEnumerator::finalize_tile_pairs_from_table() {
    const auto finalize_begin = SteadyClock::now();
    tile_pairs_.clear();
    tile_pairs_.reserve(std::max(tile_pairs_.capacity(), tile_mask_entries_));
    metrics_.dense_tile_pairs = 0;
    metrics_.max_tile_particle_pairs = 0;
    const std::size_t dense_threshold =
        std::max<std::size_t>(1, (tile_width_ * tile_width_ + 1U) / 2U);
    for (std::size_t index = 0; index < tile_mask_used_.size(); ++index) {
        if (tile_mask_used_[index] == 0U) {
            continue;
        }
        const std::uint64_t key = tile_mask_keys_[index];
        const std::uint64_t lane_mask = tile_mask_values_[index];
        const std::uint64_t hps_lane_mask = tile_mask_hps_values_[index];
        tile_pairs_.push_back(TilePair{
            static_cast<std::uint32_t>(key >> 32U),
            static_cast<std::uint32_t>(key & 0xFFFFFFFFULL),
            lane_mask,
            hps_lane_mask,
        });
        const auto lane_pairs = static_cast<std::size_t>(std::popcount(lane_mask));
        metrics_.max_tile_particle_pairs = std::max(metrics_.max_tile_particle_pairs, lane_pairs);
        if (lane_pairs >= dense_threshold) {
            ++metrics_.dense_tile_pairs;
        }
    }
    metrics_.tile_pairs = tile_pairs_.size();
    metrics_.dense_tile_fraction = tile_pairs_.empty()
        ? 0.0
        : static_cast<double>(metrics_.dense_tile_pairs) / static_cast<double>(tile_pairs_.size());
    metrics_.weight_balanced_order = tile_pairs_.size() >= 128U && metrics_.dense_tile_fraction > 0.15;
    const auto sort_begin = SteadyClock::now();
    if (metrics_.weight_balanced_order) {
        std::sort(
            tile_pairs_.begin(),
            tile_pairs_.end(),
            [](const TilePair& lhs, const TilePair& rhs) {
                const auto lhs_pairs = static_cast<std::size_t>(std::popcount(lhs.lane_mask));
                const auto rhs_pairs = static_cast<std::size_t>(std::popcount(rhs.lane_mask));
                if (lhs_pairs != rhs_pairs) {
                    return lhs_pairs > rhs_pairs;
                }
                if (lhs.tile_i != rhs.tile_i) {
                    return lhs.tile_i < rhs.tile_i;
                }
                return lhs.tile_j < rhs.tile_j;
            });
    } else {
        std::sort(
            tile_pairs_.begin(),
            tile_pairs_.end(),
            [](const TilePair& lhs, const TilePair& rhs) {
                if (lhs.tile_i != rhs.tile_i) {
                    return lhs.tile_i < rhs.tile_i;
                }
                return lhs.tile_j < rhs.tile_j;
            });
    }
    metrics_.sort_seconds = seconds_between(sort_begin, SteadyClock::now());
    metrics_.finalize_seconds = seconds_between(finalize_begin, SteadyClock::now());
}

}  // namespace hpcmd::md
