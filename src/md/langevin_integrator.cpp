#include "hpcmd/md/langevin_integrator.hpp"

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
#include <thread>
#include <vector>

#include "hpcmd/md/bond_forces.hpp"
#include "hpcmd/md/alchemical_forces.hpp"
#include "hpcmd/md/cv.hpp"
#include "hpcmd/md/debye_forces.hpp"
#include "hpcmd/md/force_buffer.hpp"
#include "hpcmd/md/force_registry.hpp"
#include "hpcmd/md/hps_debye_fused_forces.hpp"
#include "hpcmd/md/hps_forces.hpp"
#include "hpcmd/md/nonbonded_forces.hpp"

namespace hpcmd::md {
namespace {

inline constexpr double kGasConstantKjMolPerKelvin = 0.00831446261815324;

using SteadyClock = std::chrono::steady_clock;

[[nodiscard]] double seconds_between(
    SteadyClock::time_point begin,
    SteadyClock::time_point end) noexcept {
    return std::chrono::duration<double>(end - begin).count();
}

[[nodiscard]] __m256d inverse_mass_or_zero(__m256d mass) noexcept {
    const __m256d zero = _mm256_setzero_pd();
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d positive_mask = _mm256_cmp_pd(mass, zero, _CMP_GT_OQ);
    const __m256d safe_mass = _mm256_blendv_pd(one, mass, positive_mask);
    const __m256d inv_mass = _mm256_div_pd(one, safe_mass);
    return _mm256_and_pd(inv_mass, positive_mask);
}

struct ChunkRange {
    std::size_t begin = 0;
    std::size_t end = 0;
};

[[nodiscard]] ChunkRange avx4_chunk_range(
    std::size_t padded_count,
    std::size_t workers,
    std::size_t worker) noexcept {
    const std::size_t chunks = padded_count / 4;
    workers = std::max<std::size_t>(1, std::min<std::size_t>(std::max<std::size_t>(1, workers), chunks));
    if (worker >= workers || chunks == 0) {
        return {};
    }
    const std::size_t begin_chunk = (chunks * worker) / workers;
    const std::size_t end_chunk = (chunks * (worker + 1)) / workers;
    return ChunkRange{begin_chunk * 4, end_chunk * 4};
}

[[nodiscard]] ChunkRange particle_chunk_range(
    std::size_t count,
    std::size_t workers,
    std::size_t worker) noexcept {
    workers = std::max<std::size_t>(1, workers);
    if (worker >= workers || count == 0) {
        return {};
    }
    const std::size_t begin = (count * worker) / workers;
    const std::size_t end = (count * (worker + 1)) / workers;
    return ChunkRange{begin, end};
}

[[nodiscard]] std::uint64_t mix64(std::uint64_t value) noexcept {
    value += 0x9E3779B97F4A7C15ULL;
    value = (value ^ (value >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    value = (value ^ (value >> 27U)) * 0x94D049BB133111EBULL;
    return value ^ (value >> 31U);
}

template <typename Task>
void run_replica_team(std::size_t workers, const Task& task) {
    workers = std::max<std::size_t>(1, workers);
    std::vector<std::exception_ptr> errors(workers);
    std::vector<std::jthread> threads;
    threads.reserve(workers > 0 ? workers - 1 : 0);

    for (std::size_t worker = 1; worker < workers; ++worker) {
        threads.emplace_back([&, worker]() {
            try {
                task(worker);
            } catch (...) {
                errors[worker] = std::current_exception();
            }
        });
    }

    try {
        task(0);
    } catch (...) {
        errors[0] = std::current_exception();
    }

    threads.clear();

    for (const auto& error : errors) {
        if (error != nullptr) {
            std::rethrow_exception(error);
        }
    }
}

template <typename Task>
void parallel_avx4_chunks(std::size_t padded_count, std::size_t team_threads, const Task& task) {
    const std::size_t chunks = padded_count / 4;
    if (chunks == 0) {
        return;
    }
    const std::size_t workers =
        std::max<std::size_t>(1, std::min<std::size_t>(std::max<std::size_t>(1, team_threads), chunks));
    run_replica_team(workers, [&](std::size_t worker) {
        const ChunkRange range = avx4_chunk_range(padded_count, workers, worker);
        for (std::size_t i = range.begin; i < range.end; i += 4) {
            task(i);
        }
    });
}

void half_kick_and_half_drift_range(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    double dt_ps,
    ChunkRange range) {
    const __m256d half_dt = _mm256_set1_pd(0.5 * dt_ps);

    for (std::size_t i = range.begin; i < range.end; i += 4) {
        const __m256d inv_mass = inverse_mass_or_zero(_mm256_load_pd(model.particles.mass.data() + i));
        __m256d vx = _mm256_load_pd(state.vx.data() + i);
        __m256d vy = _mm256_load_pd(state.vy.data() + i);
        __m256d vz = _mm256_load_pd(state.vz.data() + i);

        vx = _mm256_fmadd_pd(half_dt, _mm256_mul_pd(_mm256_load_pd(state.fx.data() + i), inv_mass), vx);
        vy = _mm256_fmadd_pd(half_dt, _mm256_mul_pd(_mm256_load_pd(state.fy.data() + i), inv_mass), vy);
        vz = _mm256_fmadd_pd(half_dt, _mm256_mul_pd(_mm256_load_pd(state.fz.data() + i), inv_mass), vz);

        _mm256_store_pd(state.vx.data() + i, vx);
        _mm256_store_pd(state.vy.data() + i, vy);
        _mm256_store_pd(state.vz.data() + i, vz);

        _mm256_store_pd(
            state.x.data() + i,
            _mm256_fmadd_pd(half_dt, vx, _mm256_load_pd(state.x.data() + i)));
        _mm256_store_pd(
            state.y.data() + i,
            _mm256_fmadd_pd(half_dt, vy, _mm256_load_pd(state.y.data() + i)));
        _mm256_store_pd(
            state.z.data() + i,
            _mm256_fmadd_pd(half_dt, vz, _mm256_load_pd(state.z.data() + i)));
    }
}

void zero_force_range(
    hpcmd::core::SoAState& state,
    ChunkRange range) noexcept {
    const __m256d zero = _mm256_setzero_pd();
    for (std::size_t i = range.begin; i < range.end; i += 4) {
        _mm256_store_pd(state.fx.data() + i, zero);
        _mm256_store_pd(state.fy.data() + i, zero);
        _mm256_store_pd(state.fz.data() + i, zero);
    }
}

void half_kick_and_half_drift(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    double dt_ps,
    std::size_t team_threads) {
    parallel_avx4_chunks(state.padded_count, team_threads, [&](std::size_t i) {
        half_kick_and_half_drift_range(model, state, dt_ps, ChunkRange{i, i + 4});
    });
}

void apply_langevin_thermostat(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    const LangevinStepConfig& step_config,
    hpcmd::rng::Pcg32& rng) {
    const double c = std::exp(-step_config.collision_rate_ps * step_config.dt_ps);
    const double thermal_prefactor =
        std::sqrt(std::max(0.0, 1.0 - c * c) * kGasConstantKjMolPerKelvin * step_config.temperature_k);
    const __m256d c_vec = _mm256_set1_pd(c);
    const std::size_t padded = state.padded_count;

    alignas(32) std::array<double, 4> noise_x{};
    alignas(32) std::array<double, 4> noise_y{};
    alignas(32) std::array<double, 4> noise_z{};
    alignas(32) std::array<double, 4> sigma_lane{};

    for (std::size_t i = 0; i < padded; i += 4) {
        for (std::size_t lane = 0; lane < 4; ++lane) {
            const std::size_t index = i + lane;
            const double mass = model.particles.mass[index];
            sigma_lane[lane] = (mass > 0.0) ? (thermal_prefactor / std::sqrt(mass)) : 0.0;

            const auto pair_x = rng.next_normal_pair();
            const auto pair_y = rng.next_normal_pair();
            noise_x[lane] = pair_x.first;
            noise_y[lane] = pair_x.second;
            noise_z[lane] = pair_y.first;
        }

        const __m256d sigma = _mm256_load_pd(sigma_lane.data());
        const __m256d noise_vx = _mm256_mul_pd(sigma, _mm256_load_pd(noise_x.data()));
        const __m256d noise_vy = _mm256_mul_pd(sigma, _mm256_load_pd(noise_y.data()));
        const __m256d noise_vz = _mm256_mul_pd(sigma, _mm256_load_pd(noise_z.data()));

        _mm256_store_pd(
            state.vx.data() + i,
            _mm256_add_pd(_mm256_mul_pd(c_vec, _mm256_load_pd(state.vx.data() + i)), noise_vx));
        _mm256_store_pd(
            state.vy.data() + i,
            _mm256_add_pd(_mm256_mul_pd(c_vec, _mm256_load_pd(state.vy.data() + i)), noise_vy));
        _mm256_store_pd(
            state.vz.data() + i,
            _mm256_add_pd(_mm256_mul_pd(c_vec, _mm256_load_pd(state.vz.data() + i)), noise_vz));
    }
}

void apply_langevin_thermostat_range(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    const LangevinStepConfig& step_config,
    hpcmd::rng::Pcg32& rng,
    ChunkRange range) {
    const double c = std::exp(step_config.collision_rate_ps * -step_config.dt_ps);
    const double thermal_prefactor =
        std::sqrt(std::max(0.0, 1.0 - c * c) * kGasConstantKjMolPerKelvin * step_config.temperature_k);
    const __m256d c_vec = _mm256_set1_pd(c);

    alignas(32) std::array<double, 4> noise_x{};
    alignas(32) std::array<double, 4> noise_y{};
    alignas(32) std::array<double, 4> noise_z{};
    alignas(32) std::array<double, 4> sigma_lane{};

    for (std::size_t i = range.begin; i < range.end; i += 4) {
        for (std::size_t lane = 0; lane < 4; ++lane) {
            const std::size_t index = i + lane;
            const double mass = model.particles.mass[index];
            sigma_lane[lane] = (mass > 0.0) ? (thermal_prefactor / std::sqrt(mass)) : 0.0;

            const auto pair_x = rng.next_normal_pair();
            const auto pair_y = rng.next_normal_pair();
            noise_x[lane] = pair_x.first;
            noise_y[lane] = pair_x.second;
            noise_z[lane] = pair_y.first;
        }

        const __m256d sigma = _mm256_load_pd(sigma_lane.data());
        const __m256d noise_vx = _mm256_mul_pd(sigma, _mm256_load_pd(noise_x.data()));
        const __m256d noise_vy = _mm256_mul_pd(sigma, _mm256_load_pd(noise_y.data()));
        const __m256d noise_vz = _mm256_mul_pd(sigma, _mm256_load_pd(noise_z.data()));

        _mm256_store_pd(
            state.vx.data() + i,
            _mm256_add_pd(_mm256_mul_pd(c_vec, _mm256_load_pd(state.vx.data() + i)), noise_vx));
        _mm256_store_pd(
            state.vy.data() + i,
            _mm256_add_pd(_mm256_mul_pd(c_vec, _mm256_load_pd(state.vy.data() + i)), noise_vy));
        _mm256_store_pd(
            state.vz.data() + i,
            _mm256_add_pd(_mm256_mul_pd(c_vec, _mm256_load_pd(state.vz.data() + i)), noise_vz));
    }
}

void apply_langevin_thermostat_range_precomputed_mass(
    hpcmd::core::SoAState& state,
    const LangevinStepConfig& step_config,
    const std::vector<double>& inv_sqrt_mass,
    hpcmd::rng::Pcg32& rng,
    ChunkRange range) {
    const double c = std::exp(step_config.collision_rate_ps * -step_config.dt_ps);
    const double thermal_prefactor =
        std::sqrt(std::max(0.0, 1.0 - c * c) * kGasConstantKjMolPerKelvin * step_config.temperature_k);
    const __m256d c_vec = _mm256_set1_pd(c);
    const __m256d thermal_vec = _mm256_set1_pd(thermal_prefactor);

    alignas(32) std::array<double, 4> noise_x{};
    alignas(32) std::array<double, 4> noise_y{};
    alignas(32) std::array<double, 4> noise_z{};

    for (std::size_t i = range.begin; i < range.end; i += 4) {
        for (std::size_t lane = 0; lane < 4; ++lane) {
            const auto pair_x = rng.next_normal_pair();
            const auto pair_y = rng.next_normal_pair();
            noise_x[lane] = pair_x.first;
            noise_y[lane] = pair_x.second;
            noise_z[lane] = pair_y.first;
        }

        const __m256d sigma = _mm256_mul_pd(thermal_vec, _mm256_loadu_pd(inv_sqrt_mass.data() + i));
        const __m256d noise_vx = _mm256_mul_pd(sigma, _mm256_load_pd(noise_x.data()));
        const __m256d noise_vy = _mm256_mul_pd(sigma, _mm256_load_pd(noise_y.data()));
        const __m256d noise_vz = _mm256_mul_pd(sigma, _mm256_load_pd(noise_z.data()));

        _mm256_store_pd(
            state.vx.data() + i,
            _mm256_add_pd(_mm256_mul_pd(c_vec, _mm256_load_pd(state.vx.data() + i)), noise_vx));
        _mm256_store_pd(
            state.vy.data() + i,
            _mm256_add_pd(_mm256_mul_pd(c_vec, _mm256_load_pd(state.vy.data() + i)), noise_vy));
        _mm256_store_pd(
            state.vz.data() + i,
            _mm256_add_pd(_mm256_mul_pd(c_vec, _mm256_load_pd(state.vz.data() + i)), noise_vz));
    }
}

void second_half_drift_range(
    hpcmd::core::SoAState& state,
    double dt_ps,
    ChunkRange range) {
    const __m256d half_dt = _mm256_set1_pd(0.5 * dt_ps);

    for (std::size_t i = range.begin; i < range.end; i += 4) {
        __m256d vx = _mm256_load_pd(state.vx.data() + i);
        __m256d vy = _mm256_load_pd(state.vy.data() + i);
        __m256d vz = _mm256_load_pd(state.vz.data() + i);

        _mm256_store_pd(
            state.x.data() + i,
            _mm256_fmadd_pd(half_dt, vx, _mm256_load_pd(state.x.data() + i)));
        _mm256_store_pd(
            state.y.data() + i,
            _mm256_fmadd_pd(half_dt, vy, _mm256_load_pd(state.y.data() + i)));
        _mm256_store_pd(
            state.z.data() + i,
            _mm256_fmadd_pd(half_dt, vz, _mm256_load_pd(state.z.data() + i)));
    }
}

void second_half_drift(
    hpcmd::core::SoAState& state,
    double dt_ps,
    std::size_t team_threads) {
    parallel_avx4_chunks(state.padded_count, team_threads, [&](std::size_t i) {
        second_half_drift_range(state, dt_ps, ChunkRange{i, i + 4});
    });
}

void second_half_kick_range(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    double dt_ps,
    ChunkRange range) {
    const __m256d half_dt = _mm256_set1_pd(0.5 * dt_ps);

    for (std::size_t i = range.begin; i < range.end; i += 4) {
        __m256d vx = _mm256_load_pd(state.vx.data() + i);
        __m256d vy = _mm256_load_pd(state.vy.data() + i);
        __m256d vz = _mm256_load_pd(state.vz.data() + i);
        const __m256d inv_mass = inverse_mass_or_zero(_mm256_load_pd(model.particles.mass.data() + i));
        vx = _mm256_fmadd_pd(half_dt, _mm256_mul_pd(_mm256_load_pd(state.fx.data() + i), inv_mass), vx);
        vy = _mm256_fmadd_pd(half_dt, _mm256_mul_pd(_mm256_load_pd(state.fy.data() + i), inv_mass), vy);
        vz = _mm256_fmadd_pd(half_dt, _mm256_mul_pd(_mm256_load_pd(state.fz.data() + i), inv_mass), vz);

        _mm256_store_pd(state.vx.data() + i, vx);
        _mm256_store_pd(state.vy.data() + i, vy);
        _mm256_store_pd(state.vz.data() + i, vz);
    }
}

void second_half_kick(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    double dt_ps,
    std::size_t team_threads) {
    parallel_avx4_chunks(state.padded_count, team_threads, [&](std::size_t i) {
        second_half_kick_range(model, state, dt_ps, ChunkRange{i, i + 4});
    });
}

struct LocalForceAccumulator {
    std::vector<double> fx;
    std::vector<double> fy;
    std::vector<double> fz;
    std::vector<std::uint8_t> touched_mask;
    std::vector<std::size_t> touched_particles;
    CgNonbondedForceSummary nonbonded{};
    HpsForceSummary hps{};
    DebyeForceSummary debye{};
    AlchemicalForceSummary alchemical{};
    BondForceSummary bond{};
    std::size_t pair_tiles = 0;
    std::size_t particle_pairs = 0;
    std::size_t chunks = 0;
    double hps_seconds = 0.0;
    double debye_seconds = 0.0;
    double bond_seconds = 0.0;
    double zero_seconds = 0.0;
    double thermostat_seconds = 0.0;
    std::size_t zero_bytes = 0;
    bool buffers_cleared_by_reduce = false;
};

struct alignas(64) WorkerRng {
    hpcmd::rng::Pcg32 rng{};
};

class SpinBarrier {
public:
    explicit SpinBarrier(std::size_t parties)
        : parties_(std::max<std::size_t>(1, parties)),
          remaining_(parties_) {}

    void arrive_and_wait() noexcept {
        const std::uint64_t generation = generation_.load(std::memory_order_acquire);
        if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            remaining_.store(parties_, std::memory_order_release);
            generation_.fetch_add(1, std::memory_order_acq_rel);
            return;
        }

        // Spin through short waits, then yield so a team with more workers than free
        // cores still reaches the barrier instead of spinning against itself.
        for (std::uint32_t spins = 0; generation_.load(std::memory_order_acquire) == generation; ++spins) {
            if (spins < kSpinsBeforeYield) {
                _mm_pause();
            } else {
                std::this_thread::yield();
            }
        }
    }

private:
    static constexpr std::uint32_t kSpinsBeforeYield = 2048;

    const std::size_t parties_ = 1;
    std::atomic<std::size_t> remaining_;
    std::atomic<std::uint64_t> generation_{0};
};

class SpinBarrierPairlistSync final : public PairlistTeamSync {
public:
    explicit SpinBarrierPairlistSync(SpinBarrier& barrier) noexcept
        : barrier_(barrier) {}

    void wait() noexcept override {
        barrier_.arrive_and_wait();
    }

private:
    SpinBarrier& barrier_;
};

[[nodiscard]] std::size_t guided_pair_chunk_size(
    std::size_t tile_pair_count,
    std::size_t workers,
    double dense_tile_fraction) noexcept {
    if (tile_pair_count == 0 || workers == 0) {
        return 1;
    }
    const double density = std::clamp(dense_tile_fraction, 0.0, 1.0);
    const std::size_t chunks_per_worker =
        density > 0.50 ? 32U :
        (density > 0.15 ? 24U : 10U);
    const std::size_t target_chunks = std::max<std::size_t>(workers * chunks_per_worker, workers);
    const std::size_t max_chunk =
        density > 0.50 ? 16U :
        (density > 0.15 ? 32U : 96U);
    return std::clamp<std::size_t>((tile_pair_count + target_chunks - 1U) / target_chunks, 1U, max_chunk);
}

[[nodiscard]] std::size_t tile_particle_pair_count(const TilePair& tile_pair) noexcept {
    return static_cast<std::size_t>(std::popcount(tile_pair.lane_mask));
}

[[nodiscard]] std::size_t tile_range_particle_pair_count(
    const TilePairList& tile_pairs,
    std::size_t begin,
    std::size_t end) noexcept {
    std::size_t count = 0;
    end = std::min(end, tile_pairs.size());
    for (std::size_t index = begin; index < end; ++index) {
        count += tile_particle_pair_count(tile_pairs[index]);
    }
    return count;
}

[[nodiscard]] double pair_tile_imbalance_ratio(
    const std::vector<LocalForceAccumulator>& locals,
    std::size_t workers) noexcept {
    if (workers == 0) {
        return 1.0;
    }
    std::size_t total_work = 0;
    std::size_t max_work = 0;
    for (const LocalForceAccumulator& local : locals) {
        const std::size_t work = local.particle_pairs == 0 ? local.pair_tiles : local.particle_pairs;
        total_work += work;
        max_work = std::max(max_work, work);
    }
    if (total_work == 0) {
        return 1.0;
    }
    const double average = static_cast<double>(total_work) / static_cast<double>(workers);
    return average <= 0.0 ? 1.0 : static_cast<double>(max_work) / average;
}

void reset_touched_marks(LocalForceAccumulator& local) {
    for (const std::size_t particle : local.touched_particles) {
        if (particle < local.touched_mask.size()) {
            local.touched_mask[particle] = 0U;
        }
    }
    local.touched_particles.clear();
}

void mark_touched_particle(LocalForceAccumulator& local, std::size_t particle) {
    if (particle >= local.touched_mask.size()) {
        return;
    }
    if (local.touched_mask[particle] != 0U) {
        return;
    }
    local.touched_mask[particle] = 1U;
    local.touched_particles.push_back(particle);
}

void mark_touched_tile_range(
    LocalForceAccumulator& local,
    const TilePairList& tile_pairs,
    std::size_t begin,
    std::size_t end,
    std::size_t tile_width,
    std::size_t particle_count) {
    if (tile_width == 0U) {
        return;
    }
    end = std::min(end, tile_pairs.size());
    for (std::size_t index = begin; index < end; ++index) {
        const TilePair& tile = tile_pairs[index];
        std::uint64_t mask = tile.lane_mask;
        while (mask != 0U) {
            const unsigned bit = static_cast<unsigned>(std::countr_zero(mask));
            mask &= mask - 1U;
            const std::size_t lane_i = static_cast<std::size_t>(bit) / tile_width;
            const std::size_t lane_j = static_cast<std::size_t>(bit) % tile_width;
            const std::size_t particle_i = tile.tile_i * tile_width + lane_i;
            const std::size_t particle_j = tile.tile_j * tile_width + lane_j;
            if (particle_i < particle_count) {
                mark_touched_particle(local, particle_i);
            }
            if (particle_j < particle_count) {
                mark_touched_particle(local, particle_j);
            }
        }
    }
}

[[nodiscard]] hpcmd::core::ForceAccumulationMode resolve_force_accumulation(
    hpcmd::core::MdFastMode fast_mode,
    hpcmd::core::ForceAccumulationMode requested) noexcept {
    if (fast_mode == hpcmd::core::MdFastMode::kOff) {
        return hpcmd::core::ForceAccumulationMode::kLocalFull;
    }
    if (requested != hpcmd::core::ForceAccumulationMode::kAuto) {
        return requested;
    }
    if (fast_mode == hpcmd::core::MdFastMode::kAggressive) {
        return hpcmd::core::ForceAccumulationMode::kColoredDirect;
    }
    return hpcmd::core::ForceAccumulationMode::kTouched;
}

[[nodiscard]] hpcmd::core::ForceReductionPolicy resolve_reduction_policy(
    hpcmd::core::MdFastMode fast_mode,
    hpcmd::core::ForceReductionPolicy requested) noexcept {
    if (fast_mode == hpcmd::core::MdFastMode::kOff) {
        return hpcmd::core::ForceReductionPolicy::kFull;
    }
    if (requested != hpcmd::core::ForceReductionPolicy::kAuto) {
        return requested;
    }
    return hpcmd::core::ForceReductionPolicy::kHierarchical;
}

enum class TeamPhase : std::uint32_t {
    kHalfKickAndDrift = 0,
    kPrepareThermostat = 1,
    kThermostat = 2,
    kFinishThermostat = 3,
    kSecondDrift = 4,
    kPrepareForces = 5,
    kPairForces = 6,
    kReduceForces = 7,
    kFinalizeForces = 8,
    kSecondKick = 9,
    kLangevinPreForceIntegrate = 10,
    kPrepareReduction = 11,
    kStop = 12,
    kNonbondedEnergyOnly = 13,
};

// Tile chunks per worker for team energy-only sums: the weight-balanced pairlist puts dense
// tiles first, so small round-robin chunks keep the workers even.
inline constexpr std::size_t kEnergyChunksPerWorker = 16;

}  // namespace

void rescale_velocities_to_temperature(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    double target_temperature_k) {
    if (target_temperature_k <= 0.0 || model.particle_count() == 0) {
        return;
    }
    double kinetic = 0.0;
    for (std::size_t i = 0; i < model.particle_count(); ++i) {
        kinetic += 0.5 * model.particles.mass[i] *
            (state.vx[i] * state.vx[i] + state.vy[i] * state.vy[i] + state.vz[i] * state.vz[i]);
    }
    if (kinetic <= std::numeric_limits<double>::epsilon()) {
        return;
    }
    const double dof = static_cast<double>(std::max<std::size_t>(1, 3 * model.particle_count()));
    const double target_kinetic = 0.5 * dof * kGasConstantKjMolPerKelvin * target_temperature_k;
    const double scale = std::sqrt(target_kinetic / kinetic);
    for (std::size_t i = 0; i < state.padded_count; ++i) {
        state.vx[i] *= scale;
        state.vy[i] *= scale;
        state.vz[i] *= scale;
    }
}

void assign_maxwell_boltzmann_velocities(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    double temperature_k,
    std::uint64_t seed,
    std::size_t slot) {
    for (std::size_t i = 0; i < state.padded_count; ++i) {
        state.vx[i] = 0.0;
        state.vy[i] = 0.0;
        state.vz[i] = 0.0;
    }
    const std::size_t particle_count = model.particle_count();
    if (temperature_k <= 0.0 || particle_count == 0) {
        return;
    }

    const std::uint64_t slot_key = static_cast<std::uint64_t>(slot) + 1ULL;
    hpcmd::rng::Pcg32 rng(
        (seed ^ 0x6A09E667F3BCC908ULL) + slot_key * 0x9E3779B97F4A7C15ULL,
        (seed ^ 0xBB67AE8584CAA73BULL) + slot_key * 0xBF58476D1CE4E5B9ULL);
    const double kt = kGasConstantKjMolPerKelvin * temperature_k;
    double total_mass = 0.0;
    double momentum_x = 0.0;
    double momentum_y = 0.0;
    double momentum_z = 0.0;
    for (std::size_t i = 0; i < particle_count; ++i) {
        const double mass = model.particles.mass[i];
        if (mass <= 0.0) {
            continue;
        }
        const double sigma = std::sqrt(kt / mass);
        const auto xy = rng.next_normal_pair();
        const auto z = rng.next_normal_pair();
        state.vx[i] = sigma * xy.first;
        state.vy[i] = sigma * xy.second;
        state.vz[i] = sigma * z.first;
        total_mass += mass;
        momentum_x += mass * state.vx[i];
        momentum_y += mass * state.vy[i];
        momentum_z += mass * state.vz[i];
    }
    if (total_mass <= 0.0) {
        return;
    }

    const double com_vx = momentum_x / total_mass;
    const double com_vy = momentum_y / total_mass;
    const double com_vz = momentum_z / total_mass;
    double kinetic = 0.0;
    for (std::size_t i = 0; i < particle_count; ++i) {
        const double mass = model.particles.mass[i];
        if (mass <= 0.0) {
            continue;
        }
        state.vx[i] -= com_vx;
        state.vy[i] -= com_vy;
        state.vz[i] -= com_vz;
        kinetic += 0.5 * mass *
            (state.vx[i] * state.vx[i] + state.vy[i] * state.vy[i] + state.vz[i] * state.vz[i]);
    }
    if (kinetic <= std::numeric_limits<double>::min()) {
        return;
    }
    const double target_kinetic = 1.5 * static_cast<double>(particle_count) * kt;
    const double scale = std::sqrt(target_kinetic / kinetic);
    for (std::size_t i = 0; i < particle_count; ++i) {
        state.vx[i] *= scale;
        state.vy[i] *= scale;
        state.vz[i] *= scale;
    }
}

struct LangevinTeam::Impl {
    explicit Impl(std::size_t requested_workers, const KernelDispatch& requested_dispatch)
        : dispatch(requested_dispatch),
          workers(std::max<std::size_t>(1, requested_workers)),
          start_barrier(workers),
          finish_barrier(workers),
          force_reduce_barrier(workers),
          pairlist_barrier(workers),
          pairlist_sync(pairlist_barrier),
          errors(workers),
          locals(workers),
          worker_rngs(workers),
          partial_force_max(workers, 0.0) {
        if (workers <= 1) {
            return;
        }

        threads.reserve(workers - 1);
        for (std::size_t worker = 1; worker < workers; ++worker) {
            threads.emplace_back([this, worker]() {
                worker_loop(worker);
            });
        }
    }

    ~Impl() {
        stop();
    }

    void stop() noexcept {
        if (stopped || workers <= 1) {
            return;
        }
        phase.store(TeamPhase::kStop, std::memory_order_release);
        start_barrier.arrive_and_wait();
        threads.clear();
        stopped = true;
    }

    void advance_step(
        const hpcmd::core::Model& model,
        hpcmd::core::SoAState& state,
        const LangevinStepConfig& step_config,
        hpcmd::rng::Pcg32& rng,
        PairTileEnumerator& pair_enumerator,
        ScaffoldForceSummary& force_summary,
        ForceEvaluationMode mode) {
        const bool use_langevin =
            step_config.integrator == hpcmd::core::IntegratorKind::kLangevin;
        const bool use_deterministic_nvt =
            step_config.integrator == hpcmd::core::IntegratorKind::kDeterministicNvt;
        if (workers <= 1) {
            const auto integrate_begin = SteadyClock::now();
            double thermostat_seconds = 0.0;
            half_kick_and_half_drift(model, state, step_config.dt_ps, 1);
            if (use_langevin) {
                const auto thermostat_begin = SteadyClock::now();
                apply_langevin_thermostat(model, state, step_config, rng);
                thermostat_seconds = seconds_between(thermostat_begin, SteadyClock::now());
            } else if (use_deterministic_nvt) {
                rescale_velocities_to_temperature(model, state, step_config.temperature_k);
            }
            second_half_drift(state, step_config.dt_ps, 1);
            const double pre_force_integrator_seconds =
                seconds_between(integrate_begin, SteadyClock::now());
            force_summary = compute_scaffold_forces(model, state, pair_enumerator, dispatch, 1);
            apply_cv_bias_forces(
                model,
                state,
                step_config.cv,
                step_config.bias,
                force_summary,
                step_config.abf,
                step_config.abf_state);
            const auto second_kick_begin = SteadyClock::now();
            second_half_kick(model, state, step_config.dt_ps, 1);
            force_summary.integrator_seconds =
                pre_force_integrator_seconds + seconds_between(second_kick_begin, SteadyClock::now());
            force_summary.thermostat_seconds = thermostat_seconds;
            return;
        }

        model_ptr = &model;
        state_ptr = &state;
        step = step_config;
        rng_ptr = &rng;
        pair_enumerator_ptr = &pair_enumerator;
        force_summary_ptr = &force_summary;
        collect_nonbonded_energy = mode == ForceEvaluationMode::kFull;
        collect_force_norm = mode != ForceEvaluationMode::kForcesOnly;
        clear_state_forces_in_prepare = false;
        barrier_phase_seconds = 0.0;
        integrator_phase_seconds = 0.0;
        thermostat_phase_seconds = 0.0;
        configure_force_memory_policy(step_config, model);
        ensure_thermostat_mass_cache(model, state);

        if (use_langevin) {
            thermostat_base_state = rng_ptr->state();
            thermostat_base_stream = rng_ptr->stream();
            for (LocalForceAccumulator& local : locals) {
                local.thermostat_seconds = 0.0;
            }
            integrator_phase_seconds += run_phase(TeamPhase::kLangevinPreForceIntegrate);
            finish_thermostat_rng();
            for (const LocalForceAccumulator& local : locals) {
                thermostat_phase_seconds = std::max(thermostat_phase_seconds, local.thermostat_seconds);
            }
        } else if (use_deterministic_nvt) {
            integrator_phase_seconds += run_phase(TeamPhase::kHalfKickAndDrift);
            rescale_velocities_to_temperature(model, state, step_config.temperature_k);
            integrator_phase_seconds += run_phase(TeamPhase::kSecondDrift);
        } else {
            integrator_phase_seconds += run_phase(TeamPhase::kHalfKickAndDrift);
            integrator_phase_seconds += run_phase(TeamPhase::kSecondDrift);
        }
        bond = {};
        force_bond_seconds = 0.0;
        force_prepare_phase_seconds = run_phase(TeamPhase::kPrepareForces);
        force_pair_phase_seconds = run_phase(TeamPhase::kPairForces);
        if (use_touched_buffers) {
            run_phase(TeamPhase::kPrepareReduction);
        }
        force_reduce_phase_seconds = run_phase(TeamPhase::kReduceForces);
        apply_cv_bias_forces(
            model,
            state,
            step_config.cv,
            step_config.bias,
            force_summary,
            step_config.abf,
            step_config.abf_state);
        integrator_phase_seconds += run_phase(TeamPhase::kSecondKick);
        force_summary.integrator_seconds = integrator_phase_seconds;
        force_summary.thermostat_seconds = thermostat_phase_seconds;
        force_summary.barrier_seconds = barrier_phase_seconds;

        model_ptr = nullptr;
        state_ptr = nullptr;
        rng_ptr = nullptr;
        pair_enumerator_ptr = nullptr;
        force_summary_ptr = nullptr;
        tile_pairs = nullptr;
    }

    void compute_forces(
        const hpcmd::core::Model& model,
        hpcmd::core::SoAState& state,
        PairTileEnumerator& pair_enumerator,
        ScaffoldForceSummary& force_summary,
        ForceEvaluationMode mode,
        const hpcmd::core::CvConfig& cv_config,
        const hpcmd::core::BiasConfig& bias_config) {
        if (workers <= 1) {
            force_summary = compute_scaffold_forces(model, state, pair_enumerator, dispatch, 1);
            apply_cv_bias_forces(model, state, cv_config, bias_config, force_summary);
            return;
        }

        model_ptr = &model;
        state_ptr = &state;
        pair_enumerator_ptr = &pair_enumerator;
        force_summary_ptr = &force_summary;
        collect_nonbonded_energy = mode == ForceEvaluationMode::kFull;
        collect_force_norm = mode != ForceEvaluationMode::kForcesOnly;
        clear_state_forces_in_prepare = true;
        barrier_phase_seconds = 0.0;
        integrator_phase_seconds = 0.0;
        thermostat_phase_seconds = 0.0;
        configure_force_memory_policy(LangevinStepConfig{}, model);

        bond = {};
        force_bond_seconds = 0.0;
        force_prepare_phase_seconds = run_phase(TeamPhase::kPrepareForces);
        force_pair_phase_seconds = run_phase(TeamPhase::kPairForces);
        if (use_touched_buffers) {
            run_phase(TeamPhase::kPrepareReduction);
        }
        force_reduce_phase_seconds = run_phase(TeamPhase::kReduceForces);
        apply_cv_bias_forces(model, state, cv_config, bias_config, force_summary);
        force_summary.barrier_seconds = barrier_phase_seconds;

        model_ptr = nullptr;
        state_ptr = nullptr;
        pair_enumerator_ptr = nullptr;
        force_summary_ptr = nullptr;
        tile_pairs = nullptr;
    }

    void worker_loop(std::size_t worker) noexcept {
        while (true) {
            start_barrier.arrive_and_wait();
            const TeamPhase current = phase.load(std::memory_order_acquire);
            if (current == TeamPhase::kStop) {
                return;
            }

            try {
                execute_phase(current, worker);
            } catch (...) {
                errors[worker] = std::current_exception();
            }
            finish_barrier.arrive_and_wait();
        }
    }

    double run_phase(TeamPhase next_phase) {
        const auto begin = SteadyClock::now();
        std::fill(errors.begin(), errors.end(), nullptr);
        phase.store(next_phase, std::memory_order_release);
        timed_barrier_wait(start_barrier);
        try {
            execute_phase(next_phase, 0);
        } catch (...) {
            errors[0] = std::current_exception();
        }
        timed_barrier_wait(finish_barrier);
        rethrow_first_error();
        return seconds_between(begin, SteadyClock::now());
    }

    void timed_barrier_wait(SpinBarrier& barrier) noexcept {
        const auto begin = SteadyClock::now();
        barrier.arrive_and_wait();
        barrier_phase_seconds += seconds_between(begin, SteadyClock::now());
    }

    void execute_phase(TeamPhase current, std::size_t worker) {
        switch (current) {
        case TeamPhase::kLangevinPreForceIntegrate: {
            const ChunkRange range = avx4_chunk_range(state_ptr->padded_count, workers, worker);
            half_kick_and_half_drift_range(
                *model_ptr,
                *state_ptr,
                step.dt_ps,
                range);
            zero_force_range(*state_ptr, range);
            execute_thermostat(worker);
            second_half_drift_range(
                *state_ptr,
                step.dt_ps,
                range);
            break;
        }
        case TeamPhase::kHalfKickAndDrift: {
            const ChunkRange range =
                avx4_chunk_range(state_ptr->padded_count, workers, worker);
            half_kick_and_half_drift_range(
                *model_ptr,
                *state_ptr,
                step.dt_ps,
                range);
            zero_force_range(*state_ptr, range);
            break;
        }
        case TeamPhase::kPrepareThermostat:
            if (worker == 0) {
                thermostat_base_state = rng_ptr->state();
                thermostat_base_stream = rng_ptr->stream();
            }
            break;
        case TeamPhase::kThermostat:
            execute_thermostat(worker);
            break;
        case TeamPhase::kFinishThermostat:
            if (worker == 0) {
                finish_thermostat_rng();
            }
            break;
        case TeamPhase::kSecondDrift:
            second_half_drift_range(
                *state_ptr,
                step.dt_ps,
                avx4_chunk_range(state_ptr->padded_count, workers, worker));
            break;
        case TeamPhase::kPrepareForces:
            prepare_forces(worker);
            break;
        case TeamPhase::kPairForces:
            execute_pair_forces(worker);
            break;
        case TeamPhase::kPrepareReduction:
            if (worker == 0) {
                prepare_reduction();
            }
            break;
        case TeamPhase::kReduceForces:
            reduce_forces(worker);
            if (worker == 0) {
                timed_barrier_wait(force_reduce_barrier);
            } else {
                force_reduce_barrier.arrive_and_wait();
            }
            if (worker == 0) {
                finalize_forces();
            }
            break;
        case TeamPhase::kFinalizeForces:
            if (worker == 0) {
                finalize_forces();
            }
            break;
        case TeamPhase::kSecondKick:
            second_half_kick_range(
                *model_ptr,
                *state_ptr,
                step.dt_ps,
                avx4_chunk_range(state_ptr->padded_count, workers, worker));
            break;
        case TeamPhase::kNonbondedEnergyOnly:
            for (std::size_t chunk = worker; chunk < energy_partials.size(); chunk += workers) {
                const std::size_t tiles = energy_tiles->size();
                const std::size_t chunks = energy_partials.size();
                energy_partials[chunk] = compute_cg_nonbonded_energy_only_range(
                    *model_ptr,
                    *energy_state_ptr,
                    *energy_tiles,
                    chunk * tiles / chunks,
                    (chunk + 1U) * tiles / chunks,
                    energy_tile_width,
                    energy_context);
            }
            break;
        case TeamPhase::kStop:
            break;
        }
    }

    CgNonbondedForceSummary compute_nonbonded_energy_only(
        const hpcmd::core::Model& model,
        const hpcmd::core::SoAState& state,
        const TilePairList& pairlist,
        std::size_t tile_width) {
        if (workers <= 1 || pairlist.size() < workers) {
            return compute_cg_nonbonded_energy_only(model, state, pairlist, tile_width);
        }
        energy_context = make_cg_nonbonded_context(model);
        energy_partials.assign(std::min(pairlist.size(), workers * kEnergyChunksPerWorker), {});
        model_ptr = &model;
        energy_state_ptr = &state;
        energy_tiles = &pairlist;
        energy_tile_width = tile_width;
        barrier_phase_seconds = 0.0;
        (void)run_phase(TeamPhase::kNonbondedEnergyOnly);
        model_ptr = nullptr;
        energy_state_ptr = nullptr;
        energy_tiles = nullptr;

        // Chunk sums are added in chunk order, independent of which worker finished first.
        CgNonbondedForceSummary total;
        for (const CgNonbondedForceSummary& partial : energy_partials) {
            total.hps_potential_kjmol += partial.hps_potential_kjmol;
            total.debye_potential_kjmol += partial.debye_potential_kjmol;
            total.potential_energy_kjmol += partial.potential_energy_kjmol;
            total.max_pair_force_norm = std::max(total.max_pair_force_norm, partial.max_pair_force_norm);
            total.hps_pairs += partial.hps_pairs;
            total.debye_pairs += partial.debye_pairs;
            total.debye_lanes += partial.debye_lanes;
            total.charged_debye_lanes += partial.charged_debye_lanes;
            total.debye_table_bins = std::max(total.debye_table_bins, partial.debye_table_bins);
            total.debye_table_mode_kind = std::max(total.debye_table_mode_kind, partial.debye_table_mode_kind);
        }
        return total;
    }

    void ensure_thermostat_mass_cache(
        const hpcmd::core::Model& model,
        const hpcmd::core::SoAState& state) {
        if (thermostat_inv_sqrt_mass.size() == state.padded_count) {
            return;
        }
        thermostat_inv_sqrt_mass.assign(state.padded_count, 0.0);
        for (std::size_t i = 0; i < state.padded_count; ++i) {
            const double mass = model.particles.mass[i];
            thermostat_inv_sqrt_mass[i] = mass > 0.0 ? 1.0 / std::sqrt(mass) : 0.0;
        }
    }

    void execute_thermostat(std::size_t worker) {
        WorkerRng& worker_rng = worker_rngs[worker];
        const std::uint64_t worker_tag = static_cast<std::uint64_t>(worker + 1U);
        const std::uint64_t padded_tag = static_cast<std::uint64_t>(state_ptr->padded_count);
        worker_rng.rng.seed(
            mix64(thermostat_base_state ^ (worker_tag * 0xD1B54A32D192ED03ULL) ^ padded_tag),
            mix64(thermostat_base_stream + worker_tag * 0x94D049BB133111EBULL + padded_tag));
        const auto thermostat_begin = SteadyClock::now();
        if (thermostat_inv_sqrt_mass.size() == state_ptr->padded_count) {
            apply_langevin_thermostat_range_precomputed_mass(
                *state_ptr,
                step,
                thermostat_inv_sqrt_mass,
                worker_rng.rng,
                avx4_chunk_range(state_ptr->padded_count, workers, worker));
        } else {
            apply_langevin_thermostat_range(
                *model_ptr,
                *state_ptr,
                step,
                worker_rng.rng,
                avx4_chunk_range(state_ptr->padded_count, workers, worker));
        }
        locals[worker].thermostat_seconds += seconds_between(thermostat_begin, SteadyClock::now());
    }

    void finish_thermostat_rng() {
        const std::uint64_t padded_tag = static_cast<std::uint64_t>(state_ptr->padded_count);
        const std::uint64_t worker_tag = static_cast<std::uint64_t>(workers);
        rng_ptr->restore_state(
            mix64(thermostat_base_state ^ mix64(padded_tag) ^ (worker_tag * 0xBF58476D1CE4E5B9ULL)),
            mix64(thermostat_base_stream ^ (padded_tag * 0x94D049BB133111EBULL) ^ worker_tag) | 1ULL);
    }

    void configure_force_memory_policy(
        const LangevinStepConfig& step_config,
        const hpcmd::core::Model& model) {
        resolved_force_accumulation =
            resolve_force_accumulation(step_config.fast_mode, step_config.force_accumulation);
        resolved_reduction_policy =
            resolve_reduction_policy(step_config.fast_mode, step_config.reduction_policy);
        current_touch_threshold = std::clamp(step_config.force_buffer_touch_threshold, 0.0, 1.0);
        current_touch_fraction = 0.0;
        current_touched_particles = 0;
        current_direct_tiles = 0;
        current_local_tiles = 0;
        current_colored_waves = 0;
        current_reduction_bytes = 0;
        current_zero_bytes = 0;
        current_remote_numa_estimate = 0.0;
        current_tile_wait_seconds = 0.0;
        current_kernel_context_seconds = 0.0;

        const bool fused_candidate =
            !model.alchemical.enabled &&
            can_use_fused_hps_debye(model) &&
            dispatch.compute_hps_debye_fused_forces_range != nullptr;
        const bool wants_touched =
            resolved_force_accumulation == hpcmd::core::ForceAccumulationMode::kTouched ||
            resolved_force_accumulation == hpcmd::core::ForceAccumulationMode::kColoredDirect ||
            resolved_reduction_policy == hpcmd::core::ForceReductionPolicy::kTouched ||
            resolved_reduction_policy == hpcmd::core::ForceReductionPolicy::kHierarchical;

        use_touched_buffers = fused_candidate && wants_touched;
        use_colored_direct =
            fused_candidate &&
            resolved_force_accumulation == hpcmd::core::ForceAccumulationMode::kColoredDirect;
        if (use_colored_direct) {
            use_touched_buffers = false;
        }
        use_parallel_bond_path =
            !use_colored_direct &&
            model.angles.empty() &&
            model.dihedrals.empty() &&
            !model.bonds.empty();
        use_touched_reduction = use_touched_buffers &&
            resolved_reduction_policy != hpcmd::core::ForceReductionPolicy::kFull;
        if (!use_touched_buffers) {
            if (!use_colored_direct) {
                resolved_force_accumulation = hpcmd::core::ForceAccumulationMode::kLocalFull;
            }
            resolved_reduction_policy = hpcmd::core::ForceReductionPolicy::kFull;
            force_full_clear_next = true;
        }
    }

    void prepare_forces(std::size_t worker) {
        const std::size_t padded = state_ptr->padded_count;
        LocalForceAccumulator& local = locals[worker];
        const auto zero_begin = SteadyClock::now();
        local.zero_bytes = 0;
        if (clear_state_forces_in_prepare && use_parallel_bond_path) {
            const ChunkRange state_range =
                avx4_chunk_range(padded, workers, worker);
            zero_force_range(*state_ptr, state_range);
            local.zero_bytes +=
                (state_range.end - state_range.begin) * 3U * sizeof(double);
        }
        if (use_colored_direct) {
            reset_touched_marks(local);
            local.buffers_cleared_by_reduce = false;
        } else {
            if (local.fx.size() != padded) {
                local.fx.assign(padded, 0.0);
                local.fy.assign(padded, 0.0);
                local.fz.assign(padded, 0.0);
                local.touched_mask.assign(padded, 0U);
                local.touched_particles.clear();
                local.buffers_cleared_by_reduce = true;
            } else if (local.touched_mask.size() != padded) {
                local.touched_mask.assign(padded, 0U);
                local.touched_particles.clear();
                local.buffers_cleared_by_reduce = false;
            }
            const bool full_clear =
                use_touched_buffers
                    ? (force_full_clear_next ||
                       local.touched_particles.empty() ||
                       !local.buffers_cleared_by_reduce)
                    : !local.buffers_cleared_by_reduce;
            if (full_clear) {
                std::fill(local.fx.begin(), local.fx.end(), 0.0);
                std::fill(local.fy.begin(), local.fy.end(), 0.0);
                std::fill(local.fz.begin(), local.fz.end(), 0.0);
                local.zero_bytes += 3U * padded * sizeof(double);
                reset_touched_marks(local);
            } else {
                reset_touched_marks(local);
            }
            local.buffers_cleared_by_reduce = false;
        }
        local.zero_seconds = seconds_between(zero_begin, SteadyClock::now());
        local.hps = {};
        local.debye = {};
        local.nonbonded = {};
        local.alchemical = {};
        local.bond = {};
        local.pair_tiles = 0;
        local.particle_pairs = 0;
        local.chunks = 0;
        local.hps_seconds = 0.0;
        local.debye_seconds = 0.0;
        local.bond_seconds = 0.0;
        partial_force_max[worker] = 0.0;

        // Every worker enters the pairlist call: a rebuild is split across the team.
        const auto pairlist_begin = SteadyClock::now();
        const TilePairList& team_tile_pairs = pair_enumerator_ptr->tile_pairs_team(
            *model_ptr, *state_ptr, worker, workers, pairlist_sync);
        if (worker == 0) {
            tile_pairs = &team_tile_pairs;
            force_pairlist_seconds = seconds_between(pairlist_begin, SteadyClock::now());
            pair_metrics = pair_enumerator_ptr->metrics();
            next_pair_tile.store(0U, std::memory_order_relaxed);
            active_pair_workers = tile_pairs->empty()
                ? 1U
                : std::min<std::size_t>(workers, tile_pairs->size());
            pair_chunk_size = guided_pair_chunk_size(
                tile_pairs->size(),
                active_pair_workers,
                pair_metrics.dense_tile_fraction);
            const auto kernel_context_begin = SteadyClock::now();
            use_fused_hps_debye =
                !model_ptr->alchemical.enabled &&
                can_use_fused_hps_debye(*model_ptr) &&
                dispatch.compute_hps_debye_fused_forces_range != nullptr;
            // Shared by all workers for this force evaluation; rebuilding it per tile
            // chunk used to dominate generic and alchemical force time.
            if (!use_fused_hps_debye) {
                pair_context = make_cg_nonbonded_context(*model_ptr);
            }
            if (model_ptr->alchemical.enabled) {
                alchemical_tagged = make_alchemical_tagged_selection(*model_ptr);
            }
            current_kernel_context_seconds =
                seconds_between(kernel_context_begin, SteadyClock::now());
            if (!use_touched_buffers) {
                global_touched_particles.clear();
                std::fill(global_touched_mask.begin(), global_touched_mask.end(), 0U);
            }
            if (use_colored_direct) {
                build_colored_direct_plan();
            } else {
                colored_tile_pairs.clear();
                colored_wave_ranges.clear();
            }
        }

        if (use_parallel_bond_path) {
            const std::size_t bond_lane_width =
                std::max<std::size_t>(1U, dispatch.tile_width);
            const std::size_t bond_blocks =
                (model_ptr->bonds.size() + bond_lane_width - 1U) /
                bond_lane_width;
            const ChunkRange block_range =
                particle_chunk_range(bond_blocks, workers, worker);
            const std::size_t bond_begin_index =
                block_range.begin * bond_lane_width;
            const std::size_t bond_end_index =
                std::min(
                    model_ptr->bonds.size(),
                    block_range.end * bond_lane_width);
            const auto bond_begin = SteadyClock::now();
            local.bond = dispatch.compute_bond_forces_range(
                *model_ptr,
                *state_ptr,
                ForceBufferView{
                    local.fx.data(),
                    local.fy.data(),
                    local.fz.data()},
                bond_begin_index,
                bond_end_index,
                collect_nonbonded_energy,
                collect_force_norm);
            if (use_touched_buffers) {
                for (std::size_t bond_index = bond_begin_index;
                     bond_index < bond_end_index;
                     ++bond_index) {
                    const auto& current_bond = model_ptr->bonds[bond_index];
                    mark_touched_particle(local, current_bond.i);
                    mark_touched_particle(local, current_bond.j);
                }
            }
            local.bond_seconds = seconds_between(bond_begin, SteadyClock::now());
        } else if (worker == 0) {
            const auto bond_begin = SteadyClock::now();
            bond = dispatch.compute_bond_forces(*model_ptr, *state_ptr);
            force_bond_seconds = seconds_between(bond_begin, SteadyClock::now());
        }
    }

    void build_colored_direct_plan() {
        colored_tile_pairs.clear();
        colored_wave_ranges.clear();
        if (tile_pairs == nullptr || tile_pairs->empty()) {
            current_direct_tiles = 0;
            current_colored_waves = 0;
            return;
        }

        std::size_t max_tile = 0;
        for (const TilePair& tile : *tile_pairs) {
            max_tile = std::max<std::size_t>(
                max_tile,
                std::max<std::size_t>(tile.tile_i, tile.tile_j));
        }
        const std::size_t tile_count = max_tile + 1U;
        std::vector<std::vector<std::uint8_t>> color_used_tiles;
        std::vector<TilePairList> color_tiles;
        color_used_tiles.reserve(32);
        color_tiles.reserve(32);

        for (const TilePair& tile : *tile_pairs) {
            std::size_t color = 0;
            for (; color < color_used_tiles.size(); ++color) {
                auto& used = color_used_tiles[color];
                if (used[tile.tile_i] == 0U && used[tile.tile_j] == 0U) {
                    break;
                }
            }
            if (color == color_used_tiles.size()) {
                color_used_tiles.emplace_back(tile_count, 0U);
                color_tiles.emplace_back();
            }
            color_used_tiles[color][tile.tile_i] = 1U;
            color_used_tiles[color][tile.tile_j] = 1U;
            color_tiles[color].push_back(tile);
        }

        colored_tile_pairs.reserve(tile_pairs->size());
        for (const TilePairList& wave_tiles : color_tiles) {
            if (wave_tiles.empty()) {
                continue;
            }
            const std::size_t begin = colored_tile_pairs.size();
            colored_tile_pairs.insert(colored_tile_pairs.end(), wave_tiles.begin(), wave_tiles.end());
            colored_wave_ranges.push_back(ChunkRange{begin, colored_tile_pairs.size()});
        }
        current_direct_tiles = colored_tile_pairs.size();
        current_local_tiles = 0;
        current_colored_waves = colored_wave_ranges.size();
    }

    void execute_pair_forces(std::size_t worker) {
        if (use_colored_direct) {
            execute_colored_direct_pair_forces(worker);
            return;
        }
        LocalForceAccumulator& local = locals[worker];
        if (tile_pairs == nullptr) {
            return;
        }

        if (worker >= active_pair_workers) {
            return;
        }

        const ForceBufferView local_forces{
            local.fx.data(),
            local.fy.data(),
            local.fz.data()};
        while (true) {
            const std::size_t begin = next_pair_tile.fetch_add(pair_chunk_size, std::memory_order_relaxed);
            if (begin >= tile_pairs->size()) {
                break;
            }
            const std::size_t end = std::min(begin + pair_chunk_size, tile_pairs->size());
            if (model_ptr->alchemical.enabled) {
                const auto alchemical_begin = SteadyClock::now();
                const AlchemicalForceSummary chunk = compute_alchemical_forces_range(
                    *model_ptr,
                    *state_ptr,
                    local_forces,
                    *tile_pairs,
                    begin,
                    end,
                    pair_enumerator_ptr->tile_width(),
                    pair_context,
                    alchemical_tagged);
                const double elapsed = seconds_between(alchemical_begin, SteadyClock::now());
                local.hps_seconds += elapsed;
                local.debye_seconds += elapsed;
                local.alchemical.hps_potential_kjmol += chunk.hps_potential_kjmol;
                local.alchemical.debye_potential_kjmol += chunk.debye_potential_kjmol;
                local.alchemical.restraint_potential_kjmol += chunk.restraint_potential_kjmol;
                local.alchemical.potential_energy_kjmol += chunk.potential_energy_kjmol;
                local.alchemical.dhdl_elec_kjmol += chunk.dhdl_elec_kjmol;
                local.alchemical.dhdl_nb_kjmol += chunk.dhdl_nb_kjmol;
                local.alchemical.max_pair_force_norm =
                    std::max(local.alchemical.max_pair_force_norm, chunk.max_pair_force_norm);
                local.alchemical.hps_pairs += chunk.hps_pairs;
                local.alchemical.debye_pairs += chunk.debye_pairs;
                local.alchemical.tagged_particles =
                    std::max(local.alchemical.tagged_particles, chunk.tagged_particles);
                local.pair_tiles += end - begin;
                local.particle_pairs += tile_range_particle_pair_count(*tile_pairs, begin, end);
                ++local.chunks;
                continue;
            }
            if (use_fused_hps_debye) {
                const auto fused_begin = SteadyClock::now();
                if (use_touched_buffers) {
                    mark_touched_tile_range(
                        local,
                        *tile_pairs,
                        begin,
                        end,
                        pair_enumerator_ptr->tile_width(),
                        model_ptr->particle_count());
                }
                const CgNonbondedForceSummary chunk =
                    dispatch.compute_hps_debye_fused_forces_range(
                        *model_ptr,
                        *state_ptr,
                        local_forces,
                        *tile_pairs,
                        begin,
                        end,
                        collect_nonbonded_energy);
                const double fused_elapsed = seconds_between(fused_begin, SteadyClock::now());
                const std::size_t fused_pairs = chunk.hps_pairs + chunk.debye_pairs;
                if (fused_pairs > 0U) {
                    local.hps_seconds +=
                        fused_elapsed * static_cast<double>(chunk.hps_pairs) /
                        static_cast<double>(fused_pairs);
                    local.debye_seconds +=
                        fused_elapsed * static_cast<double>(chunk.debye_pairs) /
                        static_cast<double>(fused_pairs);
                } else {
                    local.hps_seconds += fused_elapsed;
                }
                local.nonbonded.hps_potential_kjmol += chunk.hps_potential_kjmol;
                local.nonbonded.debye_potential_kjmol += chunk.debye_potential_kjmol;
                local.nonbonded.potential_energy_kjmol += chunk.potential_energy_kjmol;
                local.nonbonded.max_pair_force_norm =
                    std::max(local.nonbonded.max_pair_force_norm, chunk.max_pair_force_norm);
                local.nonbonded.hps_pairs += chunk.hps_pairs;
                local.nonbonded.debye_pairs += chunk.debye_pairs;
                local.nonbonded.debye_lanes += chunk.debye_lanes;
                local.nonbonded.charged_debye_lanes += chunk.charged_debye_lanes;
                local.nonbonded.debye_table_bins =
                    std::max(local.nonbonded.debye_table_bins, chunk.debye_table_bins);
                if (chunk.debye_lanes > 0U || chunk.debye_table_bins > 0U) {
                    local.nonbonded.debye_table_mode_kind = chunk.debye_table_mode_kind;
                }
                local.pair_tiles += end - begin;
                local.particle_pairs += tile_range_particle_pair_count(*tile_pairs, begin, end);
                ++local.chunks;
                continue;
            }
            const auto generic_begin = SteadyClock::now();
            const CgNonbondedForceSummary generic_chunk = compute_cg_nonbonded_forces_range(
                *model_ptr,
                *state_ptr,
                local_forces,
                *tile_pairs,
                begin,
                end,
                pair_enumerator_ptr->tile_width(),
                pair_context);
            local.hps_seconds += seconds_between(generic_begin, SteadyClock::now());
            local.nonbonded.hps_potential_kjmol += generic_chunk.hps_potential_kjmol;
            local.nonbonded.debye_potential_kjmol += generic_chunk.debye_potential_kjmol;
            local.nonbonded.potential_energy_kjmol += generic_chunk.potential_energy_kjmol;
            local.nonbonded.max_pair_force_norm =
                std::max(local.nonbonded.max_pair_force_norm, generic_chunk.max_pair_force_norm);
            local.nonbonded.hps_pairs += generic_chunk.hps_pairs;
            local.nonbonded.debye_pairs += generic_chunk.debye_pairs;
            local.pair_tiles += end - begin;
            local.particle_pairs += tile_range_particle_pair_count(*tile_pairs, begin, end);
            ++local.chunks;
        }
    }

    void accumulate_fused_chunk_summary(
        LocalForceAccumulator& local,
        const CgNonbondedForceSummary& chunk,
        double elapsed,
        std::size_t begin,
        std::size_t end,
        const TilePairList& source_tiles) {
        local.hps_seconds += elapsed;
        local.nonbonded.hps_potential_kjmol += chunk.hps_potential_kjmol;
        local.nonbonded.debye_potential_kjmol += chunk.debye_potential_kjmol;
        local.nonbonded.potential_energy_kjmol += chunk.potential_energy_kjmol;
        local.nonbonded.max_pair_force_norm =
            std::max(local.nonbonded.max_pair_force_norm, chunk.max_pair_force_norm);
        local.nonbonded.hps_pairs += chunk.hps_pairs;
        local.nonbonded.debye_pairs += chunk.debye_pairs;
        local.pair_tiles += end - begin;
        local.particle_pairs += tile_range_particle_pair_count(source_tiles, begin, end);
        ++local.chunks;
    }

    void execute_colored_direct_pair_forces(std::size_t worker) {
        LocalForceAccumulator& local = locals[worker];
        if (colored_wave_ranges.empty()) {
            return;
        }
        const ForceBufferView direct_forces{
            state_ptr->fx.data(),
            state_ptr->fy.data(),
            state_ptr->fz.data()};
        for (const ChunkRange& wave : colored_wave_ranges) {
            const std::size_t wave_tiles = wave.end - wave.begin;
            const ChunkRange chunk = particle_chunk_range(wave_tiles, workers, worker);
            if (chunk.begin < chunk.end) {
                const std::size_t begin = wave.begin + chunk.begin;
                const std::size_t end = wave.begin + chunk.end;
                const auto fused_begin = SteadyClock::now();
                const CgNonbondedForceSummary summary =
                    dispatch.compute_hps_debye_fused_forces_range(
                        *model_ptr,
                        *state_ptr,
                        direct_forces,
                        colored_tile_pairs,
                        begin,
                        end,
                        collect_nonbonded_energy);
                accumulate_fused_chunk_summary(
                    local,
                    summary,
                    seconds_between(fused_begin, SteadyClock::now()),
                    begin,
                    end,
                    colored_tile_pairs);
            }
            if (worker == 0) {
                timed_barrier_wait(force_reduce_barrier);
            } else {
                force_reduce_barrier.arrive_and_wait();
            }
        }
    }

    void prepare_reduction() {
        if (!use_touched_buffers) {
            return;
        }
        if (global_touched_mask.size() != state_ptr->padded_count) {
            global_touched_mask.assign(state_ptr->padded_count, 0U);
        } else {
            for (const std::size_t particle : global_touched_particles) {
                if (particle < global_touched_mask.size()) {
                    global_touched_mask[particle] = 0U;
                }
            }
        }
        global_touched_particles.clear();
        for (const LocalForceAccumulator& local : locals) {
            for (const std::size_t particle : local.touched_particles) {
                if (particle >= model_ptr->particle_count()) {
                    continue;
                }
                if (global_touched_mask[particle] != 0U) {
                    continue;
                }
                global_touched_mask[particle] = 1U;
                global_touched_particles.push_back(particle);
            }
        }
        std::sort(global_touched_particles.begin(), global_touched_particles.end());
        current_touched_particles = global_touched_particles.size();
        current_touch_fraction =
            model_ptr->particle_count() == 0
                ? 0.0
                : static_cast<double>(current_touched_particles) /
                    static_cast<double>(model_ptr->particle_count());
        current_local_tiles = pair_metrics.tile_pairs;
        current_direct_tiles = 0;
        current_colored_waves = 0;
        const std::size_t touched_bytes = current_touched_particles * 3U * sizeof(double);
        current_reduction_bytes =
            touched_bytes * locals.size() + touched_bytes;
        force_full_clear_next = current_touch_fraction > current_touch_threshold;
        if (force_full_clear_next) {
            use_touched_reduction = false;
            resolved_reduction_policy = hpcmd::core::ForceReductionPolicy::kFull;
            current_reduction_bytes =
                state_ptr->padded_count * 3U * sizeof(double) * locals.size() * 2U +
                state_ptr->padded_count * 3U * sizeof(double);
        }
    }

    void reduce_forces(std::size_t worker) {
        if (use_colored_direct) {
            reduce_direct_forces(worker);
            return;
        }
        if (use_touched_reduction) {
            reduce_touched_forces(worker);
            return;
        }
        reduce_full_forces(worker);
    }

    template <std::size_t LocalCount>
    void reduce_full_forces_vectorized(std::size_t worker) {
        const ChunkRange range =
            avx4_chunk_range(state_ptr->padded_count, workers, worker);
        const __m256d zero = _mm256_setzero_pd();
        double local_max_force = 0.0;
        alignas(32) std::array<double, 4> force_norm_lanes{};
        for (std::size_t particle = range.begin; particle < range.end; particle += 4U) {
            __m256d fx = _mm256_setzero_pd();
            __m256d fy = _mm256_setzero_pd();
            __m256d fz = _mm256_setzero_pd();
            for (std::size_t local_index = 0; local_index < LocalCount; ++local_index) {
                LocalForceAccumulator& local = locals[local_index];
                fx = _mm256_add_pd(
                    fx,
                    _mm256_loadu_pd(local.fx.data() + particle));
                fy = _mm256_add_pd(
                    fy,
                    _mm256_loadu_pd(local.fy.data() + particle));
                fz = _mm256_add_pd(
                    fz,
                    _mm256_loadu_pd(local.fz.data() + particle));
                _mm256_storeu_pd(local.fx.data() + particle, zero);
                _mm256_storeu_pd(local.fy.data() + particle, zero);
                _mm256_storeu_pd(local.fz.data() + particle, zero);
            }
            fx = _mm256_add_pd(
                fx,
                _mm256_load_pd(state_ptr->fx.data() + particle));
            fy = _mm256_add_pd(
                fy,
                _mm256_load_pd(state_ptr->fy.data() + particle));
            fz = _mm256_add_pd(
                fz,
                _mm256_load_pd(state_ptr->fz.data() + particle));
            _mm256_store_pd(state_ptr->fx.data() + particle, fx);
            _mm256_store_pd(state_ptr->fy.data() + particle, fy);
            _mm256_store_pd(state_ptr->fz.data() + particle, fz);
            if (collect_force_norm && particle < model_ptr->particle_count()) {
                const __m256d force_norm = _mm256_sqrt_pd(
                    _mm256_fmadd_pd(
                        fx,
                        fx,
                        _mm256_fmadd_pd(fy, fy, _mm256_mul_pd(fz, fz))));
                _mm256_store_pd(force_norm_lanes.data(), force_norm);
                for (std::size_t lane = 0; lane < 4U; ++lane) {
                    if (particle + lane < model_ptr->particle_count()) {
                        local_max_force =
                            std::max(local_max_force, force_norm_lanes[lane]);
                    }
                }
            }
        }
        partial_force_max[worker] = local_max_force;
    }

    void reduce_full_forces(std::size_t worker) {
        if (locals.size() == 8U) {
            reduce_full_forces_vectorized<8U>(worker);
            return;
        }
        if (locals.size() == 4U) {
            reduce_full_forces_vectorized<4U>(worker);
            return;
        }
        const ChunkRange range =
            particle_chunk_range(state_ptr->padded_count, workers, worker);
        double local_max_force = 0.0;
        for (std::size_t particle = range.begin; particle < range.end; ++particle) {
            double fx = 0.0;
            double fy = 0.0;
            double fz = 0.0;
            for (LocalForceAccumulator& local : locals) {
                fx += local.fx[particle];
                fy += local.fy[particle];
                fz += local.fz[particle];
                local.fx[particle] = 0.0;
                local.fy[particle] = 0.0;
                local.fz[particle] = 0.0;
            }
            state_ptr->fx[particle] += fx;
            state_ptr->fy[particle] += fy;
            state_ptr->fz[particle] += fz;
            if (collect_force_norm && particle < model_ptr->particle_count()) {
                const double norm = std::sqrt(
                    state_ptr->fx[particle] * state_ptr->fx[particle] +
                    state_ptr->fy[particle] * state_ptr->fy[particle] +
                    state_ptr->fz[particle] * state_ptr->fz[particle]);
                local_max_force = std::max(local_max_force, norm);
            }
        }
        partial_force_max[worker] = local_max_force;
    }

    void reduce_direct_forces(std::size_t worker) {
        const ChunkRange range = particle_chunk_range(state_ptr->padded_count, workers, worker);
        double local_max_force = 0.0;
        if (!collect_force_norm) {
            partial_force_max[worker] = 0.0;
            return;
        }
        for (std::size_t particle = range.begin; particle < range.end; ++particle) {
            if (particle >= model_ptr->particle_count()) {
                continue;
            }
            const double norm = std::sqrt(
                state_ptr->fx[particle] * state_ptr->fx[particle] +
                state_ptr->fy[particle] * state_ptr->fy[particle] +
                state_ptr->fz[particle] * state_ptr->fz[particle]);
            local_max_force = std::max(local_max_force, norm);
        }
        partial_force_max[worker] = local_max_force;
    }

    void reduce_touched_forces(std::size_t worker) {
        const ChunkRange range = particle_chunk_range(global_touched_particles.size(), workers, worker);
        double local_max_force = 0.0;
        for (std::size_t index = range.begin; index < range.end; ++index) {
            const std::size_t particle = global_touched_particles[index];
            double fx = 0.0;
            double fy = 0.0;
            double fz = 0.0;
            for (LocalForceAccumulator& local : locals) {
                fx += local.fx[particle];
                fy += local.fy[particle];
                fz += local.fz[particle];
                local.fx[particle] = 0.0;
                local.fy[particle] = 0.0;
                local.fz[particle] = 0.0;
            }
            state_ptr->fx[particle] += fx;
            state_ptr->fy[particle] += fy;
            state_ptr->fz[particle] += fz;
            if (collect_force_norm) {
                const double norm = std::sqrt(
                    state_ptr->fx[particle] * state_ptr->fx[particle] +
                    state_ptr->fy[particle] * state_ptr->fy[particle] +
                    state_ptr->fz[particle] * state_ptr->fz[particle]);
                local_max_force = std::max(local_max_force, norm);
            }
        }
        partial_force_max[worker] = local_max_force;
    }

    void finalize_forces() {
        HpsForceSummary hps;
        DebyeForceSummary debye;
        CgNonbondedForceSummary nonbonded;
        AlchemicalForceSummary alchemical;
        if (use_parallel_bond_path) {
            bond = {};
            force_bond_seconds = 0.0;
            for (const LocalForceAccumulator& local : locals) {
                bond.potential_energy_kjmol += local.bond.potential_energy_kjmol;
                bond.bond_potential_kjmol += local.bond.bond_potential_kjmol;
                bond.angle_potential_kjmol += local.bond.angle_potential_kjmol;
                bond.dihedral_potential_kjmol += local.bond.dihedral_potential_kjmol;
                bond.max_force_norm =
                    std::max(bond.max_force_norm, local.bond.max_force_norm);
                force_bond_seconds =
                    std::max(force_bond_seconds, local.bond_seconds);
            }
        }
        double hps_seconds = 0.0;
        double debye_seconds = 0.0;
        double zero_seconds = 0.0;
        current_zero_bytes = 0;
        for (const LocalForceAccumulator& local : locals) {
            nonbonded.hps_potential_kjmol += local.nonbonded.hps_potential_kjmol;
            nonbonded.debye_potential_kjmol += local.nonbonded.debye_potential_kjmol;
            nonbonded.potential_energy_kjmol += local.nonbonded.potential_energy_kjmol;
            nonbonded.max_pair_force_norm =
                std::max(nonbonded.max_pair_force_norm, local.nonbonded.max_pair_force_norm);
            nonbonded.hps_pairs += local.nonbonded.hps_pairs;
            nonbonded.debye_pairs += local.nonbonded.debye_pairs;
            nonbonded.debye_lanes += local.nonbonded.debye_lanes;
            nonbonded.charged_debye_lanes += local.nonbonded.charged_debye_lanes;
            nonbonded.debye_table_bins =
                std::max(nonbonded.debye_table_bins, local.nonbonded.debye_table_bins);
            if (local.nonbonded.debye_lanes > 0U ||
                local.nonbonded.debye_table_bins > 0U) {
                nonbonded.debye_table_mode_kind = local.nonbonded.debye_table_mode_kind;
            }
            hps.potential_energy_kjmol += local.hps.potential_energy_kjmol;
            hps.max_pair_force_norm = std::max(hps.max_pair_force_norm, local.hps.max_pair_force_norm);
            hps.evaluated_pairs += local.hps.evaluated_pairs;
            debye.potential_energy_kjmol += local.debye.potential_energy_kjmol;
            debye.max_pair_force_norm = std::max(debye.max_pair_force_norm, local.debye.max_pair_force_norm);
            debye.evaluated_pairs += local.debye.evaluated_pairs;
            alchemical.hps_potential_kjmol += local.alchemical.hps_potential_kjmol;
            alchemical.debye_potential_kjmol += local.alchemical.debye_potential_kjmol;
            alchemical.restraint_potential_kjmol += local.alchemical.restraint_potential_kjmol;
            alchemical.potential_energy_kjmol += local.alchemical.potential_energy_kjmol;
            alchemical.dhdl_elec_kjmol += local.alchemical.dhdl_elec_kjmol;
            alchemical.dhdl_nb_kjmol += local.alchemical.dhdl_nb_kjmol;
            alchemical.max_pair_force_norm =
                std::max(alchemical.max_pair_force_norm, local.alchemical.max_pair_force_norm);
            alchemical.hps_pairs += local.alchemical.hps_pairs;
            alchemical.debye_pairs += local.alchemical.debye_pairs;
            alchemical.tagged_particles =
                std::max(alchemical.tagged_particles, local.alchemical.tagged_particles);
            hps_seconds += local.hps_seconds;
            debye_seconds += local.debye_seconds;
            zero_seconds = std::max(zero_seconds, local.zero_seconds);
            current_zero_bytes += local.zero_bytes;
        }
        if (!use_colored_direct) {
            for (LocalForceAccumulator& local : locals) {
                local.buffers_cleared_by_reduce = true;
            }
        }
        if (current_reduction_bytes == 0) {
            current_reduction_bytes = use_colored_direct
                ? state_ptr->padded_count * 3U * sizeof(double)
                : state_ptr->padded_count * 3U * sizeof(double) * locals.size() * 2U +
                    state_ptr->padded_count * 3U * sizeof(double);
        }
        if (model_ptr->alchemical.enabled) {
            hps.potential_energy_kjmol = alchemical.hps_potential_kjmol;
            hps.max_pair_force_norm = alchemical.max_pair_force_norm;
            hps.evaluated_pairs = alchemical.hps_pairs;
            debye.potential_energy_kjmol = alchemical.debye_potential_kjmol;
            debye.max_pair_force_norm = alchemical.max_pair_force_norm;
            debye.evaluated_pairs = alchemical.debye_pairs;
        }
        if (!model_ptr->alchemical.enabled) {
            hps.potential_energy_kjmol = nonbonded.hps_potential_kjmol;
            hps.max_pair_force_norm = nonbonded.max_pair_force_norm;
            hps.evaluated_pairs = nonbonded.hps_pairs;
            debye.potential_energy_kjmol = nonbonded.debye_potential_kjmol;
            debye.max_pair_force_norm = nonbonded.max_pair_force_norm;
            debye.evaluated_pairs = nonbonded.debye_pairs;
        }

        ScaffoldForceSummary summary;
        summary.bond_potential_kjmol = bond.potential_energy_kjmol;
        summary.angle_potential_kjmol = bond.angle_potential_kjmol;
        summary.dihedral_potential_kjmol = bond.dihedral_potential_kjmol;
        summary.hps_potential_kjmol = hps.potential_energy_kjmol;
        summary.debye_potential_kjmol = debye.potential_energy_kjmol;
        summary.potential_energy_kjmol =
            bond.potential_energy_kjmol +
            hps.potential_energy_kjmol +
            debye.potential_energy_kjmol;
        if (model_ptr->alchemical.enabled) {
            summary.alchemical_restraint_kjmol = alchemical.restraint_potential_kjmol;
            summary.alchemical_dhdl_elec_kjmol = alchemical.dhdl_elec_kjmol;
            summary.alchemical_dhdl_nb_kjmol = alchemical.dhdl_nb_kjmol;
            summary.alchemical_lambda_elec = model_ptr->alchemical.lambda_elec;
            summary.alchemical_lambda_nb = model_ptr->alchemical.lambda_nb;
            summary.alchemical_lambda_index = model_ptr->alchemical.lambda_index;
            summary.alchemical_tagged_particles = alchemical.tagged_particles;
            summary.alchemical_enabled = true;
            summary.potential_energy_kjmol += alchemical.restraint_potential_kjmol;
        }
        summary.max_force_norm = 0.0;
        if (collect_force_norm) {
            for (double value : partial_force_max) {
                summary.max_force_norm = std::max(summary.max_force_norm, value);
            }
            summary.max_force_norm = std::max(summary.max_force_norm, alchemical.max_pair_force_norm);
        }
        summary.hps_pairs = hps.evaluated_pairs;
        summary.debye_pairs = debye.evaluated_pairs;
        summary.neighbor_tile_pairs = pair_metrics.tile_pairs;
        summary.neighbor_particle_pairs = pair_metrics.particle_pairs;
        summary.pair_dynamic_chunks = 0;
        for (const LocalForceAccumulator& local : locals) {
            summary.pair_dynamic_chunks += local.chunks;
        }
        summary.pair_task_imbalance_ratio = pair_tile_imbalance_ratio(locals, active_pair_workers);
        summary.dense_pair_fraction = pair_metrics.dense_tile_fraction;
        summary.pairlist_seconds = force_pairlist_seconds;
        summary.bond_force_seconds = force_bond_seconds;
        summary.nonbonded_force_seconds = force_pair_phase_seconds;
        summary.hps_force_seconds = hps_seconds;
        summary.debye_force_seconds = debye_seconds;
        summary.force_reduce_seconds = force_reduce_phase_seconds;
        summary.force_total_seconds =
            force_prepare_phase_seconds + force_pair_phase_seconds + force_reduce_phase_seconds;
        summary.force_core_seconds = std::max(0.0, summary.force_total_seconds - force_pairlist_seconds);
        summary.force_prepare_seconds = force_prepare_phase_seconds;
        summary.force_zero_seconds = zero_seconds;
        summary.pairlist_prepare_seconds = force_pairlist_seconds;
        summary.bond_prepare_seconds = force_bond_seconds;
        summary.local_force_clear_seconds = zero_seconds;
        summary.kernel_context_seconds = current_kernel_context_seconds;
        summary.prepare_wait_seconds = std::max(
            0.0,
            force_prepare_phase_seconds -
                force_pairlist_seconds -
                force_bond_seconds -
                zero_seconds -
                current_kernel_context_seconds);
        summary.barrier_seconds = barrier_phase_seconds;
        summary.touch_fraction = current_touch_fraction;
        summary.touched_particles = current_touched_particles;
        summary.force_accumulation = resolved_force_accumulation;
        summary.reduction_policy =
            use_touched_reduction ? resolved_reduction_policy : hpcmd::core::ForceReductionPolicy::kFull;
        summary.direct_tiles = current_direct_tiles;
        summary.local_tiles = current_local_tiles;
        summary.colored_waves = current_colored_waves;
        summary.reduction_bytes = current_reduction_bytes;
        summary.zero_bytes = current_zero_bytes;
        summary.remote_numa_estimate = current_remote_numa_estimate;
        summary.tile_wait_seconds = current_tile_wait_seconds;
        summary.pairs_per_second =
            force_pair_phase_seconds > 0.0
                ? static_cast<double>(pair_metrics.particle_pairs) /
                      force_pair_phase_seconds
                : 0.0;
        summary.local_force_buffer_bytes = use_colored_direct
            ? 0U
            : locals.size() * 3U * state_ptr->padded_count * sizeof(double);
        summary.pairlist_window_seconds = force_pairlist_seconds;
        summary.pairlist_max_seconds = force_pairlist_seconds;
        summary.pairlist_rebuilds = pair_metrics.rebuilt ? 1U : 0U;
        summary.pairlist_check_seconds = pair_metrics.check_seconds;
        summary.pairlist_rebuild_seconds = pair_metrics.rebuild_seconds;
        summary.pairlist_cell_seconds = pair_metrics.cell_seconds;
        summary.pairlist_scan_seconds = pair_metrics.scan_seconds;
        summary.pairlist_finalize_seconds = pair_metrics.finalize_seconds;
        summary.pairlist_sort_seconds = pair_metrics.sort_seconds;
        summary.pairlist_max_displacement_nm = pair_metrics.max_displacement_since_rebuild_nm;
        summary.pairlist_skin_nm = pair_metrics.skin_nm;
        summary.pairlist_build_kind = pair_metrics.build_kind;
        summary.debye_table_bins = nonbonded.debye_table_bins;
        summary.debye_lanes = nonbonded.debye_lanes;
        summary.charged_debye_lanes = nonbonded.charged_debye_lanes;
        summary.debye_table_mode_kind = nonbonded.debye_table_mode_kind;
        summary.nonbonded_kernel =
            model_ptr->alchemical.enabled
                ? NonbondedKernelKind::kAlchemical
                : (use_fused_hps_debye
                       ? NonbondedKernelKind::kFusedHpsDebye
                       : NonbondedKernelKind::kGenericCg);
        summary.neighbor_list_rebuilt = pair_metrics.rebuilt;
        *force_summary_ptr = summary;
    }

    void rethrow_first_error() {
        for (const auto& error : errors) {
            if (error != nullptr) {
                std::rethrow_exception(error);
            }
        }
    }

    const KernelDispatch& dispatch;
    std::size_t workers = 1;
    SpinBarrier start_barrier;
    SpinBarrier finish_barrier;
    SpinBarrier force_reduce_barrier;
    SpinBarrier pairlist_barrier;
    SpinBarrierPairlistSync pairlist_sync;
    std::vector<std::jthread> threads;
    std::vector<std::exception_ptr> errors;
    std::vector<LocalForceAccumulator> locals;
    std::vector<WorkerRng> worker_rngs;
    std::vector<double> partial_force_max;
    std::vector<double> thermostat_inv_sqrt_mass;
    std::atomic<TeamPhase> phase{TeamPhase::kHalfKickAndDrift};
    bool stopped = false;

    const hpcmd::core::Model* model_ptr = nullptr;
    hpcmd::core::SoAState* state_ptr = nullptr;
    LangevinStepConfig step{};
    hpcmd::rng::Pcg32* rng_ptr = nullptr;
    PairTileEnumerator* pair_enumerator_ptr = nullptr;
    ScaffoldForceSummary* force_summary_ptr = nullptr;
    const TilePairList* tile_pairs = nullptr;
    std::atomic<std::size_t> next_pair_tile{0};
    std::size_t active_pair_workers = 1;
    std::size_t pair_chunk_size = 1;
    bool use_fused_hps_debye = false;
    CgNonbondedContext pair_context{};
    AlchemicalTaggedSelection alchemical_tagged{};
    // Energy-only team evaluation (compute_nonbonded_energy_only).
    const hpcmd::core::SoAState* energy_state_ptr = nullptr;
    const TilePairList* energy_tiles = nullptr;
    std::size_t energy_tile_width = 0;
    CgNonbondedContext energy_context{};
    std::vector<CgNonbondedForceSummary> energy_partials;
    bool collect_nonbonded_energy = true;
    bool collect_force_norm = true;
    bool use_colored_direct = false;
    bool use_touched_buffers = false;
    bool use_touched_reduction = false;
    bool use_parallel_bond_path = false;
    bool clear_state_forces_in_prepare = true;
    bool force_full_clear_next = true;
    hpcmd::core::ForceAccumulationMode resolved_force_accumulation =
        hpcmd::core::ForceAccumulationMode::kLocalFull;
    hpcmd::core::ForceReductionPolicy resolved_reduction_policy =
        hpcmd::core::ForceReductionPolicy::kFull;
    std::vector<std::uint8_t> global_touched_mask;
    std::vector<std::size_t> global_touched_particles;
    TilePairList colored_tile_pairs;
    std::vector<ChunkRange> colored_wave_ranges;
    double current_touch_threshold = 0.65;
    double current_touch_fraction = 0.0;
    std::size_t current_touched_particles = 0;
    std::size_t current_direct_tiles = 0;
    std::size_t current_local_tiles = 0;
    std::size_t current_colored_waves = 0;
    std::size_t current_reduction_bytes = 0;
    std::size_t current_zero_bytes = 0;
    double current_remote_numa_estimate = 0.0;
    double current_tile_wait_seconds = 0.0;
    double current_kernel_context_seconds = 0.0;
    PairListMetrics pair_metrics{};
    BondForceSummary bond{};
    double force_prepare_phase_seconds = 0.0;
    double force_pair_phase_seconds = 0.0;
    double force_reduce_phase_seconds = 0.0;
    double integrator_phase_seconds = 0.0;
    double thermostat_phase_seconds = 0.0;
    double barrier_phase_seconds = 0.0;
    double force_pairlist_seconds = 0.0;
    double force_bond_seconds = 0.0;
    std::uint64_t thermostat_base_state = 0;
    std::uint64_t thermostat_base_stream = 0;
};

LangevinTeam::LangevinTeam(
    std::size_t requested_workers,
    const KernelDispatch& dispatch)
    : impl_(std::make_unique<Impl>(requested_workers, dispatch)) {}

LangevinTeam::~LangevinTeam() = default;

LangevinTeam::LangevinTeam(LangevinTeam&&) noexcept = default;

LangevinTeam& LangevinTeam::operator=(LangevinTeam&&) noexcept = default;

std::size_t LangevinTeam::worker_count() const noexcept {
    return impl_ == nullptr ? 0 : impl_->workers;
}

void LangevinTeam::advance_step(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    const LangevinStepConfig& step_config,
    hpcmd::rng::Pcg32& rng,
    PairTileEnumerator& pair_enumerator,
    ScaffoldForceSummary& force_summary,
    ForceEvaluationMode mode) {
    if (impl_ == nullptr) {
        throw std::runtime_error("LangevinTeam has no implementation.");
    }
    impl_->advance_step(model, state, step_config, rng, pair_enumerator, force_summary, mode);
}

void LangevinTeam::compute_forces(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    PairTileEnumerator& pair_enumerator,
    ScaffoldForceSummary& force_summary,
    ForceEvaluationMode mode,
    const hpcmd::core::CvConfig& cv_config,
    const hpcmd::core::BiasConfig& bias_config) {
    if (impl_ == nullptr) {
        throw std::runtime_error("LangevinTeam has no implementation.");
    }
    impl_->compute_forces(model, state, pair_enumerator, force_summary, mode, cv_config, bias_config);
}

CgNonbondedForceSummary LangevinTeam::compute_nonbonded_energy_only(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    const TilePairList& tile_pairs,
    std::size_t tile_width) {
    if (impl_ == nullptr) {
        throw std::runtime_error("LangevinTeam has no implementation.");
    }
    return impl_->compute_nonbonded_energy_only(model, state, tile_pairs, tile_width);
}

hpcmd::core::SoAState clone_soa_state(const hpcmd::core::SoAState& source) {
    hpcmd::core::SoAState copy;
    copy.resize(source.particle_count);

    auto copy_buffer = [padded = source.padded_count](const auto& from, auto& to) {
        std::memcpy(to.data(), from.data(), padded * sizeof(double));
    };

    copy_buffer(source.x, copy.x);
    copy_buffer(source.y, copy.y);
    copy_buffer(source.z, copy.z);
    copy_buffer(source.vx, copy.vx);
    copy_buffer(source.vy, copy.vy);
    copy_buffer(source.vz, copy.vz);
    copy_buffer(source.fx, copy.fx);
    copy_buffer(source.fy, copy.fy);
    copy_buffer(source.fz, copy.fz);
    return copy;
}

std::size_t choose_sample_interval(std::size_t total_steps) noexcept {
    if (total_steps <= 20) {
        return 1;
    }
    return std::max<std::size_t>(1, std::min<std::size_t>(1000, total_steps / 20));
}

ThermoSample build_thermo_sample(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    const ScaffoldForceSummary& force_summary,
    const KernelDispatch& dispatch,
    ThermoPhase phase,
    std::size_t step,
    std::size_t iteration,
    double time_ps) {
    const double kinetic = dispatch.compute_kinetic_energy(model, state);
    const double temperature = dispatch.compute_temperature(model, state);
    return ThermoSample{
        phase,
        step,
        iteration,
        time_ps,
        force_summary.bond_potential_kjmol,
        force_summary.angle_potential_kjmol,
        force_summary.dihedral_potential_kjmol,
        force_summary.hps_potential_kjmol,
        force_summary.debye_potential_kjmol,
        force_summary.alchemical_restraint_kjmol,
        force_summary.alchemical_dhdl_elec_kjmol,
        force_summary.alchemical_dhdl_nb_kjmol,
        force_summary.alchemical_lambda_elec,
        force_summary.alchemical_lambda_nb,
        force_summary.alchemical_lambda_index,
        force_summary.alchemical_tagged_particles,
        force_summary.alchemical_enabled,
        force_summary.potential_energy_kjmol,
        kinetic,
        force_summary.potential_energy_kjmol + kinetic,
        temperature,
        force_summary.max_force_norm,
        force_summary.hps_pairs,
        force_summary.debye_pairs,
        force_summary.neighbor_tile_pairs,
        force_summary.neighbor_particle_pairs,
        force_summary.pair_dynamic_chunks,
        force_summary.pair_task_imbalance_ratio,
        force_summary.dense_pair_fraction,
        force_summary.pairlist_seconds,
        force_summary.bond_force_seconds,
        force_summary.nonbonded_force_seconds,
        force_summary.hps_force_seconds,
        force_summary.debye_force_seconds,
        force_summary.force_reduce_seconds,
        force_summary.force_total_seconds,
        force_summary.integrator_seconds,
        force_summary.thermostat_seconds,
        force_summary.force_prepare_seconds,
        force_summary.force_zero_seconds,
        force_summary.barrier_seconds,
        force_summary.finite_check_seconds,
        force_summary.energy_refresh_seconds,
        force_summary.touch_fraction,
        force_summary.touched_particles,
        static_cast<std::uint8_t>(force_summary.force_accumulation),
        static_cast<std::uint8_t>(force_summary.reduction_policy),
        force_summary.direct_tiles,
        force_summary.local_tiles,
        force_summary.colored_waves,
        force_summary.reduction_bytes,
        force_summary.zero_bytes,
        force_summary.remote_numa_estimate,
        force_summary.tile_wait_seconds,
        force_summary.pairs_per_second,
        force_summary.local_force_buffer_bytes,
        force_summary.neighbor_list_rebuilt,
        static_cast<std::uint8_t>(force_summary.nonbonded_kernel),
        force_summary.force_core_seconds,
        force_summary.pairlist_window_seconds,
        force_summary.pairlist_max_seconds,
        force_summary.pairlist_rebuilds,
        force_summary.pairlist_check_seconds,
        force_summary.pairlist_rebuild_seconds,
        force_summary.pairlist_cell_seconds,
        force_summary.pairlist_scan_seconds,
        force_summary.pairlist_finalize_seconds,
        force_summary.pairlist_sort_seconds,
        force_summary.pairlist_max_displacement_nm,
        force_summary.pairlist_skin_nm,
        static_cast<std::uint8_t>(force_summary.pairlist_build_kind),
        force_summary.pairlist_prepare_seconds,
        force_summary.bond_prepare_seconds,
        force_summary.local_force_clear_seconds,
        force_summary.prepare_wait_seconds,
        force_summary.kernel_context_seconds,
        force_summary.debye_table_bins,
        force_summary.debye_lanes,
        force_summary.charged_debye_lanes,
        force_summary.debye_table_mode_kind,
        force_summary.cv_enabled,
        force_summary.cv_kind,
        force_summary.bias_enabled,
        force_summary.bias_kind,
        force_summary.cv_chain,
        force_summary.cv_axis,
        force_summary.cv_center_nm,
        force_summary.cv_value_nm,
        force_summary.bias_center_nm,
        force_summary.bias_half_width_nm,
        force_summary.bias_k_kjmol_nm2,
        force_summary.bias_energy_kjmol,
        force_summary.bias_force_kjmol_per_nm,
        force_summary.abf_in_range,
        force_summary.abf_bin_index,
        force_summary.abf_bin_samples,
        force_summary.abf_total_samples,
        force_summary.abf_out_of_range_samples,
        force_summary.abf_histogram_bins,
        force_summary.abf_mean_force_kjmol_per_nm,
        force_summary.abf_force_m2,
        force_summary.abf_range_min_nm,
        force_summary.abf_range_max_nm,
        force_summary.abf_bin_width_nm,
    };
}

ThermoSample build_thermo_sample(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    const ScaffoldForceSummary& force_summary,
    ThermoPhase phase,
    std::size_t step,
    std::size_t iteration,
    double time_ps) {
    return build_thermo_sample(
        model,
        state,
        force_summary,
        host_preferred_kernel_dispatch(),
        phase,
        step,
        iteration,
        time_ps);
}

void advance_langevin_step(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    const LangevinStepConfig& step_config,
    hpcmd::rng::Pcg32& rng,
    PairTileEnumerator& pair_enumerator,
    ScaffoldForceSummary& force_summary,
    ForceEvaluationMode mode) {
    const hpcmd::core::ResolvedSimdBackend backend =
        pair_enumerator.tile_width() >= hpcmd::core::kAvx512DoubleLaneCount
            ? hpcmd::core::ResolvedSimdBackend::kAvx512
            : hpcmd::core::ResolvedSimdBackend::kAvx2;
    advance_langevin_step(
        model,
        state,
        step_config,
        rng,
        pair_enumerator,
        resolve_kernel_dispatch(backend),
        force_summary,
        mode);
}

void advance_langevin_step(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    const LangevinStepConfig& step_config,
    hpcmd::rng::Pcg32& rng,
    PairTileEnumerator& pair_enumerator,
    const KernelDispatch& dispatch,
    ScaffoldForceSummary& force_summary,
    ForceEvaluationMode mode) {
    LangevinTeam team(step_config.team_threads, dispatch);
    team.advance_step(model, state, step_config, rng, pair_enumerator, force_summary, mode);
}

}  // namespace hpcmd::md
