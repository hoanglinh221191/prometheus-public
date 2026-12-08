#pragma once

#include <cstddef>
#include <memory>

#include "hpcmd/core/model.hpp"
#include "hpcmd/core/run_config.hpp"
#include "hpcmd/md/kernel_dispatch.hpp"
#include "hpcmd/md/abf.hpp"
#include "hpcmd/md/pair_enumerator.hpp"
#include "hpcmd/md/scaffold_forces.hpp"
#include "hpcmd/md/thermo_sample.hpp"
#include "hpcmd/rng/pcg32.hpp"

namespace hpcmd::md {

enum class ForceEvaluationMode {
    kFull,
    kForcesWithMax,
    kForcesOnly,
};

struct LangevinStepConfig {
    double dt_ps = 0.0;
    double collision_rate_ps = 0.0;
    double temperature_k = 0.0;
    std::size_t team_threads = 1;
    hpcmd::core::IntegratorKind integrator = hpcmd::core::IntegratorKind::kLangevin;
    hpcmd::core::MdFastMode fast_mode = hpcmd::core::MdFastMode::kAuto;
    hpcmd::core::ForceAccumulationMode force_accumulation =
        hpcmd::core::ForceAccumulationMode::kAuto;
    hpcmd::core::ForceReductionPolicy reduction_policy =
        hpcmd::core::ForceReductionPolicy::kAuto;
    double force_buffer_touch_threshold = 0.65;
    hpcmd::core::CvConfig cv{};
    hpcmd::core::BiasConfig bias{};
    hpcmd::core::AbfConfig abf{};
    AbfState* abf_state = nullptr;
};

class LangevinTeam {
public:
    explicit LangevinTeam(
        std::size_t requested_workers,
        const KernelDispatch& dispatch = host_preferred_kernel_dispatch());
    ~LangevinTeam();

    LangevinTeam(const LangevinTeam&) = delete;
    LangevinTeam& operator=(const LangevinTeam&) = delete;
    LangevinTeam(LangevinTeam&&) noexcept;
    LangevinTeam& operator=(LangevinTeam&&) noexcept;

    [[nodiscard]] std::size_t worker_count() const noexcept;

    void advance_step(
        const hpcmd::core::Model& model,
        hpcmd::core::SoAState& state,
        const LangevinStepConfig& step_config,
        hpcmd::rng::Pcg32& rng,
        PairTileEnumerator& pair_enumerator,
        ScaffoldForceSummary& force_summary,
        ForceEvaluationMode mode = ForceEvaluationMode::kFull);

    void compute_forces(
        const hpcmd::core::Model& model,
        hpcmd::core::SoAState& state,
        PairTileEnumerator& pair_enumerator,
        ScaffoldForceSummary& force_summary,
        ForceEvaluationMode mode = ForceEvaluationMode::kFull,
        const hpcmd::core::CvConfig& cv_config = {},
        const hpcmd::core::BiasConfig& bias_config = {});

    // Generic nonbonded energy (no forces) of a pairlist, split over the team's workers in
    // fixed tile chunks that are added in chunk order, so the sum does not depend on timing.
    [[nodiscard]] CgNonbondedForceSummary compute_nonbonded_energy_only(
        const hpcmd::core::Model& model,
        const hpcmd::core::SoAState& state,
        const TilePairList& tile_pairs,
        std::size_t tile_width);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

[[nodiscard]] hpcmd::core::SoAState clone_soa_state(
    const hpcmd::core::SoAState& source);

[[nodiscard]] std::size_t choose_sample_interval(std::size_t total_steps) noexcept;

[[nodiscard]] ThermoSample build_thermo_sample(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    const ScaffoldForceSummary& force_summary,
    ThermoPhase phase,
    std::size_t step,
    std::size_t iteration,
    double time_ps);

[[nodiscard]] ThermoSample build_thermo_sample(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    const ScaffoldForceSummary& force_summary,
    const KernelDispatch& dispatch,
    ThermoPhase phase,
    std::size_t step,
    std::size_t iteration,
    double time_ps);

void advance_langevin_step(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    const LangevinStepConfig& step_config,
    hpcmd::rng::Pcg32& rng,
    PairTileEnumerator& pair_enumerator,
    ScaffoldForceSummary& force_summary,
    ForceEvaluationMode mode = ForceEvaluationMode::kFull);

void advance_langevin_step(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    const LangevinStepConfig& step_config,
    hpcmd::rng::Pcg32& rng,
    PairTileEnumerator& pair_enumerator,
    const KernelDispatch& dispatch,
    ScaffoldForceSummary& force_summary,
    ForceEvaluationMode mode = ForceEvaluationMode::kFull);

void rescale_velocities_to_temperature(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    double target_temperature_k);

// Maxwell-Boltzmann velocities for the start of a run, as GROMACS gen_vel does: draws
// v ~ N(0, R T / m) per component from a PCG32 stream derived from (seed, slot) and
// separate from the thermostat streams, removes the centre-of-mass momentum, then
// rescales to kinetic temperature temperature_k (3N degrees of freedom, as reported).
// Massless particles, and every particle when temperature_k <= 0, get zero velocity.
void assign_maxwell_boltzmann_velocities(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    double temperature_k,
    std::uint64_t seed,
    std::size_t slot);

}  // namespace hpcmd::md
