#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "hpcmd/core/model.hpp"
#include "hpcmd/md/scaffold_forces.hpp"

namespace hpcmd::md {

struct ForceTermPlan {
    std::string name{};
    std::string kind{};
    double cutoff_nm = 0.0;
    double scale = 1.0;
    bool active = true;
};

struct ForcePlan {
    std::string forcefield_id{};
    std::string forcefield_hash{};
    std::vector<ForceTermPlan> nonbonded_terms{};
    bool has_short_range_pair = false;
    bool has_debye_huckel = false;
    double max_pair_cutoff_nm = 0.0;
};

struct PairParameters {
    double sigma_nm = 0.0;
    double epsilon_kjmol = 0.0;
    double lambda = 0.0;
    double nu = 0.0;
    double mu = 0.0;
    double cutoff_nm = 0.0;
    bool has_pair_parameter = false;
    bool has_override = false;
    bool has_sigma = false;
    bool has_epsilon = false;
    bool has_lambda = false;
    bool has_cutoff = false;
};

struct PairParamMatrix {
    std::size_t type_count = 0;
    std::vector<PairParameters> values{};

    [[nodiscard]] const PairParameters& at(
        std::uint32_t type_i,
        std::uint32_t type_j) const;
};

struct ForceTermEnergy {
    std::string name{};
    double energy_kjmol = 0.0;
    std::size_t evaluated_pairs = 0;
};

struct ForceSummaryV2 {
    double bonded_kjmol = 0.0;
    double nonbonded_kjmol = 0.0;
    double total_kjmol = 0.0;
    double max_force_norm = 0.0;
    std::vector<ForceTermEnergy> terms{};
};

// Model terms, or the default HPS-KR (Ashbaugh-Hatch) + Debye-Huckel pair when
// a model declares none.
[[nodiscard]] std::vector<hpcmd::core::ForcefieldTermDescriptor> effective_nonbonded_terms(
    const hpcmd::core::Model& model);

// Pair-term families resolved once per force evaluation, so pair loops never
// compare kind strings.
enum class NonbondedTermKind : std::uint8_t {
    kLennardJones,  // lennard_jones and any unrecognised kind (plain LJ)
    kWca,
    kNativePair,    // hps_kr, hps_urry, ashbaugh_hatch, calvados, wang_frenkel
    kDebyeHuckel,
};

// Ashbaugh-Hatch kinds differ only in cutoff and lambda policy:
//   hps_kr          term cutoff (default 2.0 nm), lambda_ij clamped to [0, 1]
//   hps_urry        term cutoff (default 2.0 nm), lambda_ij unclamped
//   calvados        term cutoff, lambda_ij unclamped
//   ashbaugh_hatch  per-pair cutoff 4 * sigma_ij (term cutoff ignored), lambda_ij unclamped
enum class NativePairKind : std::uint8_t {
    kNone,
    kHpsKr,
    kAshbaughHatch,
    kCalvados,
    kWangFrenkel,
    kHpsUrry,
};

[[nodiscard]] NativePairKind native_pair_kind_from_name(std::string_view kind) noexcept;

struct ResolvedNonbondedTerm {
    hpcmd::core::ForcefieldTermDescriptor descriptor{};
    std::string kind{};
    NonbondedTermKind family = NonbondedTermKind::kLennardJones;
    NativePairKind native = NativePairKind::kNone;
    // Debye-Huckel constants hoisted out of the pair loop.
    double debye_cutoff_nm = 0.0;
    double debye_coeff = 0.0;
    double debye_shift = 0.0;
};

// Per-force-evaluation state for the generic and alchemical pair kernels. Build it
// once per force evaluation and share it across tile chunks and workers.
struct CgNonbondedContext {
    std::vector<ResolvedNonbondedTerm> terms{};
    PairParamMatrix matrix{};
};

[[nodiscard]] CgNonbondedContext make_cg_nonbonded_context(const hpcmd::core::Model& model);

[[nodiscard]] ForcePlan make_force_plan(const hpcmd::core::Model& model);

[[nodiscard]] PairParamMatrix build_pair_param_matrix(const hpcmd::core::Model& model);

[[nodiscard]] ForceSummaryV2 make_force_summary_v2(
    const ForcePlan& plan,
    const ScaffoldForceSummary& scaffold);

[[nodiscard]] double force_plan_pair_cutoff_nm(const hpcmd::core::Model& model) noexcept;

}  // namespace hpcmd::md
