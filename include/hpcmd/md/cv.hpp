#pragma once

#include <cstddef>

#include "hpcmd/core/model.hpp"
#include "hpcmd/core/run_config.hpp"
#include "hpcmd/core/soa_state.hpp"
#include "hpcmd/md/abf.hpp"
#include "hpcmd/md/scaffold_forces.hpp"

namespace hpcmd::md {

struct CvBiasEvaluation {
    bool cv_enabled = false;
    bool bias_enabled = false;
    hpcmd::core::RuntimeCvKind cv_kind = hpcmd::core::RuntimeCvKind::kOff;
    hpcmd::core::BiasKind bias_kind = hpcmd::core::BiasKind::kOff;
    std::size_t chain = 0;
    char axis = 'z';
    double cv_center_nm = 0.0;
    double cv_value_nm = 0.0;
    double bias_center_nm = 0.0;
    double bias_half_width_nm = 0.0;
    double bias_k_kjmol_nm2 = 0.0;
    double bias_energy_kjmol = 0.0;
    double bias_force_kjmol_per_nm = 0.0;
};

[[nodiscard]] const char* runtime_cv_kind_name(
    hpcmd::core::RuntimeCvKind kind) noexcept;

[[nodiscard]] const char* bias_kind_name(
    hpcmd::core::BiasKind kind) noexcept;

[[nodiscard]] bool cv_kind_supports_static_bias(
    hpcmd::core::RuntimeCvKind kind) noexcept;

[[nodiscard]] CvBiasEvaluation evaluate_cv_bias(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    const hpcmd::core::CvConfig& cv_config,
    const hpcmd::core::BiasConfig& bias_config);

void apply_cv_bias_forces(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    const hpcmd::core::CvConfig& cv_config,
    const hpcmd::core::BiasConfig& bias_config,
    ScaffoldForceSummary& summary,
    const hpcmd::core::AbfConfig& abf_config = {},
    AbfState* abf_state = nullptr);

void apply_cv_bias_evaluation_to_summary(
    const CvBiasEvaluation& evaluation,
    ScaffoldForceSummary& summary);

}  // namespace hpcmd::md
