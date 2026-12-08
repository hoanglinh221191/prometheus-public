#include "hpcmd/md/cv.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "hpcmd/core/pbc.hpp"

namespace hpcmd::md {
namespace {

inline constexpr double kContactCutoffNm = 0.8;

struct ChainRange {
    std::size_t begin = 0;
    std::size_t end = 0;
};

[[nodiscard]] ChainRange chain_range(
    const hpcmd::core::Model& model,
    std::size_t chain) {
    if (chain >= model.chain_count || chain + 1U >= model.chain_offsets.size()) {
        throw std::runtime_error(
            "CV chain index is outside the model chain table: " + std::to_string(chain));
    }
    const ChainRange range{model.chain_offsets[chain], model.chain_offsets[chain + 1U]};
    if (range.begin >= range.end || range.end > model.particle_count()) {
        throw std::runtime_error("CV chain has no particles or invalid particle offsets.");
    }
    return range;
}

[[nodiscard]] double mass_or_unit(
    const hpcmd::core::Model& model,
    std::size_t particle) noexcept {
    const double mass = model.particles.mass[particle];
    return mass > 0.0 ? mass : 1.0;
}

[[nodiscard]] hpcmd::core::Vec3d chain_com(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    ChainRange range) {
    hpcmd::core::Vec3d com{};
    double total_weight = 0.0;
    for (std::size_t i = range.begin; i < range.end; ++i) {
        const double weight = mass_or_unit(model, i);
        com.x += weight * state.x[i];
        com.y += weight * state.y[i];
        com.z += weight * state.z[i];
        total_weight += weight;
    }
    if (total_weight <= 0.0) {
        return {};
    }
    com.x /= total_weight;
    com.y /= total_weight;
    com.z /= total_weight;
    return com;
}

[[nodiscard]] double axis_component(
    const hpcmd::core::Vec3d& value,
    char axis) noexcept {
    if (axis == 'x') {
        return value.x;
    }
    if (axis == 'y') {
        return value.y;
    }
    return value.z;
}

void add_axis_force(
    hpcmd::core::SoAState& state,
    std::size_t particle,
    char axis,
    double force) noexcept {
    if (axis == 'x') {
        state.fx[particle] += force;
    } else if (axis == 'y') {
        state.fy[particle] += force;
    } else {
        state.fz[particle] += force;
    }
}

[[nodiscard]] double chain_rg(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    ChainRange range) {
    const hpcmd::core::Vec3d com = chain_com(model, state, range);
    double weighted_sum = 0.0;
    double total_weight = 0.0;
    for (std::size_t i = range.begin; i < range.end; ++i) {
        const double weight = mass_or_unit(model, i);
        const double dx = state.x[i] - com.x;
        const double dy = state.y[i] - com.y;
        const double dz = state.z[i] - com.z;
        weighted_sum += weight * (dx * dx + dy * dy + dz * dz);
        total_weight += weight;
    }
    return total_weight <= 0.0 ? 0.0 : std::sqrt(weighted_sum / total_weight);
}

[[nodiscard]] double chain_contact_count(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    ChainRange range) {
    const double cutoff2 = kContactCutoffNm * kContactCutoffNm;
    std::size_t contacts = 0;
    const hpcmd::core::Box& box = model.box;
    for (std::size_t i = range.begin; i < range.end; ++i) {
        const hpcmd::core::Vec3d pi{state.x[i], state.y[i], state.z[i]};
        for (std::size_t j = 0; j < model.particle_count(); ++j) {
            if (j >= range.begin && j < range.end) {
                continue;
            }
            const hpcmd::core::Vec3d pj{state.x[j], state.y[j], state.z[j]};
            const hpcmd::core::Vec3d delta =
                hpcmd::core::is_orthorhombic_box(box)
                    ? hpcmd::core::min_image_delta(pi, pj, box)
                    : hpcmd::core::Vec3d{pj.x - pi.x, pj.y - pi.y, pj.z - pi.z};
            const double r2 = delta.x * delta.x + delta.y * delta.y + delta.z * delta.z;
            if (r2 <= cutoff2) {
                ++contacts;
            }
        }
    }
    return static_cast<double>(contacts);
}

[[nodiscard]] double cv_value(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    const hpcmd::core::CvConfig& cv_config,
    ChainRange range) {
    const hpcmd::core::Vec3d com = chain_com(model, state, range);
    switch (cv_config.kind) {
        case hpcmd::core::RuntimeCvKind::kChainComAxis:
            return axis_component(com, cv_config.axis);
        case hpcmd::core::RuntimeCvKind::kChainDistanceSlabCenter:
            return axis_component(com, cv_config.axis) - cv_config.center_nm;
        case hpcmd::core::RuntimeCvKind::kChainRg:
            return chain_rg(model, state, range);
        case hpcmd::core::RuntimeCvKind::kChainContacts:
            return chain_contact_count(model, state, range);
        case hpcmd::core::RuntimeCvKind::kChainDistanceClusterCom:
            throw std::runtime_error("chain-distance-cluster-com CV is deferred until the cluster-COM runtime path.");
        case hpcmd::core::RuntimeCvKind::kOff:
        default:
            return 0.0;
    }
}

[[nodiscard]] double axis_generalized_force(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    ChainRange range,
    char axis) noexcept {
    double total_weight = 0.0;
    for (std::size_t i = range.begin; i < range.end; ++i) {
        total_weight += mass_or_unit(model, i);
    }
    if (total_weight <= 0.0) {
        return 0.0;
    }
    double force = 0.0;
    for (std::size_t i = range.begin; i < range.end; ++i) {
        const double weight = mass_or_unit(model, i) / total_weight;
        if (axis == 'x') {
            force += weight * state.fx[i];
        } else if (axis == 'y') {
            force += weight * state.fy[i];
        } else {
            force += weight * state.fz[i];
        }
    }
    return force;
}

[[nodiscard]] CvBiasEvaluation make_evaluation(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    const hpcmd::core::CvConfig& cv_config,
    const hpcmd::core::BiasConfig& bias_config,
    ChainRange range) {
    CvBiasEvaluation evaluation;
    evaluation.cv_enabled = cv_config.kind != hpcmd::core::RuntimeCvKind::kOff;
    evaluation.bias_enabled = bias_config.kind != hpcmd::core::BiasKind::kOff;
    evaluation.cv_kind = cv_config.kind;
    evaluation.bias_kind = bias_config.kind;
    evaluation.chain = cv_config.chain;
    evaluation.axis = cv_config.axis;
    evaluation.cv_center_nm = cv_config.center_nm;
    evaluation.cv_value_nm = cv_value(model, state, cv_config, range);
    evaluation.bias_center_nm = bias_config.center_nm;
    evaluation.bias_half_width_nm = bias_config.half_width_nm;
    evaluation.bias_k_kjmol_nm2 = bias_config.k_kjmol_nm2;

    if (!evaluation.bias_enabled) {
        return evaluation;
    }
    if (!cv_kind_supports_static_bias(cv_config.kind)) {
        throw std::runtime_error("Requested bias does not support the selected CV kind.");
    }
    const double delta = evaluation.cv_value_nm - bias_config.center_nm;
    if (bias_config.kind == hpcmd::core::BiasKind::kHarmonic) {
        evaluation.bias_energy_kjmol = 0.5 * bias_config.k_kjmol_nm2 * delta * delta;
        evaluation.bias_force_kjmol_per_nm = -bias_config.k_kjmol_nm2 * delta;
    } else if (bias_config.kind == hpcmd::core::BiasKind::kFlatBottom) {
        const double abs_delta = std::abs(delta);
        if (abs_delta > bias_config.half_width_nm) {
            const double excess = abs_delta - bias_config.half_width_nm;
            const double sign = delta < 0.0 ? -1.0 : 1.0;
            evaluation.bias_energy_kjmol = 0.5 * bias_config.k_kjmol_nm2 * excess * excess;
            evaluation.bias_force_kjmol_per_nm = -bias_config.k_kjmol_nm2 * excess * sign;
        }
    }
    return evaluation;
}

void distribute_axis_bias_force(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    const CvBiasEvaluation& evaluation,
    ChainRange range,
    ScaffoldForceSummary& summary) {
    if (!evaluation.bias_enabled || evaluation.bias_force_kjmol_per_nm == 0.0) {
        return;
    }
    double total_weight = 0.0;
    for (std::size_t i = range.begin; i < range.end; ++i) {
        total_weight += mass_or_unit(model, i);
    }
    if (total_weight <= 0.0) {
        return;
    }
    double max_added = 0.0;
    for (std::size_t i = range.begin; i < range.end; ++i) {
        const double weight = mass_or_unit(model, i) / total_weight;
        const double force = evaluation.bias_force_kjmol_per_nm * weight;
        add_axis_force(state, i, evaluation.axis, force);
        max_added = std::max(max_added, std::abs(force));
    }
    summary.max_force_norm = std::max(summary.max_force_norm, max_added);
}

}  // namespace

const char* runtime_cv_kind_name(hpcmd::core::RuntimeCvKind kind) noexcept {
    switch (kind) {
        case hpcmd::core::RuntimeCvKind::kChainComAxis:
            return "chain-com-axis";
        case hpcmd::core::RuntimeCvKind::kChainDistanceSlabCenter:
            return "chain-distance-slab-center";
        case hpcmd::core::RuntimeCvKind::kChainDistanceClusterCom:
            return "chain-distance-cluster-com";
        case hpcmd::core::RuntimeCvKind::kChainContacts:
            return "chain-contacts";
        case hpcmd::core::RuntimeCvKind::kChainRg:
            return "chain-rg";
        case hpcmd::core::RuntimeCvKind::kOff:
        default:
            return "off";
    }
}

const char* bias_kind_name(hpcmd::core::BiasKind kind) noexcept {
    switch (kind) {
        case hpcmd::core::BiasKind::kAbf:
            return "abf";
        case hpcmd::core::BiasKind::kHarmonic:
            return "harmonic";
        case hpcmd::core::BiasKind::kFlatBottom:
            return "flat-bottom";
        case hpcmd::core::BiasKind::kOff:
        default:
            return "off";
    }
}

bool cv_kind_supports_static_bias(hpcmd::core::RuntimeCvKind kind) noexcept {
    return kind == hpcmd::core::RuntimeCvKind::kChainComAxis ||
           kind == hpcmd::core::RuntimeCvKind::kChainDistanceSlabCenter;
}

CvBiasEvaluation evaluate_cv_bias(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state,
    const hpcmd::core::CvConfig& cv_config,
    const hpcmd::core::BiasConfig& bias_config) {
    if (cv_config.kind == hpcmd::core::RuntimeCvKind::kOff) {
        if (bias_config.kind != hpcmd::core::BiasKind::kOff) {
            throw std::runtime_error("Bias requires an active CV.");
        }
        return {};
    }
    const ChainRange range = chain_range(model, cv_config.chain);
    return make_evaluation(model, state, cv_config, bias_config, range);
}

void apply_cv_bias_evaluation_to_summary(
    const CvBiasEvaluation& evaluation,
    ScaffoldForceSummary& summary) {
    summary.cv_enabled = evaluation.cv_enabled;
    summary.cv_kind = evaluation.cv_kind;
    summary.bias_enabled = evaluation.bias_enabled;
    summary.bias_kind = evaluation.bias_kind;
    summary.cv_chain = evaluation.chain;
    summary.cv_axis = evaluation.axis;
    summary.cv_center_nm = evaluation.cv_center_nm;
    summary.cv_value_nm = evaluation.cv_value_nm;
    summary.bias_center_nm = evaluation.bias_center_nm;
    summary.bias_half_width_nm = evaluation.bias_half_width_nm;
    summary.bias_k_kjmol_nm2 = evaluation.bias_k_kjmol_nm2;
    summary.bias_energy_kjmol = evaluation.bias_energy_kjmol;
    summary.bias_force_kjmol_per_nm = evaluation.bias_force_kjmol_per_nm;
    if (evaluation.bias_enabled) {
        summary.potential_energy_kjmol += evaluation.bias_energy_kjmol;
    }
}

void apply_cv_bias_forces(
    const hpcmd::core::Model& model,
    hpcmd::core::SoAState& state,
    const hpcmd::core::CvConfig& cv_config,
    const hpcmd::core::BiasConfig& bias_config,
    ScaffoldForceSummary& summary,
    const hpcmd::core::AbfConfig& abf_config,
    AbfState* abf_state) {
    if (cv_config.kind == hpcmd::core::RuntimeCvKind::kOff &&
        bias_config.kind == hpcmd::core::BiasKind::kOff) {
        return;
    }
    const ChainRange range = chain_range(model, cv_config.chain);
    CvBiasEvaluation evaluation =
        make_evaluation(model, state, cv_config, bias_config, range);
    if (bias_config.kind == hpcmd::core::BiasKind::kAbf) {
        evaluation.bias_enabled = true;
        evaluation.bias_kind = hpcmd::core::BiasKind::kAbf;
        evaluation.bias_center_nm = 0.0;
        evaluation.bias_half_width_nm = 0.0;
        evaluation.bias_k_kjmol_nm2 = 0.0;
        if (abf_state != nullptr) {
            const double physical_force = axis_generalized_force(model, state, range, cv_config.axis);
            const AbfUpdate update = abf_state->observe_sample(evaluation.cv_value_nm, physical_force);
            evaluation.bias_force_kjmol_per_nm = update.applied_bias_force_kjmol_per_nm;
            summary.abf_in_range = update.in_range;
            summary.abf_bin_index = update.bin_index;
            summary.abf_bin_samples = update.samples;
            summary.abf_total_samples = update.total_samples;
            summary.abf_out_of_range_samples = update.out_of_range_samples;
            summary.abf_histogram_bins = abf_state->bin_count();
            summary.abf_mean_force_kjmol_per_nm = update.mean_force_kjmol_per_nm;
            summary.abf_force_m2 = update.force_m2;
            summary.abf_range_min_nm = abf_config.min_nm;
            summary.abf_range_max_nm = abf_config.max_nm;
            summary.abf_bin_width_nm = abf_config.bin_width_nm;
        }
    }
    apply_cv_bias_evaluation_to_summary(evaluation, summary);
    distribute_axis_bias_force(model, state, evaluation, range, summary);
}

}  // namespace hpcmd::md
