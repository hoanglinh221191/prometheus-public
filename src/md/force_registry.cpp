#include "hpcmd/md/force_registry.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "hpcmd/md/pair_enumerator.hpp"

namespace hpcmd::md {

const PairParameters& PairParamMatrix::at(
    std::uint32_t type_i,
    std::uint32_t type_j) const {
    if (type_i >= type_count || type_j >= type_count) {
        throw std::runtime_error("Pair parameter type index is out of range.");
    }
    return values[static_cast<std::size_t>(type_i) * type_count + type_j];
}

std::vector<hpcmd::core::ForcefieldTermDescriptor> effective_nonbonded_terms(
    const hpcmd::core::Model& model) {
    if (!model.forcefield.nonbonded_terms.empty()) {
        return model.forcefield.nonbonded_terms;
    }
    return {
        hpcmd::core::ForcefieldTermDescriptor{
            "hps", "hps_kr", "lorentz_berthelot", kHpsCutoffNm, 0.0, 1.0, false, false},
        hpcmd::core::ForcefieldTermDescriptor{
            "debye", "debye_huckel", "pair_table", kDebyeCutoffNm, 0.0, 1.0, false, false},
    };
}

NativePairKind native_pair_kind_from_name(std::string_view kind) noexcept {
    if (kind == "hps_kr") {
        return NativePairKind::kHpsKr;
    }
    if (kind == "hps_urry") {
        return NativePairKind::kHpsUrry;
    }
    if (kind == "ashbaugh_hatch") {
        return NativePairKind::kAshbaughHatch;
    }
    if (kind == "calvados") {
        return NativePairKind::kCalvados;
    }
    if (kind == "wang_frenkel") {
        return NativePairKind::kWangFrenkel;
    }
    return NativePairKind::kNone;
}

CgNonbondedContext make_cg_nonbonded_context(const hpcmd::core::Model& model) {
    CgNonbondedContext context;
    context.matrix = build_pair_param_matrix(model);
    const auto terms = effective_nonbonded_terms(model);
    context.terms.reserve(terms.size());
    const double screening = model.forcefield.debye_screening_length_nm;
    for (const auto& term : terms) {
        ResolvedNonbondedTerm resolved;
        resolved.descriptor = term;
        resolved.kind = term.kind.empty() ? term.name : term.kind;
        resolved.native = native_pair_kind_from_name(resolved.kind);
        if (resolved.kind == "debye_huckel") {
            resolved.family = NonbondedTermKind::kDebyeHuckel;
            resolved.debye_cutoff_nm = term.cutoff_nm > 0.0 ? term.cutoff_nm : kDebyeCutoffNm;
            resolved.debye_coeff =
                model.forcefield.debye_electrostatic_coeff *
                model.forcefield.electrostatic_scale *
                term.scale;
            resolved.debye_shift = term.shifted && screening > 0.0
                ? std::exp(-resolved.debye_cutoff_nm / screening) / resolved.debye_cutoff_nm
                : 0.0;
        } else if (resolved.native != NativePairKind::kNone) {
            resolved.family = NonbondedTermKind::kNativePair;
        } else if (resolved.kind == "wca") {
            resolved.family = NonbondedTermKind::kWca;
        }
        context.terms.push_back(std::move(resolved));
    }
    return context;
}

ForcePlan make_force_plan(const hpcmd::core::Model& model) {
    ForcePlan plan;
    plan.forcefield_id = model.forcefield.id;
    plan.forcefield_hash = model.forcefield.hash;
    plan.max_pair_cutoff_nm = kDebyeCutoffNm;

    for (const auto& descriptor : model.forcefield.nonbonded_terms) {
        ForceTermPlan term;
        term.name = descriptor.name.empty() ? descriptor.kind : descriptor.name;
        term.kind = descriptor.kind;
        term.cutoff_nm = descriptor.cutoff_nm;
        term.scale = descriptor.scale;
        term.active = descriptor.scale != 0.0;
        plan.has_short_range_pair = plan.has_short_range_pair ||
            descriptor.kind == "hps_kr" ||
            descriptor.kind == "hps_urry" ||
            descriptor.kind == "ashbaugh_hatch" ||
            descriptor.kind == "wca" ||
            descriptor.kind == "lennard_jones" ||
            descriptor.kind == "calvados" ||
            descriptor.kind == "mpipi" ||
            descriptor.kind == "wang_frenkel";
        plan.has_debye_huckel = plan.has_debye_huckel || descriptor.kind == "debye_huckel";
        if (term.active && term.cutoff_nm > 0.0) {
            plan.max_pair_cutoff_nm = std::max(plan.max_pair_cutoff_nm, term.cutoff_nm);
        }
        plan.nonbonded_terms.push_back(std::move(term));
    }

    if (plan.nonbonded_terms.empty()) {
        plan.has_short_range_pair = true;
        plan.has_debye_huckel = true;
        plan.nonbonded_terms.push_back(ForceTermPlan{"hps", "hps_kr", kHpsCutoffNm, 1.0, true});
        plan.nonbonded_terms.push_back(ForceTermPlan{"debye", "debye_huckel", kDebyeCutoffNm, 1.0, true});
    }
    return plan;
}

PairParamMatrix build_pair_param_matrix(const hpcmd::core::Model& model) {
    std::size_t type_count = std::max<std::size_t>(1, model.forcefield.type_names.size());
    for (const std::uint32_t type_id : model.particles.type_id) {
        type_count = std::max<std::size_t>(type_count, static_cast<std::size_t>(type_id) + 1U);
    }
    for (const auto& override_pair : model.forcefield.pair_overrides) {
        type_count = std::max<std::size_t>(
            type_count,
            std::max<std::size_t>(
                static_cast<std::size_t>(override_pair.type_i) + 1U,
                static_cast<std::size_t>(override_pair.type_j) + 1U));
    }
    for (const auto& pair : model.forcefield.pair_parameters) {
        type_count = std::max<std::size_t>(
            type_count,
            std::max<std::size_t>(
                static_cast<std::size_t>(pair.type_i) + 1U,
                static_cast<std::size_t>(pair.type_j) + 1U));
    }

    std::vector<double> sigma_by_type(type_count, 0.0);
    std::vector<double> lambda_by_type(type_count, 0.0);
    std::vector<bool> seen_type(type_count, false);
    for (std::size_t particle = 0; particle < model.particle_count(); ++particle) {
        const std::uint32_t type_id =
            particle < model.particles.type_id.size() ? model.particles.type_id[particle] : 0U;
        if (type_id >= type_count || seen_type[type_id]) {
            continue;
        }
        sigma_by_type[type_id] = model.particles.sigma[particle];
        lambda_by_type[type_id] = model.particles.hydropathy[particle];
        seen_type[type_id] = true;
    }

    PairParamMatrix matrix;
    matrix.type_count = type_count;
    matrix.values.resize(type_count * type_count);
    for (std::size_t i = 0; i < type_count; ++i) {
        for (std::size_t j = 0; j < type_count; ++j) {
            PairParameters params;
            params.sigma_nm = 0.5 * (sigma_by_type[i] + sigma_by_type[j]);
            params.epsilon_kjmol = model.forcefield.hps_epsilon_kjmol;
            params.lambda = 0.5 * (lambda_by_type[i] + lambda_by_type[j]);
            matrix.values[i * type_count + j] = params;
        }
    }

    for (const auto& pair : model.forcefield.pair_parameters) {
        if (pair.type_i >= type_count || pair.type_j >= type_count) {
            continue;
        }
        PairParameters params;
        params.sigma_nm = pair.sigma_nm;
        params.epsilon_kjmol = pair.epsilon_kjmol;
        params.nu = pair.nu;
        params.mu = pair.mu;
        params.cutoff_nm = pair.cutoff_nm;
        params.has_pair_parameter = true;
        params.has_sigma = true;
        params.has_epsilon = true;
        params.has_cutoff = true;
        const std::size_t ij = static_cast<std::size_t>(pair.type_i) * type_count + pair.type_j;
        const std::size_t ji = static_cast<std::size_t>(pair.type_j) * type_count + pair.type_i;
        matrix.values[ij] = params;
        matrix.values[ji] = params;
    }

    for (const auto& override_pair : model.forcefield.pair_overrides) {
        if (override_pair.type_i >= type_count || override_pair.type_j >= type_count) {
            continue;
        }
        const std::size_t ij =
            static_cast<std::size_t>(override_pair.type_i) * type_count + override_pair.type_j;
        const std::size_t ji =
            static_cast<std::size_t>(override_pair.type_j) * type_count + override_pair.type_i;
        PairParameters params = matrix.values[ij];
        if (override_pair.has_sigma) {
            params.sigma_nm = override_pair.sigma_nm;
            params.has_sigma = true;
        }
        if (override_pair.has_epsilon) {
            params.epsilon_kjmol = override_pair.epsilon_kjmol;
            params.has_epsilon = true;
        }
        if (override_pair.has_lambda) {
            params.lambda = override_pair.lambda;
            params.has_lambda = true;
        }
        if (override_pair.has_cutoff) {
            params.cutoff_nm = override_pair.cutoff_nm;
            params.has_cutoff = true;
        }
        params.has_override = true;
        matrix.values[ij] = params;
        matrix.values[ji] = params;
    }
    return matrix;
}

ForceSummaryV2 make_force_summary_v2(
    const ForcePlan& plan,
    const ScaffoldForceSummary& scaffold) {
    ForceSummaryV2 summary;
    summary.bonded_kjmol = scaffold.bond_potential_kjmol;
    summary.nonbonded_kjmol = scaffold.hps_potential_kjmol + scaffold.debye_potential_kjmol;
    summary.total_kjmol = scaffold.potential_energy_kjmol;
    summary.max_force_norm = scaffold.max_force_norm;

    for (const auto& term : plan.nonbonded_terms) {
        if (term.kind == "debye_huckel") {
            summary.terms.push_back(ForceTermEnergy{term.name, scaffold.debye_potential_kjmol, scaffold.debye_pairs});
        } else {
            summary.terms.push_back(ForceTermEnergy{term.name, scaffold.hps_potential_kjmol, scaffold.hps_pairs});
        }
    }
    return summary;
}

double force_plan_pair_cutoff_nm(const hpcmd::core::Model& model) noexcept {
    double cutoff = kDebyeCutoffNm;
    bool per_pair_sigma_cutoff = false;
    for (const auto& descriptor : model.forcefield.nonbonded_terms) {
        if (descriptor.scale != 0.0 && descriptor.cutoff_nm > 0.0) {
            cutoff = std::max(cutoff, descriptor.cutoff_nm);
        }
        per_pair_sigma_cutoff = per_pair_sigma_cutoff ||
            (descriptor.scale != 0.0 && descriptor.kind == "ashbaugh_hatch");
    }
    if (per_pair_sigma_cutoff) {
        // ashbaugh_hatch ignores the term cutoff and cuts each pair at 4 * sigma_ij.
        double max_sigma = 0.0;
        for (std::size_t particle = 0; particle < model.particle_count(); ++particle) {
            max_sigma = std::max(max_sigma, model.particles.sigma[particle]);
        }
        cutoff = std::max(cutoff, 4.0 * max_sigma);
    }
    for (const auto& override_pair : model.forcefield.pair_overrides) {
        if (override_pair.has_cutoff && override_pair.cutoff_nm > 0.0) {
            cutoff = std::max(cutoff, override_pair.cutoff_nm);
        }
    }
    for (const auto& pair : model.forcefield.pair_parameters) {
        if (pair.cutoff_nm > 0.0) {
            cutoff = std::max(cutoff, pair.cutoff_nm);
        }
    }
    return cutoff;
}

}  // namespace hpcmd::md
