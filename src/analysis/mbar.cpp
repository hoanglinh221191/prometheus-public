#include "hpcmd/analysis/mbar.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace hpcmd::analysis {
namespace {

inline constexpr double kBoltzmann = 0.008314462618;

struct FlattenedSamples {
    std::vector<double> beta{};
    std::vector<double> log_counts{};
    std::vector<std::size_t> counts{};
    std::vector<double> all_energies{};
    std::vector<std::vector<double>> per_state{};
    double energy_shift_kjmol = 0.0;
};

struct LogSumExpAccumulator {
    double max_value = -std::numeric_limits<double>::infinity();
    double scaled_sum = 0.0;
    bool finite = true;

    void add(double value) {
        if (value == -std::numeric_limits<double>::infinity()) {
            return;
        }
        if (!std::isfinite(value)) {
            finite = false;
            return;
        }
        if (scaled_sum == 0.0) {
            max_value = value;
            scaled_sum = 1.0;
            return;
        }
        if (value > max_value) {
            scaled_sum = scaled_sum * std::exp(max_value - value) + 1.0;
            max_value = value;
        } else {
            scaled_sum += std::exp(value - max_value);
        }
    }

    [[nodiscard]] double value() const {
        if (!finite || scaled_sum <= 0.0 || !std::isfinite(max_value)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return max_value + std::log(scaled_sum);
    }
};

[[nodiscard]] bool finite_vector(const std::vector<double>& values) {
    return std::all_of(values.begin(), values.end(), [](double value) {
        return std::isfinite(value);
    });
}

[[nodiscard]] FlattenedSamples flatten_states(const std::vector<MbarStateData>& states) {
    if (states.size() < 2) {
        throw std::runtime_error("MBAR requires at least two sampled temperatures.");
    }

    FlattenedSamples flattened;
    flattened.per_state.reserve(states.size());
    double energy_min = std::numeric_limits<double>::infinity();
    for (const auto& state : states) {
        if (state.temperature_k <= 0.0) {
            throw std::runtime_error("MBAR sampled temperature must be > 0.");
        }
        if (state.energies_kjmol.empty()) {
            throw std::runtime_error("MBAR state has no energies.");
        }
        for (const double energy : state.energies_kjmol) {
            if (!std::isfinite(energy)) {
                throw std::runtime_error("MBAR energies must be finite.");
            }
            energy_min = std::min(energy_min, energy);
        }
    }
    flattened.energy_shift_kjmol = energy_min;

    for (const auto& state : states) {
        flattened.beta.push_back(1.0 / (kBoltzmann * state.temperature_k));
        flattened.counts.push_back(state.energies_kjmol.size());
        flattened.log_counts.push_back(std::log(static_cast<double>(state.energies_kjmol.size())));
        std::vector<double> shifted;
        shifted.reserve(state.energies_kjmol.size());
        for (const double energy : state.energies_kjmol) {
            const double value = energy - flattened.energy_shift_kjmol;
            if (!std::isfinite(value)) {
                throw std::runtime_error("MBAR shifted energy range exceeds finite double precision.");
            }
            shifted.push_back(value);
        }
        flattened.per_state.push_back(shifted);
        flattened.all_energies.insert(
            flattened.all_energies.end(),
            shifted.begin(),
            shifted.end());
    }
    return flattened;
}

[[nodiscard]] std::vector<double> initialize_free_energies(
    const std::vector<double>& beta,
    const std::vector<std::vector<double>>& per_state) {
    std::vector<double> f(beta.size(), 0.0);
    for (std::size_t i = 1; i < beta.size(); ++i) {
        long double energy_sum = 0.0L;
        for (const double energy : per_state[i - 1]) {
            energy_sum += static_cast<long double>(energy);
        }
        const double mean_energy = static_cast<double>(
            energy_sum / static_cast<long double>(per_state[i - 1].size()));
        f[i] = f[i - 1] + (beta[i] - beta[i - 1]) * mean_energy;
        if (!std::isfinite(f[i])) {
            std::fill(f.begin(), f.end(), 0.0);
            return f;
        }
    }
    const double shift = f.front();
    for (auto& value : f) {
        value -= shift;
    }
    return f;
}

struct SolveResult {
    bool converged = false;
    bool used_bar = false;
    bool stalled = false;
    std::size_t iterations = 0;
    double residual = 0.0;
    double best_residual = std::numeric_limits<double>::infinity();
    double max_abs_residual = std::numeric_limits<double>::infinity();
    double fixed_point_step = std::numeric_limits<double>::infinity();
    double elapsed_seconds = 0.0;
    bool finite = true;
    std::string solver_mode{};
    std::vector<double> free_energies{};
    std::vector<double> log_denom{};
    std::vector<MbarConvergenceTrace> trace{};
};

void normalize_gauge(std::vector<double>& values) {
    if (values.empty()) {
        return;
    }
    const double shift = values.front();
    for (double& value : values) {
        value -= shift;
    }
}

struct ProblemEvaluation {
    bool finite = false;
    double residual_rel = std::numeric_limits<double>::infinity();
    double max_abs_residual = std::numeric_limits<double>::infinity();
    double fixed_point_step = std::numeric_limits<double>::infinity();
    std::vector<double> log_denom{};
    std::vector<double> fixed_update{};
};

[[nodiscard]] double inv_one_plus_exp(double value) {
    if (value >= 0.0) {
        const double exponential = std::exp(-value);
        return exponential / (1.0 + exponential);
    }
    const double exponential = std::exp(value);
    return 1.0 / (1.0 + exponential);
}

template <typename ReducedPotential>
[[nodiscard]] ProblemEvaluation evaluate_problem(
    const std::vector<std::size_t>& counts,
    const std::vector<double>& log_counts,
    std::size_t sample_count,
    const std::vector<double>& free_energies,
    const ReducedPotential& reduced_potential) {
    ProblemEvaluation evaluation;
    const std::size_t state_count = counts.size();
    if (state_count == 0U || sample_count == 0U ||
        log_counts.size() != state_count ||
        free_energies.size() != state_count ||
        !finite_vector(free_energies)) {
        return evaluation;
    }

    evaluation.log_denom.assign(sample_count, 0.0);
    for (std::size_t sample = 0; sample < sample_count; ++sample) {
        LogSumExpAccumulator accumulator;
        for (std::size_t state = 0; state < state_count; ++state) {
            accumulator.add(
                log_counts[state] +
                free_energies[state] -
                reduced_potential(state, sample));
        }
        evaluation.log_denom[sample] = accumulator.value();
        if (!std::isfinite(evaluation.log_denom[sample])) {
            return evaluation;
        }
    }

    long double total_count = 0.0L;
    for (const std::size_t count : counts) {
        total_count += static_cast<long double>(count);
    }
    if (total_count <= 0.0L) {
        return evaluation;
    }

    evaluation.fixed_update.assign(state_count, 0.0);
    evaluation.max_abs_residual = 0.0;
    for (std::size_t state = 0; state < state_count; ++state) {
        LogSumExpAccumulator accumulator;
        long double assigned = 0.0L;
        for (std::size_t sample = 0; sample < sample_count; ++sample) {
            const double log_base =
                -reduced_potential(state, sample) -
                evaluation.log_denom[sample];
            accumulator.add(log_base);
            if (counts[state] == 0U) {
                continue;
            }
            double log_weight =
                log_counts[state] +
                free_energies[state] -
                reduced_potential(state, sample) -
                evaluation.log_denom[sample];
            if (!std::isfinite(log_weight)) {
                return evaluation;
            }
            log_weight = std::min(0.0, log_weight);
            assigned += static_cast<long double>(std::exp(log_weight));
        }
        const double log_normalization = accumulator.value();
        if (!std::isfinite(log_normalization)) {
            return evaluation;
        }
        evaluation.fixed_update[state] = -log_normalization;
        if (counts[state] == 0U) {
            continue;
        }
        const long double residual =
            static_cast<long double>(counts[state]) - assigned;
        evaluation.max_abs_residual = std::max(
            evaluation.max_abs_residual,
            std::abs(static_cast<double>(residual)));
    }
    normalize_gauge(evaluation.fixed_update);
    if (!finite_vector(evaluation.fixed_update)) {
        return evaluation;
    }

    evaluation.fixed_point_step = 0.0;
    for (std::size_t state = 0; state < state_count; ++state) {
        evaluation.fixed_point_step = std::max(
            evaluation.fixed_point_step,
            std::abs(evaluation.fixed_update[state] - free_energies[state]));
    }
    evaluation.residual_rel = static_cast<double>(
        static_cast<long double>(evaluation.max_abs_residual) / total_count);
    evaluation.finite =
        std::isfinite(evaluation.residual_rel) &&
        std::isfinite(evaluation.max_abs_residual) &&
        std::isfinite(evaluation.fixed_point_step);
    return evaluation;
}

[[nodiscard]] double dot_product(
    const std::vector<double>& lhs,
    const std::vector<double>& rhs) {
    double value = 0.0;
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        value += lhs[i] * rhs[i];
    }
    return value;
}

[[nodiscard]] bool solve_linear_system(
    std::vector<std::vector<double>> matrix,
    std::vector<double> rhs,
    std::vector<double>& solution) {
    const std::size_t n = rhs.size();
    solution.assign(n, 0.0);
    for (std::size_t col = 0; col < n; ++col) {
        std::size_t pivot = col;
        double pivot_abs = std::abs(matrix[col][col]);
        for (std::size_t row = col + 1; row < n; ++row) {
            const double candidate = std::abs(matrix[row][col]);
            if (candidate > pivot_abs) {
                pivot = row;
                pivot_abs = candidate;
            }
        }
        if (pivot_abs < 1.0e-20) {
            return false;
        }
        if (pivot != col) {
            std::swap(matrix[pivot], matrix[col]);
            std::swap(rhs[pivot], rhs[col]);
        }
        const double scale = matrix[col][col];
        for (std::size_t c = col; c < n; ++c) {
            matrix[col][c] /= scale;
        }
        rhs[col] /= scale;
        for (std::size_t row = 0; row < n; ++row) {
            if (row == col) {
                continue;
            }
            const double factor = matrix[row][col];
            if (factor == 0.0) {
                continue;
            }
            for (std::size_t c = col; c < n; ++c) {
                matrix[row][c] -= factor * matrix[col][c];
            }
            rhs[row] -= factor * rhs[col];
        }
    }
    solution = std::move(rhs);
    return finite_vector(solution);
}

[[nodiscard]] bool make_diis_candidate(
    const std::vector<std::vector<double>>& fixed_history,
    const std::vector<std::vector<double>>& residual_history,
    std::vector<double>& candidate) {
    const std::size_t m = fixed_history.size();
    if (m < 2U || residual_history.size() != m) {
        return false;
    }
    std::vector<std::vector<double>> matrix(m + 1U, std::vector<double>(m + 1U, 0.0));
    std::vector<double> rhs(m + 1U, 0.0);
    rhs[m] = 1.0;
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < m; ++j) {
            matrix[i][j] = dot_product(residual_history[i], residual_history[j]);
        }
        matrix[i][i] += 1.0e-14;
        matrix[i][m] = 1.0;
        matrix[m][i] = 1.0;
    }
    std::vector<double> solution;
    if (!solve_linear_system(std::move(matrix), std::move(rhs), solution)) {
        return false;
    }
    candidate.assign(fixed_history.front().size(), 0.0);
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t k = 0; k < candidate.size(); ++k) {
            candidate[k] += solution[i] * fixed_history[i][k];
        }
    }
    normalize_gauge(candidate);
    return finite_vector(candidate);
}

template <typename ReducedPotential>
[[nodiscard]] bool solve_two_state_bar(
    const std::vector<std::size_t>& counts,
    std::size_t sample_count,
    const ReducedPotential& reduced_potential,
    double tolerance,
    std::size_t max_iterations,
    std::vector<double>& free_energies,
    std::size_t& iterations) {
    if (counts.size() != 2U || counts[0] == 0U || counts[1] == 0U || sample_count == 0U) {
        return false;
    }

    const double log_ratio =
        std::log(static_cast<double>(counts[0])) -
        std::log(static_cast<double>(counts[1]));
    double min_base = std::numeric_limits<double>::infinity();
    double max_base = -std::numeric_limits<double>::infinity();
    for (std::size_t sample = 0; sample < sample_count; ++sample) {
        const double base =
            log_ratio +
            reduced_potential(1U, sample) -
            reduced_potential(0U, sample);
        if (!std::isfinite(base)) {
            return false;
        }
        min_base = std::min(min_base, base);
        max_base = std::max(max_base, base);
    }

    double low = min_base - 64.0;
    double high = max_base + 64.0;
    if (!std::isfinite(low) || !std::isfinite(high)) {
        return false;
    }
    const long double total_count =
        static_cast<long double>(counts[0]) +
        static_cast<long double>(counts[1]);
    const auto residual_at = [&](double delta_f) {
        long double assigned_to_state1 = 0.0L;
        for (std::size_t sample = 0; sample < sample_count; ++sample) {
            const double argument =
                log_ratio +
                reduced_potential(1U, sample) -
                reduced_potential(0U, sample) -
                delta_f;
            assigned_to_state1 += static_cast<long double>(inv_one_plus_exp(argument));
        }
        return static_cast<double>(
            (static_cast<long double>(counts[1]) - assigned_to_state1) /
            total_count);
    };

    double low_residual = residual_at(low);
    double high_residual = residual_at(high);
    if (!std::isfinite(low_residual) || !std::isfinite(high_residual) ||
        low_residual < 0.0 || high_residual > 0.0) {
        return false;
    }

    double midpoint = 0.5 * (low + high);
    iterations = 0U;
    for (; iterations < max_iterations; ++iterations) {
        midpoint = low + 0.5 * (high - low);
        const double residual = residual_at(midpoint);
        if (!std::isfinite(residual)) {
            return false;
        }
        if (std::abs(residual) <= tolerance) {
            ++iterations;
            break;
        }
        if (residual > 0.0) {
            low = midpoint;
        } else {
            high = midpoint;
        }
    }

    free_energies = {0.0, midpoint};
    return finite_vector(free_energies);
}

template <typename ReducedPotential>
[[nodiscard]] SolveResult solve_problem(
    const std::vector<std::size_t>& counts,
    const std::vector<double>& log_counts,
    std::size_t sample_count,
    std::vector<double> initial_free_energies,
    const ReducedPotential& reduced_potential,
    const MbarOptions& options) {
    const auto begin = std::chrono::steady_clock::now();
    SolveResult result;
    result.free_energies = std::move(initial_free_energies);
    normalize_gauge(result.free_energies);
    result.solver_mode =
        options.acceleration_depth > 1U
            ? "residual_fixed_point+line_search+anderson_diis"
            : "residual_fixed_point+line_search";

    const std::size_t max_iterations = std::max<std::size_t>(1U, options.max_iterations);
    const double tolerance = options.tolerance > 0.0 ? options.tolerance : 1.0e-8;
    const std::size_t acceleration_depth = std::min<std::size_t>(
        std::max<std::size_t>(0U, options.acceleration_depth),
        counts.size() + 2U);

    if (counts.size() == 2U) {
        std::vector<double> bar_free;
        std::size_t bar_iterations = 0U;
        if (solve_two_state_bar(
                counts,
                sample_count,
                reduced_potential,
                tolerance,
                max_iterations,
                bar_free,
                bar_iterations)) {
            const auto evaluation = evaluate_problem(
                counts,
                log_counts,
                sample_count,
                bar_free,
                reduced_potential);
            result.used_bar = true;
            result.solver_mode = "bar";
            result.finite = evaluation.finite;
            result.converged = evaluation.finite && evaluation.residual_rel <= tolerance;
            result.iterations = bar_iterations;
            result.residual = evaluation.residual_rel;
            result.best_residual = evaluation.residual_rel;
            result.max_abs_residual = evaluation.max_abs_residual;
            result.fixed_point_step = evaluation.fixed_point_step;
            result.free_energies = std::move(bar_free);
            result.log_denom = evaluation.log_denom;
            if (options.write_trace) {
                result.trace.push_back(MbarConvergenceTrace{
                    result.iterations,
                    result.residual,
                    0.0,
                    1.0,
                    false,
                });
            }
            result.elapsed_seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
            return result;
        }
    }

    ProblemEvaluation current = evaluate_problem(
        counts,
        log_counts,
        sample_count,
        result.free_energies,
        reduced_potential);
    result.finite = current.finite;
    if (!current.finite) {
        result.elapsed_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        return result;
    }

    std::vector<double> best_free = result.free_energies;
    double best_residual = current.residual_rel;
    std::vector<std::vector<double>> fixed_history;
    std::vector<std::vector<double>> residual_history;
    fixed_history.reserve(acceleration_depth);
    residual_history.reserve(acceleration_depth);

    double previous_residual = std::numeric_limits<double>::quiet_NaN();
    for (std::size_t iteration = 0; iteration < max_iterations; ++iteration) {
        result.iterations = iteration + 1U;
        result.residual = current.residual_rel;
        if (current.residual_rel < best_residual) {
            best_free = result.free_energies;
            best_residual = current.residual_rel;
        }
        if (current.residual_rel <= tolerance) {
            if (options.write_trace) {
                result.trace.push_back(MbarConvergenceTrace{
                    iteration + 1U,
                    current.residual_rel,
                    std::isfinite(previous_residual) && previous_residual > 0.0
                        ? current.residual_rel / previous_residual
                        : 0.0,
                    0.0,
                    false,
                });
            }
            result.converged = true;
            break;
        }

        std::vector<double> residual_vector(current.fixed_update.size(), 0.0);
        for (std::size_t state = 0; state < current.fixed_update.size(); ++state) {
            residual_vector[state] =
                current.fixed_update[state] - result.free_energies[state];
        }
        if (acceleration_depth > 1U) {
            fixed_history.push_back(current.fixed_update);
            residual_history.push_back(residual_vector);
            if (fixed_history.size() > acceleration_depth) {
                fixed_history.erase(fixed_history.begin());
                residual_history.erase(residual_history.begin());
            }
        }

        std::vector<double> next;
        ProblemEvaluation next_evaluation;
        double accepted_scale = 0.0;
        bool accepted = false;
        bool accelerated = false;
        if (acceleration_depth > 1U && fixed_history.size() >= 2U && (iteration % 2U) == 1U) {
            std::vector<double> candidate;
            if (make_diis_candidate(fixed_history, residual_history, candidate)) {
                auto candidate_evaluation = evaluate_problem(
                    counts,
                    log_counts,
                    sample_count,
                    candidate,
                    reduced_potential);
                if (candidate_evaluation.finite &&
                    (candidate_evaluation.residual_rel < current.residual_rel ||
                     candidate_evaluation.residual_rel <= tolerance)) {
                    next = std::move(candidate);
                    next_evaluation = std::move(candidate_evaluation);
                    accepted_scale = 1.0;
                    accepted = true;
                    accelerated = true;
                }
            }
        }

        if (!accepted) {
            for (double scale = 1.0; scale >= (1.0 / 128.0); scale *= 0.5) {
                std::vector<double> candidate = result.free_energies;
                for (std::size_t state = 0; state < candidate.size(); ++state) {
                    candidate[state] += scale * residual_vector[state];
                }
                normalize_gauge(candidate);
                auto candidate_evaluation = evaluate_problem(
                    counts,
                    log_counts,
                    sample_count,
                    candidate,
                    reduced_potential);
                if (candidate_evaluation.finite &&
                    (candidate_evaluation.residual_rel < current.residual_rel ||
                     candidate_evaluation.residual_rel <= tolerance)) {
                    next = std::move(candidate);
                    next_evaluation = std::move(candidate_evaluation);
                    accepted_scale = scale;
                    accepted = true;
                    break;
                }
            }
        }

        if (options.write_trace) {
            result.trace.push_back(MbarConvergenceTrace{
                iteration + 1U,
                current.residual_rel,
                std::isfinite(previous_residual) && previous_residual > 0.0
                    ? current.residual_rel / previous_residual
                    : 0.0,
                accepted_scale,
                accelerated,
            });
        }
        previous_residual = current.residual_rel;
        if (!accepted) {
            result.stalled = true;
            break;
        }
        result.free_energies = std::move(next);
        current = std::move(next_evaluation);
        if (current.residual_rel < best_residual) {
            best_free = result.free_energies;
            best_residual = current.residual_rel;
        }
    }

    result.free_energies = std::move(best_free);
    const auto final_evaluation = evaluate_problem(
        counts,
        log_counts,
        sample_count,
        result.free_energies,
        reduced_potential);
    result.log_denom = final_evaluation.log_denom;
    result.finite = final_evaluation.finite;
    result.residual = final_evaluation.residual_rel;
    result.best_residual = final_evaluation.residual_rel;
    result.max_abs_residual = final_evaluation.max_abs_residual;
    result.fixed_point_step = final_evaluation.fixed_point_step;
    result.converged = result.finite && result.residual <= tolerance;
    result.elapsed_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    return result;
}

[[nodiscard]] SolveResult solve_mbar(const FlattenedSamples& data, const MbarOptions& options) {
    const auto reduced_potential = [&](std::size_t state, std::size_t sample) {
        return data.beta[state] * data.all_energies[sample];
    };
    return solve_problem(
        data.counts,
        data.log_counts,
        data.all_energies.size(),
        initialize_free_energies(data.beta, data.per_state),
        reduced_potential,
        options);
}

[[nodiscard]] std::vector<double> normalized_target_weights(
    const std::vector<double>& energies,
    const std::vector<double>& log_denom,
    double beta_target) {
    if (energies.empty() || energies.size() != log_denom.size() || !std::isfinite(beta_target)) {
        throw std::runtime_error("MBAR target weights received invalid dimensions or beta.");
    }
    std::vector<double> log_weights;
    log_weights.reserve(energies.size());
    for (std::size_t n = 0; n < energies.size(); ++n) {
        const double log_weight = -beta_target * energies[n] - log_denom[n];
        if (!std::isfinite(log_weight)) {
            throw std::runtime_error("MBAR target log weight is not finite.");
        }
        log_weights.push_back(log_weight);
    }
    const double max_log_weight = *std::max_element(log_weights.begin(), log_weights.end());
    if (!std::isfinite(max_log_weight)) {
        throw std::runtime_error("MBAR target log-weight normalization is not finite.");
    }
    std::vector<double> weights(log_weights.size(), 0.0);
    long double norm = 0.0L;
    for (std::size_t i = 0; i < log_weights.size(); ++i) {
        weights[i] = std::exp(log_weights[i] - max_log_weight);
        if (!std::isfinite(weights[i])) {
            throw std::runtime_error("MBAR target weight is not finite.");
        }
        norm += static_cast<long double>(weights[i]);
    }
    if (!(norm > 0.0L) || !std::isfinite(norm)) {
        throw std::runtime_error("MBAR target weights have zero or non-finite normalization.");
    }
    for (auto& weight : weights) {
        weight = static_cast<double>(static_cast<long double>(weight) / norm);
    }
    return weights;
}

[[nodiscard]] double effective_sample_size(const std::vector<double>& weights) {
    long double sum_sq = 0.0L;
    for (const double weight : weights) {
        sum_sq += static_cast<long double>(weight) * static_cast<long double>(weight);
    }
    return sum_sq <= 0.0L ? 0.0 : static_cast<double>(1.0L / sum_sq);
}

[[nodiscard]] std::vector<double> adjacent_overlap(
    const std::vector<double>& energies,
    const std::vector<double>& log_denom,
    const std::vector<double>& beta) {
    if (beta.size() < 2) {
        return {};
    }
    std::vector<double> overlap(beta.size() - 1, 0.0);
    for (std::size_t pair = 0; pair + 1 < beta.size(); ++pair) {
        const auto w0 = normalized_target_weights(energies, log_denom, beta[pair]);
        const auto w1 = normalized_target_weights(energies, log_denom, beta[pair + 1]);
        double value = 0.0;
        for (std::size_t n = 0; n < energies.size(); ++n) {
            value += std::min(w0[n], w1[n]);
        }
        overlap[pair] = value;
    }
    return overlap;
}

struct CurveSample {
    std::vector<double> temperatures{};
    std::vector<double> mean_energy{};
    std::vector<double> heat_capacity{};
};

[[nodiscard]] CurveSample compute_curve(
    const std::vector<double>& energies,
    const std::vector<double>& log_denom,
    const std::vector<double>& sampled_temperatures,
    double energy_shift_kjmol,
    std::size_t target_points) {
    const double min_temperature = *std::min_element(sampled_temperatures.begin(), sampled_temperatures.end());
    const double max_temperature = *std::max_element(sampled_temperatures.begin(), sampled_temperatures.end());

    CurveSample sample;
    sample.temperatures.reserve(target_points + sampled_temperatures.size());
    if (target_points <= 1) {
        sample.temperatures.push_back(min_temperature);
    } else {
        const double dt =
            (max_temperature - min_temperature) / static_cast<double>(target_points - 1);
        for (std::size_t i = 0; i < target_points; ++i) {
            sample.temperatures.push_back(min_temperature + dt * static_cast<double>(i));
        }
    }
    sample.temperatures.insert(
        sample.temperatures.end(),
        sampled_temperatures.begin(),
        sampled_temperatures.end());
    std::sort(sample.temperatures.begin(), sample.temperatures.end());
    sample.temperatures.erase(
        std::unique(sample.temperatures.begin(), sample.temperatures.end()),
        sample.temperatures.end());

    sample.mean_energy.resize(sample.temperatures.size(), 0.0);
    sample.heat_capacity.resize(sample.temperatures.size(), 0.0);
    for (std::size_t i = 0; i < sample.temperatures.size(); ++i) {
        const double beta_t = 1.0 / (kBoltzmann * sample.temperatures[i]);
        const auto weights = normalized_target_weights(energies, log_denom, beta_t);
        long double mean = 0.0L;
        for (std::size_t n = 0; n < energies.size(); ++n) {
            mean +=
                static_cast<long double>(weights[n]) *
                static_cast<long double>(energies[n]);
        }
        long double variance = 0.0L;
        for (std::size_t n = 0; n < energies.size(); ++n) {
            const long double delta =
                static_cast<long double>(energies[n]) - mean;
            variance += static_cast<long double>(weights[n]) * delta * delta;
        }
        sample.mean_energy[i] = static_cast<double>(
            mean + static_cast<long double>(energy_shift_kjmol));
        sample.heat_capacity[i] = static_cast<double>(
            variance *
            static_cast<long double>(kBoltzmann) *
            static_cast<long double>(beta_t) *
            static_cast<long double>(beta_t));
        if (!std::isfinite(sample.mean_energy[i]) ||
            !std::isfinite(sample.heat_capacity[i])) {
            throw std::runtime_error("MBAR observable curve contains a non-finite value.");
        }
    }
    return sample;
}

[[nodiscard]] std::size_t peak_index(const std::vector<double>& values) {
    return static_cast<std::size_t>(
        std::distance(values.begin(), std::max_element(values.begin(), values.end())));
}

[[nodiscard]] std::vector<MbarStateData> bootstrap_states(
    const std::vector<MbarStateData>& states,
    std::mt19937_64& rng) {
    std::vector<MbarStateData> boot = states;
    for (auto& state : boot) {
        std::uniform_int_distribution<std::size_t> distribution(
            0,
            state.energies_kjmol.size() - 1);
        std::vector<double> resampled;
        resampled.reserve(state.energies_kjmol.size());
        for (std::size_t i = 0; i < state.energies_kjmol.size(); ++i) {
            resampled.push_back(state.energies_kjmol[distribution(rng)]);
        }
        state.energies_kjmol = std::move(resampled);
    }
    return boot;
}

[[nodiscard]] std::vector<double> curve_stddev(
    const std::vector<double>& sum,
    const std::vector<double>& sum_sq,
    std::size_t count) {
    std::vector<double> stddev(sum.size(), 0.0);
    if (count == 0) {
        return stddev;
    }
    for (std::size_t i = 0; i < sum.size(); ++i) {
        const double mean = sum[i] / static_cast<double>(count);
        double variance = sum_sq[i] / static_cast<double>(count) - mean * mean;
        if (variance < 0.0) {
            variance = 0.0;
        }
        stddev[i] = std::sqrt(variance);
    }
    return stddev;
}

[[nodiscard]] std::vector<double> normalized_matrix_weights(
    const std::vector<MbarMatrixSample>& samples,
    const std::vector<double>& log_denom,
    std::size_t target_state) {
    if (samples.empty() || samples.size() != log_denom.size()) {
        throw std::runtime_error("Matrix MBAR target weights received invalid dimensions.");
    }
    std::vector<double> log_weights(samples.size(), 0.0);
    for (std::size_t n = 0; n < samples.size(); ++n) {
        if (target_state >= samples[n].reduced_potential_by_state.size()) {
            throw std::runtime_error("Matrix MBAR target state is out of range.");
        }
        log_weights[n] = -samples[n].reduced_potential_by_state[target_state] - log_denom[n];
        if (!std::isfinite(log_weights[n])) {
            throw std::runtime_error("Matrix MBAR target log weight is not finite.");
        }
    }
    const double max_log_weight = *std::max_element(log_weights.begin(), log_weights.end());
    std::vector<double> weights(log_weights.size(), 0.0);
    long double norm = 0.0L;
    for (std::size_t n = 0; n < log_weights.size(); ++n) {
        weights[n] = std::exp(log_weights[n] - max_log_weight);
        if (!std::isfinite(weights[n])) {
            throw std::runtime_error("Matrix MBAR target weight is not finite.");
        }
        norm += static_cast<long double>(weights[n]);
    }
    if (!(norm > 0.0L) || !std::isfinite(norm)) {
        throw std::runtime_error("Matrix MBAR target weights have zero or non-finite normalization.");
    }
    for (auto& weight : weights) {
        weight = static_cast<double>(static_cast<long double>(weight) / norm);
    }
    return weights;
}

}  // namespace

MbarResult run_mbar(
    const std::vector<MbarStateData>& states,
    const MbarOptions& options) {
    const auto data = flatten_states(states);
    const auto solve = solve_mbar(data, options);

    MbarResult result;
    result.converged = solve.converged;
    result.used_bar = solve.used_bar;
    result.stalled = solve.stalled;
    result.finite = solve.finite;
    result.iterations = solve.iterations;
    result.max_iterations = std::max<std::size_t>(1U, options.max_iterations);
    result.acceleration_depth = options.acceleration_depth;
    result.residual = solve.residual;
    result.best_residual = solve.best_residual;
    result.max_abs_residual = solve.max_abs_residual;
    result.fixed_point_step = solve.fixed_point_step;
    result.tolerance = options.tolerance > 0.0 ? options.tolerance : 1.0e-8;
    result.elapsed_seconds = solve.elapsed_seconds;
    result.solver_mode = solve.solver_mode;
    result.convergence_trace = solve.trace;
    result.sample_counts = data.counts;
    result.reduced_free_energies = solve.free_energies;
    result.sampled_temperatures_k.reserve(states.size());
    for (const auto& state : states) {
        result.sampled_temperatures_k.push_back(state.temperature_k);
    }
    if (!solve.finite || !finite_vector(solve.free_energies) ||
        solve.log_denom.size() != data.all_energies.size() ||
        !finite_vector(solve.log_denom)) {
        throw std::runtime_error("MBAR solver failed to produce a finite state; observable outputs were not written.");
    }

    const auto curve = compute_curve(
        data.all_energies,
        solve.log_denom,
        result.sampled_temperatures_k,
        data.energy_shift_kjmol,
        std::max<std::size_t>(2, options.target_points));
    result.target_temperatures_k = curve.temperatures;
    result.mean_energy_kjmol = curve.mean_energy;
    result.heat_capacity_kjmol_per_k = curve.heat_capacity;
    result.energy_stddev_kjmol.assign(curve.mean_energy.size(), 0.0);
    result.heat_capacity_stddev_kjmol_per_k.assign(curve.heat_capacity.size(), 0.0);

    for (const double beta : data.beta) {
        const auto weights = normalized_target_weights(data.all_energies, solve.log_denom, beta);
        result.ess.push_back(effective_sample_size(weights));
    }
    result.adjacent_overlap = adjacent_overlap(data.all_energies, solve.log_denom, data.beta);
    result.min_adjacent_overlap = result.adjacent_overlap.empty()
        ? 1.0
        : *std::min_element(result.adjacent_overlap.begin(), result.adjacent_overlap.end());
    result.insufficient_overlap = result.min_adjacent_overlap < 1.0e-3;

    const std::size_t peak = peak_index(result.heat_capacity_kjmol_per_k);
    result.peak_temperature_k = result.target_temperatures_k[peak];
    result.peak_heat_capacity_kjmol_per_k = result.heat_capacity_kjmol_per_k[peak];

    if (options.bootstraps > 0) {
        std::mt19937_64 rng(0xC0FFEEULL);
        std::vector<double> sum_energy(result.target_temperatures_k.size(), 0.0);
        std::vector<double> sum_energy_sq(result.target_temperatures_k.size(), 0.0);
        std::vector<double> sum_cv(result.target_temperatures_k.size(), 0.0);
        std::vector<double> sum_cv_sq(result.target_temperatures_k.size(), 0.0);
        std::vector<double> peak_temperatures;
        peak_temperatures.reserve(options.bootstraps);

        for (std::size_t bootstrap = 0; bootstrap < options.bootstraps; ++bootstrap) {
            const auto boot_states = bootstrap_states(states, rng);
            const auto boot_data = flatten_states(boot_states);
            MbarOptions boot_options = options;
            boot_options.write_trace = false;
            const auto boot_solve = solve_mbar(boot_data, boot_options);
            if (!boot_solve.finite || !boot_solve.converged ||
                boot_solve.log_denom.size() != boot_data.all_energies.size() ||
                !finite_vector(boot_solve.log_denom)) {
                ++result.bootstraps_skipped;
                continue;
            }
            const auto boot_curve = compute_curve(
                boot_data.all_energies,
                boot_solve.log_denom,
                result.sampled_temperatures_k,
                boot_data.energy_shift_kjmol,
                std::max<std::size_t>(2, options.target_points));
            for (std::size_t i = 0; i < boot_curve.temperatures.size(); ++i) {
                sum_energy[i] += boot_curve.mean_energy[i];
                sum_energy_sq[i] += boot_curve.mean_energy[i] * boot_curve.mean_energy[i];
                sum_cv[i] += boot_curve.heat_capacity[i];
                sum_cv_sq[i] += boot_curve.heat_capacity[i] * boot_curve.heat_capacity[i];
            }
            peak_temperatures.push_back(
                boot_curve.temperatures[peak_index(boot_curve.heat_capacity)]);
            ++result.bootstraps_completed;
        }

        result.energy_stddev_kjmol = curve_stddev(
            sum_energy,
            sum_energy_sq,
            result.bootstraps_completed);
        result.heat_capacity_stddev_kjmol_per_k = curve_stddev(
            sum_cv,
            sum_cv_sq,
            result.bootstraps_completed);
        if (!peak_temperatures.empty()) {
            const double mean_peak = std::accumulate(
                peak_temperatures.begin(),
                peak_temperatures.end(),
                0.0) / static_cast<double>(peak_temperatures.size());
            double variance = 0.0;
            for (const double value : peak_temperatures) {
                const double delta = value - mean_peak;
                variance += delta * delta;
            }
            variance /= static_cast<double>(peak_temperatures.size());
            result.peak_temperature_std_k = std::sqrt(variance);
        }
    }

    return result;
}

MbarMatrixResult run_mbar_matrix(
    const MbarMatrixInput& input,
    const MbarOptions& options) {
    const std::size_t state_count = input.states.size();
    if (state_count < 2U) {
        throw std::runtime_error("Matrix MBAR requires at least two thermodynamic states.");
    }
    if (input.samples.empty()) {
        throw std::runtime_error("Matrix MBAR requires at least one reduced-potential sample.");
    }

    const std::size_t stride = std::max<std::size_t>(1U, options.stride);
    std::vector<MbarMatrixSample> samples;
    samples.reserve((input.samples.size() + stride - 1U) / stride);
    std::vector<std::size_t> counts(state_count, 0U);
    for (std::size_t index = 0; index < input.samples.size(); index += stride) {
        const auto& sample = input.samples[index];
        if (sample.sampled_state >= state_count) {
            throw std::runtime_error("Matrix MBAR sample state index is out of range.");
        }
        if (sample.reduced_potential_by_state.size() != state_count) {
            throw std::runtime_error("Matrix MBAR sample does not contain all target states.");
        }
        for (const double value : sample.reduced_potential_by_state) {
            if (!std::isfinite(value)) {
                throw std::runtime_error("Matrix MBAR reduced potentials must be finite.");
            }
        }
        samples.push_back(sample);
        ++counts[sample.sampled_state];
    }
    if (samples.empty()) {
        throw std::runtime_error("Matrix MBAR stride removed all samples.");
    }

    MbarMatrixResult result;
    result.sample_counts = counts;
    result.max_iterations = std::max<std::size_t>(1U, options.max_iterations);
    result.tolerance = options.tolerance > 0.0 ? options.tolerance : 1.0e-8;

    const bool missing_sampled_state = std::any_of(
        counts.begin(),
        counts.end(),
        [](std::size_t count) { return count == 0U; });
    if (missing_sampled_state) {
        result.converged = false;
        result.finite = true;
        result.stalled = true;
        result.insufficient_overlap = true;
        result.residual = 1.0;
        result.best_residual = 1.0;
        result.max_abs_residual = static_cast<double>(samples.size());
        result.fixed_point_step = 1.0;
        result.min_adjacent_overlap = 0.0;
        result.solver_mode = "unavailable_missing_sampled_state";
        return result;
    }

    std::vector<double> log_counts(state_count, 0.0);
    for (std::size_t state = 0; state < state_count; ++state) {
        log_counts[state] = std::log(static_cast<double>(counts[state]));
    }

    const auto reduced_potential = [&](std::size_t state, std::size_t sample) {
        return samples[sample].reduced_potential_by_state[state];
    };
    const auto solve = solve_problem(
        counts,
        log_counts,
        samples.size(),
        std::vector<double>(state_count, 0.0),
        reduced_potential,
        options);
    result.converged = solve.converged;
    result.finite = solve.finite;
    result.used_bar = solve.used_bar;
    result.stalled = solve.stalled;
    result.iterations = solve.iterations;
    result.residual = std::isfinite(solve.residual) ? solve.residual : 1.0;
    result.best_residual =
        std::isfinite(solve.best_residual) ? solve.best_residual : result.residual;
    result.max_abs_residual =
        std::isfinite(solve.max_abs_residual)
            ? solve.max_abs_residual
            : static_cast<double>(samples.size());
    result.fixed_point_step =
        std::isfinite(solve.fixed_point_step) ? solve.fixed_point_step : 1.0;
    result.solver_mode = solve.solver_mode;
    if (!solve.finite || solve.free_energies.size() != state_count ||
        solve.log_denom.size() != samples.size() ||
        !finite_vector(solve.free_energies) ||
        !finite_vector(solve.log_denom)) {
        result.converged = false;
        result.finite = false;
        result.stalled = true;
        result.reduced_free_energies.clear();
        return result;
    }
    result.reduced_free_energies = solve.free_energies;

    result.reference_beta_mol_per_kj = input.states.front().beta_mol_per_kj;
    if (result.reference_beta_mol_per_kj <= 0.0 && input.states.front().temperature_k > 0.0) {
        result.reference_beta_mol_per_kj = 1.0 / (kBoltzmann * input.states.front().temperature_k);
    }
    result.delta_f_from_state0.resize(state_count, 0.0);
    result.delta_g_from_state0_kjmol.resize(state_count, 0.0);
    for (std::size_t state = 0; state < state_count; ++state) {
        result.delta_f_from_state0[state] =
            result.reduced_free_energies[state] - result.reduced_free_energies.front();
        result.delta_g_from_state0_kjmol[state] =
            result.reference_beta_mol_per_kj > 0.0
                ? result.delta_f_from_state0[state] / result.reference_beta_mol_per_kj
                : result.delta_f_from_state0[state];
    }

    std::vector<std::vector<double>> target_weights;
    target_weights.reserve(state_count);
    result.ess.reserve(state_count);
    for (std::size_t state = 0; state < state_count; ++state) {
        target_weights.push_back(normalized_matrix_weights(samples, solve.log_denom, state));
        result.ess.push_back(effective_sample_size(target_weights.back()));
    }

    result.overlap_matrix.assign(state_count, std::vector<double>(state_count, 0.0));
    for (std::size_t i = 0; i < state_count; ++i) {
        for (std::size_t j = 0; j < state_count; ++j) {
            double overlap = 0.0;
            for (std::size_t n = 0; n < samples.size(); ++n) {
                overlap += std::min(target_weights[i][n], target_weights[j][n]);
            }
            result.overlap_matrix[i][j] = overlap;
        }
    }
    if (state_count > 1U) {
        result.adjacent_overlap.reserve(state_count - 1U);
        for (std::size_t state = 0; state + 1U < state_count; ++state) {
            result.adjacent_overlap.push_back(result.overlap_matrix[state][state + 1U]);
        }
        result.min_adjacent_overlap =
            *std::min_element(result.adjacent_overlap.begin(), result.adjacent_overlap.end());
    } else {
        result.min_adjacent_overlap = 1.0;
    }
    result.insufficient_overlap = result.min_adjacent_overlap < 1.0e-3;
    return result;
}

void write_mbar_outputs(
    const std::filesystem::path& output_dir,
    const MbarResult& result) {
    std::filesystem::create_directories(output_dir);

    {
        std::ofstream output(output_dir / "mbar_cv.dat", std::ios::out | std::ios::trunc);
        if (!output.is_open()) {
            throw std::runtime_error("Unable to open mbar_cv.dat for writing.");
        }
        output << "# T(K) <E>(kJ/mol) StdDev_E Cv(kJ/mol/K) StdDev_Cv\n";
        for (std::size_t i = 0; i < result.target_temperatures_k.size(); ++i) {
            output << std::setprecision(17)
                   << result.target_temperatures_k[i] << ' '
                   << result.mean_energy_kjmol[i] << ' '
                   << result.energy_stddev_kjmol[i] << ' '
                   << result.heat_capacity_kjmol_per_k[i] << ' '
                   << result.heat_capacity_stddev_kjmol_per_k[i] << '\n';
        }
    }

    {
        std::ofstream output(output_dir / "mbar_log.txt", std::ios::out | std::ios::trunc);
        if (!output.is_open()) {
            throw std::runtime_error("Unable to open mbar_log.txt for writing.");
        }
        output << "PROMETHEUS MBAR\n";
        output << "converged=" << (result.converged ? "yes" : "no") << '\n';
        output << "finite=" << (result.finite ? "yes" : "no") << '\n';
        output << "used_bar=" << (result.used_bar ? "yes" : "no") << '\n';
        output << "stalled=" << (result.stalled ? "yes" : "no") << '\n';
        output << "solver_mode=" << result.solver_mode << '\n';
        output << "residual_definition=max_abs_Nk_minus_sum_Wnk_over_total_samples\n";
        output << "iterations=" << result.iterations << '\n';
        output << "max_iterations=" << result.max_iterations << '\n';
        output << "tolerance=" << std::setprecision(17) << result.tolerance << '\n';
        output << "residual=" << std::setprecision(17) << result.residual << '\n';
        output << "best_residual=" << std::setprecision(17) << result.best_residual << '\n';
        output << "max_abs_residual=" << std::setprecision(17) << result.max_abs_residual << '\n';
        output << "fixed_point_step=" << std::setprecision(17) << result.fixed_point_step << '\n';
        output << "bootstraps_completed=" << result.bootstraps_completed << '\n';
        output << "bootstraps_skipped=" << result.bootstraps_skipped << '\n';
        output << "elapsed_seconds=" << std::setprecision(17) << result.elapsed_seconds << '\n';
        output << "min_adjacent_overlap=" << std::setprecision(17) << result.min_adjacent_overlap << '\n';
        output << "peak_temperature_k=" << std::setprecision(17) << result.peak_temperature_k << '\n';
        output << "peak_heat_capacity_kjmol_per_k=" << std::setprecision(17)
               << result.peak_heat_capacity_kjmol_per_k << '\n';
    }

    {
        std::ofstream output(output_dir / "mbar_diagnostics.json", std::ios::out | std::ios::trunc);
        if (!output.is_open()) {
            throw std::runtime_error("Unable to open mbar_diagnostics.json for writing.");
        }
        output << "{\n";
        output << "  \"format\": \"PROMETHEUS_MBAR_DIAGNOSTICS\",\n";
        output << "  \"converged\": " << (result.converged ? "true" : "false") << ",\n";
        output << "  \"used_bar\": " << (result.used_bar ? "true" : "false") << ",\n";
        output << "  \"insufficient_overlap\": " << (result.insufficient_overlap ? "true" : "false") << ",\n";
        output << "  \"stalled\": " << (result.stalled ? "true" : "false") << ",\n";
        output << "  \"finite\": " << (result.finite ? "true" : "false") << ",\n";
        output << "  \"solver_mode\": \"" << result.solver_mode << "\",\n";
        output << "  \"residual_definition\": "
                  "\"max_abs_Nk_minus_sum_Wnk_over_total_samples\",\n";
        output << "  \"iterations\": " << result.iterations << ",\n";
        output << "  \"max_iterations\": " << result.max_iterations << ",\n";
        output << "  \"tolerance\": " << std::setprecision(17) << result.tolerance << ",\n";
        output << "  \"acceleration_depth\": " << result.acceleration_depth << ",\n";
        output << "  \"residual\": " << std::setprecision(17) << result.residual << ",\n";
        output << "  \"best_residual\": " << std::setprecision(17) << result.best_residual << ",\n";
        output << "  \"max_abs_residual\": " << std::setprecision(17)
               << result.max_abs_residual << ",\n";
        output << "  \"fixed_point_step\": " << std::setprecision(17)
               << result.fixed_point_step << ",\n";
        output << "  \"bootstraps_completed\": " << result.bootstraps_completed << ",\n";
        output << "  \"bootstraps_skipped\": " << result.bootstraps_skipped << ",\n";
        output << "  \"elapsed_seconds\": " << std::setprecision(17) << result.elapsed_seconds << ",\n";
        output << "  \"min_adjacent_overlap\": " << std::setprecision(17)
               << result.min_adjacent_overlap << ",\n";
        output << "  \"peak_temperature_k\": " << std::setprecision(17) << result.peak_temperature_k << ",\n";
        output << "  \"peak_heat_capacity_kjmol_per_k\": " << std::setprecision(17)
               << result.peak_heat_capacity_kjmol_per_k << ",\n";
        output << "  \"peak_temperature_std_k\": " << std::setprecision(17)
               << result.peak_temperature_std_k << ",\n";
        output << "  \"sampled_temperatures_k\": [";
        for (std::size_t i = 0; i < result.sampled_temperatures_k.size(); ++i) {
            if (i != 0) {
                output << ", ";
            }
            output << std::setprecision(17) << result.sampled_temperatures_k[i];
        }
        output << "],\n";
        output << "  \"sample_counts\": [";
        for (std::size_t i = 0; i < result.sample_counts.size(); ++i) {
            if (i != 0) {
                output << ", ";
            }
            output << result.sample_counts[i];
        }
        output << "],\n";
        output << "  \"ess\": [";
        for (std::size_t i = 0; i < result.ess.size(); ++i) {
            if (i != 0) {
                output << ", ";
            }
            output << std::setprecision(17) << result.ess[i];
        }
        output << "],\n";
        output << "  \"adjacent_overlap\": [";
        for (std::size_t i = 0; i < result.adjacent_overlap.size(); ++i) {
            if (i != 0) {
                output << ", ";
            }
            output << std::setprecision(17) << result.adjacent_overlap[i];
        }
        output << "]\n";
        output << "}\n";
    }

    if (!result.convergence_trace.empty()) {
        std::ofstream output(output_dir / "mbar_convergence_trace.csv", std::ios::out | std::ios::trunc);
        if (!output.is_open()) {
            throw std::runtime_error("Unable to open mbar_convergence_trace.csv for writing.");
        }
        output << "iteration,residual,residual_ratio,damping,accelerated\n";
        for (const auto& row : result.convergence_trace) {
            output << row.iteration << ','
                   << std::setprecision(17) << row.residual << ','
                   << std::setprecision(17) << row.residual_ratio << ','
                   << std::setprecision(17) << row.damping << ','
                   << (row.accelerated ? "true" : "false") << '\n';
        }
    }
}

}  // namespace hpcmd::analysis
