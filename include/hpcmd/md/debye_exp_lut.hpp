#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>

#include "hpcmd/core/run_config.hpp"

namespace hpcmd::md {

class DebyeExpLut {
public:
    void reset(double screening_length_nm, double min_r_nm, double max_r_nm) {
        screening_length_nm_ = screening_length_nm;
        min_r_nm_ = min_r_nm;
        max_r_nm_ = std::max(max_r_nm, min_r_nm + 1.0e-6);
        inv_step_nm_ = static_cast<double>(values_.size() - 1U) / (max_r_nm_ - min_r_nm_);
        for (std::size_t index = 0; index < values_.size(); ++index) {
            const double r =
                min_r_nm_ + static_cast<double>(index) / inv_step_nm_;
            values_[index] = std::exp(-r / screening_length_nm_);
        }
        valid_ = screening_length_nm_ > 0.0;
    }

    [[nodiscard]] bool matches(
        double screening_length_nm,
        double min_r_nm,
        double max_r_nm) const noexcept {
        return valid_ &&
               std::abs(screening_length_nm_ - screening_length_nm) <= 1.0e-12 &&
               std::abs(min_r_nm_ - min_r_nm) <= 1.0e-12 &&
               std::abs(max_r_nm_ - max_r_nm) <= 1.0e-12;
    }

    [[nodiscard]] double evaluate(double r_nm) const noexcept {
        if (!valid_) {
            return 0.0;
        }
        const double clamped = std::clamp(r_nm, min_r_nm_, max_r_nm_);
        const double scaled = (clamped - min_r_nm_) * inv_step_nm_;
        const auto index = static_cast<std::size_t>(scaled);
        if (index + 1U >= values_.size()) {
            return values_.back();
        }
        const double t = scaled - static_cast<double>(index);
        return values_[index] + t * (values_[index + 1U] - values_[index]);
    }

private:
    static constexpr std::size_t kBins = 16384;
    std::array<double, kBins + 1U> values_{};
    double screening_length_nm_ = 0.0;
    double min_r_nm_ = 0.0;
    double max_r_nm_ = 0.0;
    double inv_step_nm_ = 0.0;
    bool valid_ = false;
};

// For U = exp(-r/lambda)/r: energy_base = U and force_over_r_base = (dU/dr)/r, so the
// kernels get the force on particle i as force_over_r_base * (r_j - r_i), unnormalized.
struct DebyeKernelValue {
    double energy_base = 0.0;
    double force_over_r_base = 0.0;
};

class DebyeR2ForceTable {
public:
    void reset(double screening_length_nm, double min_r_nm, double max_r_nm) {
        screening_length_nm_ = screening_length_nm;
        min_r2_nm2_ = min_r_nm * min_r_nm;
        const double max_r = std::max(max_r_nm, min_r_nm + 1.0e-6);
        max_r2_nm2_ = max_r * max_r;
        inv_step_r2_ =
            static_cast<double>(energy_base_.size() - 1U) /
            std::max(1.0e-12, max_r2_nm2_ - min_r2_nm2_);
        const double inverse_screening = screening_length_nm_ > 0.0
            ? 1.0 / screening_length_nm_
            : 0.0;
        for (std::size_t index = 0; index < energy_base_.size(); ++index) {
            const double r2 =
                min_r2_nm2_ + static_cast<double>(index) / inv_step_r2_;
            const double r = std::sqrt(std::max(r2, min_r2_nm2_));
            const double inverse_r = 1.0 / r;
            const double exp_term = std::exp(-r * inverse_screening);
            energy_base_[index] = exp_term * inverse_r;
            force_over_r_base_[index] =
                -exp_term * inverse_r * inverse_r * (inverse_screening + inverse_r);
        }
        valid_ = screening_length_nm_ > 0.0;
    }

    [[nodiscard]] bool matches(
        double screening_length_nm,
        double min_r_nm,
        double max_r_nm) const noexcept {
        const double min_r2 = min_r_nm * min_r_nm;
        const double max_r = std::max(max_r_nm, min_r_nm + 1.0e-6);
        const double max_r2 = max_r * max_r;
        return valid_ &&
               std::abs(screening_length_nm_ - screening_length_nm) <= 1.0e-12 &&
               std::abs(min_r2_nm2_ - min_r2) <= 1.0e-12 &&
               std::abs(max_r2_nm2_ - max_r2) <= 1.0e-12;
    }

    [[nodiscard]] DebyeKernelValue evaluate_r2(double safe_r2_nm2) const noexcept {
        if (!valid_) {
            return DebyeKernelValue{};
        }
        const double clamped = std::clamp(safe_r2_nm2, min_r2_nm2_, max_r2_nm2_);
        const double scaled = (clamped - min_r2_nm2_) * inv_step_r2_;
        const auto index = static_cast<std::size_t>(scaled);
        if (index + 1U >= energy_base_.size()) {
            return DebyeKernelValue{energy_base_.back(), force_over_r_base_.back()};
        }
        const double t = scaled - static_cast<double>(index);
        return DebyeKernelValue{
            energy_base_[index] + t * (energy_base_[index + 1U] - energy_base_[index]),
            force_over_r_base_[index] +
                t * (force_over_r_base_[index + 1U] - force_over_r_base_[index])};
    }

    [[nodiscard]] static constexpr std::size_t bins() noexcept {
        return kBins;
    }

private:
    static constexpr std::size_t kBins = 65536;
    std::array<double, kBins + 1U> energy_base_{};
    std::array<double, kBins + 1U> force_over_r_base_{};
    double screening_length_nm_ = 0.0;
    double min_r2_nm2_ = 0.0;
    double max_r2_nm2_ = 0.0;
    double inv_step_r2_ = 0.0;
    bool valid_ = false;
};

struct DebyeKernelContext {
    hpcmd::core::DebyeExpMode resolved_mode = hpcmd::core::DebyeExpMode::kStd;
    const DebyeR2ForceTable* table = nullptr;
    double screening_length_nm = 0.0;
    double min_r2_nm2 = 0.0;
    double max_r2_nm2 = 0.0;
    std::size_t table_bins = 0;

    [[nodiscard]] DebyeKernelValue evaluate_r2(double safe_r2_nm2) const noexcept {
        if (table != nullptr) {
            return table->evaluate_r2(safe_r2_nm2);
        }
        if (screening_length_nm <= 0.0) {
            return DebyeKernelValue{};
        }
        const double clamped = std::clamp(safe_r2_nm2, min_r2_nm2, max_r2_nm2);
        const double r = std::sqrt(std::max(clamped, min_r2_nm2));
        const double inverse_r = 1.0 / r;
        const double inverse_screening = 1.0 / screening_length_nm;
        const double exp_term = std::exp(-r * inverse_screening);
        return DebyeKernelValue{
            exp_term * inverse_r,
            -exp_term * inverse_r * inverse_r * (inverse_screening + inverse_r)};
    }
};

[[nodiscard]] inline std::atomic<int>& debye_exp_mode_storage() noexcept {
    static std::atomic<int> mode{
        static_cast<int>(hpcmd::core::DebyeExpMode::kStd)};
    return mode;
}

inline void set_debye_exp_mode(hpcmd::core::DebyeExpMode mode) noexcept {
    debye_exp_mode_storage().store(static_cast<int>(mode), std::memory_order_relaxed);
}

[[nodiscard]] inline hpcmd::core::DebyeExpMode debye_exp_mode() noexcept {
    return static_cast<hpcmd::core::DebyeExpMode>(
        debye_exp_mode_storage().load(std::memory_order_relaxed));
}

[[nodiscard]] inline const char* debye_exp_mode_name(
    hpcmd::core::DebyeExpMode mode) noexcept {
    switch (mode) {
    case hpcmd::core::DebyeExpMode::kStd:
        return "std";
    case hpcmd::core::DebyeExpMode::kLut:
        return "lut";
    case hpcmd::core::DebyeExpMode::kAuto:
    default:
        return "auto";
    }
}

[[nodiscard]] inline hpcmd::core::DebyeExpMode resolved_debye_exp_mode() noexcept {
    const hpcmd::core::DebyeExpMode mode = debye_exp_mode();
    return mode == hpcmd::core::DebyeExpMode::kAuto
        ? hpcmd::core::DebyeExpMode::kLut
        : mode;
}

[[nodiscard]] inline DebyeKernelContext make_debye_kernel_context(
    double screening_length_nm,
    double min_r_nm,
    double max_r_nm) {
    DebyeKernelContext context;
    context.screening_length_nm = screening_length_nm;
    context.min_r2_nm2 = min_r_nm * min_r_nm;
    const double max_r = std::max(max_r_nm, min_r_nm + 1.0e-6);
    context.max_r2_nm2 = max_r * max_r;
    context.resolved_mode = resolved_debye_exp_mode();
    if (screening_length_nm <= 0.0) {
        return context;
    }
    if (context.resolved_mode == hpcmd::core::DebyeExpMode::kStd) {
        return context;
    }
    thread_local DebyeR2ForceTable table;
    if (!table.matches(screening_length_nm, min_r_nm, max_r_nm)) {
        table.reset(screening_length_nm, min_r_nm, max_r_nm);
    }
    context.table = &table;
    context.table_bins = DebyeR2ForceTable::bins();
    return context;
}

[[nodiscard]] inline double fast_debye_exp(
    double r_nm,
    double screening_length_nm,
    double min_r_nm,
    double max_r_nm) {
    if (screening_length_nm <= 0.0) {
        return 0.0;
    }
    if (resolved_debye_exp_mode() == hpcmd::core::DebyeExpMode::kStd) {
        return std::exp(-r_nm / screening_length_nm);
    }
    thread_local DebyeExpLut lut;
    if (!lut.matches(screening_length_nm, min_r_nm, max_r_nm)) {
        lut.reset(screening_length_nm, min_r_nm, max_r_nm);
    }
    return lut.evaluate(r_nm);
}

}  // namespace hpcmd::md
