#include "hpcmd/md/abf.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace hpcmd::md {
namespace {

[[nodiscard]] std::size_t compute_bin_count(const hpcmd::core::AbfConfig& config) {
    if (!std::isfinite(config.min_nm) || !std::isfinite(config.max_nm) ||
        !std::isfinite(config.bin_width_nm)) {
        throw std::runtime_error("ABF range and bin width must be finite.");
    }
    if (config.max_nm <= config.min_nm) {
        throw std::runtime_error("ABF max must be greater than min.");
    }
    if (config.bin_width_nm <= 0.0) {
        throw std::runtime_error("ABF bin width must be positive.");
    }
    const double span = config.max_nm - config.min_nm;
    const auto bins = static_cast<std::size_t>(std::ceil(span / config.bin_width_nm));
    if (bins == 0U) {
        throw std::runtime_error("ABF bin count must be nonzero.");
    }
    return bins;
}

[[nodiscard]] double clamp_force(double value, double cap) noexcept {
    if (cap <= 0.0) {
        return value;
    }
    return std::clamp(value, -cap, cap);
}

}  // namespace

AbfState AbfState::from_config(const hpcmd::core::AbfConfig& config) {
    return AbfState(config);
}

AbfState::AbfState(const hpcmd::core::AbfConfig& config)
    : config_(config) {
    const std::size_t bins = compute_bin_count(config_);
    bins_.resize(bins);
    for (std::size_t i = 0; i < bins_.size(); ++i) {
        const double min_nm = config_.min_nm + static_cast<double>(i) * config_.bin_width_nm;
        bins_[i].bin_index = i;
        bins_[i].min_nm = min_nm;
        bins_[i].max_nm = std::min(config_.max_nm, min_nm + config_.bin_width_nm);
        bins_[i].center_nm = 0.5 * (bins_[i].min_nm + bins_[i].max_nm);
    }
}

std::size_t AbfState::bin_count() const noexcept {
    return bins_.size();
}

std::size_t AbfState::total_samples() const noexcept {
    return total_samples_;
}

std::size_t AbfState::out_of_range_samples() const noexcept {
    return out_of_range_samples_;
}

const hpcmd::core::AbfConfig& AbfState::config() const noexcept {
    return config_;
}

AbfUpdate AbfState::observe_sample(
    double cv_value_nm,
    double physical_generalized_force_kjmol_per_nm) {
    ++total_samples_;
    AbfUpdate update;
    update.total_samples = total_samples_;

    if (cv_value_nm < config_.min_nm || cv_value_nm >= config_.max_nm ||
        !std::isfinite(cv_value_nm) || !std::isfinite(physical_generalized_force_kjmol_per_nm)) {
        ++out_of_range_samples_;
        update.out_of_range_samples = out_of_range_samples_;
        return update;
    }

    const auto bin = static_cast<std::size_t>((cv_value_nm - config_.min_nm) / config_.bin_width_nm);
    const std::size_t bin_index = std::min(bin, bins_.size() - 1U);
    AbfBinSnapshot& snapshot = bins_[bin_index];
    const double mean_force = -physical_generalized_force_kjmol_per_nm;
    ++snapshot.samples;
    const double delta = mean_force - snapshot.mean_force_kjmol_per_nm;
    snapshot.mean_force_kjmol_per_nm += delta / static_cast<double>(snapshot.samples);
    const double delta2 = mean_force - snapshot.mean_force_kjmol_per_nm;
    snapshot.force_m2 += delta * delta2;

    update.in_range = true;
    update.bin_index = bin_index;
    update.samples = snapshot.samples;
    update.out_of_range_samples = out_of_range_samples_;
    update.mean_force_kjmol_per_nm = snapshot.mean_force_kjmol_per_nm;
    update.force_m2 = snapshot.force_m2;
    if (snapshot.samples >= config_.min_samples) {
        update.applied_bias_force_kjmol_per_nm =
            clamp_force(snapshot.mean_force_kjmol_per_nm, config_.force_cap_kjmol_nm);
    }
    return update;
}

std::vector<AbfBinSnapshot> AbfState::snapshot_bins() const {
    return bins_;
}

void AbfState::restore_bin(
    const AbfBinSnapshot& bin,
    std::size_t total_samples,
    std::size_t out_of_range_samples) {
    if (bin.bin_index >= bins_.size()) {
        throw std::runtime_error("ABF restore bin index is outside the configured range.");
    }
    bins_[bin.bin_index].samples = bin.samples;
    bins_[bin.bin_index].mean_force_kjmol_per_nm = bin.mean_force_kjmol_per_nm;
    bins_[bin.bin_index].force_m2 = bin.force_m2;
    total_samples_ = std::max(total_samples_, total_samples);
    out_of_range_samples_ = std::max(out_of_range_samples_, out_of_range_samples);
}

std::vector<AbfPmfBin> integrate_abf_pmf(const std::vector<AbfBinSnapshot>& bins) {
    std::vector<AbfPmfBin> pmf;
    pmf.reserve(bins.size());
    double value = 0.0;
    for (std::size_t i = 0; i < bins.size(); ++i) {
        if (i > 0U) {
            const double dx = bins[i].center_nm - bins[i - 1U].center_nm;
            value += 0.5 * (bins[i - 1U].mean_force_kjmol_per_nm + bins[i].mean_force_kjmol_per_nm) * dx;
        }
        pmf.push_back(
            AbfPmfBin{
                bins[i].bin_index,
                bins[i].center_nm,
                bins[i].samples,
                bins[i].mean_force_kjmol_per_nm,
                value,
            });
    }
    return pmf;
}

}  // namespace hpcmd::md
