#pragma once

#include <cstddef>
#include <vector>

#include "hpcmd/core/run_config.hpp"

namespace hpcmd::md {

struct AbfBinSnapshot {
    std::size_t bin_index = 0;
    double center_nm = 0.0;
    double min_nm = 0.0;
    double max_nm = 0.0;
    std::size_t samples = 0;
    double mean_force_kjmol_per_nm = 0.0;
    double force_m2 = 0.0;
};

struct AbfUpdate {
    bool in_range = false;
    std::size_t bin_index = 0;
    std::size_t samples = 0;
    std::size_t total_samples = 0;
    std::size_t out_of_range_samples = 0;
    double mean_force_kjmol_per_nm = 0.0;
    double force_m2 = 0.0;
    double applied_bias_force_kjmol_per_nm = 0.0;
};

struct AbfPmfBin {
    std::size_t bin_index = 0;
    double center_nm = 0.0;
    std::size_t samples = 0;
    double mean_force_kjmol_per_nm = 0.0;
    double pmf_kjmol = 0.0;
};

class AbfState {
public:
    [[nodiscard]] static AbfState from_config(const hpcmd::core::AbfConfig& config);

    AbfState() = default;
    explicit AbfState(const hpcmd::core::AbfConfig& config);

    [[nodiscard]] std::size_t bin_count() const noexcept;
    [[nodiscard]] std::size_t total_samples() const noexcept;
    [[nodiscard]] std::size_t out_of_range_samples() const noexcept;
    [[nodiscard]] const hpcmd::core::AbfConfig& config() const noexcept;

    [[nodiscard]] AbfUpdate observe_sample(
        double cv_value_nm,
        double physical_generalized_force_kjmol_per_nm);

    [[nodiscard]] std::vector<AbfBinSnapshot> snapshot_bins() const;
    void restore_bin(const AbfBinSnapshot& bin, std::size_t total_samples, std::size_t out_of_range_samples);

private:
    hpcmd::core::AbfConfig config_{};
    std::vector<AbfBinSnapshot> bins_{};
    std::size_t total_samples_ = 0;
    std::size_t out_of_range_samples_ = 0;
};

[[nodiscard]] std::vector<AbfPmfBin> integrate_abf_pmf(
    const std::vector<AbfBinSnapshot>& bins);

}  // namespace hpcmd::md
