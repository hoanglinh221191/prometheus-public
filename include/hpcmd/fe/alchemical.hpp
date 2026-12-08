#pragma once

#include <cstddef>
#include <filesystem>
#include <string>

#include "hpcmd/core/model.hpp"
#include "hpcmd/core/run_config.hpp"

namespace hpcmd::fe {

struct AlchemicalCorrectionConfig {
    std::size_t tagged_chain = 0;
    double standard_state_molar = 1.0;
    char phase_axis = 'z';
    double restraint_k_kjmol_nm2 = 0.0;
    double dense_center_nm = 0.0;
    double dilute_center_nm = 0.0;
    double restraint_half_width_nm = 0.0;
    std::string dense_manifest_path{};
    std::string dilute_manifest_path{};
};

[[nodiscard]] bool is_alchemical_ensemble(hpcmd::core::EnsembleKind ensemble) noexcept;

[[nodiscard]] hpcmd::core::AlchemicalConfig read_alchemical_spec(
    const std::filesystem::path& path);

[[nodiscard]] AlchemicalCorrectionConfig make_alchemical_correction_config(
    const hpcmd::core::AlchemicalConfig& config,
    bool require_manifests);

void apply_alchemical_config_to_model(
    hpcmd::core::Model& model,
    const hpcmd::core::AlchemicalConfig& config,
    bool use_dilute_center = false);

}  // namespace hpcmd::fe
