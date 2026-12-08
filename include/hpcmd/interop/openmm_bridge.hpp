#pragma once

#include <cstddef>
#include <filesystem>

#include "hpcmd/core/model.hpp"

namespace hpcmd::interop {

inline constexpr const char* kOpenMmReferenceFileName = "openmm_reference.csv";

struct OpenMmReferenceEnergy {
    bool has_bond = false;
    bool has_hps = false;
    bool has_debye = false;
    bool has_potential = false;
    double bond_kjmol = 0.0;
    double hps_kjmol = 0.0;
    double debye_kjmol = 0.0;
    double potential_kjmol = 0.0;
};

struct OpenMmConvertResult {
    std::filesystem::path output_model_path;
    std::filesystem::path output_json_path;
    std::filesystem::path reference_path;
    std::size_t particles = 0;
    std::size_t chains = 0;
    std::size_t bonds = 0;
    bool reference_written = false;
};

struct OpenMmConvertOptions {
    std::filesystem::path source_forcefield_path{};
};

struct OpenMmValidationResult {
    bool ok = false;
    double tolerance_kjmol = 0.0;
    double max_abs_diff_kjmol = 0.0;
    OpenMmReferenceEnergy reference{};
    OpenMmReferenceEnergy computed{};
};

[[nodiscard]] OpenMmConvertResult convert_openmm_export(
    const std::filesystem::path& input,
    const std::filesystem::path& output_directory);

[[nodiscard]] OpenMmConvertResult convert_openmm_export(
    const std::filesystem::path& input,
    const std::filesystem::path& output_directory,
    const OpenMmConvertOptions& options);

[[nodiscard]] OpenMmReferenceEnergy read_openmm_reference(
    const std::filesystem::path& reference_path);

[[nodiscard]] OpenMmValidationResult validate_openmm_reference(
    const hpcmd::core::Model& model,
    const OpenMmReferenceEnergy& reference,
    double tolerance_kjmol = 1.0e-5);

[[nodiscard]] OpenMmValidationResult validate_openmm_reference(
    const hpcmd::core::Model& model,
    const std::filesystem::path& reference_path,
    double tolerance_kjmol = 1.0e-5);

}  // namespace hpcmd::interop
