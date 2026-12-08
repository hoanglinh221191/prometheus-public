#pragma once

#include <filesystem>
#include <string>

#include "hpcmd/core/model.hpp"
#include "hpcmd/core/run_config.hpp"

namespace hpcmd::io {

inline constexpr const char* kModelFileExtension = ".pmodel";

struct ModelJsonOptions {
    std::string source_spec_path{};
    std::string source_spec_hash{};
    std::string source_export_path{};
    std::string source_forcefield_path{};
    std::string init_report_json{};
};

[[nodiscard]] std::filesystem::path default_model_json_path(
    const std::filesystem::path& model_path);

[[nodiscard]] hpcmd::core::Model load_model_from_path(
    const std::filesystem::path& model_source,
    const hpcmd::core::RuntimeConfig& runtime);

void write_model_file(
    const std::filesystem::path& path,
    const hpcmd::core::Model& model);

void write_model_json(
    const std::filesystem::path& path,
    const hpcmd::core::Model& model,
    const ModelJsonOptions& options = {});

void write_model_bundle(
    const std::filesystem::path& model_path,
    const hpcmd::core::Model& model,
    const ModelJsonOptions& options = {});

}  // namespace hpcmd::io
