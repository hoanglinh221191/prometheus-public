#include "hpcmd/fe/alchemical.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "hpcmd/md/force_registry.hpp"
#include "hpcmd/md/native_pair_evaluator.hpp"

namespace hpcmd::fe {
namespace {

[[nodiscard]] std::string trim(std::string text) {
    auto not_space = [](unsigned char ch) { return std::isspace(ch) == 0; };
    text.erase(text.begin(), std::find_if(text.begin(), text.end(), not_space));
    text.erase(std::find_if(text.rbegin(), text.rend(), not_space).base(), text.end());
    return text;
}

[[nodiscard]] std::string lowercase(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return text;
}

[[nodiscard]] bool parse_bool(std::string_view value) {
    std::string token(value);
    token = lowercase(trim(std::move(token)));
    return token == "1" || token == "true" || token == "yes" || token == "on";
}

void parse_key_value(
    const std::filesystem::path& path,
    std::string_view section,
    const std::string& key,
    const std::string& value,
    hpcmd::core::AlchemicalConfig& config) {
    const std::string lowered_key = lowercase(key);
    const std::string lowered_section(section);
    if (lowered_section == "alchemical") {
        if (lowered_key == "tagged_chain") {
            config.tagged_chain = static_cast<std::size_t>(std::stoull(value));
            config.has_tagged_chain = true;
        } else if (lowered_key == "mode" || lowered_key == "reference_mode") {
            config.reference_mode = lowercase(value);
        } else if (lowered_key == "enabled") {
            config.enabled = parse_bool(value);
        } else if (lowered_key == "standard_state_molar") {
            config.standard_state_molar = std::stod(value);
            config.has_standard_state_molar = true;
        } else if (lowered_key == "softcore_alpha") {
            config.softcore_alpha = std::stod(value);
        } else {
            throw std::runtime_error("Unknown [alchemical] key in " + path.string() + ": " + key);
        }
        return;
    }

    if (lowered_section == "lambda_schedule") {
        if (lowered_key == "preset") {
            config.lambda_schedule_preset = value;
        } else if (lowered_key == "file") {
            config.lambda_schedule_preset = "file:" + value;
        } else {
            throw std::runtime_error("Unknown [lambda_schedule] key in " + path.string() + ": " + key);
        }
        return;
    }

    if (lowered_section == "restraint") {
        if (lowered_key == "type") {
            if (lowercase(value) != "com-flat-bottom") {
                throw std::runtime_error("Unsupported alchemical restraint type: " + value);
            }
            config.has_restraint_type = true;
        } else if (lowered_key == "axis") {
            if (value.empty()) {
                throw std::runtime_error("Alchemical restraint axis cannot be empty.");
            }
            const char axis = static_cast<char>(std::tolower(static_cast<unsigned char>(value.front())));
            if (axis != 'x' && axis != 'y' && axis != 'z') {
                throw std::runtime_error("Alchemical restraint axis must be x, y, or z.");
            }
            config.phase_axis = axis;
            config.has_phase_axis = true;
        } else if (lowered_key == "k_kjmol_nm2") {
            config.restraint_k_kjmol_nm2 = std::stod(value);
            config.has_restraint_k = true;
        } else if (lowered_key == "dense_center_nm") {
            config.dense_center_nm = std::stod(value);
            config.has_dense_center = true;
        } else if (lowered_key == "dilute_center_nm") {
            config.dilute_center_nm = std::stod(value);
            config.has_dilute_center = true;
        } else if (lowered_key == "active_center_nm") {
            config.active_center_nm = std::stod(value);
            config.has_active_center = true;
        } else if (lowered_key == "half_width_nm") {
            config.restraint_half_width_nm = std::stod(value);
            config.has_restraint_half_width = true;
        } else {
            throw std::runtime_error("Unknown [restraint] key in " + path.string() + ": " + key);
        }
        return;
    }

    if (lowered_section == "separate_box") {
        if (lowered_key == "dense_manifest") {
            config.dense_manifest_path = value;
            config.has_dense_manifest = true;
        } else if (lowered_key == "dilute_manifest") {
            config.dilute_manifest_path = value;
            config.has_dilute_manifest = true;
        } else {
            throw std::runtime_error("Unknown [separate_box] key in " + path.string() + ": " + key);
        }
        return;
    }

    throw std::runtime_error("Unknown alchemical FE spec section in " + path.string() + ": " + std::string(section));
}

}  // namespace

bool is_alchemical_ensemble(hpcmd::core::EnsembleKind ensemble) noexcept {
    return ensemble == hpcmd::core::EnsembleKind::kAlchemicalHrex ||
           ensemble == hpcmd::core::EnsembleKind::kExpandedAlchemy ||
           ensemble == hpcmd::core::EnsembleKind::kTemperatureLambdaAlchemy;
}

hpcmd::core::AlchemicalConfig read_alchemical_spec(
    const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input.is_open()) {
        throw std::runtime_error("Unable to open alchemical FE spec: " + path.string());
    }

    hpcmd::core::AlchemicalConfig config;
    config.enabled = true;
    config.fe_spec_path = path.string();
    std::string section{"alchemical"};
    std::string line;
    std::size_t line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        const auto comment = line.find_first_of("#;");
        if (comment != std::string::npos) {
            line.resize(comment);
        }
        line = trim(std::move(line));
        if (line.empty()) {
            continue;
        }
        if (line.front() == '[' && line.back() == ']') {
            section = lowercase(trim(line.substr(1, line.size() - 2U)));
            continue;
        }
        const auto equal = line.find('=');
        if (equal == std::string::npos) {
            throw std::runtime_error(
                "Malformed alchemical FE spec line " + std::to_string(line_number) +
                " in " + path.string() + ": expected key=value.");
        }
        const std::string key = trim(line.substr(0, equal));
        const std::string value = trim(line.substr(equal + 1U));
        parse_key_value(path, section, key, value, config);
    }

    if (config.standard_state_molar <= 0.0) {
        throw std::runtime_error("standard_state_molar must be > 0 in " + path.string());
    }
    if (config.restraint_k_kjmol_nm2 < 0.0 || config.restraint_half_width_nm < 0.0) {
        throw std::runtime_error("Alchemical restraint k and half_width must be non-negative.");
    }
    if (!config.has_active_center) {
        config.active_center_nm =
            config.reference_mode == "dilute" ? config.dilute_center_nm : config.dense_center_nm;
    }
    return config;
}

AlchemicalCorrectionConfig make_alchemical_correction_config(
    const hpcmd::core::AlchemicalConfig& config,
    bool require_manifests) {
    std::vector<std::string> missing;
    if (!config.has_tagged_chain) {
        missing.push_back("[alchemical].tagged_chain");
    }
    if (!config.has_standard_state_molar) {
        missing.push_back("[alchemical].standard_state_molar");
    }
    if (!config.has_restraint_type) {
        missing.push_back("[restraint].type");
    }
    if (!config.has_phase_axis) {
        missing.push_back("[restraint].axis");
    }
    if (!config.has_restraint_k) {
        missing.push_back("[restraint].k_kjmol_nm2");
    }
    if (!config.has_dense_center) {
        missing.push_back("[restraint].dense_center_nm");
    }
    if (!config.has_dilute_center) {
        missing.push_back("[restraint].dilute_center_nm");
    }
    if (!config.has_restraint_half_width) {
        missing.push_back("[restraint].half_width_nm");
    }
    if (require_manifests && !config.has_dense_manifest) {
        missing.push_back("[separate_box].dense_manifest");
    }
    if (require_manifests && !config.has_dilute_manifest) {
        missing.push_back("[separate_box].dilute_manifest");
    }
    if (!missing.empty()) {
        std::ostringstream message;
        message << "Alchemical transfer spec";
        if (!config.fe_spec_path.empty()) {
            message << " " << config.fe_spec_path;
        }
        message << " is missing required correction field";
        if (missing.size() > 1U) {
            message << "s";
        }
        message << ": ";
        for (std::size_t i = 0; i < missing.size(); ++i) {
            if (i > 0U) {
                message << ", ";
            }
            message << missing[i];
        }
        throw std::runtime_error(message.str());
    }
    if (!std::isfinite(config.standard_state_molar) || config.standard_state_molar <= 0.0) {
        throw std::runtime_error("Alchemical standard_state_molar must be finite and > 0.");
    }
    if (!std::isfinite(config.restraint_k_kjmol_nm2) || config.restraint_k_kjmol_nm2 < 0.0) {
        throw std::runtime_error("Alchemical restraint k_kjmol_nm2 must be finite and non-negative.");
    }
    if (!std::isfinite(config.restraint_half_width_nm) || config.restraint_half_width_nm <= 0.0) {
        throw std::runtime_error("Alchemical restraint half_width_nm must be finite and > 0.");
    }
    if (!std::isfinite(config.dense_center_nm) || !std::isfinite(config.dilute_center_nm)) {
        throw std::runtime_error("Alchemical dense/dilute restraint centers must be finite.");
    }
    if (require_manifests && (config.dense_manifest_path.empty() || config.dilute_manifest_path.empty())) {
        throw std::runtime_error("Alchemical transfer spec requires non-empty dense and dilute manifests.");
    }

    AlchemicalCorrectionConfig corrections;
    corrections.tagged_chain = config.tagged_chain;
    corrections.standard_state_molar = config.standard_state_molar;
    corrections.phase_axis = config.phase_axis;
    corrections.restraint_k_kjmol_nm2 = config.restraint_k_kjmol_nm2;
    corrections.dense_center_nm = config.dense_center_nm;
    corrections.dilute_center_nm = config.dilute_center_nm;
    corrections.restraint_half_width_nm = config.restraint_half_width_nm;
    corrections.dense_manifest_path = config.dense_manifest_path;
    corrections.dilute_manifest_path = config.dilute_manifest_path;
    return corrections;
}

void apply_alchemical_config_to_model(
    hpcmd::core::Model& model,
    const hpcmd::core::AlchemicalConfig& config,
    bool use_dilute_center) {
    model.alchemical.enabled = config.enabled;
    model.alchemical.tagged_chain = config.tagged_chain;
    model.alchemical.lambda_index = 0;
    model.alchemical.hamiltonian_state_id = 0;
    model.alchemical.lambda_elec = 1.0;
    model.alchemical.lambda_nb = 1.0;
    model.alchemical.softcore_alpha = config.softcore_alpha;
    model.alchemical.softcore = model.forcefield.alchemical_softcore;
    model.alchemical.softcore.alpha = config.softcore_alpha;
    model.alchemical.restraint_axis = config.phase_axis;
    model.alchemical.restraint_center_nm =
        use_dilute_center ? config.dilute_center_nm :
        (config.active_center_nm != 0.0 ? config.active_center_nm : config.dense_center_nm);
    model.alchemical.restraint_half_width_nm = config.restraint_half_width_nm;
    model.alchemical.restraint_k_kjmol_nm2 = config.restraint_k_kjmol_nm2;
    model.alchemical.standard_state_molar = config.standard_state_molar;
    model.alchemical.reference_mode = config.reference_mode;
    model.alchemical.tagged_particles.clear();

    if (model.alchemical.enabled && config.tagged_chain + 1U >= model.chain_offsets.size()) {
        throw std::runtime_error("Alchemical tagged_chain is out of range for the loaded model.");
    }
    if (model.alchemical.enabled) {
        for (const auto& term : hpcmd::md::effective_nonbonded_terms(model)) {
            const std::string& kind = term.kind.empty() ? term.name : term.kind;
            if (term.scale != 0.0 && kind != "debye_huckel" &&
                !hpcmd::md::native_pair_kind_supported(kind)) {
                throw std::runtime_error(
                    "Alchemical ensembles do not support nonbonded kind: " + kind);
            }
        }
    }
}

}  // namespace hpcmd::fe
