#pragma once

#include <filesystem>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "hpcmd/core/model.hpp"

namespace hpcmd::init {

struct ForcefieldParticleParam {
    char residue_code = '\0';
    std::string type_name{};
    double mass = std::numeric_limits<double>::quiet_NaN();
    double sigma = std::numeric_limits<double>::quiet_NaN();
    double hydropathy = std::numeric_limits<double>::quiet_NaN();
    double charge = std::numeric_limits<double>::quiet_NaN();
};

struct ParsedForcefield {
    hpcmd::core::ForcefieldMetadata metadata{};
    std::vector<ForcefieldParticleParam> particle_params{};
    std::unordered_map<char, std::size_t> residue_to_type{};
    std::unordered_map<char, std::size_t> residue_to_inaccessible_type{};
};

[[nodiscard]] ParsedForcefield read_forcefield_params(
    const std::filesystem::path& path);

[[nodiscard]] ParsedForcefield make_hps_kr_forcefield();

[[nodiscard]] ParsedForcefield make_hps_urry_forcefield();

[[nodiscard]] ParsedForcefield make_calvados3_forcefield();

[[nodiscard]] ParsedForcefield make_mpipi2021_forcefield();

}  // namespace hpcmd::init
