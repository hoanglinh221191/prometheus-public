#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "hpcmd/core/model.hpp"
#include "hpcmd/init/model_init.hpp"

namespace hpcmd::init {

struct InitTemplateChain {
    std::string label{};
    std::string sequence{};
    std::vector<hpcmd::core::Vec3d> positions{};
    std::vector<std::uint32_t> residue_indices{};
    std::vector<std::uint32_t> domain_ids{};
};

struct InitTemplateBond {
    std::size_t i = 0;
    std::size_t j = 0;
    double force_constant = 0.0;
    double equilibrium_distance = 0.0;
    hpcmd::core::BondKind kind = hpcmd::core::BondKind::kOther;
    std::uint32_t group_id = hpcmd::core::kNoRestraintGroup;
};

struct InitPlacementTemplate {
    std::string name{};
    std::vector<InitTemplateChain> chains{};
    std::vector<std::size_t> chain_offsets{};
    std::vector<hpcmd::core::Vec3d> positions{};
    std::vector<InitTemplateBond> bonds{};
    std::vector<std::string> restraint_group_names{};
    double enclosing_radius_nm = 0.0;
    hpcmd::core::Vec3d origin_to_center{};
    std::string source_path{};
    std::string source_hash{};
};

[[nodiscard]] InitPlacementTemplate build_structure_template(
    const InitSpeciesSpec& species,
    const std::filesystem::path& source_directory,
    double backbone_k_kjmol_nm2,
    double idr_backbone_r0_nm);

}  // namespace hpcmd::init
