#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "hpcmd/core/model.hpp"
#include "hpcmd/core/types.hpp"

namespace hpcmd::core {

enum class PbcMode {
    kRaw,
    kWholeWrap,
    kWholeCenterCluster,
};

[[nodiscard]] std::string pbc_mode_name(PbcMode mode);
[[nodiscard]] PbcMode parse_pbc_mode(std::string_view text);

[[nodiscard]] bool is_orthorhombic_box(const Box& box, double epsilon = 1.0e-9) noexcept;
[[nodiscard]] Vec3d orthorhombic_box_lengths(const Box& box) noexcept;
[[nodiscard]] double wrap_coordinate(double coordinate, double box_length) noexcept;
[[nodiscard]] Vec3d wrap_vector(const Vec3d& value, const Box& box) noexcept;
[[nodiscard]] double min_image_delta_component(double from, double to, double box_length) noexcept;
[[nodiscard]] Vec3d min_image_delta(const Vec3d& from, const Vec3d& to, const Box& box) noexcept;

void make_chain_whole(
    const Box& box,
    std::vector<float>& x,
    std::vector<float>& y,
    std::vector<float>& z,
    std::size_t first_particle,
    std::size_t last_particle);

void wrap_particle_selection_by_center_of_mass(
    const Box& box,
    const ParticleTable& particles,
    const std::vector<std::size_t>& particle_indices,
    std::vector<float>& x,
    std::vector<float>& y,
    std::vector<float>& z);

void center_system_on_selection_in_box(
    const Box& box,
    const ParticleTable& particles,
    const std::vector<std::size_t>& particle_indices,
    std::vector<float>& x,
    std::vector<float>& y,
    std::vector<float>& z);

void make_model_chains_whole(
    const Model& model,
    std::vector<float>& x,
    std::vector<float>& y,
    std::vector<float>& z);

void wrap_model_chains_by_center_of_mass(
    const Model& model,
    std::vector<float>& x,
    std::vector<float>& y,
    std::vector<float>& z);

void center_clustered_system_on_chain_mask(
    const Model& model,
    const std::vector<bool>& chain_mask,
    std::vector<float>& x,
    std::vector<float>& y,
    std::vector<float>& z);

void apply_postprocess_pbc(
    const Model& model,
    PbcMode mode,
    std::vector<float>& x,
    std::vector<float>& y,
    std::vector<float>& z);

}  // namespace hpcmd::core
