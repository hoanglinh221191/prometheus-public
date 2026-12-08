#include "hpcmd/core/pbc.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace hpcmd::core {
namespace {

class DisjointSet {
public:
    explicit DisjointSet(std::size_t size)
        : parent_(size),
          rank_(size, 0) {
        for (std::size_t i = 0; i < size; ++i) {
            parent_[i] = i;
        }
    }

    [[nodiscard]] std::size_t find(std::size_t value) {
        if (parent_[value] != value) {
            parent_[value] = find(parent_[value]);
        }
        return parent_[value];
    }

    void unite(std::size_t lhs, std::size_t rhs) {
        lhs = find(lhs);
        rhs = find(rhs);
        if (lhs == rhs) {
            return;
        }
        if (rank_[lhs] < rank_[rhs]) {
            std::swap(lhs, rhs);
        }
        parent_[rhs] = lhs;
        if (rank_[lhs] == rank_[rhs]) {
            ++rank_[lhs];
        }
    }

private:
    std::vector<std::size_t> parent_{};
    std::vector<std::size_t> rank_{};
};

[[nodiscard]] double selection_weight(
    const ParticleTable& particles,
    std::size_t particle_index) noexcept {
    const double mass = particles.mass[particle_index];
    return mass > 0.0 ? mass : 1.0;
}

[[nodiscard]] Vec3d selection_center_of_mass(
    const ParticleTable& particles,
    const std::vector<std::size_t>& particle_indices,
    const std::vector<float>& x,
    const std::vector<float>& y,
    const std::vector<float>& z) {
    if (particle_indices.empty()) {
        return Vec3d{};
    }

    Vec3d center{};
    double total_weight = 0.0;
    for (const std::size_t particle_index : particle_indices) {
        const double weight = selection_weight(particles, particle_index);
        center.x += weight * static_cast<double>(x[particle_index]);
        center.y += weight * static_cast<double>(y[particle_index]);
        center.z += weight * static_cast<double>(z[particle_index]);
        total_weight += weight;
    }
    if (total_weight <= 0.0) {
        return Vec3d{};
    }
    center.x /= total_weight;
    center.y /= total_weight;
    center.z /= total_weight;
    return center;
}

void translate_particles(
    const std::vector<std::size_t>& particle_indices,
    const Vec3d& delta,
    std::vector<float>& x,
    std::vector<float>& y,
    std::vector<float>& z) {
    for (const std::size_t particle_index : particle_indices) {
        x[particle_index] = static_cast<float>(static_cast<double>(x[particle_index]) + delta.x);
        y[particle_index] = static_cast<float>(static_cast<double>(y[particle_index]) + delta.y);
        z[particle_index] = static_cast<float>(static_cast<double>(z[particle_index]) + delta.z);
    }
}

void translate_chain(
    std::size_t first_particle,
    std::size_t last_particle,
    const Vec3d& delta,
    std::vector<float>& x,
    std::vector<float>& y,
    std::vector<float>& z) {
    for (std::size_t particle_index = first_particle; particle_index < last_particle; ++particle_index) {
        x[particle_index] = static_cast<float>(static_cast<double>(x[particle_index]) + delta.x);
        y[particle_index] = static_cast<float>(static_cast<double>(y[particle_index]) + delta.y);
        z[particle_index] = static_cast<float>(static_cast<double>(z[particle_index]) + delta.z);
    }
}

[[nodiscard]] std::vector<std::size_t> selection_from_chains(
    const Model& model,
    const std::vector<bool>& chain_mask) {
    std::vector<std::size_t> particle_indices;
    for (std::size_t chain_index = 0; chain_index < chain_mask.size(); ++chain_index) {
        if (!chain_mask[chain_index]) {
            continue;
        }
        for (std::size_t particle = model.chain_offsets[chain_index];
             particle < model.chain_offsets[chain_index + 1];
             ++particle) {
            particle_indices.push_back(particle);
        }
    }
    return particle_indices;
}

[[nodiscard]] std::vector<std::size_t> chain_particle_indices(
    const Model& model,
    std::size_t chain_index) {
    std::vector<std::size_t> particle_indices;
    for (std::size_t particle = model.chain_offsets[chain_index];
         particle < model.chain_offsets[chain_index + 1];
         ++particle) {
        particle_indices.push_back(particle);
    }
    return particle_indices;
}

[[nodiscard]] Vec3d chain_center_of_mass(
    const Model& model,
    std::size_t chain_index,
    const std::vector<float>& x,
    const std::vector<float>& y,
    const std::vector<float>& z) {
    return selection_center_of_mass(
        model.particles,
        chain_particle_indices(model, chain_index),
        x,
        y,
        z);
}

[[nodiscard]] std::vector<bool> largest_cluster_chain_mask(
    const Model& model,
    const std::vector<float>& x,
    const std::vector<float>& y,
    const std::vector<float>& z) {
    if (model.chain_count == 0) {
        return {};
    }

    const Vec3d box_lengths = orthorhombic_box_lengths(model.box);
    DisjointSet dsu(model.chain_count);
    for (std::size_t chain_i = 0; chain_i < model.chain_count; ++chain_i) {
        for (std::size_t chain_j = chain_i + 1; chain_j < model.chain_count; ++chain_j) {
            bool connected = false;
            for (std::size_t i = model.chain_offsets[chain_i];
                 i < model.chain_offsets[chain_i + 1] && !connected;
                 ++i) {
                for (std::size_t j = model.chain_offsets[chain_j];
                     j < model.chain_offsets[chain_j + 1];
                     ++j) {
                    const double cutoff =
                        1.2 * 0.5 * (model.particles.sigma[i] + model.particles.sigma[j]);
                    const double dx =
                        min_image_delta_component(static_cast<double>(x[i]), static_cast<double>(x[j]), box_lengths.x);
                    const double dy =
                        min_image_delta_component(static_cast<double>(y[i]), static_cast<double>(y[j]), box_lengths.y);
                    const double dz =
                        min_image_delta_component(static_cast<double>(z[i]), static_cast<double>(z[j]), box_lengths.z);
                    const double distance_sq = dx * dx + dy * dy + dz * dz;
                    if (distance_sq <= cutoff * cutoff) {
                        dsu.unite(chain_i, chain_j);
                        connected = true;
                        break;
                    }
                }
            }
        }
    }

    std::vector<std::size_t> sizes(model.chain_count, 0);
    for (std::size_t chain_index = 0; chain_index < model.chain_count; ++chain_index) {
        ++sizes[dsu.find(chain_index)];
    }

    std::size_t best_root = dsu.find(0);
    std::size_t best_size = sizes[best_root];
    for (std::size_t chain_index = 1; chain_index < model.chain_count; ++chain_index) {
        const std::size_t root = dsu.find(chain_index);
        if (sizes[root] > best_size) {
            best_root = root;
            best_size = sizes[root];
        }
    }

    std::vector<bool> mask(model.chain_count, false);
    for (std::size_t chain_index = 0; chain_index < model.chain_count; ++chain_index) {
        mask[chain_index] = dsu.find(chain_index) == best_root;
    }
    return mask;
}

}  // namespace

std::string pbc_mode_name(PbcMode mode) {
    switch (mode) {
        case PbcMode::kRaw:
            return "raw";
        case PbcMode::kWholeCenterCluster:
            return "whole-center-cluster";
        case PbcMode::kWholeWrap:
        default:
            return "whole-wrap";
    }
}

PbcMode parse_pbc_mode(std::string_view text) {
    std::string token(text);
    std::transform(token.begin(), token.end(), token.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (token == "raw") {
        return PbcMode::kRaw;
    }
    if (token == "whole-wrap" || token == "whole_wrap") {
        return PbcMode::kWholeWrap;
    }
    if (token == "whole-center-cluster" || token == "whole_center_cluster") {
        return PbcMode::kWholeCenterCluster;
    }
    throw std::runtime_error("Unsupported -pbc value: " + token);
}

bool is_orthorhombic_box(const Box& box, double epsilon) noexcept {
    const auto near_zero = [epsilon](double value) {
        return std::abs(value) <= epsilon;
    };
    return std::abs(box.a.x) > epsilon &&
           std::abs(box.b.y) > epsilon &&
           std::abs(box.c.z) > epsilon &&
           near_zero(box.a.y) &&
           near_zero(box.a.z) &&
           near_zero(box.b.x) &&
           near_zero(box.b.z) &&
           near_zero(box.c.x) &&
           near_zero(box.c.y);
}

Vec3d orthorhombic_box_lengths(const Box& box) noexcept {
    return Vec3d{
        std::abs(box.a.x),
        std::abs(box.b.y),
        std::abs(box.c.z),
    };
}

double wrap_coordinate(double coordinate, double box_length) noexcept {
    if (box_length <= 0.0) {
        return coordinate;
    }
    double wrapped = std::fmod(coordinate, box_length);
    if (wrapped < 0.0) {
        wrapped += box_length;
    }
    return wrapped;
}

Vec3d wrap_vector(const Vec3d& value, const Box& box) noexcept {
    const Vec3d lengths = orthorhombic_box_lengths(box);
    return Vec3d{
        wrap_coordinate(value.x, lengths.x),
        wrap_coordinate(value.y, lengths.y),
        wrap_coordinate(value.z, lengths.z),
    };
}

double min_image_delta_component(double from, double to, double box_length) noexcept {
    if (box_length <= 0.0) {
        return to - from;
    }
    double delta = to - from;
    if (delta > 0.5 * box_length) {
        delta -= box_length;
    } else if (delta < -0.5 * box_length) {
        delta += box_length;
    }
    return delta;
}

Vec3d min_image_delta(const Vec3d& from, const Vec3d& to, const Box& box) noexcept {
    const Vec3d lengths = orthorhombic_box_lengths(box);
    return Vec3d{
        min_image_delta_component(from.x, to.x, lengths.x),
        min_image_delta_component(from.y, to.y, lengths.y),
        min_image_delta_component(from.z, to.z, lengths.z),
    };
}

void make_chain_whole(
    const Box& box,
    std::vector<float>& x,
    std::vector<float>& y,
    std::vector<float>& z,
    std::size_t first_particle,
    std::size_t last_particle) {
    if (last_particle <= first_particle + 1) {
        return;
    }
    const Vec3d lengths = orthorhombic_box_lengths(box);
    for (std::size_t particle = first_particle + 1; particle < last_particle; ++particle) {
        const double prev_x = static_cast<double>(x[particle - 1]);
        const double prev_y = static_cast<double>(y[particle - 1]);
        const double prev_z = static_cast<double>(z[particle - 1]);
        const double current_x = static_cast<double>(x[particle]);
        const double current_y = static_cast<double>(y[particle]);
        const double current_z = static_cast<double>(z[particle]);
        x[particle] = static_cast<float>(prev_x + min_image_delta_component(prev_x, current_x, lengths.x));
        y[particle] = static_cast<float>(prev_y + min_image_delta_component(prev_y, current_y, lengths.y));
        z[particle] = static_cast<float>(prev_z + min_image_delta_component(prev_z, current_z, lengths.z));
    }
}

void wrap_particle_selection_by_center_of_mass(
    const Box& box,
    const ParticleTable& particles,
    const std::vector<std::size_t>& particle_indices,
    std::vector<float>& x,
    std::vector<float>& y,
    std::vector<float>& z) {
    if (particle_indices.empty()) {
        return;
    }
    const Vec3d center = selection_center_of_mass(particles, particle_indices, x, y, z);
    const Vec3d wrapped_center = wrap_vector(center, box);
    translate_particles(
        particle_indices,
        Vec3d{
            wrapped_center.x - center.x,
            wrapped_center.y - center.y,
            wrapped_center.z - center.z,
        },
        x,
        y,
        z);
}

void center_system_on_selection_in_box(
    const Box& box,
    const ParticleTable& particles,
    const std::vector<std::size_t>& particle_indices,
    std::vector<float>& x,
    std::vector<float>& y,
    std::vector<float>& z) {
    if (particle_indices.empty()) {
        return;
    }
    const Vec3d lengths = orthorhombic_box_lengths(box);
    const Vec3d center = selection_center_of_mass(particles, particle_indices, x, y, z);
    const Vec3d box_center{0.5 * lengths.x, 0.5 * lengths.y, 0.5 * lengths.z};
    const std::vector<std::size_t> all_indices = [&]() {
        std::vector<std::size_t> indices(x.size(), 0);
        for (std::size_t i = 0; i < indices.size(); ++i) {
            indices[i] = i;
        }
        return indices;
    }();
    translate_particles(
        all_indices,
        Vec3d{
            box_center.x - center.x,
            box_center.y - center.y,
            box_center.z - center.z,
        },
        x,
        y,
        z);
}

void make_model_chains_whole(
    const Model& model,
    std::vector<float>& x,
    std::vector<float>& y,
    std::vector<float>& z) {
    for (std::size_t chain_index = 0; chain_index < model.chain_count; ++chain_index) {
        make_chain_whole(
            model.box,
            x,
            y,
            z,
            model.chain_offsets[chain_index],
            model.chain_offsets[chain_index + 1]);
    }
}

void wrap_model_chains_by_center_of_mass(
    const Model& model,
    std::vector<float>& x,
    std::vector<float>& y,
    std::vector<float>& z) {
    for (std::size_t chain_index = 0; chain_index < model.chain_count; ++chain_index) {
        wrap_particle_selection_by_center_of_mass(
            model.box,
            model.particles,
            chain_particle_indices(model, chain_index),
            x,
            y,
            z);
    }
}

void center_clustered_system_on_chain_mask(
    const Model& model,
    const std::vector<bool>& chain_mask,
    std::vector<float>& x,
    std::vector<float>& y,
    std::vector<float>& z) {
    if (chain_mask.empty()) {
        return;
    }

    std::size_t reference_chain = chain_mask.size();
    for (std::size_t chain_index = 0; chain_index < chain_mask.size(); ++chain_index) {
        if (chain_mask[chain_index]) {
            reference_chain = chain_index;
            break;
        }
    }
    if (reference_chain == chain_mask.size()) {
        return;
    }

    const Vec3d reference_center = chain_center_of_mass(model, reference_chain, x, y, z);
    for (std::size_t chain_index = 0; chain_index < chain_mask.size(); ++chain_index) {
        if (!chain_mask[chain_index] || chain_index == reference_chain) {
            continue;
        }
        const Vec3d current_center = chain_center_of_mass(model, chain_index, x, y, z);
        const Vec3d nearest = min_image_delta(reference_center, current_center, model.box);
        const Vec3d desired_center{
            reference_center.x + nearest.x,
            reference_center.y + nearest.y,
            reference_center.z + nearest.z,
        };
        translate_chain(
            model.chain_offsets[chain_index],
            model.chain_offsets[chain_index + 1],
            Vec3d{
                desired_center.x - current_center.x,
                desired_center.y - current_center.y,
                desired_center.z - current_center.z,
            },
            x,
            y,
            z);
    }

    center_system_on_selection_in_box(
        model.box,
        model.particles,
        selection_from_chains(model, chain_mask),
        x,
        y,
        z);
    wrap_model_chains_by_center_of_mass(model, x, y, z);
}

void apply_postprocess_pbc(
    const Model& model,
    PbcMode mode,
    std::vector<float>& x,
    std::vector<float>& y,
    std::vector<float>& z) {
    if (mode == PbcMode::kRaw || model.chain_count == 0) {
        return;
    }
    if (!is_orthorhombic_box(model.box)) {
        throw std::runtime_error("PBC post-processing requires an orthorhombic/cubic box.");
    }

    make_model_chains_whole(model, x, y, z);

    if (mode == PbcMode::kWholeWrap) {
        wrap_model_chains_by_center_of_mass(model, x, y, z);
        return;
    }

    std::vector<bool> cluster_mask = largest_cluster_chain_mask(model, x, y, z);
    center_clustered_system_on_chain_mask(model, cluster_mask, x, y, z);
}

}  // namespace hpcmd::core
