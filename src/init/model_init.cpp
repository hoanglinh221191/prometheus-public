#include "hpcmd/init/model_init.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numbers>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "hpcmd/core/pbc.hpp"
#include "hpcmd/core/sha256.hpp"
#include "hpcmd/init/forcefield_params.hpp"
#include "hpcmd/init/structure_builder.hpp"
#include "hpcmd/md/minimizer.hpp"
#include "hpcmd/rng/pcg32.hpp"

namespace hpcmd::init {
namespace {

using hpcmd::core::Bond;
using hpcmd::core::Model;
using hpcmd::core::ModelSpecies;
using hpcmd::core::Vec3d;

inline constexpr double kAvogadro = 6.02214076e23;
inline constexpr double kVacuumPermittivityFm = 8.8541878128e-12;
inline constexpr double kBoltzmannJPerK = 1.380649e-23;
inline constexpr double kElementaryChargeC = 1.602176634e-19;
inline constexpr double kCoulombKjMolNmPerE2 = 138.935456;
inline constexpr double kHistidinePka = 6.0;
inline constexpr double kCalvadosNTerminalMassDa = 2.0;
inline constexpr double kCalvadosCTerminalMassDa = 16.0;

struct HpsResidueParam {
    double mass = 0.0;
    double charge = 0.0;
    double sigma = 0.0;
    double hydropathy = 0.0;
};

struct ChainTemplate {
    std::vector<Vec3d> positions{};
    double enclosing_radius_nm = 0.0;
    double mass_per_chain_gmol = 0.0;
    Vec3d origin_to_center{};
};

struct UnitPlacement {
    std::size_t unit_index = 0;
    std::size_t template_index = 0;
    Vec3d center{};
    std::vector<Vec3d> positions{};
};

[[nodiscard]] std::string trim(std::string text) {
    auto not_space = [](unsigned char c) { return std::isspace(c) == 0; };
    text.erase(text.begin(), std::find_if(text.begin(), text.end(), not_space));
    text.erase(std::find_if(text.rbegin(), text.rend(), not_space).base(), text.end());
    return text;
}

[[nodiscard]] std::string lowercase(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return text;
}

[[nodiscard]] bool parse_bool(std::string value) {
    value = lowercase(trim(std::move(value)));
    if (value == "1" || value == "true" || value == "yes" || value == "on") {
        return true;
    }
    if (value == "0" || value == "false" || value == "no" || value == "off") {
        return false;
    }
    throw std::runtime_error("Invalid boolean value in init spec.");
}

[[nodiscard]] double water_relative_permittivity(double temperature_K) {
    return 5321.0 / temperature_K + 233.76 - 0.9297 * temperature_K +
        1.417e-3 * temperature_K * temperature_K -
        8.292e-7 * temperature_K * temperature_K * temperature_K;
}

[[nodiscard]] double debye_length_nm(
    double ionic_strength_mM,
    double temperature_K,
    double relative_permittivity) {
    // Numerically, 1 mM equals 1 mol/m^3.
    const double numerator =
        relative_permittivity * kVacuumPermittivityFm * kBoltzmannJPerK * temperature_K;
    const double denominator =
        2.0 * kAvogadro * kElementaryChargeC * kElementaryChargeC * ionic_strength_mM;
    return 1.0e9 * std::sqrt(numerator / denominator);
}

[[nodiscard]] std::string canonical_termini_policy(std::string value) {
    value = lowercase(trim(std::move(value)));
    if (value.empty() || value == "unspecified") {
        return "unspecified";
    }
    if (value == "none") {
        return "none";
    }
    if (value == "both") {
        return "both";
    }
    if (value == "n" || value == "n_only" || value == "n-terminal" ||
        value == "n_terminus") {
        return "n";
    }
    if (value == "c" || value == "c_only" || value == "c-terminal" ||
        value == "c_terminus") {
        return "c";
    }
    throw std::runtime_error(
        "charge_termini must be one of unspecified, none, both, n, or c.");
}

[[nodiscard]] std::vector<std::size_t> parse_residue_indices(const std::string& value) {
    std::set<std::size_t> indices;
    std::istringstream tokens(value);
    std::string token;
    while (std::getline(tokens, token, ',')) {
        token = trim(std::move(token));
        if (token.empty()) {
            throw std::runtime_error("inaccessible_residues contains an empty item.");
        }
        const auto dash = token.find('-');
        const std::size_t first = static_cast<std::size_t>(std::stoull(token.substr(0, dash)));
        const std::size_t last =
            dash == std::string::npos
                ? first
                : static_cast<std::size_t>(std::stoull(token.substr(dash + 1)));
        if (first == 0U || last < first) {
            throw std::runtime_error("inaccessible_residues expects positive 1-based indices and ascending ranges.");
        }
        for (std::size_t index = first; index <= last; ++index) {
            indices.insert(index);
        }
    }
    return {indices.begin(), indices.end()};
}

[[nodiscard]] std::vector<std::string> parse_string_list(const std::string& value) {
    std::vector<std::string> items;
    std::istringstream tokens(value);
    std::string token;
    while (std::getline(tokens, token, ',')) {
        token = trim(std::move(token));
        if (token.empty()) {
            throw std::runtime_error("List-valued init key contains an empty item.");
        }
        items.push_back(std::move(token));
    }
    return items;
}

[[nodiscard]] std::vector<InitDomainSpec> parse_domain_specs(const std::string& value) {
    std::vector<InitDomainSpec> domains;
    for (const auto& token : parse_string_list(value)) {
        const auto at = token.find('@');
        const auto colon = token.find(':', at == std::string::npos ? 0U : at + 1U);
        const auto dash = token.find('-', colon == std::string::npos ? 0U : colon + 1U);
        if (at == std::string::npos || colon == std::string::npos || dash == std::string::npos) {
            throw std::runtime_error(
                "structured_domains expects name@chain:first-last items.");
        }
        InitDomainSpec domain;
        domain.name = trim(token.substr(0, at));
        domain.chain_label = trim(token.substr(at + 1U, colon - at - 1U));
        domain.first_residue = static_cast<std::size_t>(
            std::stoull(trim(token.substr(colon + 1U, dash - colon - 1U))));
        domain.last_residue = static_cast<std::size_t>(
            std::stoull(trim(token.substr(dash + 1U))));
        if (domain.name.empty() || domain.chain_label.empty() ||
            domain.first_residue == 0U || domain.last_residue < domain.first_residue) {
            throw std::runtime_error("Invalid structured_domains item: " + token);
        }
        domains.push_back(std::move(domain));
    }
    return domains;
}

[[nodiscard]] std::vector<InitInterfaceSpec> parse_interface_specs(const std::string& value) {
    std::vector<InitInterfaceSpec> interfaces;
    for (const auto& token : parse_string_list(value)) {
        const auto at = token.find('@');
        const auto dash = token.find('-', at == std::string::npos ? 0U : at + 1U);
        if (at == std::string::npos || dash == std::string::npos) {
            throw std::runtime_error(
                "assembly_interfaces expects name@chainA-chainB items.");
        }
        InitInterfaceSpec interface;
        interface.name = trim(token.substr(0, at));
        interface.chain_a = trim(token.substr(at + 1U, dash - at - 1U));
        interface.chain_b = trim(token.substr(dash + 1U));
        if (interface.name.empty() || interface.chain_a.empty() || interface.chain_b.empty()) {
            throw std::runtime_error("Invalid assembly_interfaces item: " + token);
        }
        interfaces.push_back(std::move(interface));
    }
    return interfaces;
}

[[nodiscard]] std::string json_escape(const std::string& value) {
    std::string escaped;
    escaped.reserve(value.size());
    for (const char ch : value) {
        switch (ch) {
            case '\\':
                escaped += "\\\\";
                break;
            case '"':
                escaped += "\\\"";
                break;
            case '\n':
                escaped += "\\n";
                break;
            case '\r':
                escaped += "\\r";
                break;
            case '\t':
                escaped += "\\t";
                break;
            default:
                escaped += ch;
                break;
        }
    }
    return escaped;
}

[[nodiscard]] const HpsResidueParam& hps_param_for(char residue_code) {
    static const std::array<HpsResidueParam, 26> table = [] {
        std::array<HpsResidueParam, 26> params{};
        // Dignon et al. 2018 HPS (KR scale): S1 Table, S1 Data lambda, S2 Data sigma.
        params['A' - 'A'] = {71.08, 0.0, 0.504, 0.72973};
        params['C' - 'A'] = {103.1, 0.0, 0.548, 0.594595};
        params['D' - 'A'] = {115.1, -1.0, 0.558, 0.378378};
        params['E' - 'A'] = {129.1, -1.0, 0.592, 0.459459};
        params['F' - 'A'] = {147.2, 0.0, 0.636, 1.00000};
        params['G' - 'A'] = {57.05, 0.0, 0.450, 0.648649};
        params['H' - 'A'] = {137.1, 0.5, 0.608, 0.513514};
        params['I' - 'A'] = {113.2, 0.0, 0.618, 0.972973};
        params['K' - 'A'] = {128.2, 1.0, 0.636, 0.513514};
        params['L' - 'A'] = {113.2, 0.0, 0.618, 0.972973};
        params['M' - 'A'] = {131.2, 0.0, 0.618, 0.837838};
        params['N' - 'A'] = {114.1, 0.0, 0.568, 0.432432};
        params['P' - 'A'] = {97.12, 0.0, 0.556, 1.00000};
        params['Q' - 'A'] = {128.1, 0.0, 0.602, 0.513514};
        params['R' - 'A'] = {156.2, 1.0, 0.656, 0.00000};
        params['S' - 'A'] = {87.08, 0.0, 0.518, 0.594595};
        params['T' - 'A'] = {101.1, 0.0, 0.562, 0.675676};
        params['V' - 'A'] = {99.07, 0.0, 0.586, 0.891892};
        params['W' - 'A'] = {186.2, 0.0, 0.678, 0.945946};
        params['Y' - 'A'] = {163.2, 0.0, 0.646, 0.864865};
        return params;
    }();

    const unsigned char upper =
        static_cast<unsigned char>(std::toupper(static_cast<unsigned char>(residue_code)));
    if (upper < 'A' || upper > 'Z') {
        throw std::runtime_error("Unsupported residue code in init spec.");
    }
    const HpsResidueParam& param = table[upper - 'A'];
    if (param.mass == 0.0) {
        throw std::runtime_error("Unsupported residue code in init spec.");
    }
    return param;
}

// Chain mass exactly as apply_forcefield_metadata assigns it: selected force-field
// table (HPS table as fallback, inaccessible types honored) plus the CALVADOS
// terminal mass patch for the declared charge_termini policy.
[[nodiscard]] double forcefield_chain_mass_gmol(
    const InitSpeciesSpec& species,
    const ParsedForcefield& forcefield,
    const std::string& termini_policy) {
    double mass = 0.0;
    for (std::size_t index = 0; index < species.sequence.size(); ++index) {
        const char residue =
            static_cast<char>(std::toupper(static_cast<unsigned char>(species.sequence[index])));
        const bool inaccessible = std::binary_search(
            species.inaccessible_residues.begin(),
            species.inaccessible_residues.end(),
            index + 1U);
        const auto& type_map =
            inaccessible ? forcefield.residue_to_inaccessible_type : forcefield.residue_to_type;
        double residue_mass = hps_param_for(residue).mass;
        const auto type_it = type_map.find(residue);
        if (type_it != type_map.end() && type_it->second < forcefield.particle_params.size() &&
            std::isfinite(forcefield.particle_params[type_it->second].mass)) {
            residue_mass = forcefield.particle_params[type_it->second].mass;
        }
        mass += residue_mass;
    }
    if (termini_policy == "both" || termini_policy == "n") {
        mass += kCalvadosNTerminalMassDa;
    }
    if (termini_policy == "both" || termini_policy == "c") {
        mass += kCalvadosCTerminalMassDa;
    }
    return mass;
}

[[nodiscard]] std::string chain_builder_name(InitChainBuilder builder) {
    switch (builder) {
        case InitChainBuilder::kSelfAvoidingWalk:
            return "saw";
        case InitChainBuilder::kArchimedeanSpiral:
            return "archimedean_spiral";
        case InitChainBuilder::kZigzag:
            return "zigzag";
    }
    return "unknown";
}

[[nodiscard]] std::string placement_mode_name(InitPlacementMode mode) {
    switch (mode) {
        case InitPlacementMode::kRandom:
            return "random";
        case InitPlacementMode::kCubicGrid:
            return "cubic_grid";
        case InitPlacementMode::kSlabGrid:
            return "slab_grid";
        case InitPlacementMode::kPackedSlab:
            return "packed_slab";
    }
    return "unknown";
}

[[nodiscard]] InitChainBuilder parse_chain_builder(const std::string& value) {
    const std::string normalized = lowercase(trim(value));
    if (normalized == "saw" || normalized == "self_avoiding_walk") {
        return InitChainBuilder::kSelfAvoidingWalk;
    }
    if (normalized == "archimedean_spiral" || normalized == "spiral") {
        return InitChainBuilder::kArchimedeanSpiral;
    }
    if (normalized == "zigzag") {
        return InitChainBuilder::kZigzag;
    }
    throw std::runtime_error("Unknown chain_builder in init spec: " + value);
}

[[nodiscard]] InitPlacementMode parse_placement_mode(const std::string& value) {
    const std::string normalized = lowercase(trim(value));
    if (normalized == "random") {
        return InitPlacementMode::kRandom;
    }
    if (normalized == "cubic_grid" || normalized == "grid") {
        return InitPlacementMode::kCubicGrid;
    }
    if (normalized == "slab_grid" || normalized == "slab") {
        return InitPlacementMode::kSlabGrid;
    }
    if (normalized == "packed_slab" || normalized == "dense_slab" ||
        normalized == "slab_random") {
        return InitPlacementMode::kPackedSlab;
    }
    throw std::runtime_error("Unknown placement_mode in init spec: " + value);
}

[[nodiscard]] double next_unit_double(hpcmd::rng::Pcg32& rng) {
    constexpr double kDenominator =
        static_cast<double>(std::numeric_limits<std::uint32_t>::max()) + 1.0;
    return (static_cast<double>(rng.next_u32()) + 0.5) / kDenominator;
}

[[nodiscard]] hpcmd::core::Box cubic_box(double box_size_nm) {
    return hpcmd::core::Box{
        Vec3d{box_size_nm, 0.0, 0.0},
        Vec3d{0.0, box_size_nm, 0.0},
        Vec3d{0.0, 0.0, box_size_nm},
    };
}

[[nodiscard]] hpcmd::core::Box orthorhombic_box(double x_nm, double y_nm, double z_nm) {
    return hpcmd::core::Box{
        Vec3d{x_nm, 0.0, 0.0},
        Vec3d{0.0, y_nm, 0.0},
        Vec3d{0.0, 0.0, z_nm},
    };
}

[[nodiscard]] double norm_sq(const Vec3d& value) {
    return value.x * value.x + value.y * value.y + value.z * value.z;
}

inline constexpr std::size_t kNoSpatialIndex = std::numeric_limits<std::size_t>::max();

struct SpatialParticle {
    Vec3d position{};
    double sigma_nm = 0.0;
    std::size_t chain_index = kNoSpatialIndex;
    std::size_t assembly_index = kNoSpatialIndex;
};

class PeriodicParticleGrid {
public:
    PeriodicParticleGrid(
        const hpcmd::core::Box& box,
        double cutoff_nm,
        std::size_t expected_particles)
        : box_(box), lengths_(hpcmd::core::orthorhombic_box_lengths(box)) {
        if (!std::isfinite(cutoff_nm) || cutoff_nm <= 0.0) {
            throw std::runtime_error("Particle packing grid requires a finite positive cutoff.");
        }
        counts_[0] = axis_cell_count(lengths_.x, cutoff_nm);
        counts_[1] = axis_cell_count(lengths_.y, cutoff_nm);
        counts_[2] = axis_cell_count(lengths_.z, cutoff_nm);
        cells_.reserve(std::max<std::size_t>(expected_particles / 2U, 16U));
    }

    [[nodiscard]] bool overlaps_candidate(
        const std::vector<Vec3d>& positions,
        const std::vector<double>& sigmas_nm,
        double overlap_scale) const {
        if (positions.size() != sigmas_nm.size()) {
            throw std::runtime_error("Packed-slab particle positions and sigma values do not match.");
        }
        for (std::size_t i = 0; i < positions.size(); ++i) {
            bool overlap = false;
            for_each_neighbor(positions[i], [&](const SpatialParticle& existing) {
                const double threshold_nm =
                    overlap_scale * 0.5 * (sigmas_nm[i] + existing.sigma_nm);
                const Vec3d delta = hpcmd::core::min_image_delta(
                    positions[i], existing.position, box_);
                if (norm_sq(delta) < threshold_nm * threshold_nm) {
                    overlap = true;
                    return false;
                }
                return true;
            });
            if (overlap) {
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] double max_overlap_with(
        const Vec3d& position,
        double sigma_nm,
        double overlap_scale,
        std::size_t chain_index,
        std::size_t assembly_index) const {
        double max_overlap_nm = 0.0;
        for_each_neighbor(position, [&](const SpatialParticle& existing) {
            if (existing.chain_index == chain_index ||
                (assembly_index != kNoSpatialIndex &&
                 existing.assembly_index == assembly_index)) {
                return true;
            }
            const double threshold_nm =
                overlap_scale * 0.5 * (sigma_nm + existing.sigma_nm);
            const Vec3d delta = hpcmd::core::min_image_delta(
                position, existing.position, box_);
            const double distance_nm = std::sqrt(std::max(norm_sq(delta), 1.0e-24));
            max_overlap_nm = std::max(max_overlap_nm, threshold_nm - distance_nm);
            return true;
        });
        return std::max(0.0, max_overlap_nm);
    }

    void insert(
        const Vec3d& position,
        double sigma_nm,
        std::size_t chain_index = kNoSpatialIndex,
        std::size_t assembly_index = kNoSpatialIndex) {
        cells_[cell_key(position)].push_back(
            SpatialParticle{position, sigma_nm, chain_index, assembly_index});
    }

    void insert_candidate(
        const std::vector<Vec3d>& positions,
        const std::vector<double>& sigmas_nm) {
        if (positions.size() != sigmas_nm.size()) {
            throw std::runtime_error("Packed-slab particle positions and sigma values do not match.");
        }
        for (std::size_t i = 0; i < positions.size(); ++i) {
            insert(positions[i], sigmas_nm[i]);
        }
    }

private:
    [[nodiscard]] static std::size_t axis_cell_count(double length_nm, double cutoff_nm) {
        return std::max<std::size_t>(
            1U,
            static_cast<std::size_t>(std::floor(length_nm / cutoff_nm)));
    }

    [[nodiscard]] static std::size_t axis_index(
        double coordinate_nm,
        double length_nm,
        std::size_t count) {
        const double wrapped_nm =
            coordinate_nm - std::floor(coordinate_nm / length_nm) * length_nm;
        const double scaled = wrapped_nm / length_nm * static_cast<double>(count);
        return std::min(
            count - 1U,
            static_cast<std::size_t>(std::floor(std::max(0.0, scaled))));
    }

    [[nodiscard]] static std::size_t neighbor_index(
        std::size_t base,
        int offset,
        std::size_t count) {
        const auto signed_count = static_cast<std::ptrdiff_t>(count);
        auto value = (static_cast<std::ptrdiff_t>(base) + offset) % signed_count;
        if (value < 0) {
            value += signed_count;
        }
        return static_cast<std::size_t>(value);
    }

    [[nodiscard]] std::size_t cell_key(const Vec3d& position) const {
        const std::size_t ix = axis_index(position.x, lengths_.x, counts_[0]);
        const std::size_t iy = axis_index(position.y, lengths_.y, counts_[1]);
        const std::size_t iz = axis_index(position.z, lengths_.z, counts_[2]);
        return (ix * counts_[1] + iy) * counts_[2] + iz;
    }

    template <typename Visitor>
    void for_each_neighbor(const Vec3d& position, Visitor&& visitor) const {
        const std::size_t ix = axis_index(position.x, lengths_.x, counts_[0]);
        const std::size_t iy = axis_index(position.y, lengths_.y, counts_[1]);
        const std::size_t iz = axis_index(position.z, lengths_.z, counts_[2]);
        for (int dx = -1; dx <= 1; ++dx) {
            const std::size_t nx = neighbor_index(ix, dx, counts_[0]);
            for (int dy = -1; dy <= 1; ++dy) {
                const std::size_t ny = neighbor_index(iy, dy, counts_[1]);
                for (int dz = -1; dz <= 1; ++dz) {
                    const std::size_t nz = neighbor_index(iz, dz, counts_[2]);
                    const std::size_t key = (nx * counts_[1] + ny) * counts_[2] + nz;
                    const auto cell = cells_.find(key);
                    if (cell == cells_.end()) {
                        continue;
                    }
                    for (const auto& particle : cell->second) {
                        if (!visitor(particle)) {
                            return;
                        }
                    }
                }
            }
        }
    }

    hpcmd::core::Box box_{};
    Vec3d lengths_{};
    std::array<std::size_t, 3> counts_{1U, 1U, 1U};
    std::unordered_map<std::size_t, std::vector<SpatialParticle>> cells_{};
};

[[nodiscard]] Vec3d add(const Vec3d& lhs, const Vec3d& rhs) {
    return Vec3d{lhs.x + rhs.x, lhs.y + rhs.y, lhs.z + rhs.z};
}

[[nodiscard]] Vec3d sub(const Vec3d& lhs, const Vec3d& rhs) {
    return Vec3d{lhs.x - rhs.x, lhs.y - rhs.y, lhs.z - rhs.z};
}

[[nodiscard]] Vec3d scale(const Vec3d& value, double factor) {
    return Vec3d{value.x * factor, value.y * factor, value.z * factor};
}

[[nodiscard]] Vec3d random_signed_offset(double amplitude_nm, hpcmd::rng::Pcg32& rng) {
    if (amplitude_nm <= 0.0) {
        return Vec3d{};
    }
    const auto sample = [&]() {
        return (2.0 * next_unit_double(rng) - 1.0) * amplitude_nm;
    };
    return Vec3d{sample(), sample(), sample()};
}

[[nodiscard]] Vec3d random_unit_direction(hpcmd::rng::Pcg32& rng) {
    const double z = 2.0 * next_unit_double(rng) - 1.0;
    const double phi = 2.0 * std::numbers::pi * next_unit_double(rng);
    const double radius = std::sqrt(std::max(0.0, 1.0 - z * z));
    return Vec3d{radius * std::cos(phi), radius * std::sin(phi), z};
}

[[nodiscard]] std::array<double, 4> random_unit_quaternion(hpcmd::rng::Pcg32& rng) {
    const double u1 = std::clamp(next_unit_double(rng), 1.0e-12, 1.0 - 1.0e-12);
    const double u2 = next_unit_double(rng);
    const double u3 = next_unit_double(rng);
    const double sqrt1 = std::sqrt(1.0 - u1);
    const double sqrt2 = std::sqrt(u1);
    const double theta1 = 2.0 * std::numbers::pi * u2;
    const double theta2 = 2.0 * std::numbers::pi * u3;
    return {
        sqrt1 * std::sin(theta1),
        sqrt1 * std::cos(theta1),
        sqrt2 * std::sin(theta2),
        sqrt2 * std::cos(theta2),
    };
}

[[nodiscard]] std::array<double, 4> identity_quaternion() {
    return {0.0, 0.0, 0.0, 1.0};
}

[[nodiscard]] Vec3d rotate_vec3(const Vec3d& value, const std::array<double, 4>& q) {
    const double x = q[0];
    const double y = q[1];
    const double z = q[2];
    const double w = q[3];
    const double xx = x * x;
    const double yy = y * y;
    const double zz = z * z;
    const double xy = x * y;
    const double xz = x * z;
    const double yz = y * z;
    const double wx = w * x;
    const double wy = w * y;
    const double wz = w * z;
    return Vec3d{
        (1.0 - 2.0 * (yy + zz)) * value.x + 2.0 * (xy - wz) * value.y + 2.0 * (xz + wy) * value.z,
        2.0 * (xy + wz) * value.x + (1.0 - 2.0 * (xx + zz)) * value.y + 2.0 * (yz - wx) * value.z,
        2.0 * (xz - wy) * value.x + 2.0 * (yz + wx) * value.y + (1.0 - 2.0 * (xx + yy)) * value.z,
    };
}

[[nodiscard]] ChainTemplate finalize_chain_template(
    std::vector<Vec3d> positions,
    std::string_view sequence) {
    Vec3d center{};
    double mass_per_chain_gmol = 0.0;
    for (std::size_t i = 0; i < positions.size(); ++i) {
        const auto& param = hps_param_for(sequence[i]);
        center = add(center, positions[i]);
        mass_per_chain_gmol += param.mass;
    }
    center = scale(center, 1.0 / static_cast<double>(positions.size()));
    double enclosing_radius_nm = 0.0;
    for (auto& position : positions) {
        position = sub(position, center);
        enclosing_radius_nm = std::max(enclosing_radius_nm, std::sqrt(norm_sq(position)));
    }
    return ChainTemplate{std::move(positions), enclosing_radius_nm, mass_per_chain_gmol, center};
}

[[nodiscard]] ChainTemplate build_self_avoiding_walk(
    const InitSpeciesSpec& species,
    double bond_length_nm,
    const std::vector<double>& particle_sigmas_nm,
    double overlap_scale,
    hpcmd::rng::Pcg32& rng) {
    if (species.sequence.empty()) {
        throw std::runtime_error("Species sequence must not be empty.");
    }
    if (particle_sigmas_nm.size() != species.sequence.size()) {
        throw std::runtime_error("Self-avoiding walk sigma table does not match the sequence.");
    }
    if (!std::isfinite(overlap_scale) || overlap_scale <= 0.0) {
        throw std::runtime_error("Self-avoiding walk requires a positive overlap scale.");
    }

    constexpr std::size_t kMaxRestarts = 256;
    constexpr std::size_t kCandidatesPerStep = 256;

    for (std::size_t restart = 0; restart < kMaxRestarts; ++restart) {
        std::vector<Vec3d> positions;
        positions.reserve(species.sequence.size());
        positions.push_back(Vec3d{0.0, 0.0, 0.0});
        bool success = true;

        for (std::size_t residue_index = 1; residue_index < species.sequence.size(); ++residue_index) {
            bool placed = false;
            for (std::size_t attempt = 0; attempt < kCandidatesPerStep; ++attempt) {
                const Vec3d candidate = add(
                    positions.back(),
                    scale(random_unit_direction(rng), bond_length_nm));
                bool clashes = false;
                for (std::size_t existing_index = 0;
                     existing_index + 1U < positions.size();
                     ++existing_index) {
                    const double exclusion_distance_nm = overlap_scale * 0.5 *
                        (particle_sigmas_nm[residue_index] + particle_sigmas_nm[existing_index]);
                    if (norm_sq(sub(candidate, positions[existing_index])) <
                        exclusion_distance_nm * exclusion_distance_nm) {
                        clashes = true;
                        break;
                    }
                }
                if (!clashes) {
                    positions.push_back(candidate);
                    placed = true;
                    break;
                }
            }
            if (!placed) {
                success = false;
                break;
            }
        }

        if (!success) {
            continue;
        }

        return finalize_chain_template(std::move(positions), species.sequence);
    }

    throw std::runtime_error(
        "Unable to construct a self-avoiding walk template for species '" + species.name + "'.");
}

[[nodiscard]] ChainTemplate build_archimedean_spiral(
    const InitSpeciesSpec& species,
    double bond_length_nm,
    const std::vector<double>& particle_sigmas_nm,
    double overlap_scale) {
    if (species.sequence.empty()) {
        throw std::runtime_error("Species sequence must not be empty.");
    }
    if (particle_sigmas_nm.size() != species.sequence.size()) {
        throw std::runtime_error("Archimedean spiral sigma table does not match the sequence.");
    }
    if (!std::isfinite(overlap_scale) || overlap_scale <= 0.0) {
        throw std::runtime_error("Archimedean spiral requires a positive overlap scale.");
    }

    const double max_sigma_nm =
        *std::max_element(particle_sigmas_nm.begin(), particle_sigmas_nm.end());
    const double turn_spacing_nm = std::max(
        2.5 * bond_length_nm,
        overlap_scale * max_sigma_nm + 0.15);
    const double radial_rate_nm = turn_spacing_nm / (2.0 * std::numbers::pi);
    const auto spiral_position = [&](double theta) {
        const double radius_nm = radial_rate_nm * theta;
        return Vec3d{
            radius_nm * std::cos(theta),
            radius_nm * std::sin(theta),
            0.0,
        };
    };

    std::vector<Vec3d> positions;
    positions.reserve(species.sequence.size());
    double theta = 2.0 * std::numbers::pi;
    positions.push_back(spiral_position(theta));
    for (std::size_t residue_index = 1;
         residue_index < species.sequence.size();
         ++residue_index) {
        const Vec3d previous = positions.back();
        const double local_radius_nm = radial_rate_nm * theta;
        double delta_theta = 1.5 * bond_length_nm /
            std::sqrt(local_radius_nm * local_radius_nm +
                      radial_rate_nm * radial_rate_nm);
        delta_theta = std::max(delta_theta, 1.0e-4);
        double lower = theta;
        double upper = theta + delta_theta;
        while (std::sqrt(norm_sq(sub(spiral_position(upper), previous))) < bond_length_nm) {
            delta_theta *= 2.0;
            upper = theta + delta_theta;
            if (delta_theta > 2.0 * std::numbers::pi) {
                throw std::runtime_error(
                    "Unable to advance Archimedean spiral by one backbone bond.");
            }
        }
        for (int iteration = 0; iteration < 64; ++iteration) {
            const double middle = 0.5 * (lower + upper);
            const double distance_nm =
                std::sqrt(norm_sq(sub(spiral_position(middle), previous)));
            if (distance_nm < bond_length_nm) {
                lower = middle;
            } else {
                upper = middle;
            }
        }
        theta = 0.5 * (lower + upper);
        positions.push_back(spiral_position(theta));
    }

    for (std::size_t i = 0; i < positions.size(); ++i) {
        for (std::size_t j = 0; j + 1U < i; ++j) {
            const double exclusion_nm = overlap_scale * 0.5 *
                (particle_sigmas_nm[i] + particle_sigmas_nm[j]);
            if (norm_sq(sub(positions[i], positions[j])) <
                exclusion_nm * exclusion_nm) {
                throw std::runtime_error(
                    "Archimedean spiral generated an internal excluded-volume clash.");
            }
        }
    }
    return finalize_chain_template(std::move(positions), species.sequence);
}

[[nodiscard]] ChainTemplate build_zigzag_chain(
    const InitSpeciesSpec& species,
    double bond_length_nm) {
    if (species.sequence.empty()) {
        throw std::runtime_error("Species sequence must not be empty.");
    }

    constexpr int kMaxX = 6;
    constexpr int kMaxY = 6;
    int x = 0;
    int y = 0;
    int z = 0;
    int dx = 1;
    int dy = 1;

    std::vector<Vec3d> positions;
    positions.reserve(species.sequence.size());
    for (std::size_t residue_index = 0; residue_index < species.sequence.size(); ++residue_index) {
        positions.push_back(Vec3d{
            static_cast<double>(x) * bond_length_nm,
            static_cast<double>(y) * bond_length_nm,
            static_cast<double>(z) * bond_length_nm,
        });
        if ((x + dx >= kMaxX) || (x + dx < 0)) {
            if ((y + dy >= kMaxY) || (y + dy < 0)) {
                ++z;
                dy *= -1;
                dx *= -1;
            } else {
                y += dy;
                dx *= -1;
            }
        } else {
            x += dx;
        }
    }
    return finalize_chain_template(std::move(positions), species.sequence);
}

[[nodiscard]] bool has_rectangular_box(const InitSpec& spec) {
    return spec.box_x_nm > 0.0 || spec.box_y_nm > 0.0 || spec.box_z_nm > 0.0;
}

[[nodiscard]] hpcmd::core::Box resolve_box(
    const InitSpec& spec,
    std::size_t total_chains) {
    if (spec.box_size_nm > 0.0) {
        return cubic_box(spec.box_size_nm);
    }
    if (has_rectangular_box(spec)) {
        return orthorhombic_box(spec.box_x_nm, spec.box_y_nm, spec.box_z_nm);
    }
    if (spec.target_total_concentration_mM <= 0.0) {
        throw std::runtime_error(
            "init spec requires either box_size_nm, box_x_nm/box_y_nm/box_z_nm, or target_total_concentration_mM.");
    }
    const double concentration_mol_per_l = spec.target_total_concentration_mM * 1.0e-3;
    const double volume_l = static_cast<double>(total_chains) / (kAvogadro * concentration_mol_per_l);
    const double volume_nm3 = volume_l * 1.0e24;
    return cubic_box(std::cbrt(volume_nm3));
}

[[nodiscard]] double representative_box_size_nm(const hpcmd::core::Box& box) {
    const Vec3d lengths = hpcmd::core::orthorhombic_box_lengths(box);
    return std::cbrt(lengths.x * lengths.y * lengths.z);
}

[[nodiscard]] std::vector<std::size_t> build_particle_to_chain(const Model& model) {
    std::vector<std::size_t> chain_of_particle(model.particle_count(), 0);
    for (std::size_t chain_index = 0; chain_index < model.chain_count; ++chain_index) {
        for (std::size_t particle = model.chain_offsets[chain_index];
             particle < model.chain_offsets[chain_index + 1];
             ++particle) {
            chain_of_particle[particle] = chain_index;
        }
    }
    return chain_of_particle;
}

[[nodiscard]] double compute_max_interchain_overlap_nm(
    const Model& model,
    double overlap_scale) {
    if (model.particle_count() == 0U) {
        return 0.0;
    }
    const auto particle_chain = build_particle_to_chain(model);
    double max_sigma_nm = 0.0;
    for (std::size_t i = 0; i < model.particle_count(); ++i) {
        max_sigma_nm = std::max(max_sigma_nm, model.particles.sigma[i]);
    }
    PeriodicParticleGrid grid(
        model.box,
        overlap_scale * max_sigma_nm,
        model.particle_count());
    double max_overlap = 0.0;
    for (std::size_t i = 0; i < model.particle_count(); ++i) {
        const std::size_t chain_index = particle_chain[i];
        const std::size_t assembly_index =
            chain_index < model.chain_assembly_ids.size()
                ? model.chain_assembly_ids[chain_index]
                : kNoSpatialIndex;
        const Vec3d position{
            model.initial_state.x[i],
            model.initial_state.y[i],
            model.initial_state.z[i],
        };
        max_overlap = std::max(
            max_overlap,
            grid.max_overlap_with(
                position,
                model.particles.sigma[i],
                overlap_scale,
                chain_index,
                assembly_index));
        grid.insert(
            position,
            model.particles.sigma[i],
            chain_index,
            assembly_index);
    }
    return max_overlap;
}

[[nodiscard]] bool placement_ok(
    const Vec3d& candidate,
    double candidate_radius,
    const hpcmd::core::Box& box,
    const std::vector<UnitPlacement>& placed,
    const std::vector<double>& radii_nm) {
    for (const auto& existing : placed) {
        const Vec3d delta = hpcmd::core::min_image_delta(candidate, existing.center, box);
        const double min_center_distance =
            0.8 * (candidate_radius + radii_nm[existing.template_index]) + 1.0;
        if (norm_sq(delta) < min_center_distance * min_center_distance) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] std::vector<Vec3d> instantiate_unit_positions(
    const InitPlacementTemplate& unit_template,
    Vec3d center,
    const hpcmd::core::Box& box,
    const std::array<double, 4>& quaternion) {
    std::vector<Vec3d> positions;
    positions.reserve(unit_template.positions.size());
    for (const auto& position : unit_template.positions) {
        positions.push_back(
            hpcmd::core::wrap_vector(
                add(center, rotate_vec3(position, quaternion)),
                box));
    }
    return positions;
}

[[nodiscard]] InitPlacementTemplate make_sequence_placement_template(
    const InitSpeciesSpec& species,
    ChainTemplate chain_template,
    double bond_k,
    double bond_r0_nm) {
    InitPlacementTemplate result;
    result.name = species.name;
    result.enclosing_radius_nm = chain_template.enclosing_radius_nm;
    result.origin_to_center = chain_template.origin_to_center;
    result.positions = chain_template.positions;
    result.chain_offsets = {0U, result.positions.size()};
    InitTemplateChain chain;
    chain.label = species.name;
    chain.sequence = species.sequence;
    chain.positions = result.positions;
    chain.residue_indices.resize(species.sequence.size(), 0U);
    chain.domain_ids.assign(species.sequence.size(), hpcmd::core::kNoRestraintGroup);
    for (std::size_t residue = 0; residue < species.sequence.size(); ++residue) {
        chain.residue_indices[residue] = static_cast<std::uint32_t>(residue + 1U);
        if (residue > 0U) {
            result.bonds.push_back(InitTemplateBond{
                residue - 1U,
                residue,
                bond_k,
                bond_r0_nm,
                hpcmd::core::BondKind::kBackbone,
                hpcmd::core::kNoRestraintGroup,
            });
        }
    }
    result.chains.push_back(std::move(chain));
    return result;
}

[[nodiscard]] std::filesystem::path resolve_forcefield_path(const InitSpec& spec) {
    std::filesystem::path path(spec.forcefield.param_file);
    const std::string token = lowercase(path.string());
    if (token == "hps_kr" || token == "hps-kr" ||
        token == "builtin:hps_kr" || token == "builtin:hps-kr" ||
        token == "hps_urry" || token == "hps-urry" ||
        token == "builtin:hps_urry" || token == "builtin:hps-urry" ||
        token == "calvados3" || token == "builtin:calvados3" ||
        token == "mpipi" || token == "mpipi2021" ||
        token == "builtin:mpipi" || token == "builtin:mpipi2021") {
        return path;
    }
    if (path.empty() || path.is_absolute() || spec.source_directory.empty()) {
        return path;
    }
    return spec.source_directory / path;
}

void apply_forcefield_metadata(
    Model& model,
    const InitSpec& spec,
    const ParsedForcefield& forcefield) {
    model.forcefield = forcefield.metadata;
    if (model.forcefield.id.empty()) {
        model.forcefield.id = spec.forcefield.name.empty() ? "custom_cg" : spec.forcefield.name;
    }
    if (model.forcefield.source_path.empty() && !spec.forcefield.param_file.empty()) {
        model.forcefield.source_path = spec.forcefield.param_file;
    }
    if (model.forcefield.type_names.empty()) {
        model.forcefield.type_names = make_hps_kr_forcefield().metadata.type_names;
    }

    model.residue_names.assign(model.particle_count(), {});
    model.bead_names.assign(model.particle_count(), {});
    model.particles.type_id.assign(model.particle_count(), 0U);
    const bool is_calvados3 =
        lowercase(forcefield.metadata.model) == "calvados" ||
        lowercase(forcefield.metadata.parameter_set) == "calvados3";
    const bool strict_residue_table =
        is_calvados3 ||
        lowercase(forcefield.metadata.model) == "mpipi" ||
        lowercase(forcefield.metadata.parameter_set) == "mpipi2021";

    std::size_t particle = 0;
    for (std::size_t chain = 0; chain < model.chain_count; ++chain) {
        const std::size_t species_index =
            chain < model.chain_species.size() ? model.chain_species[chain] : 0U;
        const std::string& sequence = spec.species.at(species_index).sequence;
        for (std::size_t residue_index = 0; residue_index < sequence.size(); ++residue_index) {
            if (particle >= model.particle_count()) {
                return;
            }
            const char residue =
                static_cast<char>(std::toupper(static_cast<unsigned char>(sequence[residue_index])));
            model.residue_names[particle] = std::string(1, residue);
            model.bead_names[particle] =
                spec.species[species_index].name + ":" + std::to_string(residue_index);

            const bool inaccessible = std::binary_search(
                spec.species[species_index].inaccessible_residues.begin(),
                spec.species[species_index].inaccessible_residues.end(),
                residue_index + 1U);
            const auto& type_map =
                inaccessible ? forcefield.residue_to_inaccessible_type : forcefield.residue_to_type;
            const auto type_it = type_map.find(residue);
            if (type_it != type_map.end()) {
                model.particles.type_id[particle] = static_cast<std::uint32_t>(type_it->second);
                if (type_it->second < forcefield.particle_params.size()) {
                    const ForcefieldParticleParam& params = forcefield.particle_params[type_it->second];
                    if (std::isfinite(params.mass)) {
                        model.particles.mass[particle] = params.mass;
                    }
                    if (std::isfinite(params.sigma)) {
                        model.particles.sigma[particle] = params.sigma;
                    }
                    if (std::isfinite(params.hydropathy)) {
                        model.particles.hydropathy[particle] = params.hydropathy;
                    }
                    if (std::isfinite(params.charge)) {
                        model.particles.charge[particle] = params.charge;
                    }
                }
            } else if (strict_residue_table) {
                throw std::runtime_error(
                    "Forcefield " + model.forcefield.id +
                    " has no particle parameter for residue " + std::string(1, residue) + ".");
            }
            ++particle;
        }
    }

    const std::string termini = canonical_termini_policy(spec.forcefield.charge_termini);
    const bool has_ionic_strength = spec.forcefield.ionic_strength_mM > 0.0;
    const bool has_explicit_debye = spec.forcefield.debye_screening_length_nm > 0.0;
    const bool has_explicit_permittivity = spec.forcefield.relative_permittivity > 0.0;
    const bool has_explicit_scale = spec.forcefield.electrostatic_scale >= 0.0;
    const bool has_solution_ph = spec.forcefield.solution_pH >= 0.0;
    const bool has_terminal_policy = termini != "unspecified";
    const bool has_solution_override =
        has_ionic_strength || has_explicit_debye || has_explicit_permittivity ||
        has_explicit_scale || has_solution_ph || has_terminal_policy;
    if (has_solution_override && !is_calvados3) {
        throw std::runtime_error(
            "Native solution-condition and charge overrides currently require CALVADOS3.");
    }

    if (has_ionic_strength) {
        const double temperature_K = spec.forcefield.electrostatic_temperature_K;
        const double relative_permittivity = has_explicit_permittivity
            ? spec.forcefield.relative_permittivity
            : water_relative_permittivity(temperature_K);
        if (!std::isfinite(relative_permittivity) || relative_permittivity <= 1.0) {
            throw std::runtime_error(
                "The CALVADOS3 water dielectric model is invalid at the requested temperature.");
        }
        model.forcefield.ionic_strength_mM = spec.forcefield.ionic_strength_mM;
        model.forcefield.electrostatic_temperature_K = temperature_K;
        model.forcefield.relative_permittivity = relative_permittivity;
        model.forcefield.debye_screening_length_nm = debye_length_nm(
            spec.forcefield.ionic_strength_mM,
            temperature_K,
            relative_permittivity);
        model.forcefield.debye_electrostatic_coeff = kCoulombKjMolNmPerE2;
        model.forcefield.electrostatic_scale = has_explicit_scale
            ? spec.forcefield.electrostatic_scale
            : 1.0 / relative_permittivity;
    } else {
        if (has_explicit_debye) {
            model.forcefield.debye_screening_length_nm =
                spec.forcefield.debye_screening_length_nm;
        }
        if (has_explicit_permittivity) {
            model.forcefield.electrostatic_temperature_K =
                spec.forcefield.electrostatic_temperature_K;
            model.forcefield.relative_permittivity = spec.forcefield.relative_permittivity;
            model.forcefield.debye_electrostatic_coeff = kCoulombKjMolNmPerE2;
            if (!has_explicit_scale) {
                model.forcefield.electrostatic_scale =
                    1.0 / spec.forcefield.relative_permittivity;
            }
        }
        if (has_explicit_scale) {
            model.forcefield.electrostatic_scale = spec.forcefield.electrostatic_scale;
        }
    }

    if (has_solution_ph) {
        const double histidine_charge =
            1.0 / (1.0 + std::pow(10.0, spec.forcefield.solution_pH - kHistidinePka));
        for (std::size_t index = 0; index < model.particle_count(); ++index) {
            if (model.residue_names[index] == "H") {
                model.particles.charge[index] = histidine_charge;
            }
        }
        model.forcefield.solution_pH = spec.forcefield.solution_pH;
    }
    if (has_terminal_policy) {
        const bool charge_n = termini == "both" || termini == "n";
        const bool charge_c = termini == "both" || termini == "c";
        for (std::size_t chain = 0; chain < model.chain_count; ++chain) {
            const std::size_t begin = model.chain_offsets.at(chain);
            const std::size_t end = model.chain_offsets.at(chain + 1U);
            if (begin == end) {
                continue;
            }
            // CALVADOS patch_terminal_qs/patch_terminal_mws: +1 e and +2 Da on the
            // N-terminal bead, -1 e and +16 Da on the C-terminal bead.
            if (charge_n) {
                model.particles.charge[begin] += 1.0;
                model.particles.mass[begin] += kCalvadosNTerminalMassDa;
            }
            if (charge_c) {
                model.particles.charge[end - 1U] -= 1.0;
                model.particles.mass[end - 1U] += kCalvadosCTerminalMassDa;
            }
        }
        model.forcefield.charge_termini = termini;
    }
    if (has_solution_ph || has_terminal_policy) {
        std::ostringstream charge_policy;
        charge_policy << "calvados_henderson_hasselbalch_histidine_pka6"
                      << ";pH=";
        if (has_solution_ph) {
            charge_policy << std::setprecision(17) << spec.forcefield.solution_pH;
        } else {
            charge_policy << "fixed_histidine";
        }
        charge_policy << ";termini=" << termini;
        model.forcefield.charge_policy = charge_policy.str();
    }
    if (has_solution_override) {
        std::ostringstream normalized;
        normalized << model.forcefield.hash
                   << "|ionic_strength_mM=" << std::setprecision(17)
                   << model.forcefield.ionic_strength_mM
                   << "|electrostatic_temperature_K="
                   << model.forcefield.electrostatic_temperature_K
                   << "|relative_permittivity=" << model.forcefield.relative_permittivity
                   << "|debye_screening_length_nm="
                   << model.forcefield.debye_screening_length_nm
                   << "|electrostatic_scale=" << model.forcefield.electrostatic_scale
                   << "|solution_pH=" << model.forcefield.solution_pH
                   << "|charge_termini=" << model.forcefield.charge_termini;
        model.forcefield.hash = "sha256:" + hpcmd::core::sha256_hex(normalized.str());
    }
}

[[nodiscard]] Model build_model_from_placements(
    const InitSpec& spec,
    const std::vector<InitPlacementTemplate>& templates,
    const std::vector<UnitPlacement>& placements,
    const hpcmd::core::Box& box) {
    Model model;
    model.name = spec.name;
    model.box = box;
    for (const auto& placement : placements) {
        model.chain_count += templates.at(placement.template_index).chains.size();
    }
    model.species.reserve(spec.species.size());
    for (const auto& species : spec.species) {
        model.species.push_back(ModelSpecies{species.name, species.sequence});
    }

    std::vector<UnitPlacement> ordered = placements;
    std::sort(ordered.begin(), ordered.end(), [](const UnitPlacement& lhs, const UnitPlacement& rhs) {
        return lhs.unit_index < rhs.unit_index;
    });

    std::size_t particle_count = 0;
    for (const auto& placement : ordered) {
        particle_count += placement.positions.size();
    }
    model.particles.resize(particle_count);
    model.initial_state.resize(particle_count);
    model.chain_offsets.reserve(model.chain_count + 1);
    model.chain_species.reserve(model.chain_count);
    model.chain_offsets.push_back(0);
    model.chain_labels.reserve(model.chain_count);
    model.chain_assembly_ids.reserve(model.chain_count);
    model.particle_residue_indices.reserve(particle_count);
    model.particle_domain_ids.reserve(particle_count);

    std::size_t particle_index = 0;
    for (const auto& placement : ordered) {
        const auto& unit_template = templates.at(placement.template_index);
        const std::size_t species_index = placement.template_index;
        const std::size_t particle_base = particle_index;
        std::vector<std::uint32_t> group_map(unit_template.restraint_group_names.size());
        for (std::size_t group = 0; group < unit_template.restraint_group_names.size(); ++group) {
            if (model.restraint_group_names.size() >=
                static_cast<std::size_t>(hpcmd::core::kNoRestraintGroup)) {
                throw std::runtime_error("Structured init generated too many restraint groups.");
            }
            group_map[group] = static_cast<std::uint32_t>(model.restraint_group_names.size());
            model.restraint_group_names.push_back(
                spec.species[species_index].name + "_" + std::to_string(placement.unit_index) + ":" +
                unit_template.restraint_group_names[group]);
        }

        for (std::size_t local_chain = 0; local_chain < unit_template.chains.size(); ++local_chain) {
            const auto& chain = unit_template.chains[local_chain];
            model.chain_species.push_back(species_index);
            model.chain_assembly_ids.push_back(placement.unit_index);
            model.chain_labels.push_back(
                spec.species[species_index].name + "_" + std::to_string(placement.unit_index) + ":" + chain.label);
            for (std::size_t residue = 0; residue < chain.sequence.size(); ++residue) {
                const std::size_t local_particle = unit_template.chain_offsets[local_chain] + residue;
                const auto& param = hps_param_for(chain.sequence[residue]);
                model.particles.mass[particle_index] = param.mass;
                model.particles.sigma[particle_index] = param.sigma;
                model.particles.hydropathy[particle_index] = param.hydropathy;
                model.particles.charge[particle_index] = param.charge;
                model.initial_state.x[particle_index] = placement.positions[local_particle].x;
                model.initial_state.y[particle_index] = placement.positions[local_particle].y;
                model.initial_state.z[particle_index] = placement.positions[local_particle].z;
                model.initial_state.vx[particle_index] = 0.0;
                model.initial_state.vy[particle_index] = 0.0;
                model.initial_state.vz[particle_index] = 0.0;
                model.initial_state.fx[particle_index] = 0.0;
                model.initial_state.fy[particle_index] = 0.0;
                model.initial_state.fz[particle_index] = 0.0;
                model.particle_residue_indices.push_back(chain.residue_indices[residue]);
                const std::uint32_t local_domain = chain.domain_ids[residue];
                model.particle_domain_ids.push_back(
                    local_domain == hpcmd::core::kNoRestraintGroup
                        ? hpcmd::core::kNoRestraintGroup
                        : group_map.at(local_domain));
                ++particle_index;
            }
            model.chain_offsets.push_back(particle_index);
        }

        for (const auto& bond : unit_template.bonds) {
            model.bonds.push_back(Bond{
                particle_base + bond.i,
                particle_base + bond.j,
                bond.force_constant,
                bond.equilibrium_distance,
            });
            model.bond_kinds.push_back(bond.kind);
            model.bond_group_ids.push_back(
                bond.group_id == hpcmd::core::kNoRestraintGroup
                    ? hpcmd::core::kNoRestraintGroup
                    : group_map.at(bond.group_id));
        }
    }

    for (std::size_t i = particle_count; i < model.initial_state.padded_count; ++i) {
        model.particles.mass[i] = 0.0;
        model.particles.sigma[i] = 0.0;
        model.particles.hydropathy[i] = 0.0;
        model.particles.charge[i] = 0.0;
        model.initial_state.x[i] = 0.0;
        model.initial_state.y[i] = 0.0;
        model.initial_state.z[i] = 0.0;
        model.initial_state.vx[i] = 0.0;
        model.initial_state.vy[i] = 0.0;
        model.initial_state.vz[i] = 0.0;
        model.initial_state.fx[i] = 0.0;
        model.initial_state.fy[i] = 0.0;
        model.initial_state.fz[i] = 0.0;
    }

    for (const auto& unit_template : templates) {
        if (!unit_template.source_path.empty()) {
            model.structure_source_files.push_back(unit_template.source_path);
            model.structure_source_hashes.push_back(unit_template.source_hash);
        }
    }
    return model;
}

void validate_spec(const InitSpec& spec) {
    if (spec.name.empty()) {
        throw std::runtime_error("init spec is missing [system] name.");
    }
    if ((spec.bond_k > 0.0) != (spec.bond_r0_nm > 0.0)) {
        throw std::runtime_error("init spec must define both bond_k and bond_r0_nm, or omit both for forcefield defaults.");
    }
    const bool has_box = spec.box_size_nm > 0.0;
    const bool has_rect_box = has_rectangular_box(spec);
    const bool has_concentration = spec.target_total_concentration_mM > 0.0;
    const int box_spec_count = (has_box ? 1 : 0) + (has_rect_box ? 1 : 0) + (has_concentration ? 1 : 0);
    if (box_spec_count != 1) {
        throw std::runtime_error(
            "init spec must define exactly one of box_size_nm, box_x_nm/box_y_nm/box_z_nm, or target_total_concentration_mM.");
    }
    if (has_rect_box && (spec.box_x_nm <= 0.0 || spec.box_y_nm <= 0.0 || spec.box_z_nm <= 0.0)) {
        throw std::runtime_error("init spec rectangular box requires all of box_x_nm, box_y_nm, and box_z_nm > 0.");
    }
    if (spec.packing.chain_margin_nm < 0.0) {
        throw std::runtime_error("init spec chain_margin_nm must be >= 0.");
    }
    if (spec.packing.grid_margin_nm < 0.0) {
        throw std::runtime_error("init spec grid_margin_nm must be >= 0.");
    }
    if (spec.packing.slab_thickness_nm < 0.0) {
        throw std::runtime_error("init spec slab_thickness_nm must be >= 0.");
    }
    if (spec.packing.slab_center_z_nm < 0.0) {
        throw std::runtime_error("init spec slab_center_z_nm must be >= 0.");
    }
    if (spec.packing.target_slab_protomer_concentration_mM < 0.0 ||
        !std::isfinite(spec.packing.target_slab_protomer_concentration_mM)) {
        throw std::runtime_error(
            "init spec target_slab_protomer_concentration_mM must be finite and >= 0.");
    }
    if (spec.packing.placement_mode == InitPlacementMode::kPackedSlab) {
        if (!has_rect_box) {
            throw std::runtime_error(
                "packed_slab requires explicit box_x_nm, box_y_nm, and box_z_nm.");
        }
        const bool has_slab_thickness = spec.packing.slab_thickness_nm > 0.0;
        const bool has_slab_concentration =
            spec.packing.target_slab_protomer_concentration_mM > 0.0;
        if (has_slab_thickness == has_slab_concentration) {
            throw std::runtime_error(
                "packed_slab requires exactly one of slab_thickness_nm or "
                "target_slab_protomer_concentration_mM.");
        }
    } else if (spec.packing.target_slab_protomer_concentration_mM > 0.0) {
        throw std::runtime_error(
            "target_slab_protomer_concentration_mM is only valid with placement_mode=packed_slab.");
    }
    if (spec.packing.jitter_nm < 0.0) {
        throw std::runtime_error("init spec jitter_nm must be >= 0.");
    }
    if (spec.packing.minimization_max_displacement_nm <= 0.0) {
        throw std::runtime_error("init spec minimization_max_displacement_nm must be > 0.");
    }
    if (spec.packing.minimization_force_tolerance <= 0.0) {
        throw std::runtime_error("init spec minimization_force_tolerance must be > 0.");
    }
    if (spec.packing.overlap_scale <= 0.0) {
        throw std::runtime_error("init spec overlap_scale must be > 0.");
    }
    if (spec.packing.packing_retry_limit == 0U) {
        throw std::runtime_error("init spec packing_retry_limit must be > 0.");
    }
    if (spec.forcefield.ionic_strength_mM == 0.0) {
        throw std::runtime_error(
            "ionic_strength_mM must be the positive total effective ionic strength; "
            "zero added salt is not zero ionic strength when buffer ions are present.");
    }
    if (spec.forcefield.ionic_strength_mM < 0.0 &&
        spec.forcefield.ionic_strength_mM != -1.0) {
        throw std::runtime_error("ionic_strength_mM must be positive or omitted.");
    }
    if (spec.forcefield.electrostatic_temperature_K <= 0.0 ||
        !std::isfinite(spec.forcefield.electrostatic_temperature_K)) {
        throw std::runtime_error("electrostatic_temperature_K must be finite and > 0.");
    }
    if ((spec.forcefield.relative_permittivity <= 0.0 &&
         spec.forcefield.relative_permittivity != -1.0) ||
        !std::isfinite(spec.forcefield.relative_permittivity)) {
        throw std::runtime_error("relative_permittivity must be positive or omitted.");
    }
    if ((spec.forcefield.debye_screening_length_nm <= 0.0 &&
         spec.forcefield.debye_screening_length_nm != -1.0) ||
        !std::isfinite(spec.forcefield.debye_screening_length_nm)) {
        throw std::runtime_error("debye_screening_length_nm must be positive or omitted.");
    }
    if (spec.forcefield.ionic_strength_mM > 0.0 &&
        spec.forcefield.debye_screening_length_nm > 0.0) {
        throw std::runtime_error(
            "Specify ionic_strength_mM or debye_screening_length_nm, not both.");
    }
    if ((spec.forcefield.electrostatic_scale < 0.0 &&
         spec.forcefield.electrostatic_scale != -1.0) ||
        !std::isfinite(spec.forcefield.electrostatic_scale)) {
        throw std::runtime_error("electrostatic_scale must be non-negative or omitted.");
    }
    if (spec.forcefield.solution_pH < 0.0 && spec.forcefield.solution_pH != -1.0) {
        throw std::runtime_error("solution_pH must be in [0, 14] or omitted.");
    }
    if (spec.forcefield.solution_pH > 14.0 || !std::isfinite(spec.forcefield.solution_pH)) {
        throw std::runtime_error("solution_pH must be in [0, 14] or omitted.");
    }
    (void)canonical_termini_policy(spec.forcefield.charge_termini);
    if (spec.species.empty()) {
        throw std::runtime_error("init spec requires at least one [species] block.");
    }

    std::set<std::string> names;
    for (const auto& species : spec.species) {
        if (species.name.empty()) {
            throw std::runtime_error("Every [species] block requires name.");
        }
        if (!names.insert(species.name).second) {
            throw std::runtime_error("Duplicate species name in init spec: " + species.name);
        }
        if (species.sequence.empty()) {
            throw std::runtime_error("Species '" + species.name + "' requires sequence.");
        }
        const bool structured = !species.structure_file.empty();
        if (structured) {
            if (species.chain_count != 0U || species.assembly_count == 0U) {
                throw std::runtime_error(
                    "Structured species '" + species.name +
                    "' requires assembly_count > 0 and must omit chain_count.");
            }
            if (species.structured_domains.empty()) {
                throw std::runtime_error(
                    "Structured species '" + species.name +
                    "' requires explicit structured_domains; no domains are inferred.");
            }
            if (species.enm_cutoff_nm <= 0.0 || species.enm_k_kjmol_nm2 <= 0.0 ||
                species.assembly_cutoff_nm <= 0.0 || species.assembly_k_kjmol_nm2 <= 0.0) {
                throw std::runtime_error(
                    "Structured species ENM and assembly cutoff/force constants must be positive.");
            }
        } else if (species.chain_count == 0U || species.assembly_count != 0U) {
            throw std::runtime_error(
                "Sequence-built species '" + species.name +
                "' requires chain_count > 0 and must omit assembly_count.");
        }
        for (const std::size_t residue_index : species.inaccessible_residues) {
            if (residue_index == 0U || residue_index > species.sequence.size()) {
                throw std::runtime_error(
                    "Species '" + species.name +
                    "' has inaccessible_residues index outside its sequence length.");
            }
        }
        for (const char residue : species.sequence) {
            (void)hps_param_for(residue);
        }
    }
}

}  // namespace

InitSpec read_init_spec(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input.is_open()) {
        throw std::runtime_error("Unable to open init spec: " + path.string());
    }

    enum class Section {
        kNone,
        kSystem,
        kForcefield,
        kPacking,
        kSpecies,
    };

    InitSpec spec;
    spec.source_directory = path.parent_path();
    Section section = Section::kNone;
    std::optional<InitSpeciesSpec> current_species;
    std::string line;
    std::size_t line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        const auto comment_pos = line.find('#');
        if (comment_pos != std::string::npos) {
            line.resize(comment_pos);
        }
        line = trim(std::move(line));
        if (line.empty()) {
            continue;
        }
        if (line.front() == '[' && line.back() == ']') {
            if (section == Section::kSpecies && current_species.has_value()) {
                spec.species.push_back(*current_species);
                current_species.reset();
            }
            const std::string section_name = lowercase(trim(line.substr(1, line.size() - 2)));
            if (section_name == "system") {
                section = Section::kSystem;
            } else if (section_name == "forcefield") {
                section = Section::kForcefield;
            } else if (section_name == "packing") {
                section = Section::kPacking;
            } else if (section_name == "species") {
                section = Section::kSpecies;
                current_species = InitSpeciesSpec{};
            } else {
                throw std::runtime_error(
                    "Unknown init spec section at line " + std::to_string(line_number) + ".");
            }
            continue;
        }

        const auto equal_pos = line.find('=');
        if (equal_pos == std::string::npos) {
            throw std::runtime_error(
                "Invalid init spec line " + std::to_string(line_number) + ": " + line);
        }
        const std::string key = lowercase(trim(line.substr(0, equal_pos)));
        const std::string value = trim(line.substr(equal_pos + 1));

        switch (section) {
            case Section::kSystem:
                if (key == "name") {
                    spec.name = value;
                } else if (key == "bond_k") {
                    spec.bond_k = std::stod(value);
                } else if (key == "bond_r0_nm") {
                    spec.bond_r0_nm = std::stod(value);
                } else if (key == "box_size_nm") {
                    spec.box_size_nm = std::stod(value);
                } else if (key == "box_x_nm" || key == "box_lx_nm") {
                    spec.box_x_nm = std::stod(value);
                } else if (key == "box_y_nm" || key == "box_ly_nm") {
                    spec.box_y_nm = std::stod(value);
                } else if (key == "box_z_nm" || key == "box_lz_nm") {
                    spec.box_z_nm = std::stod(value);
                } else if (key == "target_total_concentration_mm" ||
                           key == "target_total_protomer_concentration_mm" ||
                           key == "target_total_concentration_millimolar") {
                    spec.target_total_concentration_mM = std::stod(value);
                } else {
                    throw std::runtime_error(
                        "Unknown [system] key at line " + std::to_string(line_number) + ": " + key);
                }
                break;
            case Section::kForcefield:
                if (key == "name" || key == "id") {
                    spec.forcefield.name = value;
                } else if (key == "param_file" || key == "file" || key == "params") {
                    spec.forcefield.param_file = value;
                } else if (key == "ionic_strength_mm" ||
                           key == "total_ionic_strength_mm") {
                    spec.forcefield.ionic_strength_mM = std::stod(value);
                } else if (key == "electrostatic_temperature_k" || key == "temperature_k") {
                    spec.forcefield.electrostatic_temperature_K = std::stod(value);
                } else if (key == "relative_permittivity" || key == "dielectric_constant") {
                    spec.forcefield.relative_permittivity = std::stod(value);
                } else if (key == "debye_screening_length_nm" || key == "debye_length_nm") {
                    spec.forcefield.debye_screening_length_nm = std::stod(value);
                } else if (key == "electrostatic_scale") {
                    spec.forcefield.electrostatic_scale = std::stod(value);
                } else if (key == "ph" || key == "solution_ph") {
                    spec.forcefield.solution_pH = std::stod(value);
                } else if (key == "charge_termini" || key == "terminal_charges") {
                    spec.forcefield.charge_termini = value;
                } else {
                    throw std::runtime_error(
                        "Unknown [forcefield] key at line " + std::to_string(line_number) + ": " + key);
                }
                break;
            case Section::kPacking:
                if (key == "chain_builder") {
                    spec.packing.chain_builder = parse_chain_builder(value);
                } else if (key == "placement_mode") {
                    spec.packing.placement_mode = parse_placement_mode(value);
                } else if (key == "chain_margin_nm") {
                    spec.packing.chain_margin_nm = std::stod(value);
                } else if (key == "grid_margin_nm") {
                    spec.packing.grid_margin_nm = std::stod(value);
                } else if (key == "jitter_nm") {
                    spec.packing.jitter_nm = std::stod(value);
                } else if (key == "random_rotate") {
                    spec.packing.random_rotate = parse_bool(value);
                } else if (key == "slab_thickness_nm") {
                    spec.packing.slab_thickness_nm = std::stod(value);
                } else if (key == "slab_center_z_nm" || key == "slab_center_nm") {
                    spec.packing.slab_center_z_nm = std::stod(value);
                } else if (key == "target_slab_protomer_concentration_mm" ||
                           key == "slab_protomer_concentration_mm") {
                    spec.packing.target_slab_protomer_concentration_mM = std::stod(value);
                } else if (key == "soft_relax_steps" || key == "minimization_steps" || key == "minimize_steps") {
                    spec.packing.minimization_steps = static_cast<std::size_t>(std::stoull(value));
                } else if (
                    key == "soft_relax_max_displacement_nm" ||
                    key == "minimization_max_displacement_nm" ||
                    key == "minimize_max_displacement_nm") {
                    spec.packing.minimization_max_displacement_nm = std::stod(value);
                } else if (
                    key == "minimization_force_tolerance" ||
                    key == "minimize_force_tolerance") {
                    spec.packing.minimization_force_tolerance = std::stod(value);
                } else if (key == "overlap_scale") {
                    spec.packing.overlap_scale = std::stod(value);
                } else if (key == "packing_retry_limit") {
                    spec.packing.packing_retry_limit = static_cast<std::size_t>(std::stoull(value));
                } else {
                    throw std::runtime_error(
                        "Unknown [packing] key at line " + std::to_string(line_number) + ": " + key);
                }
                break;
            case Section::kSpecies:
                if (!current_species.has_value()) {
                    current_species = InitSpeciesSpec{};
                }
                if (key == "name") {
                    current_species->name = value;
                } else if (key == "sequence") {
                    current_species->sequence = value;
                } else if (key == "chain_count") {
                    current_species->chain_count = static_cast<std::size_t>(std::stoull(value));
                } else if (key == "assembly_count") {
                    current_species->assembly_count = static_cast<std::size_t>(std::stoull(value));
                } else if (key == "structure_file" || key == "pdb") {
                    current_species->structure_file = value;
                } else if (key == "structure_chains") {
                    current_species->structure_chains = parse_string_list(value);
                } else if (key == "structured_domains" || key == "domains") {
                    current_species->structured_domains = parse_domain_specs(value);
                } else if (key == "assembly_interfaces" || key == "interfaces") {
                    current_species->assembly_interfaces = parse_interface_specs(value);
                } else if (key == "enm_cutoff_nm") {
                    current_species->enm_cutoff_nm = std::stod(value);
                } else if (key == "enm_k_kjmol_nm2" || key == "enm_k") {
                    current_species->enm_k_kjmol_nm2 = std::stod(value);
                } else if (key == "assembly_cutoff_nm") {
                    current_species->assembly_cutoff_nm = std::stod(value);
                } else if (key == "assembly_k_kjmol_nm2" || key == "assembly_k") {
                    current_species->assembly_k_kjmol_nm2 = std::stod(value);
                } else if (key == "inaccessible_residues") {
                    current_species->inaccessible_residues = parse_residue_indices(value);
                } else {
                    throw std::runtime_error(
                        "Unknown [species] key at line " + std::to_string(line_number) + ": " + key);
                }
                break;
            case Section::kNone:
            default:
                throw std::runtime_error(
                    "init spec keys must appear inside a section. Bad line " + std::to_string(line_number) + ".");
        }
    }

    if (section == Section::kSpecies && current_species.has_value()) {
        spec.species.push_back(*current_species);
    }

    validate_spec(spec);
    return spec;
}

InitBuildResult build_model_from_spec(
    const InitSpec& input_spec,
    std::uint64_t seed) {
    InitSpec spec = input_spec;
    validate_spec(spec);

    InitBuildResult result;
    result.ok = false;
    result.report.seed = seed;
    result.report.chain_builder = chain_builder_name(spec.packing.chain_builder);
    result.report.placement_mode = placement_mode_name(spec.packing.placement_mode);
    result.report.target_total_concentration_mM = spec.target_total_concentration_mM;
    result.report.target_slab_protomer_concentration_mM =
        spec.packing.target_slab_protomer_concentration_mM;
    result.report.minimization_steps_requested = spec.packing.minimization_steps;

    try {
        const ParsedForcefield forcefield = spec.forcefield.param_file.empty()
            ? make_hps_kr_forcefield()
            : read_forcefield_params(resolve_forcefield_path(spec));
        if (spec.bond_k <= 0.0 && spec.bond_r0_nm <= 0.0) {
            spec.bond_k = forcefield.metadata.chain_bond_k_kjmol_nm2;
            spec.bond_r0_nm = forcefield.metadata.chain_bond_r0_nm;
        }
        if (spec.bond_k <= 0.0 || spec.bond_r0_nm <= 0.0) {
            throw std::runtime_error(
                "init spec requires bond_k and bond_r0_nm because the selected forcefield has no chain-bond defaults.");
        }
        for (const auto& species : spec.species) {
            if (!species.inaccessible_residues.empty() &&
                forcefield.residue_to_inaccessible_type.empty()) {
                throw std::runtime_error(
                    "inaccessible_residues requires a forcefield with inaccessible residue types.");
            }
        }
        const bool has_structured_species = std::any_of(
            spec.species.begin(), spec.species.end(), [](const InitSpeciesSpec& species) {
                return !species.structure_file.empty();
            });
        if (has_structured_species &&
            lowercase(forcefield.metadata.parameter_set) != "calvados3") {
            throw std::runtime_error(
                "The native structured COM builder currently requires the CALVADOS3 parameter set.");
        }
        if (has_structured_species) {
            if (spec.forcefield.ionic_strength_mM <= 0.0) {
                throw std::runtime_error(
                    "Structured CALVADOS3 init requires positive total ionic_strength_mM.");
            }
            if (spec.forcefield.solution_pH < 0.0) {
                throw std::runtime_error(
                    "Structured CALVADOS3 init requires an explicit solution_pH.");
            }
            if (canonical_termini_policy(spec.forcefield.charge_termini) == "unspecified") {
                throw std::runtime_error(
                    "Structured CALVADOS3 init requires an explicit charge_termini policy.");
            }
        }

        hpcmd::rng::Pcg32 rng(seed, seed ^ 0x9E3779B97F4A7C15ULL);
        std::vector<InitPlacementTemplate> templates;
        templates.reserve(spec.species.size());
        std::vector<std::vector<double>> template_particle_sigmas_nm;
        template_particle_sigmas_nm.reserve(spec.species.size());
        result.report.species.reserve(spec.species.size());
        for (const auto& species : spec.species) {
            const auto particle_sigma_nm = [&](char residue, std::size_t residue_index) {
                const bool inaccessible = std::binary_search(
                    species.inaccessible_residues.begin(),
                    species.inaccessible_residues.end(),
                    residue_index + 1U);
                const auto& type_map = inaccessible
                    ? forcefield.residue_to_inaccessible_type
                    : forcefield.residue_to_type;
                const char normalized_residue = static_cast<char>(std::toupper(
                    static_cast<unsigned char>(residue)));
                const auto type = type_map.find(normalized_residue);
                double sigma_nm = hps_param_for(normalized_residue).sigma;
                if (type != type_map.end() && type->second < forcefield.particle_params.size()) {
                    const double forcefield_sigma =
                        forcefield.particle_params[type->second].sigma;
                    if (std::isfinite(forcefield_sigma) && forcefield_sigma > 0.0) {
                        sigma_nm = forcefield_sigma;
                    }
                }
                return sigma_nm;
            };

            InitPlacementTemplate unit_template;
            if (!species.structure_file.empty()) {
                unit_template = build_structure_template(
                    species,
                    spec.source_directory,
                    spec.bond_k,
                    spec.bond_r0_nm);
            } else {
                std::vector<double> particle_sigmas_nm;
                particle_sigmas_nm.reserve(species.sequence.size());
                for (std::size_t residue_index = 0;
                     residue_index < species.sequence.size();
                     ++residue_index) {
                    particle_sigmas_nm.push_back(
                        particle_sigma_nm(species.sequence[residue_index], residue_index));
                }
                ChainTemplate chain_template;
                switch (spec.packing.chain_builder) {
                    case InitChainBuilder::kSelfAvoidingWalk:
                        chain_template = build_self_avoiding_walk(
                            species,
                            spec.bond_r0_nm,
                            particle_sigmas_nm,
                            spec.packing.overlap_scale,
                            rng);
                        break;
                    case InitChainBuilder::kArchimedeanSpiral:
                        chain_template = build_archimedean_spiral(
                            species,
                            spec.bond_r0_nm,
                            particle_sigmas_nm,
                            spec.packing.overlap_scale);
                        break;
                    case InitChainBuilder::kZigzag:
                        chain_template = build_zigzag_chain(species, spec.bond_r0_nm);
                        break;
                }
                unit_template = make_sequence_placement_template(
                    species,
                    std::move(chain_template),
                    spec.bond_k,
                    spec.bond_r0_nm);
            }

            std::vector<double> unit_particle_sigmas_nm;
            unit_particle_sigmas_nm.reserve(unit_template.positions.size());
            for (const auto& chain : unit_template.chains) {
                for (std::size_t residue_index = 0;
                     residue_index < chain.sequence.size();
                     ++residue_index) {
                    unit_particle_sigmas_nm.push_back(
                        particle_sigma_nm(chain.sequence[residue_index], residue_index));
                }
            }
            if (unit_particle_sigmas_nm.size() != unit_template.positions.size()) {
                throw std::runtime_error(
                    "Init placement template particle sigma count mismatch for species '" +
                    species.name + "'.");
            }

            const std::size_t unit_count =
                species.structure_file.empty() ? species.chain_count : species.assembly_count;
            std::size_t backbone_bonds = 0U;
            std::size_t enm_bonds = 0U;
            std::size_t assembly_bonds = 0U;
            for (const auto& bond : unit_template.bonds) {
                switch (bond.kind) {
                    case hpcmd::core::BondKind::kBackbone:
                        ++backbone_bonds;
                        break;
                    case hpcmd::core::BondKind::kElasticNetwork:
                        ++enm_bonds;
                        break;
                    case hpcmd::core::BondKind::kAssemblyRestraint:
                        ++assembly_bonds;
                        break;
                    case hpcmd::core::BondKind::kOther:
                        break;
                }
            }
            const double mass_per_chain_gmol = forcefield_chain_mass_gmol(
                species,
                forcefield,
                canonical_termini_policy(spec.forcefield.charge_termini));
            const std::size_t chain_count = unit_count * unit_template.chains.size();
            result.report.total_chains += chain_count;
            result.report.total_assemblies += unit_count;
            result.report.total_particles += unit_count * unit_template.positions.size();
            InitSpeciesReport species_report;
            species_report.name = species.name;
            species_report.chain_count = chain_count;
            species_report.residues_per_chain = species.sequence.size();
            species_report.mass_per_chain_gmol = mass_per_chain_gmol;
            species_report.enclosing_radius_nm = unit_template.enclosing_radius_nm;
            species_report.assembly_count = unit_count;
            species_report.chains_per_assembly = unit_template.chains.size();
            species_report.backbone_bonds = unit_count * backbone_bonds;
            species_report.elastic_network_bonds = unit_count * enm_bonds;
            species_report.assembly_restraints = unit_count * assembly_bonds;
            species_report.structure_source = unit_template.source_path;
            species_report.structure_hash = unit_template.source_hash;
            result.report.species.push_back(std::move(species_report));
            templates.push_back(std::move(unit_template));
            template_particle_sigmas_nm.push_back(std::move(unit_particle_sigmas_nm));
        }

        const hpcmd::core::Box box = resolve_box(spec, result.report.total_chains);
        const Vec3d box_lengths = hpcmd::core::orthorhombic_box_lengths(box);
        result.report.box_size_nm = representative_box_size_nm(box);
        result.report.box_x_nm = box_lengths.x;
        result.report.box_y_nm = box_lengths.y;
        result.report.box_z_nm = box_lengths.z;
        result.report.slab_thickness_nm = spec.packing.slab_thickness_nm;
        result.report.slab_center_z_nm = spec.packing.slab_center_z_nm;
        const double box_volume_nm3 = box_lengths.x * box_lengths.y * box_lengths.z;
        const double concentration_factor = 1000.0 / (0.602214076 * box_volume_nm3);
        result.report.actual_total_protomer_concentration_mM =
            concentration_factor * static_cast<double>(result.report.total_chains);
        result.report.actual_total_assembly_concentration_mM =
            concentration_factor * static_cast<double>(result.report.total_assemblies);
        for (auto& species_report : result.report.species) {
            species_report.protomer_concentration_mM =
                concentration_factor * static_cast<double>(species_report.chain_count);
            species_report.assembly_concentration_mM =
                concentration_factor * static_cast<double>(species_report.assembly_count);
        }

        double packed_slab_thickness_nm = 0.0;
        double packed_slab_center_z_nm = 0.0;
        if (spec.packing.placement_mode == InitPlacementMode::kPackedSlab) {
            packed_slab_thickness_nm = spec.packing.slab_thickness_nm;
            if (spec.packing.target_slab_protomer_concentration_mM > 0.0) {
                packed_slab_thickness_nm =
                    1000.0 * static_cast<double>(result.report.total_chains) /
                    (0.602214076 * box_lengths.x * box_lengths.y *
                     spec.packing.target_slab_protomer_concentration_mM);
            }
            packed_slab_center_z_nm = spec.packing.slab_center_z_nm > 0.0
                ? spec.packing.slab_center_z_nm
                : 0.5 * box_lengths.z;
            if (!std::isfinite(packed_slab_thickness_nm) ||
                packed_slab_thickness_nm <= 0.0 ||
                packed_slab_thickness_nm >= box_lengths.z) {
                throw std::runtime_error(
                    "packed_slab resolved thickness must be finite, positive, and smaller than box_z_nm.");
            }
            const double slab_min_z_nm =
                packed_slab_center_z_nm - 0.5 * packed_slab_thickness_nm;
            const double slab_max_z_nm =
                packed_slab_center_z_nm + 0.5 * packed_slab_thickness_nm;
            if (slab_min_z_nm < 0.0 || slab_max_z_nm > box_lengths.z) {
                throw std::runtime_error(
                    "packed_slab must fit fully inside the z dimension of the simulation box.");
            }

            result.report.slab_thickness_nm = packed_slab_thickness_nm;
            result.report.slab_center_z_nm = packed_slab_center_z_nm;
            result.report.slab_volume_nm3 =
                box_lengths.x * box_lengths.y * packed_slab_thickness_nm;
            const double slab_concentration_factor =
                1000.0 / (0.602214076 * result.report.slab_volume_nm3);
            result.report.slab_total_protomer_concentration_mM =
                slab_concentration_factor * static_cast<double>(result.report.total_chains);
            result.report.slab_total_assembly_concentration_mM =
                slab_concentration_factor * static_cast<double>(result.report.total_assemblies);
            result.report.slab_particle_number_density_nm3 =
                static_cast<double>(result.report.total_particles) /
                result.report.slab_volume_nm3;
            for (auto& species_report : result.report.species) {
                species_report.slab_protomer_concentration_mM =
                    slab_concentration_factor * static_cast<double>(species_report.chain_count);
                species_report.slab_assembly_concentration_mM =
                    slab_concentration_factor * static_cast<double>(species_report.assembly_count);
                result.report.slab_mass_concentration_g_L +=
                    1.0e-3 * species_report.slab_protomer_concentration_mM *
                    species_report.mass_per_chain_gmol;
            }
        }

        std::vector<UnitPlacement> placements;
        std::vector<double> radii_nm;
        radii_nm.reserve(templates.size());
        for (const auto& unit_template : templates) {
            radii_nm.push_back(unit_template.enclosing_radius_nm);
        }

        std::size_t unit_index = 0;
        std::vector<std::pair<std::size_t, std::size_t>> unit_requests;
        for (std::size_t species_index = 0; species_index < spec.species.size(); ++species_index) {
            const auto& species = spec.species[species_index];
            const std::size_t unit_count =
                species.structure_file.empty() ? species.chain_count : species.assembly_count;
            for (std::size_t count = 0; count < unit_count; ++count) {
                unit_requests.push_back({unit_index, species_index});
                ++unit_index;
            }
        }
        placements.reserve(unit_requests.size());
        std::sort(unit_requests.begin(), unit_requests.end(), [&](const auto& lhs, const auto& rhs) {
            return templates[lhs.second].enclosing_radius_nm > templates[rhs.second].enclosing_radius_nm;
        });

        if (spec.packing.placement_mode == InitPlacementMode::kCubicGrid) {
            std::sort(unit_requests.begin(), unit_requests.end(), [](const auto& lhs, const auto& rhs) {
                return lhs.first < rhs.first;
            });
            const std::size_t grid_side = std::max<std::size_t>(
                1,
                static_cast<std::size_t>(std::ceil(std::cbrt(static_cast<double>(unit_requests.size())))));
            const Vec3d spacing{
                box_lengths.x / static_cast<double>(grid_side),
                box_lengths.y / static_cast<double>(grid_side),
                box_lengths.z / static_cast<double>(grid_side),
            };
            result.report.placement_grid_side = grid_side;
            result.report.placement_grid_x = grid_side;
            result.report.placement_grid_y = grid_side;
            result.report.placement_grid_z = grid_side;
            result.report.placement_spacing_nm = std::min({spacing.x, spacing.y, spacing.z});

            for (const auto& request : unit_requests) {
                const std::size_t requested_unit_index = request.first;
                const std::size_t template_index = request.second;
                const std::size_t ix = requested_unit_index % grid_side;
                const std::size_t iy = (requested_unit_index / grid_side) % grid_side;
                const std::size_t iz = requested_unit_index / (grid_side * grid_side);
                Vec3d center{
                    (static_cast<double>(ix) + 0.5) * spacing.x,
                    (static_cast<double>(iy) + 0.5) * spacing.y,
                    (static_cast<double>(iz) + 0.5) * spacing.z,
                };
                center = add(center, random_signed_offset(spec.packing.jitter_nm, rng));
                center = hpcmd::core::wrap_vector(center, box);
                const auto quaternion =
                    spec.packing.random_rotate ? random_unit_quaternion(rng) : identity_quaternion();
                placements.push_back(UnitPlacement{
                    requested_unit_index,
                    template_index,
                    center,
                    instantiate_unit_positions(templates[template_index], center, box, quaternion),
                });
                ++result.report.placement_attempts;
            }
        } else if (spec.packing.placement_mode == InitPlacementMode::kSlabGrid) {
            std::sort(unit_requests.begin(), unit_requests.end(), [](const auto& lhs, const auto& rhs) {
                return lhs.first < rhs.first;
            });
            const double margin = spec.packing.grid_margin_nm;
            const double slab_thickness = spec.packing.slab_thickness_nm > 0.0
                ? spec.packing.slab_thickness_nm
                : box_lengths.z / 3.0;
            const double slab_center = spec.packing.slab_center_z_nm > 0.0
                ? spec.packing.slab_center_z_nm
                : 0.5 * box_lengths.z;
            const double usable_x = std::max(box_lengths.x - 2.0 * margin, 1.0e-6);
            const double usable_y = std::max(box_lengths.y - 2.0 * margin, 1.0e-6);
            const double raw_z_min = slab_center - 0.5 * slab_thickness;
            const double raw_z_max = slab_center + 0.5 * slab_thickness;
            const double z_min = std::clamp(raw_z_min + margin, margin, std::max(margin, box_lengths.z - margin));
            const double z_max = std::clamp(raw_z_max - margin, z_min + 1.0e-6, std::max(z_min + 1.0e-6, box_lengths.z - margin));
            const double usable_z = std::max(z_max - z_min, 1.0e-6);
            const double target_spacing =
                std::cbrt((usable_x * usable_y * usable_z) / static_cast<double>(unit_requests.size()));
            std::size_t nx = std::max<std::size_t>(
                1,
                static_cast<std::size_t>(std::ceil(usable_x / std::max(target_spacing, 1.0e-6))));
            std::size_t ny = std::max<std::size_t>(
                1,
                static_cast<std::size_t>(std::ceil(usable_y / std::max(target_spacing, 1.0e-6))));
            std::size_t nz = std::max<std::size_t>(
                1,
                static_cast<std::size_t>(std::ceil(usable_z / std::max(target_spacing, 1.0e-6))));
            while (nx * ny * nz < unit_requests.size()) {
                const double sx = usable_x / static_cast<double>(nx);
                const double sy = usable_y / static_cast<double>(ny);
                const double sz = usable_z / static_cast<double>(nz);
                if (sx >= sy && sx >= sz) {
                    ++nx;
                } else if (sy >= sx && sy >= sz) {
                    ++ny;
                } else {
                    ++nz;
                }
            }
            const Vec3d spacing{
                usable_x / static_cast<double>(nx),
                usable_y / static_cast<double>(ny),
                usable_z / static_cast<double>(nz),
            };
            result.report.placement_grid_side = 0;
            result.report.placement_grid_x = nx;
            result.report.placement_grid_y = ny;
            result.report.placement_grid_z = nz;
            result.report.placement_spacing_nm = std::min({spacing.x, spacing.y, spacing.z});
            result.report.slab_thickness_nm = slab_thickness;
            result.report.slab_center_z_nm = slab_center;

            for (const auto& request : unit_requests) {
                const std::size_t requested_unit_index = request.first;
                const std::size_t template_index = request.second;
                const std::size_t linear = requested_unit_index;
                const std::size_t ix = linear % nx;
                const std::size_t iy = (linear / nx) % ny;
                const std::size_t iz = linear / (nx * ny);
                Vec3d center{
                    margin + (static_cast<double>(ix) + 0.5) * spacing.x,
                    margin + (static_cast<double>(iy) + 0.5) * spacing.y,
                    z_min + (static_cast<double>(iz) + 0.5) * spacing.z,
                };
                center = add(center, random_signed_offset(spec.packing.jitter_nm, rng));
                center = hpcmd::core::wrap_vector(center, box);
                const auto quaternion =
                    spec.packing.random_rotate ? random_unit_quaternion(rng) : identity_quaternion();
                placements.push_back(UnitPlacement{
                    requested_unit_index,
                    template_index,
                    center,
                    instantiate_unit_positions(templates[template_index], center, box, quaternion),
                });
                ++result.report.placement_attempts;
            }
        } else if (spec.packing.placement_mode == InitPlacementMode::kPackedSlab) {
            double max_template_radius_nm = 0.0;
            double max_particle_sigma_nm = 0.0;
            for (std::size_t template_index = 0; template_index < templates.size(); ++template_index) {
                max_template_radius_nm = std::max(
                    max_template_radius_nm,
                    templates[template_index].enclosing_radius_nm);
                for (const double sigma_nm : template_particle_sigmas_nm[template_index]) {
                    max_particle_sigma_nm = std::max(max_particle_sigma_nm, sigma_nm);
                }
            }
            const double boundary_margin_nm = spec.packing.grid_margin_nm;
            if (2.0 * (max_template_radius_nm + boundary_margin_nm) >=
                packed_slab_thickness_nm) {
                throw std::runtime_error(
                    "packed_slab is too thin for the largest placement template and boundary margin.");
            }
            if (2.0 * max_template_radius_nm >=
                std::min(box_lengths.x, box_lengths.y)) {
                throw std::runtime_error(
                    "packed_slab lateral box is too small for the largest placement template without self images.");
            }

            const double slab_min_z_nm =
                packed_slab_center_z_nm - 0.5 * packed_slab_thickness_nm;
            const double slab_max_z_nm =
                packed_slab_center_z_nm + 0.5 * packed_slab_thickness_nm;
            PeriodicParticleGrid particle_grid(
                box,
                spec.packing.overlap_scale * max_particle_sigma_nm,
                result.report.total_particles);
            result.report.placement_grid_side = 0U;
            result.report.placement_grid_x = 0U;
            result.report.placement_grid_y = 0U;
            result.report.placement_grid_z = 0U;
            result.report.placement_spacing_nm = 0.0;

            for (const auto& request : unit_requests) {
                const std::size_t requested_unit_index = request.first;
                const std::size_t template_index = request.second;
                const double radius_nm = templates[template_index].enclosing_radius_nm;
                const double center_min_z_nm =
                    slab_min_z_nm + boundary_margin_nm + radius_nm;
                const double center_max_z_nm =
                    slab_max_z_nm - boundary_margin_nm - radius_nm;
                bool placed = false;
                for (std::size_t attempt = 0;
                     attempt < spec.packing.packing_retry_limit;
                     ++attempt) {
                    ++result.report.placement_attempts;
                    const Vec3d center{
                        next_unit_double(rng) * box_lengths.x,
                        next_unit_double(rng) * box_lengths.y,
                        center_min_z_nm +
                            next_unit_double(rng) * (center_max_z_nm - center_min_z_nm),
                    };
                    const auto quaternion = spec.packing.random_rotate
                        ? random_unit_quaternion(rng)
                        : identity_quaternion();
                    auto positions = instantiate_unit_positions(
                        templates[template_index],
                        center,
                        box,
                        quaternion);
                    if (particle_grid.overlaps_candidate(
                            positions,
                            template_particle_sigmas_nm[template_index],
                            spec.packing.overlap_scale)) {
                        ++result.report.placement_rejections;
                        continue;
                    }
                    particle_grid.insert_candidate(
                        positions,
                        template_particle_sigmas_nm[template_index]);
                    placements.push_back(UnitPlacement{
                        requested_unit_index,
                        template_index,
                        center,
                        std::move(positions),
                    });
                    placed = true;
                    break;
                }
                if (!placed) {
                    result.report.message =
                        "Unable to particle-pack unit " +
                        std::to_string(requested_unit_index) +
                        " into the requested slab without inter-assembly overlap.";
                    return result;
                }
            }
        } else {
            for (const auto& request : unit_requests) {
                const std::size_t requested_unit_index = request.first;
                const std::size_t template_index = request.second;
                bool placed = false;
                for (std::size_t attempt = 0; attempt < spec.packing.packing_retry_limit; ++attempt) {
                    ++result.report.placement_attempts;
                    Vec3d center{
                        next_unit_double(rng) * box_lengths.x,
                        next_unit_double(rng) * box_lengths.y,
                        next_unit_double(rng) * box_lengths.z,
                    };
                    center = add(center, random_signed_offset(spec.packing.jitter_nm, rng));
                    center = hpcmd::core::wrap_vector(center, box);
                    if (!placement_ok(
                            center,
                            templates[template_index].enclosing_radius_nm,
                            box,
                            placements,
                            radii_nm)) {
                        continue;
                    }

                    const auto quaternion =
                        spec.packing.random_rotate ? random_unit_quaternion(rng) : identity_quaternion();
                    placements.push_back(UnitPlacement{
                        requested_unit_index,
                        template_index,
                        center,
                        instantiate_unit_positions(templates[template_index], center, box, quaternion),
                    });
                    placed = true;
                    break;
                }
                if (!placed) {
                    result.report.message =
                        "Unable to place all chains without gross overlap in the requested box.";
                    return result;
                }
            }
        }

        result.model = build_model_from_placements(spec, templates, placements, box);
        apply_forcefield_metadata(result.model, spec, forcefield);
        if (has_structured_species) {
            result.model.forcefield.has_elastic_network = true;
            result.model.forcefield.representation = "com";
        }
        hpcmd::core::MdConfig init_md_config;
        init_md_config.minimize_steps = spec.packing.minimization_steps;
        init_md_config.minimize_max_displacement_nm = spec.packing.minimization_max_displacement_nm;
        init_md_config.minimize_force_tolerance = spec.packing.minimization_force_tolerance;
        const auto minimization =
            hpcmd::md::run_energy_minimizer(
                result.model,
                result.model.initial_state,
                init_md_config,
                hpcmd::md::host_preferred_kernel_dispatch(),
                1);
        result.report.minimization_steps_completed = minimization.steps_completed;
        result.report.initial_potential_kjmol = minimization.initial_potential_kjmol;
        result.report.final_potential_kjmol = minimization.final_potential_kjmol;
        result.report.initial_max_force = minimization.initial_max_force_norm;
        result.report.final_max_force = minimization.final_max_force_norm;
        result.report.minimization_converged = minimization.converged;
        result.report.final_max_overlap_nm =
            compute_max_interchain_overlap_nm(result.model, spec.packing.overlap_scale);
        result.report.success = true;
        if (spec.packing.minimization_steps == 0U) {
            result.report.message = "ok (minimization disabled)";
        } else {
            result.report.message =
                minimization.converged ? "ok" : "ok (minimization reached step limit)";
        }
        result.ok = true;
        return result;
    } catch (const std::exception& exception) {
        result.report.message = exception.what();
        result.report.success = false;
        return result;
    }
}

std::string init_report_json(const InitBuildReport& report) {
    std::ostringstream output;
    output << "{\n";
    output << "    \"success\": " << (report.success ? "true" : "false") << ",\n";
    output << "    \"message\": \"" << json_escape(report.message) << "\",\n";
    output << "    \"seed\": " << report.seed << ",\n";
    output << "    \"chain_builder\": \"" << json_escape(report.chain_builder) << "\",\n";
    output << "    \"placement_mode\": \"" << json_escape(report.placement_mode) << "\",\n";
    output << "    \"box_size_nm\": " << std::setprecision(17) << report.box_size_nm << ",\n";
    output << "    \"box_x_nm\": " << std::setprecision(17) << report.box_x_nm << ",\n";
    output << "    \"box_y_nm\": " << std::setprecision(17) << report.box_y_nm << ",\n";
    output << "    \"box_z_nm\": " << std::setprecision(17) << report.box_z_nm << ",\n";
    output << "    \"target_total_concentration_mM\": " << std::setprecision(17)
           << report.target_total_concentration_mM << ",\n";
    output << "    \"target_slab_protomer_concentration_mM\": " << std::setprecision(17)
           << report.target_slab_protomer_concentration_mM << ",\n";
    output << "    \"total_chains\": " << report.total_chains << ",\n";
    output << "    \"total_assemblies\": " << report.total_assemblies << ",\n";
    output << "    \"total_particles\": " << report.total_particles << ",\n";
    output << "    \"actual_total_protomer_concentration_mM\": " << std::setprecision(17)
           << report.actual_total_protomer_concentration_mM << ",\n";
    output << "    \"actual_total_assembly_concentration_mM\": " << std::setprecision(17)
           << report.actual_total_assembly_concentration_mM << ",\n";
    output << "    \"placement_attempts\": " << report.placement_attempts << ",\n";
    output << "    \"placement_rejections\": " << report.placement_rejections << ",\n";
    output << "    \"placement_grid_side\": " << report.placement_grid_side << ",\n";
    output << "    \"placement_grid_x\": " << report.placement_grid_x << ",\n";
    output << "    \"placement_grid_y\": " << report.placement_grid_y << ",\n";
    output << "    \"placement_grid_z\": " << report.placement_grid_z << ",\n";
    output << "    \"placement_spacing_nm\": " << std::setprecision(17) << report.placement_spacing_nm << ",\n";
    output << "    \"slab_thickness_nm\": " << std::setprecision(17) << report.slab_thickness_nm << ",\n";
    output << "    \"slab_center_z_nm\": " << std::setprecision(17) << report.slab_center_z_nm << ",\n";
    output << "    \"slab_volume_nm3\": " << std::setprecision(17) << report.slab_volume_nm3 << ",\n";
    output << "    \"slab_total_protomer_concentration_mM\": " << std::setprecision(17)
           << report.slab_total_protomer_concentration_mM << ",\n";
    output << "    \"slab_total_assembly_concentration_mM\": " << std::setprecision(17)
           << report.slab_total_assembly_concentration_mM << ",\n";
    output << "    \"slab_mass_concentration_g_L\": " << std::setprecision(17)
           << report.slab_mass_concentration_g_L << ",\n";
    output << "    \"slab_particle_number_density_nm3\": " << std::setprecision(17)
           << report.slab_particle_number_density_nm3 << ",\n";
    output << "    \"minimization_steps_requested\": " << report.minimization_steps_requested << ",\n";
    output << "    \"minimization_steps_completed\": " << report.minimization_steps_completed << ",\n";
    output << "    \"initial_potential_kjmol\": " << std::setprecision(17)
           << report.initial_potential_kjmol << ",\n";
    output << "    \"final_potential_kjmol\": " << std::setprecision(17)
           << report.final_potential_kjmol << ",\n";
    output << "    \"initial_max_force\": " << std::setprecision(17)
           << report.initial_max_force << ",\n";
    output << "    \"final_max_force\": " << std::setprecision(17)
           << report.final_max_force << ",\n";
    output << "    \"minimization_converged\": "
           << (report.minimization_converged ? "true" : "false") << ",\n";
    output << "    \"final_max_overlap_nm\": " << std::setprecision(17) << report.final_max_overlap_nm << ",\n";
    output << "    \"species\": [\n";
    for (std::size_t i = 0; i < report.species.size(); ++i) {
        const auto& species = report.species[i];
        output << "      {\n";
        output << "        \"name\": \"" << json_escape(species.name) << "\",\n";
        output << "        \"chain_count\": " << species.chain_count << ",\n";
        output << "        \"residues_per_chain\": " << species.residues_per_chain << ",\n";
        output << "        \"mass_per_chain_gmol\": " << std::setprecision(17) << species.mass_per_chain_gmol << ",\n";
        output << "        \"enclosing_radius_nm\": " << std::setprecision(17) << species.enclosing_radius_nm << ",\n";
        output << "        \"assembly_count\": " << species.assembly_count << ",\n";
        output << "        \"chains_per_assembly\": " << species.chains_per_assembly << ",\n";
        output << "        \"backbone_bonds\": " << species.backbone_bonds << ",\n";
        output << "        \"elastic_network_bonds\": " << species.elastic_network_bonds << ",\n";
        output << "        \"assembly_restraints\": " << species.assembly_restraints << ",\n";
        output << "        \"protomer_concentration_mM\": " << std::setprecision(17)
               << species.protomer_concentration_mM << ",\n";
        output << "        \"assembly_concentration_mM\": " << std::setprecision(17)
               << species.assembly_concentration_mM << ",\n";
        output << "        \"slab_protomer_concentration_mM\": " << std::setprecision(17)
               << species.slab_protomer_concentration_mM << ",\n";
        output << "        \"slab_assembly_concentration_mM\": " << std::setprecision(17)
               << species.slab_assembly_concentration_mM << ",\n";
        output << "        \"structure_source\": \"" << json_escape(species.structure_source) << "\",\n";
        output << "        \"structure_hash\": \"" << json_escape(species.structure_hash) << "\"\n";
        output << "      }" << (i + 1 == report.species.size() ? "\n" : ",\n");
    }
    output << "    ]\n";
    output << "  }";
    return output.str();
}

}  // namespace hpcmd::init
