#include "hpcmd/analysis/scientific_observables.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "hpcmd/core/pbc.hpp"

namespace hpcmd::analysis {
namespace {

using hpcmd::core::BondKind;
using hpcmd::core::Vec3d;

inline constexpr double kMoleculesPerNm3PerMolar = 0.602214076;
inline constexpr double kDistanceBinWidthNm = 0.1;
inline constexpr std::size_t kMinimumPhaseProfileFrames = 100U;

[[nodiscard]] std::string trim(std::string value) {
    auto not_space = [](unsigned char ch) { return std::isspace(ch) == 0; };
    value.erase(value.begin(), std::find_if(value.begin(), value.end(), not_space));
    value.erase(std::find_if(value.rbegin(), value.rend(), not_space).base(), value.end());
    return value;
}

[[nodiscard]] std::string lowercase(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return value;
}

[[nodiscard]] bool contains_token(const std::string& text, const std::string& token) {
    std::string normalized = lowercase(text);
    std::replace(normalized.begin(), normalized.end(), '_', '-');
    return normalized.find(token) != std::string::npos;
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

[[nodiscard]] double squared_distance(const Vec3d& lhs, const Vec3d& rhs) {
    const double dx = lhs.x - rhs.x;
    const double dy = lhs.y - rhs.y;
    const double dz = lhs.z - rhs.z;
    return dx * dx + dy * dy + dz * dz;
}

[[nodiscard]] std::size_t flat_pair_index(
    std::size_t item_count,
    std::size_t first,
    std::size_t second) {
    if (first >= second || second >= item_count) {
        throw std::runtime_error("Scientific observable pair index is invalid.");
    }
    return first * (2U * item_count - first - 1U) / 2U + (second - first - 1U);
}

struct RunningMoments {
    std::uint64_t count = 0U;
    double mean = 0.0;
    double m2 = 0.0;

    void add(double value) {
        ++count;
        const double delta = value - mean;
        mean += delta / static_cast<double>(count);
        m2 += delta * (value - mean);
    }

    [[nodiscard]] double variance() const noexcept {
        return count > 1U ? m2 / static_cast<double>(count - 1U) : 0.0;
    }
};

struct ContactMatrix {
    std::size_t species_i = 0U;
    std::size_t species_j = 0U;
    std::size_t rows = 0U;
    std::size_t columns = 0U;
    std::uint64_t eligible_chain_pairs = 0U;
    std::uint64_t eligible_assembly_pairs = 0U;
    std::vector<std::uint64_t> counts{};
};

struct DistanceProbe {
    std::string label{};
    std::size_t species = 0U;
    std::uint32_t residue_i = 0U;
    std::uint32_t residue_j = 0U;
    std::vector<std::pair<std::size_t, std::size_t>> particle_pairs{};
    RunningMoments moments{};
    std::vector<std::uint64_t> histogram{};
};

struct DiffusionStat {
    std::uint64_t count = 0U;
    double sum_dt_ps = 0.0;
    double sum_squared_displacement_nm2 = 0.0;
};

struct RestraintStat {
    std::string name{};
    BondKind kind = BondKind::kOther;
    std::size_t bonds_per_frame = 0U;
    std::uint64_t observations = 0U;
    std::uint64_t retained = 0U;
    double sum_abs_delta_nm = 0.0;
    double sum_squared_delta_nm2 = 0.0;
    double max_abs_delta_nm = 0.0;
};

struct RestraintEntry {
    std::size_t i = 0U;
    std::size_t j = 0U;
    double r0_nm = 0.0;
    std::size_t statistic = 0U;
};

struct PhaseClassification {
    std::string status{"no_two_phase"};
    std::string profile_status{"no_two_phase"};
    bool coexistence_values_valid = false;
    std::vector<std::uint8_t> dense_bins{};
    std::vector<std::uint8_t> dilute_bins{};
};

void invalidate_phase_masks(PhaseClassification& phase) {
    std::fill(phase.dense_bins.begin(), phase.dense_bins.end(), 0U);
    std::fill(phase.dilute_bins.begin(), phase.dilute_bins.end(), 0U);
    phase.coexistence_values_valid = false;
}

[[nodiscard]] std::vector<std::string> split_probe_specs(std::string value) {
    std::replace(value.begin(), value.end(), ';', ',');
    std::vector<std::string> tokens;
    std::istringstream input(value);
    std::string token;
    while (std::getline(input, token, ',')) {
        token = trim(std::move(token));
        if (!token.empty()) {
            tokens.push_back(std::move(token));
        }
    }
    return tokens;
}

[[nodiscard]] PhaseClassification classify_phase_bins(const std::vector<double>& density) {
    PhaseClassification result;
    result.dense_bins.assign(density.size(), 0U);
    result.dilute_bins.assign(density.size(), 0U);
    if (density.size() < 8U) {
        result.status = "insufficient_bins";
        return result;
    }
    const auto [minimum, maximum] = std::minmax_element(density.begin(), density.end());
    if (!std::isfinite(*minimum) || !std::isfinite(*maximum) || *maximum <= *minimum) {
        result.status = "flat_profile";
        return result;
    }
    double low = *minimum;
    double high = *maximum;
    std::vector<std::uint8_t> high_label(density.size(), 0U);
    for (std::size_t iteration = 0; iteration < 64U; ++iteration) {
        double low_sum = 0.0;
        double high_sum = 0.0;
        std::size_t low_count = 0U;
        std::size_t high_count = 0U;
        for (std::size_t bin = 0; bin < density.size(); ++bin) {
            high_label[bin] =
                std::abs(density[bin] - high) < std::abs(density[bin] - low) ? 1U : 0U;
            if (high_label[bin] != 0U) {
                high_sum += density[bin];
                ++high_count;
            } else {
                low_sum += density[bin];
                ++low_count;
            }
        }
        if (low_count == 0U || high_count == 0U) {
            result.status = "unresolved_profile";
            return result;
        }
        const double next_low = low_sum / static_cast<double>(low_count);
        const double next_high = high_sum / static_cast<double>(high_count);
        if (std::abs(next_low - low) + std::abs(next_high - high) < 1.0e-12) {
            low = next_low;
            high = next_high;
            break;
        }
        low = next_low;
        high = next_high;
    }
    if (high < low) {
        std::swap(high, low);
        for (auto& label : high_label) {
            label = label == 0U ? 1U : 0U;
        }
    }
    const double ratio = low > 0.0 ? high / low : std::numeric_limits<double>::infinity();
    if (ratio < 1.5) {
        result.status = "insufficient_density_separation";
        return result;
    }

    for (std::size_t bin = 0; bin < density.size(); ++bin) {
        const std::size_t previous = (bin + density.size() - 1U) % density.size();
        const std::size_t next = (bin + 1U) % density.size();
        if (high_label[bin] != 0U && high_label[previous] != 0U && high_label[next] != 0U) {
            result.dense_bins[bin] = 1U;
        }
        if (high_label[bin] == 0U && high_label[previous] == 0U && high_label[next] == 0U) {
            result.dilute_bins[bin] = 1U;
        }
    }
    const auto dense_count = std::count(result.dense_bins.begin(), result.dense_bins.end(), 1U);
    const auto dilute_count = std::count(result.dilute_bins.begin(), result.dilute_bins.end(), 1U);
    if (dense_count < 2 || dilute_count < 2) {
        result.status = "interfaces_not_resolved";
        std::fill(result.dense_bins.begin(), result.dense_bins.end(), 0U);
        std::fill(result.dilute_bins.begin(), result.dilute_bins.end(), 0U);
        return result;
    }
    result.status = "resolved";
    result.profile_status = result.status;
    return result;
}

[[nodiscard]] const char* bond_kind_name(BondKind kind) {
    switch (kind) {
        case BondKind::kBackbone:
            return "backbone";
        case BondKind::kElasticNetwork:
            return "elastic_network";
        case BondKind::kAssemblyRestraint:
            return "assembly_restraint";
        case BondKind::kOther:
            return "other";
    }
    return "other";
}

}  // namespace

bool scientific_observables_requested(
    const std::string& suite,
    const std::string& observables) {
    return contains_token(suite, "tau-ydj1") ||
           contains_token(suite, "scientific-coexistence") ||
           contains_token(observables, "species-density") ||
           contains_token(observables, "residue-contacts") ||
           contains_token(observables, "distance-probes") ||
           contains_token(observables, "relative-diffusion") ||
           contains_token(observables, "restraint-integrity");
}

class ScientificObservables::Impl {
public:
    Impl(
        const hpcmd::core::Model& model,
        std::size_t density_bins,
        std::string distance_probes,
        std::size_t diffusion_max_lag_frames)
        : model_(model),
          density_bins_(std::max<std::size_t>(8U, density_bins)),
          box_lengths_(hpcmd::core::orthorhombic_box_lengths(model.box)) {
        if (model_.chain_count == 0U || model_.particle_count() == 0U) {
            throw std::runtime_error("Scientific observables require a non-empty model.");
        }
        if (model_.chain_offsets.size() != model_.chain_count + 1U ||
            model_.chain_species.size() != model_.chain_count || model_.species.empty()) {
            throw std::runtime_error("Scientific observables require complete chain/species metadata.");
        }
        if (!model_.chain_assembly_ids.empty() &&
            model_.chain_assembly_ids.size() != model_.chain_count) {
            throw std::runtime_error(
                "Scientific observables require chain_assembly_ids to be empty or complete.");
        }
        if (box_lengths_.x <= 0.0 || box_lengths_.y <= 0.0 || box_lengths_.z <= 0.0) {
            throw std::runtime_error("Scientific observables require a positive orthorhombic box.");
        }

        particle_chain_.resize(model_.particle_count(), 0U);
        particle_residue_.resize(model_.particle_count(), 0U);
        species_lengths_.resize(model_.species.size(), 0U);
        chain_counts_.assign(model_.species.size(), 0U);
        chain_masses_.assign(model_.chain_count, 0.0);
        for (std::size_t species = 0; species < model_.species.size(); ++species) {
            species_lengths_[species] = model_.species[species].sequence.size();
        }
        for (std::size_t chain = 0; chain < model_.chain_count; ++chain) {
            const std::size_t species = model_.chain_species[chain];
            if (species >= model_.species.size()) {
                throw std::runtime_error("Scientific observables found an invalid chain_species index.");
            }
            ++chain_counts_[species];
            const std::size_t begin = model_.chain_offsets[chain];
            const std::size_t end = model_.chain_offsets[chain + 1U];
            species_lengths_[species] = std::max(species_lengths_[species], end - begin);
            for (std::size_t particle = begin; particle < end; ++particle) {
                particle_chain_[particle] = chain;
                const std::uint32_t residue =
                    particle < model_.particle_residue_indices.size()
                        ? model_.particle_residue_indices[particle]
                        : static_cast<std::uint32_t>(particle - begin + 1U);
                particle_residue_[particle] = residue;
                species_lengths_[species] = std::max(
                    species_lengths_[species],
                    static_cast<std::size_t>(residue));
                chain_masses_[chain] += std::max(model_.particles.mass[particle], 1.0);
            }
        }

        chain_assembly_.resize(model_.chain_count, 0U);
        std::map<std::size_t, std::size_t> assembly_remap;
        assembly_counts_.assign(model_.species.size(), 0U);
        for (std::size_t chain = 0; chain < model_.chain_count; ++chain) {
            const std::size_t source_id = model_.chain_assembly_ids.empty()
                ? chain
                : model_.chain_assembly_ids[chain];
            auto [found, inserted] = assembly_remap.emplace(source_id, assembly_remap.size());
            const std::size_t assembly = found->second;
            chain_assembly_[chain] = assembly;
            if (inserted) {
                assembly_species_.push_back(model_.chain_species[chain]);
                assembly_masses_.push_back(0.0);
                assembly_chains_.emplace_back();
                ++assembly_counts_[model_.chain_species[chain]];
            } else if (assembly_species_[assembly] != model_.chain_species[chain]) {
                throw std::runtime_error(
                    "Scientific observables require every assembly to contain one species.");
            }
            assembly_masses_[assembly] += chain_masses_[chain];
            assembly_chains_[assembly].push_back(chain);
        }

        build_contact_matrices();
        build_distance_probes(std::move(distance_probes));
        build_diffusion_lags(diffusion_max_lag_frames);
        build_restraint_entries();

        const std::size_t density_size = model_.species.size() * density_bins_;
        density_sum_counts_.assign(density_size, 0.0);
        density_sum_squared_counts_.assign(density_size, 0.0);
        frame_density_counts_.assign(density_size, 0.0);
        assembly_density_sum_counts_.assign(density_size, 0.0);
        assembly_density_sum_squared_counts_.assign(density_size, 0.0);
        frame_assembly_density_counts_.assign(density_size, 0.0);
        chain_com_.assign(model_.chain_count, Vec3d{});
        assembly_com_.assign(assembly_species_.size(), Vec3d{});
        previous_wrapped_com_.assign(assembly_species_.size(), Vec3d{});
        unwrapped_com_.assign(assembly_species_.size(), Vec3d{});
        diffusion_initialized_.assign(assembly_species_.size(), 0U);
        const std::size_t ring_size = max_lag_frames_ + 1U;
        diffusion_ring_.assign(ring_size * assembly_species_.size(), Vec3d{});
        diffusion_time_ring_.assign(ring_size, 0.0);
        const std::size_t assembly_pair_count = assembly_species_.size() < 2U
            ? 0U
            : assembly_species_.size() * (assembly_species_.size() - 1U) / 2U;
        assembly_pair_flags_.assign(assembly_pair_count, 0U);
    }

    void begin_frame(double) {
        if (frame_open_) {
            throw std::runtime_error("Scientific observable frame was opened twice.");
        }
        frame_open_ = true;
    }

    void observe_interchain_contact(std::size_t particle_i, std::size_t particle_j) {
        if (!frame_open_ || particle_i >= model_.particle_count() || particle_j >= model_.particle_count()) {
            throw std::runtime_error("Scientific contact observation is outside an open valid frame.");
        }
        std::size_t chain_i = particle_chain_[particle_i];
        std::size_t chain_j = particle_chain_[particle_j];
        if (chain_i == chain_j || chain_assembly_[chain_i] == chain_assembly_[chain_j]) {
            return;
        }
        std::size_t species_i = model_.chain_species[chain_i];
        std::size_t species_j = model_.chain_species[chain_j];
        std::uint32_t residue_i = particle_residue_[particle_i];
        std::uint32_t residue_j = particle_residue_[particle_j];
        if (species_i > species_j ||
            (species_i == species_j && residue_i > residue_j)) {
            std::swap(species_i, species_j);
            std::swap(residue_i, residue_j);
        }
        const std::size_t matrix_index = contact_matrix_lookup_.at(
            species_i * model_.species.size() + species_j);
        auto& matrix = contact_matrices_.at(matrix_index);
        if (residue_i == 0U || residue_j == 0U ||
            residue_i > matrix.rows || residue_j > matrix.columns) {
            throw std::runtime_error("Scientific residue contact index exceeds species topology.");
        }
        const std::size_t flat =
            (static_cast<std::size_t>(residue_i) - 1U) * matrix.columns +
            (static_cast<std::size_t>(residue_j) - 1U);
        ++matrix.counts[flat];
    }

    void end_frame(
        const std::vector<float>& x,
        const std::vector<float>& y,
        const std::vector<float>& z,
        const std::vector<std::uint8_t>& chain_pair_flags,
        double time_ps) {
        if (!frame_open_) {
            throw std::runtime_error("Scientific observable frame was not opened.");
        }
        if (x.size() < model_.particle_count() || y.size() < model_.particle_count() ||
            z.size() < model_.particle_count()) {
            throw std::runtime_error("Scientific observable coordinates are shorter than the model.");
        }
        compute_chain_centers(x, y, z);
        accumulate_density();
        accumulate_distances(x, y, z);
        accumulate_diffusion(time_ps);
        accumulate_network(chain_pair_flags);
        accumulate_restraint_integrity(x, y, z);
        ++frames_;
        frame_open_ = false;
    }

    void write_outputs(const std::filesystem::path& output_dir) const {
        std::filesystem::create_directories(output_dir);
        const PhaseClassification phase = write_species_density(output_dir);
        write_coexistence(output_dir, phase);
        write_residue_contacts(output_dir);
        write_distance_outputs(output_dir);
        write_diffusion_outputs(output_dir);
        write_network_outputs(output_dir);
        write_restraint_outputs(output_dir);
        write_manifest(output_dir, phase);
    }

    [[nodiscard]] std::size_t frames() const noexcept {
        return frames_;
    }

private:
    void build_contact_matrices() {
        const std::size_t species_count = model_.species.size();
        contact_matrix_lookup_.assign(
            species_count * species_count,
            std::numeric_limits<std::size_t>::max());
        for (std::size_t i = 0; i < species_count; ++i) {
            for (std::size_t j = i; j < species_count; ++j) {
                ContactMatrix matrix;
                matrix.species_i = i;
                matrix.species_j = j;
                matrix.rows = species_lengths_[i];
                matrix.columns = species_lengths_[j];
                matrix.counts.assign(matrix.rows * matrix.columns, 0U);
                const std::size_t index = contact_matrices_.size();
                contact_matrix_lookup_[i * species_count + j] = index;
                contact_matrix_lookup_[j * species_count + i] = index;
                contact_matrices_.push_back(std::move(matrix));
            }
        }
        for (std::size_t chain_i = 0; chain_i < model_.chain_count; ++chain_i) {
            for (std::size_t chain_j = chain_i + 1U; chain_j < model_.chain_count; ++chain_j) {
                if (chain_assembly_[chain_i] == chain_assembly_[chain_j]) {
                    continue;
                }
                std::size_t species_i = model_.chain_species[chain_i];
                std::size_t species_j = model_.chain_species[chain_j];
                if (species_i > species_j) {
                    std::swap(species_i, species_j);
                }
                const std::size_t matrix = contact_matrix_lookup_[species_i * species_count + species_j];
                ++contact_matrices_[matrix].eligible_chain_pairs;
            }
        }
        for (std::size_t assembly_i = 0; assembly_i < assembly_species_.size(); ++assembly_i) {
            for (std::size_t assembly_j = assembly_i + 1U;
                 assembly_j < assembly_species_.size();
                 ++assembly_j) {
                std::size_t species_i = assembly_species_[assembly_i];
                std::size_t species_j = assembly_species_[assembly_j];
                if (species_i > species_j) {
                    std::swap(species_i, species_j);
                }
                const std::size_t matrix = contact_matrix_lookup_[species_i * species_count + species_j];
                ++contact_matrices_[matrix].eligible_assembly_pairs;
            }
        }
        network_edge_counts_.assign(contact_matrices_.size(), 0U);
    }

    void build_distance_probes(std::string specifications) {
        const double maximum_distance = std::sqrt(
            box_lengths_.x * box_lengths_.x +
            box_lengths_.y * box_lengths_.y +
            box_lengths_.z * box_lengths_.z);
        const std::size_t histogram_bins = std::max<std::size_t>(
            1U,
            static_cast<std::size_t>(std::ceil(maximum_distance / kDistanceBinWidthNm)) + 1U);
        for (const auto& token : split_probe_specs(std::move(specifications))) {
            const auto colon = token.rfind(':');
            const auto dash = token.find('-', colon == std::string::npos ? 0U : colon + 1U);
            if (colon == std::string::npos || dash == std::string::npos) {
                throw std::runtime_error("distance_probes expects species:first-last items.");
            }
            const std::string species_name = trim(token.substr(0, colon));
            const auto species_found = std::find_if(
                model_.species.begin(), model_.species.end(), [&](const hpcmd::core::ModelSpecies& species) {
                    return lowercase(species.name) == lowercase(species_name);
                });
            if (species_found == model_.species.end()) {
                throw std::runtime_error("distance_probes references unknown species: " + species_name);
            }
            DistanceProbe probe;
            probe.species = static_cast<std::size_t>(std::distance(model_.species.begin(), species_found));
            probe.residue_i = static_cast<std::uint32_t>(
                std::stoul(trim(token.substr(colon + 1U, dash - colon - 1U))));
            probe.residue_j = static_cast<std::uint32_t>(std::stoul(trim(token.substr(dash + 1U))));
            if (probe.residue_i == 0U || probe.residue_j == 0U) {
                throw std::runtime_error("distance_probes residue indices are 1-based and positive.");
            }
            probe.label = model_.species[probe.species].name + ":" +
                std::to_string(probe.residue_i) + "-" + std::to_string(probe.residue_j);
            probe.histogram.assign(histogram_bins, 0U);
            for (std::size_t chain = 0; chain < model_.chain_count; ++chain) {
                if (model_.chain_species[chain] != probe.species) {
                    continue;
                }
                std::size_t first = model_.particle_count();
                std::size_t second = model_.particle_count();
                for (std::size_t particle = model_.chain_offsets[chain];
                     particle < model_.chain_offsets[chain + 1U];
                     ++particle) {
                    if (particle_residue_[particle] == probe.residue_i) {
                        first = particle;
                    }
                    if (particle_residue_[particle] == probe.residue_j) {
                        second = particle;
                    }
                }
                if (first == model_.particle_count() || second == model_.particle_count()) {
                    throw std::runtime_error(
                        "distance_probes residue is missing from a selected species chain.");
                }
                probe.particle_pairs.emplace_back(first, second);
            }
            if (probe.particle_pairs.empty()) {
                throw std::runtime_error("distance_probes selected zero chains.");
            }
            distance_probes_.push_back(std::move(probe));
        }
    }

    void build_diffusion_lags(std::size_t requested_max_lag) {
        max_lag_frames_ = std::max<std::size_t>(1U, requested_max_lag);
        for (std::size_t lag = 1U; lag <= max_lag_frames_;) {
            diffusion_lags_.push_back(lag);
            if (lag > max_lag_frames_ / 2U) {
                break;
            }
            lag *= 2U;
        }
        diffusion_stats_.assign(
            model_.species.size() * diffusion_lags_.size(),
            DiffusionStat{});
    }

    void build_restraint_entries() {
        if (model_.bond_kinds.size() != model_.bonds.size() ||
            model_.bond_group_ids.size() != model_.bonds.size()) {
            return;
        }
        std::vector<std::size_t> group_to_statistic(
            model_.restraint_group_names.size(),
            std::numeric_limits<std::size_t>::max());
        for (std::size_t bond_index = 0; bond_index < model_.bonds.size(); ++bond_index) {
            const BondKind kind = model_.bond_kinds[bond_index];
            if (kind != BondKind::kElasticNetwork && kind != BondKind::kAssemblyRestraint) {
                continue;
            }
            const std::uint32_t group_id = model_.bond_group_ids[bond_index];
            if (group_id == hpcmd::core::kNoRestraintGroup ||
                group_id >= model_.restraint_group_names.size()) {
                throw std::runtime_error("Annotated structural restraint is missing its group metadata.");
            }
            std::size_t statistic = group_to_statistic[group_id];
            if (statistic == std::numeric_limits<std::size_t>::max()) {
                statistic = restraint_stats_.size();
                group_to_statistic[group_id] = statistic;
                restraint_stats_.push_back(RestraintStat{
                    model_.restraint_group_names[group_id], kind, 0U, 0U, 0U, 0.0, 0.0, 0.0});
            } else if (restraint_stats_[statistic].kind != kind) {
                throw std::runtime_error("A structural restraint group mixes bond kinds.");
            }
            ++restraint_stats_[statistic].bonds_per_frame;
            const auto& bond = model_.bonds[bond_index];
            restraint_entries_.push_back(RestraintEntry{
                bond.i, bond.j, bond.equilibrium_distance, statistic});
        }
    }

    void compute_chain_centers(
        const std::vector<float>& x,
        const std::vector<float>& y,
        const std::vector<float>& z) {
        for (std::size_t chain = 0; chain < model_.chain_count; ++chain) {
            Vec3d center{};
            double total_mass = 0.0;
            for (std::size_t particle = model_.chain_offsets[chain];
                 particle < model_.chain_offsets[chain + 1U];
                 ++particle) {
                const double mass = std::max(model_.particles.mass[particle], 1.0);
                center.x += mass * static_cast<double>(x[particle]);
                center.y += mass * static_cast<double>(y[particle]);
                center.z += mass * static_cast<double>(z[particle]);
                total_mass += mass;
            }
            if (total_mass <= 0.0) {
                throw std::runtime_error("Scientific observable chain has zero total mass.");
            }
            center.x /= total_mass;
            center.y /= total_mass;
            center.z /= total_mass;
            chain_com_[chain] = hpcmd::core::wrap_vector(center, model_.box);
        }
        for (std::size_t assembly = 0; assembly < assembly_chains_.size(); ++assembly) {
            const auto& members = assembly_chains_[assembly];
            if (members.empty() || assembly_masses_[assembly] <= 0.0) {
                throw std::runtime_error("Scientific observable assembly has zero mass.");
            }
            const Vec3d reference = chain_com_[members.front()];
            Vec3d center{};
            for (const std::size_t chain : members) {
                const Vec3d delta = hpcmd::core::min_image_delta(
                    reference,
                    chain_com_[chain],
                    model_.box);
                const Vec3d image{
                    reference.x + delta.x,
                    reference.y + delta.y,
                    reference.z + delta.z,
                };
                center.x += chain_masses_[chain] * image.x;
                center.y += chain_masses_[chain] * image.y;
                center.z += chain_masses_[chain] * image.z;
            }
            center.x /= assembly_masses_[assembly];
            center.y /= assembly_masses_[assembly];
            center.z /= assembly_masses_[assembly];
            assembly_com_[assembly] = hpcmd::core::wrap_vector(center, model_.box);
        }
    }

    void accumulate_density() {
        std::fill(frame_density_counts_.begin(), frame_density_counts_.end(), 0.0);
        std::fill(
            frame_assembly_density_counts_.begin(),
            frame_assembly_density_counts_.end(),
            0.0);
        for (std::size_t chain = 0; chain < model_.chain_count; ++chain) {
            const std::size_t species = model_.chain_species[chain];
            const double normalized = chain_com_[chain].z / box_lengths_.z;
            const std::size_t bin = std::min(
                density_bins_ - 1U,
                static_cast<std::size_t>(normalized * static_cast<double>(density_bins_)));
            frame_density_counts_[species * density_bins_ + bin] += 1.0;
        }
        for (std::size_t assembly = 0; assembly < assembly_species_.size(); ++assembly) {
            const std::size_t species = assembly_species_[assembly];
            const double normalized = assembly_com_[assembly].z / box_lengths_.z;
            const std::size_t bin = std::min(
                density_bins_ - 1U,
                static_cast<std::size_t>(normalized * static_cast<double>(density_bins_)));
            frame_assembly_density_counts_[species * density_bins_ + bin] += 1.0;
        }
        for (std::size_t index = 0; index < frame_density_counts_.size(); ++index) {
            density_sum_counts_[index] += frame_density_counts_[index];
            density_sum_squared_counts_[index] +=
                frame_density_counts_[index] * frame_density_counts_[index];
            assembly_density_sum_counts_[index] += frame_assembly_density_counts_[index];
            assembly_density_sum_squared_counts_[index] +=
                frame_assembly_density_counts_[index] * frame_assembly_density_counts_[index];
        }
    }

    void accumulate_distances(
        const std::vector<float>& x,
        const std::vector<float>& y,
        const std::vector<float>& z) {
        for (auto& probe : distance_probes_) {
            for (const auto& [first, second] : probe.particle_pairs) {
                const double dx = static_cast<double>(x[first]) - static_cast<double>(x[second]);
                const double dy = static_cast<double>(y[first]) - static_cast<double>(y[second]);
                const double dz = static_cast<double>(z[first]) - static_cast<double>(z[second]);
                const double value = std::sqrt(dx * dx + dy * dy + dz * dz);
                probe.moments.add(value);
                const std::size_t bin = std::min(
                    probe.histogram.size() - 1U,
                    static_cast<std::size_t>(value / kDistanceBinWidthNm));
                ++probe.histogram[bin];
            }
        }
    }

    void accumulate_diffusion(double time_ps) {
        const std::size_t ring_size = max_lag_frames_ + 1U;
        for (std::size_t assembly = 0; assembly < assembly_species_.size(); ++assembly) {
            const Vec3d wrapped = assembly_com_[assembly];
            if (diffusion_initialized_[assembly] == 0U) {
                unwrapped_com_[assembly] = wrapped;
                diffusion_initialized_[assembly] = 1U;
            } else {
                const Vec3d delta = hpcmd::core::min_image_delta(
                    previous_wrapped_com_[assembly], wrapped, model_.box);
                unwrapped_com_[assembly].x += delta.x;
                unwrapped_com_[assembly].y += delta.y;
                unwrapped_com_[assembly].z += delta.z;
            }
            previous_wrapped_com_[assembly] = wrapped;
        }

        for (std::size_t lag_index = 0; lag_index < diffusion_lags_.size(); ++lag_index) {
            const std::size_t lag = diffusion_lags_[lag_index];
            if (frames_ < lag) {
                continue;
            }
            const std::size_t old_slot = (frames_ - lag) % ring_size;
            const double dt_ps = time_ps - diffusion_time_ring_[old_slot];
            if (dt_ps <= 0.0) {
                continue;
            }
            for (std::size_t assembly = 0; assembly < assembly_species_.size(); ++assembly) {
                const Vec3d& old = diffusion_ring_[
                    old_slot * assembly_species_.size() + assembly];
                auto& stat = diffusion_stats_[
                    assembly_species_[assembly] * diffusion_lags_.size() + lag_index];
                ++stat.count;
                stat.sum_dt_ps += dt_ps;
                stat.sum_squared_displacement_nm2 += squared_distance(unwrapped_com_[assembly], old);
            }
        }
        const std::size_t slot = frames_ % ring_size;
        diffusion_time_ring_[slot] = time_ps;
        for (std::size_t assembly = 0; assembly < assembly_species_.size(); ++assembly) {
            diffusion_ring_[slot * assembly_species_.size() + assembly] = unwrapped_com_[assembly];
        }
    }

    void accumulate_network(const std::vector<std::uint8_t>& flags) {
        const std::size_t expected = model_.chain_count < 2U
            ? 0U
            : model_.chain_count * (model_.chain_count - 1U) / 2U;
        if (flags.size() != expected) {
            throw std::runtime_error("Scientific network flags do not match chain-pair topology.");
        }
        std::fill(assembly_pair_flags_.begin(), assembly_pair_flags_.end(), 0U);
        std::size_t chain_pair = 0U;
        for (std::size_t chain_i = 0; chain_i < model_.chain_count; ++chain_i) {
            for (std::size_t chain_j = chain_i + 1U;
                 chain_j < model_.chain_count;
                 ++chain_j, ++chain_pair) {
                if (flags[chain_pair] == 0U) {
                    continue;
                }
                std::size_t assembly_i = chain_assembly_[chain_i];
                std::size_t assembly_j = chain_assembly_[chain_j];
                if (assembly_i == assembly_j) {
                    continue;
                }
                if (assembly_i > assembly_j) {
                    std::swap(assembly_i, assembly_j);
                }
                assembly_pair_flags_[flat_pair_index(
                    assembly_species_.size(), assembly_i, assembly_j)] = 1U;
            }
        }

        std::uint64_t frame_edges = 0U;
        std::uint64_t frame_heterotypic_edges = 0U;
        for (std::size_t assembly_i = 0; assembly_i < assembly_species_.size(); ++assembly_i) {
            for (std::size_t assembly_j = assembly_i + 1U;
                 assembly_j < assembly_species_.size();
                 ++assembly_j) {
                if (assembly_pair_flags_[flat_pair_index(
                        assembly_species_.size(), assembly_i, assembly_j)] == 0U) {
                    continue;
                }
                std::size_t species_i = assembly_species_[assembly_i];
                std::size_t species_j = assembly_species_[assembly_j];
                if (species_i > species_j) {
                    std::swap(species_i, species_j);
                }
                const std::size_t matrix = contact_matrix_lookup_[
                    species_i * model_.species.size() + species_j];
                ++network_edge_counts_[matrix];
                ++frame_edges;
                if (species_i != species_j) {
                    ++frame_heterotypic_edges;
                }
            }
        }
        network_edges_.add(static_cast<double>(frame_edges));
        network_heterotypic_fraction_.add(
            frame_edges == 0U
                ? 0.0
                : static_cast<double>(frame_heterotypic_edges) / static_cast<double>(frame_edges));
    }

    void accumulate_restraint_integrity(
        const std::vector<float>& x,
        const std::vector<float>& y,
        const std::vector<float>& z) {
        for (const auto& entry : restraint_entries_) {
            const Vec3d from{
                static_cast<double>(x[entry.i]),
                static_cast<double>(y[entry.i]),
                static_cast<double>(z[entry.i]),
            };
            const Vec3d to{
                static_cast<double>(x[entry.j]),
                static_cast<double>(y[entry.j]),
                static_cast<double>(z[entry.j]),
            };
            const Vec3d delta = hpcmd::core::min_image_delta(from, to, model_.box);
            const double current = std::sqrt(delta.x * delta.x + delta.y * delta.y + delta.z * delta.z);
            const double difference = current - entry.r0_nm;
            const double absolute = std::abs(difference);
            auto& stat = restraint_stats_[entry.statistic];
            ++stat.observations;
            stat.sum_abs_delta_nm += absolute;
            stat.sum_squared_delta_nm2 += difference * difference;
            stat.max_abs_delta_nm = std::max(stat.max_abs_delta_nm, absolute);
            if (absolute / std::max(entry.r0_nm, 1.0e-12) <= 0.2) {
                ++stat.retained;
            }
        }
    }

    [[nodiscard]] std::vector<double> species_bin_density(
        std::size_t species,
        const std::vector<double>& accumulated_counts) const {
        std::vector<double> density(density_bins_, 0.0);
        if (frames_ == 0U) {
            return density;
        }
        const double bin_volume = box_lengths_.x * box_lengths_.y * box_lengths_.z /
            static_cast<double>(density_bins_);
        for (std::size_t bin = 0; bin < density_bins_; ++bin) {
            density[bin] = accumulated_counts[species * density_bins_ + bin] /
                (static_cast<double>(frames_) * bin_volume);
        }
        return density;
    }

    [[nodiscard]] double naive_frame_sem(
        std::size_t index,
        const std::vector<double>& sums,
        const std::vector<double>& squared_sums,
        double bin_volume) const {
        if (frames_ <= 1U) {
            return 0.0;
        }
        const double count = sums[index];
        const double variance = std::max(
            0.0,
            (squared_sums[index] - count * count / static_cast<double>(frames_)) /
                static_cast<double>(frames_ - 1U));
        return std::sqrt(variance / static_cast<double>(frames_)) / bin_volume;
    }

    [[nodiscard]] PhaseClassification write_species_density(
        const std::filesystem::path& output_dir) const {
        std::ofstream output(output_dir / "species_density_z.csv", std::ios::out | std::ios::trunc);
        if (!output.is_open()) {
            throw std::runtime_error("Unable to write species_density_z.csv.");
        }
        output << "bin,z_center_nm,species,protomer_number_density_nm3,protomer_concentration_mM,"
                  "assembly_number_density_nm3,assembly_concentration_mM,"
                  "naive_frame_sem_protomer_nm3,naive_frame_sem_assembly_nm3\n";
        const double bin_width = box_lengths_.z / static_cast<double>(density_bins_);
        const double bin_volume = box_lengths_.x * box_lengths_.y * bin_width;
        std::vector<double> total_density(density_bins_, 0.0);
        for (std::size_t species = 0; species < model_.species.size(); ++species) {
            const auto protomer_density = species_bin_density(species, density_sum_counts_);
            const auto assembly_density = species_bin_density(species, assembly_density_sum_counts_);
            for (std::size_t bin = 0; bin < density_bins_; ++bin) {
                total_density[bin] += assembly_density[bin];
                const std::size_t index = species * density_bins_ + bin;
                const double protomer_sem = naive_frame_sem(
                    index, density_sum_counts_, density_sum_squared_counts_, bin_volume);
                const double assembly_sem = naive_frame_sem(
                    index,
                    assembly_density_sum_counts_,
                    assembly_density_sum_squared_counts_,
                    bin_volume);
                output << bin << ','
                       << std::setprecision(17) << (static_cast<double>(bin) + 0.5) * bin_width << ','
                       << model_.species[species].name << ','
                       << std::setprecision(17) << protomer_density[bin] << ','
                       << 1000.0 * protomer_density[bin] / kMoleculesPerNm3PerMolar << ','
                       << assembly_density[bin] << ','
                       << 1000.0 * assembly_density[bin] / kMoleculesPerNm3PerMolar << ','
                       << protomer_sem << ',' << assembly_sem << '\n';
            }
        }
        PhaseClassification phase = classify_phase_bins(total_density);
        phase.profile_status = phase.status;
        if (phase.status != "resolved") {
            invalidate_phase_masks(phase);
            return phase;
        }
        if (frames_ < kMinimumPhaseProfileFrames) {
            phase.status = "insufficient_temporal_sampling";
            invalidate_phase_masks(phase);
            return phase;
        }

        double dilute_density_sum = 0.0;
        for (std::size_t bin = 0; bin < density_bins_; ++bin) {
            if (phase.dilute_bins[bin] != 0U) {
                dilute_density_sum += total_density[bin];
            }
        }
        if (dilute_density_sum <= 0.0) {
            phase.status = "dilute_below_detection";
            invalidate_phase_masks(phase);
            return phase;
        }
        phase.status = "candidate_two_phase_profile";
        phase.coexistence_values_valid = true;
        return phase;
    }

    void write_coexistence(
        const std::filesystem::path& output_dir,
        const PhaseClassification& phase) const {
        std::ofstream output(output_dir / "coexistence_by_species.csv", std::ios::out | std::ios::trunc);
        if (!output.is_open()) {
            throw std::runtime_error("Unable to write coexistence_by_species.csv.");
        }
        output << "species,status,dense_bins,dilute_bins,"
                  "dense_protomer_number_density_nm3,dilute_protomer_number_density_nm3,"
                  "dense_protomer_mM,dilute_protomer_mM,protomer_partition_coefficient,"
                  "dense_assembly_number_density_nm3,dilute_assembly_number_density_nm3,"
                  "dense_assembly_mM,dilute_assembly_mM,assembly_partition_coefficient,"
                  "spatial_sem_dense_protomer_nm3,spatial_sem_dilute_protomer_nm3,"
                  "spatial_sem_dense_assembly_nm3,spatial_sem_dilute_assembly_nm3\n";
        const std::size_t dense_bins = static_cast<std::size_t>(
            std::count(phase.dense_bins.begin(), phase.dense_bins.end(), 1U));
        const std::size_t dilute_bins = static_cast<std::size_t>(
            std::count(phase.dilute_bins.begin(), phase.dilute_bins.end(), 1U));
        for (std::size_t species = 0; species < model_.species.size(); ++species) {
            const auto protomer_density = species_bin_density(species, density_sum_counts_);
            const auto assembly_density = species_bin_density(species, assembly_density_sum_counts_);
            auto summarize = [&](
                const std::vector<double>& density,
                const std::vector<std::uint8_t>& mask) {
                RunningMoments moments;
                for (std::size_t bin = 0; bin < mask.size(); ++bin) {
                    if (mask[bin] != 0U) {
                        moments.add(density[bin]);
                    }
                }
                const double sem = moments.count > 0U
                    ? std::sqrt(moments.variance() / static_cast<double>(moments.count))
                    : 0.0;
                return std::pair<double, double>{moments.mean, sem};
            };
            auto dense_protomer = summarize(protomer_density, phase.dense_bins);
            auto dilute_protomer = summarize(protomer_density, phase.dilute_bins);
            auto dense_assembly = summarize(assembly_density, phase.dense_bins);
            auto dilute_assembly = summarize(assembly_density, phase.dilute_bins);
            const double nan = std::numeric_limits<double>::quiet_NaN();
            if (!phase.coexistence_values_valid) {
                dense_protomer = {nan, nan};
                dilute_protomer = {nan, nan};
                dense_assembly = {nan, nan};
                dilute_assembly = {nan, nan};
            }
            const double protomer_partition =
                phase.coexistence_values_valid && dilute_protomer.first > 0.0
                    ? dense_protomer.first / dilute_protomer.first
                    : nan;
            const double assembly_partition =
                phase.coexistence_values_valid && dilute_assembly.first > 0.0
                    ? dense_assembly.first / dilute_assembly.first
                    : nan;
            output << model_.species[species].name << ',' << phase.status << ','
                   << dense_bins << ',' << dilute_bins << ','
                   << std::setprecision(17) << dense_protomer.first << ',' << dilute_protomer.first << ','
                   << 1000.0 * dense_protomer.first / kMoleculesPerNm3PerMolar << ','
                   << 1000.0 * dilute_protomer.first / kMoleculesPerNm3PerMolar << ','
                   << protomer_partition << ','
                   << dense_assembly.first << ',' << dilute_assembly.first << ','
                   << 1000.0 * dense_assembly.first / kMoleculesPerNm3PerMolar << ','
                   << 1000.0 * dilute_assembly.first / kMoleculesPerNm3PerMolar << ','
                   << assembly_partition << ','
                   << dense_protomer.second << ',' << dilute_protomer.second << ','
                   << dense_assembly.second << ',' << dilute_assembly.second << '\n';
        }
    }

    void write_residue_contacts(const std::filesystem::path& output_dir) const {
        std::ofstream output(output_dir / "residue_contact_probability.csv", std::ios::out | std::ios::trunc);
        if (!output.is_open()) {
            throw std::runtime_error("Unable to write residue_contact_probability.csv.");
        }
        output << "species_i,residue_i,code_i,species_j,residue_j,code_j,contact_observations,eligible_protomer_pair_opportunities,probability\n";
        for (const auto& matrix : contact_matrices_) {
            for (std::size_t residue_i = 0; residue_i < matrix.rows; ++residue_i) {
                for (std::size_t residue_j = 0; residue_j < matrix.columns; ++residue_j) {
                    if (matrix.species_i == matrix.species_j && residue_j < residue_i) {
                        continue;
                    }
                    const std::uint64_t count = matrix.counts[residue_i * matrix.columns + residue_j];
                    const std::uint64_t orientation_factor =
                        matrix.species_i == matrix.species_j && residue_i != residue_j ? 2U : 1U;
                    const std::uint64_t denominator =
                        matrix.eligible_chain_pairs * static_cast<std::uint64_t>(frames_) *
                        orientation_factor;
                    const char code_i = residue_i < model_.species[matrix.species_i].sequence.size()
                        ? model_.species[matrix.species_i].sequence[residue_i]
                        : '?';
                    const char code_j = residue_j < model_.species[matrix.species_j].sequence.size()
                        ? model_.species[matrix.species_j].sequence[residue_j]
                        : '?';
                    output << model_.species[matrix.species_i].name << ',' << residue_i + 1U << ',' << code_i << ','
                           << model_.species[matrix.species_j].name << ',' << residue_j + 1U << ',' << code_j << ','
                           << count << ',' << denominator << ','
                           << std::setprecision(17)
                           << (denominator == 0U ? 0.0 : static_cast<double>(count) / static_cast<double>(denominator))
                           << '\n';
                }
            }
        }
    }

    void write_distance_outputs(const std::filesystem::path& output_dir) const {
        std::ofstream summary(output_dir / "distance_probe_summary.csv", std::ios::out | std::ios::trunc);
        std::ofstream histogram(output_dir / "distance_probe_histogram.csv", std::ios::out | std::ios::trunc);
        if (!summary.is_open() || !histogram.is_open()) {
            throw std::runtime_error("Unable to write distance probe outputs.");
        }
        summary << "probe,samples,mean_nm,stddev_nm\n";
        histogram << "probe,bin,lower_nm,upper_nm,count,probability\n";
        for (const auto& probe : distance_probes_) {
            summary << probe.label << ',' << probe.moments.count << ','
                    << std::setprecision(17) << probe.moments.mean << ','
                    << std::sqrt(probe.moments.variance()) << '\n';
            for (std::size_t bin = 0; bin < probe.histogram.size(); ++bin) {
                histogram << probe.label << ',' << bin << ','
                          << std::setprecision(17) << static_cast<double>(bin) * kDistanceBinWidthNm << ','
                          << static_cast<double>(bin + 1U) * kDistanceBinWidthNm << ','
                          << probe.histogram[bin] << ','
                          << (probe.moments.count == 0U
                                  ? 0.0
                                  : static_cast<double>(probe.histogram[bin]) /
                                        static_cast<double>(probe.moments.count))
                          << '\n';
            }
        }
    }

    void write_diffusion_outputs(const std::filesystem::path& output_dir) const {
        std::ofstream output(output_dir / "species_relative_msd.csv", std::ios::out | std::ios::trunc);
        std::ofstream summary(output_dir / "relative_diffusion_summary.csv", std::ios::out | std::ios::trunc);
        if (!output.is_open() || !summary.is_open()) {
            throw std::runtime_error("Unable to write relative diffusion outputs.");
        }
        output << "species,lag_frames,mean_lag_ps,assembly_samples,assembly_com_msd_nm2\n";
        summary << "species,points_used,assembly_diffusion_proxy_nm2_per_ps,fit_intercept_nm2\n";
        for (std::size_t species = 0; species < model_.species.size(); ++species) {
            std::vector<std::pair<double, double>> fit_points;
            for (std::size_t lag_index = 0; lag_index < diffusion_lags_.size(); ++lag_index) {
                const auto& stat = diffusion_stats_[species * diffusion_lags_.size() + lag_index];
                const double lag_ps = stat.count == 0U ? 0.0 : stat.sum_dt_ps / static_cast<double>(stat.count);
                const double msd = stat.count == 0U
                    ? 0.0
                    : stat.sum_squared_displacement_nm2 / static_cast<double>(stat.count);
                output << model_.species[species].name << ',' << diffusion_lags_[lag_index] << ','
                       << std::setprecision(17) << lag_ps << ',' << stat.count << ',' << msd << '\n';
                if (stat.count > 0U && lag_index >= diffusion_lags_.size() / 2U) {
                    fit_points.emplace_back(lag_ps, msd);
                }
            }
            double slope = 0.0;
            double intercept = 0.0;
            if (fit_points.size() >= 2U) {
                double mean_x = 0.0;
                double mean_y = 0.0;
                for (const auto& [x, y] : fit_points) {
                    mean_x += x;
                    mean_y += y;
                }
                mean_x /= static_cast<double>(fit_points.size());
                mean_y /= static_cast<double>(fit_points.size());
                double numerator = 0.0;
                double denominator = 0.0;
                for (const auto& [x, y] : fit_points) {
                    numerator += (x - mean_x) * (y - mean_y);
                    denominator += (x - mean_x) * (x - mean_x);
                }
                slope = denominator > 0.0 ? numerator / denominator : 0.0;
                intercept = mean_y - slope * mean_x;
            }
            summary << model_.species[species].name << ',' << fit_points.size() << ','
                    << std::setprecision(17) << slope / 6.0 << ',' << intercept << '\n';
        }
    }

    void write_network_outputs(const std::filesystem::path& output_dir) const {
        std::ofstream output(output_dir / "species_network.csv", std::ios::out | std::ios::trunc);
        std::ofstream summary(output_dir / "network_summary.csv", std::ios::out | std::ios::trunc);
        if (!output.is_open() || !summary.is_open()) {
            throw std::runtime_error("Unable to write species network outputs.");
        }
        output << "species_i,species_j,eligible_assembly_pairs,edge_observations,edge_probability\n";
        for (std::size_t matrix_index = 0; matrix_index < contact_matrices_.size(); ++matrix_index) {
            const auto& matrix = contact_matrices_[matrix_index];
            const std::uint64_t denominator =
                matrix.eligible_assembly_pairs * static_cast<std::uint64_t>(frames_);
            output << model_.species[matrix.species_i].name << ','
                   << model_.species[matrix.species_j].name << ','
                   << matrix.eligible_assembly_pairs << ',' << network_edge_counts_[matrix_index] << ','
                   << std::setprecision(17)
                   << (denominator == 0U
                           ? 0.0
                           : static_cast<double>(network_edge_counts_[matrix_index]) /
                                 static_cast<double>(denominator))
                   << '\n';
        }
        summary << "frames,mean_edges_per_frame,edge_stddev,mean_heterotypic_edge_fraction\n";
        summary << frames_ << ',' << std::setprecision(17) << network_edges_.mean << ','
                << std::sqrt(network_edges_.variance()) << ','
                << network_heterotypic_fraction_.mean << '\n';
    }

    void write_restraint_outputs(const std::filesystem::path& output_dir) const {
        std::ofstream output(output_dir / "restraint_integrity.csv", std::ios::out | std::ios::trunc);
        if (!output.is_open()) {
            throw std::runtime_error("Unable to write restraint_integrity.csv.");
        }
        output << "group,kind,bonds_per_frame,observations,mean_abs_delta_nm,rms_delta_nm,max_abs_delta_nm,retained_fraction_20pct\n";
        for (const auto& stat : restraint_stats_) {
            const double inverse = stat.observations == 0U
                ? 0.0
                : 1.0 / static_cast<double>(stat.observations);
            output << stat.name << ',' << bond_kind_name(stat.kind) << ',' << stat.bonds_per_frame << ','
                   << stat.observations << ',' << std::setprecision(17)
                   << stat.sum_abs_delta_nm * inverse << ','
                   << std::sqrt(stat.sum_squared_delta_nm2 * inverse) << ','
                   << stat.max_abs_delta_nm << ','
                   << static_cast<double>(stat.retained) * inverse << '\n';
        }
    }

    void write_manifest(
        const std::filesystem::path& output_dir,
        const PhaseClassification& phase) const {
        std::ofstream output(output_dir / "scientific_observables.json", std::ios::out | std::ios::trunc);
        if (!output.is_open()) {
            throw std::runtime_error("Unable to write scientific_observables.json.");
        }
        output << "{\n";
        output << "  \"format\": \"PROMETHEUS_SCIENTIFIC_OBSERVABLES_V1\",\n";
        output << "  \"frames\": " << frames_ << ",\n";
        output << "  \"assemblies\": " << assembly_species_.size() << ",\n";
        output << "  \"phase_status\": \"" << json_escape(phase.status) << "\",\n";
        output << "  \"profile_status\": \"" << json_escape(phase.profile_status) << "\",\n";
        output << "  \"minimum_phase_profile_frames\": " << kMinimumPhaseProfileFrames << ",\n";
        output << "  \"coexistence_values_valid\": "
               << (phase.coexistence_values_valid ? "true" : "false") << ",\n";
        output << "  \"density_definition\": \"protomer-COM and assembly-COM number density in z bins\",\n";
        output << "  \"contact_definition\": \"inter-assembly bead distance <= 0.6*(sigma_i+sigma_j); intra-assembly contacts excluded\",\n";
        output << "  \"diffusion_definition\": \"relative CG diffusion proxy from unwrapped assembly-COM MSD slope divided by 6\",\n";
        output << "  \"network_definition\": \"assembly contact graph edge probability; not a geometric spanning-percolation certificate\",\n";
        output << "  \"performance_contract\": \"contact scan fused with the base analysis; bounded power-of-two-lag diffusion ring; no per-frame large allocation\",\n";
        output << "  \"uncertainty_note\": \"density SEM ignores temporal autocorrelation; campaign-level uncertainty requires independent replicas\",\n";
        output << "  \"claim_boundary\": \"candidate_two_phase_profile is a profile-level diagnostic, not proof of equilibrated coexistence; require equilibration, stationarity, and independent-replica agreement\"\n";
        output << "}\n";
    }

    const hpcmd::core::Model& model_;
    std::size_t density_bins_ = 0U;
    Vec3d box_lengths_{};
    std::vector<std::size_t> particle_chain_{};
    std::vector<std::uint32_t> particle_residue_{};
    std::vector<std::size_t> species_lengths_{};
    std::vector<std::size_t> chain_counts_{};
    std::vector<double> chain_masses_{};
    std::vector<std::size_t> chain_assembly_{};
    std::vector<std::size_t> assembly_species_{};
    std::vector<std::size_t> assembly_counts_{};
    std::vector<double> assembly_masses_{};
    std::vector<std::vector<std::size_t>> assembly_chains_{};
    std::vector<ContactMatrix> contact_matrices_{};
    std::vector<std::size_t> contact_matrix_lookup_{};
    std::vector<std::uint64_t> network_edge_counts_{};
    std::vector<std::uint8_t> assembly_pair_flags_{};
    std::vector<DistanceProbe> distance_probes_{};
    std::vector<std::size_t> diffusion_lags_{};
    std::vector<DiffusionStat> diffusion_stats_{};
    std::size_t max_lag_frames_ = 1U;
    std::vector<Vec3d> chain_com_{};
    std::vector<Vec3d> assembly_com_{};
    std::vector<Vec3d> previous_wrapped_com_{};
    std::vector<Vec3d> unwrapped_com_{};
    std::vector<std::uint8_t> diffusion_initialized_{};
    std::vector<Vec3d> diffusion_ring_{};
    std::vector<double> diffusion_time_ring_{};
    std::vector<double> density_sum_counts_{};
    std::vector<double> density_sum_squared_counts_{};
    std::vector<double> frame_density_counts_{};
    std::vector<double> assembly_density_sum_counts_{};
    std::vector<double> assembly_density_sum_squared_counts_{};
    std::vector<double> frame_assembly_density_counts_{};
    std::vector<RestraintEntry> restraint_entries_{};
    std::vector<RestraintStat> restraint_stats_{};
    RunningMoments network_edges_{};
    RunningMoments network_heterotypic_fraction_{};
    std::size_t frames_ = 0U;
    bool frame_open_ = false;
};

ScientificObservables::ScientificObservables(
    const hpcmd::core::Model& model,
    std::size_t density_bins,
    std::string distance_probes,
    std::size_t diffusion_max_lag_frames)
    : impl_(std::make_unique<Impl>(
          model,
          density_bins,
          std::move(distance_probes),
          diffusion_max_lag_frames)) {}

ScientificObservables::~ScientificObservables() = default;
ScientificObservables::ScientificObservables(ScientificObservables&&) noexcept = default;
ScientificObservables& ScientificObservables::operator=(ScientificObservables&&) noexcept = default;

void ScientificObservables::begin_frame(double time_ps) {
    impl_->begin_frame(time_ps);
}

void ScientificObservables::observe_interchain_contact(
    std::size_t particle_i,
    std::size_t particle_j) {
    impl_->observe_interchain_contact(particle_i, particle_j);
}

void ScientificObservables::end_frame(
    const std::vector<float>& x,
    const std::vector<float>& y,
    const std::vector<float>& z,
    const std::vector<std::uint8_t>& chain_pair_flags,
    double time_ps) {
    impl_->end_frame(x, y, z, chain_pair_flags, time_ps);
}

void ScientificObservables::write_outputs(const std::filesystem::path& output_dir) const {
    impl_->write_outputs(output_dir);
}

std::size_t ScientificObservables::frames() const noexcept {
    return impl_->frames();
}

}  // namespace hpcmd::analysis
