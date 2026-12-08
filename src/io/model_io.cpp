#include "hpcmd/io/model_io.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "hpcmd/exec/jthread_executor.hpp"
#include "hpcmd/exec/placement.hpp"
#include "hpcmd/io/atomic_file.hpp"

namespace hpcmd::io {
namespace {

using hpcmd::core::Bond;
using hpcmd::core::Box;
using hpcmd::core::Model;
using hpcmd::core::ModelSpecies;
using hpcmd::core::RuntimeConfig;
using hpcmd::core::Vec3d;

inline constexpr char kModelMagic[8] = {'P', 'M', 'D', 'L', 'v', '0', '0', '1'};
inline constexpr std::uint32_t kModelVersion = 8U;
// v1 files predate forcefield metadata and always used the removed legacy HPS kernel.
inline constexpr std::uint32_t kMinimumSupportedModelVersion = 2U;
inline constexpr std::uint32_t kEndianMarker = 0x01020304U;

struct ModelFileHeader {
    char magic[8];
    std::uint32_t version = 0;
    std::uint32_t endian_marker = 0;
    std::uint64_t particle_count = 0;
    std::uint64_t chain_count = 0;
    std::uint64_t species_count = 0;
    std::uint64_t bond_count = 0;
    double box_ax = 0.0;
    double box_ay = 0.0;
    double box_az = 0.0;
    double box_bx = 0.0;
    double box_by = 0.0;
    double box_bz = 0.0;
    double box_cx = 0.0;
    double box_cy = 0.0;
    double box_cz = 0.0;
};

struct NormalizedMetadata {
    std::vector<ModelSpecies> species{};
    std::vector<std::size_t> chain_species{};
};

template <typename T>
void write_pod(std::ofstream& output, const T& value) {
    output.write(reinterpret_cast<const char*>(&value), sizeof(T));
    if (!output) {
        throw std::runtime_error("Failed while writing PROMETHEUS model file.");
    }
}

template <typename T>
void read_pod(std::ifstream& input, T& value, const std::filesystem::path& path) {
    input.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!input) {
        throw std::runtime_error("PROMETHEUS model file is truncated: " + path.string());
    }
}

void write_string(std::ofstream& output, const std::string& value) {
    const auto length = static_cast<std::uint64_t>(value.size());
    write_pod(output, length);
    output.write(value.data(), static_cast<std::streamsize>(value.size()));
    if (!output) {
        throw std::runtime_error("Failed while writing PROMETHEUS model string block.");
    }
}

[[nodiscard]] std::string read_string(std::ifstream& input, const std::filesystem::path& path) {
    std::uint64_t length = 0;
    read_pod(input, length, path);
    if (length > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::runtime_error("PROMETHEUS model string block is too large: " + path.string());
    }
    std::string value(static_cast<std::size_t>(length), '\0');
    input.read(value.data(), static_cast<std::streamsize>(value.size()));
    if (!input) {
        throw std::runtime_error("PROMETHEUS model string block is truncated: " + path.string());
    }
    return value;
}

void write_size_vector(std::ofstream& output, const std::vector<std::size_t>& values) {
    const auto count = static_cast<std::uint64_t>(values.size());
    write_pod(output, count);
    for (const auto value : values) {
        write_pod(output, static_cast<std::uint64_t>(value));
    }
}

[[nodiscard]] std::vector<std::size_t> read_size_vector(
    std::ifstream& input,
    const std::filesystem::path& path) {
    std::uint64_t count = 0;
    read_pod(input, count, path);
    if (count > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::runtime_error("PROMETHEUS model vector is too large: " + path.string());
    }
    std::vector<std::size_t> values(static_cast<std::size_t>(count), 0);
    for (auto& value : values) {
        std::uint64_t encoded = 0;
        read_pod(input, encoded, path);
        if (encoded > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
            throw std::runtime_error("PROMETHEUS model index exceeds platform size_t: " + path.string());
        }
        value = static_cast<std::size_t>(encoded);
    }
    return values;
}

void write_u32_vector(std::ofstream& output, const std::vector<std::uint32_t>& values) {
    const auto count = static_cast<std::uint64_t>(values.size());
    write_pod(output, count);
    for (const auto value : values) {
        write_pod(output, value);
    }
}

[[nodiscard]] std::vector<std::uint32_t> read_u32_vector(
    std::ifstream& input,
    const std::filesystem::path& path) {
    std::uint64_t count = 0;
    read_pod(input, count, path);
    if (count > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::runtime_error("PROMETHEUS model u32 vector is too large: " + path.string());
    }
    std::vector<std::uint32_t> values(static_cast<std::size_t>(count), 0U);
    for (auto& value : values) {
        read_pod(input, value, path);
    }
    return values;
}

void write_string_vector(std::ofstream& output, const std::vector<std::string>& values) {
    const auto count = static_cast<std::uint64_t>(values.size());
    write_pod(output, count);
    for (const auto& value : values) {
        write_string(output, value);
    }
}

[[nodiscard]] std::vector<std::string> read_string_vector(
    std::ifstream& input,
    const std::filesystem::path& path) {
    std::uint64_t count = 0;
    read_pod(input, count, path);
    if (count > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::runtime_error("PROMETHEUS model string vector is too large: " + path.string());
    }
    std::vector<std::string> values;
    values.reserve(static_cast<std::size_t>(count));
    for (std::size_t i = 0; i < static_cast<std::size_t>(count); ++i) {
        values.push_back(read_string(input, path));
    }
    return values;
}

void write_double_array(
    std::ofstream& output,
    const double* values,
    std::size_t count) {
    if (count == 0) {
        return;
    }
    output.write(
        reinterpret_cast<const char*>(values),
        static_cast<std::streamsize>(count * sizeof(double)));
    if (!output) {
        throw std::runtime_error("Failed while writing PROMETHEUS model numeric block.");
    }
}

void read_double_array(
    std::ifstream& input,
    std::vector<double>& values,
    const std::filesystem::path& path) {
    if (values.empty()) {
        return;
    }
    input.read(
        reinterpret_cast<char*>(values.data()),
        static_cast<std::streamsize>(values.size() * sizeof(double)));
    if (!input) {
        throw std::runtime_error("PROMETHEUS model numeric block is truncated: " + path.string());
    }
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

[[nodiscard]] std::string json_vec3(const Vec3d& value) {
    std::ostringstream stream;
    stream << '['
           << std::setprecision(17) << value.x << ", "
           << std::setprecision(17) << value.y << ", "
           << std::setprecision(17) << value.z << ']';
    return stream.str();
}

[[nodiscard]] const char* bond_kind_name(hpcmd::core::BondKind kind) {
    switch (kind) {
        case hpcmd::core::BondKind::kBackbone:
            return "backbone";
        case hpcmd::core::BondKind::kElasticNetwork:
            return "elastic_network";
        case hpcmd::core::BondKind::kAssemblyRestraint:
            return "assembly_restraint";
        case hpcmd::core::BondKind::kOther:
            return "other";
    }
    return "other";
}

[[nodiscard]] std::filesystem::path temp_output_path(const std::filesystem::path& path) {
    return path.string() + ".tmp";
}

[[nodiscard]] NormalizedMetadata normalize_metadata(const Model& model) {
    if (model.chain_count == 0) {
        throw std::runtime_error("PROMETHEUS model has zero chains.");
    }
    if (model.chain_offsets.size() != model.chain_count + 1) {
        throw std::runtime_error("PROMETHEUS model chain_offsets must have chain_count + 1 entries.");
    }
    if (model.chain_offsets.front() != 0 || model.chain_offsets.back() != model.particle_count()) {
        throw std::runtime_error("PROMETHEUS model chain_offsets do not span the particle table.");
    }
    for (std::size_t i = 1; i < model.chain_offsets.size(); ++i) {
        if (model.chain_offsets[i] < model.chain_offsets[i - 1]) {
            throw std::runtime_error("PROMETHEUS model chain_offsets must be monotonic.");
        }
    }

    NormalizedMetadata metadata;
    metadata.species = model.species;
    metadata.chain_species = model.chain_species;

    if (metadata.species.empty()) {
        metadata.species.push_back(ModelSpecies{"default", {}});
    }
    if (metadata.chain_species.empty()) {
        metadata.chain_species.assign(model.chain_count, 0);
    }
    if (metadata.chain_species.size() != model.chain_count) {
        throw std::runtime_error("PROMETHEUS model chain_species size must match chain_count.");
    }
    for (const auto species_index : metadata.chain_species) {
        if (species_index >= metadata.species.size()) {
            throw std::runtime_error("PROMETHEUS model chain_species references an unknown species.");
        }
    }

    if (!model.bond_kinds.empty() && model.bond_kinds.size() != model.bonds.size()) {
        throw std::runtime_error("PROMETHEUS model bond_kinds size must match bond count.");
    }
    if (!model.bond_group_ids.empty() && model.bond_group_ids.size() != model.bonds.size()) {
        throw std::runtime_error("PROMETHEUS model bond_group_ids size must match bond count.");
    }
    if (!model.particle_residue_indices.empty() &&
        model.particle_residue_indices.size() != model.particle_count()) {
        throw std::runtime_error(
            "PROMETHEUS model particle_residue_indices size must match particle count.");
    }
    if (!model.particle_domain_ids.empty() &&
        model.particle_domain_ids.size() != model.particle_count()) {
        throw std::runtime_error(
            "PROMETHEUS model particle_domain_ids size must match particle count.");
    }
    if (!model.chain_labels.empty() && model.chain_labels.size() != model.chain_count) {
        throw std::runtime_error("PROMETHEUS model chain_labels size must match chain count.");
    }
    if (!model.chain_assembly_ids.empty() &&
        model.chain_assembly_ids.size() != model.chain_count) {
        throw std::runtime_error(
            "PROMETHEUS model chain_assembly_ids size must match chain count.");
    }
    if (model.structure_source_files.size() != model.structure_source_hashes.size()) {
        throw std::runtime_error(
            "PROMETHEUS model structure source files and hashes must have equal sizes.");
    }
    for (const auto group_id : model.bond_group_ids) {
        if (group_id != hpcmd::core::kNoRestraintGroup &&
            group_id >= model.restraint_group_names.size()) {
            throw std::runtime_error("PROMETHEUS model bond_group_ids references an unknown group.");
        }
    }
    for (const auto group_id : model.particle_domain_ids) {
        if (group_id != hpcmd::core::kNoRestraintGroup &&
            group_id >= model.restraint_group_names.size()) {
            throw std::runtime_error("PROMETHEUS model particle_domain_ids references an unknown group.");
        }
    }
    if (model.forcefield.ionic_strength_mM < 0.0 ||
        model.forcefield.electrostatic_temperature_K < 0.0 ||
        model.forcefield.relative_permittivity < 0.0 ||
        !std::isfinite(model.forcefield.ionic_strength_mM) ||
        !std::isfinite(model.forcefield.electrostatic_temperature_K) ||
        !std::isfinite(model.forcefield.relative_permittivity)) {
        throw std::runtime_error(
            "PROMETHEUS model has invalid electrostatic solution metadata.");
    }
    if (!std::isfinite(model.forcefield.solution_pH) ||
        (model.forcefield.solution_pH != -1.0 &&
         (model.forcefield.solution_pH < 0.0 || model.forcefield.solution_pH > 14.0))) {
        throw std::runtime_error("PROMETHEUS model has invalid solution pH metadata.");
    }

    return metadata;
}

[[nodiscard]] Box box_from_header(const ModelFileHeader& header) {
    return Box{
        Vec3d{header.box_ax, header.box_ay, header.box_az},
        Vec3d{header.box_bx, header.box_by, header.box_bz},
        Vec3d{header.box_cx, header.box_cy, header.box_cz},
    };
}

void populate_model_from_arrays(
    Model& model,
    const RuntimeConfig& runtime,
    const std::vector<double>& mass,
    const std::vector<double>& sigma,
    const std::vector<double>& hydropathy,
    const std::vector<double>& charge,
    const std::vector<double>& x,
    const std::vector<double>& y,
    const std::vector<double>& z) {
    const std::size_t particle_count = model.particles.particle_count;
    const std::size_t padded_count = model.initial_state.padded_count;

    auto fill_range = [&](std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            if (i < particle_count) {
                model.particles.mass[i] = mass[i];
                model.particles.sigma[i] = sigma[i];
                model.particles.hydropathy[i] = hydropathy[i];
                model.particles.charge[i] = charge[i];
                model.initial_state.x[i] = x[i];
                model.initial_state.y[i] = y[i];
                model.initial_state.z[i] = z[i];
            } else {
                model.particles.mass[i] = 0.0;
                model.particles.sigma[i] = 0.0;
                model.particles.hydropathy[i] = 0.0;
                model.particles.charge[i] = 0.0;
                model.initial_state.x[i] = 0.0;
                model.initial_state.y[i] = 0.0;
                model.initial_state.z[i] = 0.0;
            }

            model.initial_state.vx[i] = 0.0;
            model.initial_state.vy[i] = 0.0;
            model.initial_state.vz[i] = 0.0;
            model.initial_state.fx[i] = 0.0;
            model.initial_state.fy[i] = 0.0;
            model.initial_state.fz[i] = 0.0;
        }
    };

    if (runtime.first_touch_initialize && runtime.worker_threads > 1) {
        RuntimeConfig first_touch_runtime = runtime;
        if (!hpcmd::exec::detect_placement_summary().affinity_supported) {
            first_touch_runtime.pin_threads = false;
        }
        hpcmd::exec::JThreadExecutor executor(runtime.worker_threads, first_touch_runtime);
        executor.parallel_for(0, padded_count, [&](hpcmd::exec::IndexRange range) {
            fill_range(range.begin, range.end);
        });
    } else {
        fill_range(0, padded_count);
    }
}

[[nodiscard]] std::vector<std::size_t> chain_counts_from_map(
    const std::vector<std::size_t>& chain_species,
    std::size_t species_count) {
    std::vector<std::size_t> counts(species_count, 0);
    for (const auto species_index : chain_species) {
        ++counts[species_index];
    }
    return counts;
}

}  // namespace

std::filesystem::path default_model_json_path(const std::filesystem::path& model_path) {
    return std::filesystem::path(model_path.string() + ".json");
}

Model load_model_from_path(
    const std::filesystem::path& model_source,
    const RuntimeConfig& runtime) {
    if (!std::filesystem::is_regular_file(model_source)) {
        throw std::runtime_error("PROMETHEUS runtime requires a .pmodel file: " + model_source.string());
    }

    std::ifstream input(model_source, std::ios::binary);
    if (!input.is_open()) {
        throw std::runtime_error("Unable to open PROMETHEUS model file: " + model_source.string());
    }

    ModelFileHeader header{};
    read_pod(input, header, model_source);
    if (std::memcmp(header.magic, kModelMagic, sizeof(kModelMagic)) != 0) {
        throw std::runtime_error("Input is not a PROMETHEUS .pmodel file: " + model_source.string());
    }
    if (header.version == 1U) {
        throw std::runtime_error(
            "PROMETHEUS model " + model_source.string() +
            " is version 1, which only supported the removed legacy HPS kernel "
            "((1 - lambda) * LJ). Rebuild the model with init -ff hps_kr (or hps_urry).");
    }
    if (header.version < kMinimumSupportedModelVersion || header.version > kModelVersion) {
        throw std::runtime_error("Unsupported PROMETHEUS model version: " + model_source.string());
    }
    if (header.endian_marker != kEndianMarker) {
        throw std::runtime_error("PROMETHEUS model endianness does not match this runtime: " + model_source.string());
    }
    if (header.particle_count == 0 || header.chain_count == 0) {
        throw std::runtime_error("PROMETHEUS model must contain at least one particle and one chain.");
    }

    Model model;
    model.name = read_string(input, model_source);
    model.box = box_from_header(header);
    model.chain_count = static_cast<std::size_t>(header.chain_count);
    model.chain_offsets = read_size_vector(input, model_source);
    model.chain_species = read_size_vector(input, model_source);

    model.species.reserve(static_cast<std::size_t>(header.species_count));
    for (std::size_t i = 0; i < static_cast<std::size_t>(header.species_count); ++i) {
        ModelSpecies species;
        species.name = read_string(input, model_source);
        species.sequence = read_string(input, model_source);
        model.species.push_back(std::move(species));
    }

    model.bonds.reserve(static_cast<std::size_t>(header.bond_count));
    for (std::size_t i = 0; i < static_cast<std::size_t>(header.bond_count); ++i) {
        Bond bond;
        std::uint64_t encoded_i = 0;
        std::uint64_t encoded_j = 0;
        read_pod(input, encoded_i, model_source);
        read_pod(input, encoded_j, model_source);
        if (encoded_i > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()) ||
            encoded_j > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
            throw std::runtime_error("PROMETHEUS model bond index exceeds platform size_t: " + model_source.string());
        }
        bond.i = static_cast<std::size_t>(encoded_i);
        bond.j = static_cast<std::size_t>(encoded_j);
        read_pod(input, bond.force_constant, model_source);
        read_pod(input, bond.equilibrium_distance, model_source);
        model.bonds.push_back(bond);
    }

    const std::size_t particle_count = static_cast<std::size_t>(header.particle_count);
    std::vector<double> mass(particle_count, 0.0);
    std::vector<double> sigma(particle_count, 0.0);
    std::vector<double> hydropathy(particle_count, 0.0);
    std::vector<double> charge(particle_count, 0.0);
    std::vector<double> x(particle_count, 0.0);
    std::vector<double> y(particle_count, 0.0);
    std::vector<double> z(particle_count, 0.0);
    read_double_array(input, mass, model_source);
    read_double_array(input, sigma, model_source);
    read_double_array(input, hydropathy, model_source);
    read_double_array(input, charge, model_source);
    read_double_array(input, x, model_source);
    read_double_array(input, y, model_source);
    read_double_array(input, z, model_source);

    hpcmd::core::ForcefieldMetadata forcefield{};
    std::vector<std::uint32_t> particle_type_id(particle_count, 0U);
    std::vector<std::string> residue_names;
    std::vector<std::string> bead_names;
    std::vector<hpcmd::core::Angle> angles;
    std::vector<hpcmd::core::Dihedral> dihedrals;
    std::vector<hpcmd::core::BondKind> bond_kinds;
    std::vector<std::uint32_t> bond_group_ids;
    std::vector<std::uint32_t> particle_residue_indices;
    std::vector<std::uint32_t> particle_domain_ids;
    std::vector<std::string> chain_labels;
    std::vector<std::size_t> chain_assembly_ids;
    std::vector<std::string> restraint_group_names;
    std::vector<std::string> structure_source_files;
    std::vector<std::string> structure_source_hashes;
    if (header.version >= 2U) {
        forcefield.id = read_string(input, model_source);
        forcefield.hash = read_string(input, model_source);
        forcefield.source_path = read_string(input, model_source);
        forcefield.mixing_rule = read_string(input, model_source);
        read_pod(input, forcefield.hps_epsilon_kjmol, model_source);
        read_pod(input, forcefield.debye_screening_length_nm, model_source);
        read_pod(input, forcefield.debye_electrostatic_coeff, model_source);
        read_pod(input, forcefield.electrostatic_scale, model_source);
        if (header.version >= 4U) {
            forcefield.model = read_string(input, model_source);
            forcefield.parameter_set = read_string(input, model_source);
            forcefield.representation = read_string(input, model_source);
            forcefield.residue_table_hash = read_string(input, model_source);
            forcefield.parameter_source = read_string(input, model_source);
            forcefield.charge_policy = read_string(input, model_source);
            std::uint32_t has_elastic_network = 0;
            read_pod(input, has_elastic_network, model_source);
            forcefield.has_elastic_network = has_elastic_network != 0U;
            if (header.version >= 5U) {
                forcefield.parameter_source_file = read_string(input, model_source);
                forcefield.parameter_source_hash = read_string(input, model_source);
                forcefield.parameter_source_date = read_string(input, model_source);
            }
        }
        forcefield.type_names = read_string_vector(input, model_source);
        particle_type_id = read_u32_vector(input, model_source);
        residue_names = read_string_vector(input, model_source);
        bead_names = read_string_vector(input, model_source);

        std::uint64_t term_count = 0;
        read_pod(input, term_count, model_source);
        forcefield.nonbonded_terms.reserve(static_cast<std::size_t>(term_count));
        for (std::size_t i = 0; i < static_cast<std::size_t>(term_count); ++i) {
            hpcmd::core::ForcefieldTermDescriptor term;
            term.name = read_string(input, model_source);
            term.kind = read_string(input, model_source);
            term.mixing_rule = read_string(input, model_source);
            read_pod(input, term.cutoff_nm, model_source);
            read_pod(input, term.switch_distance_nm, model_source);
            read_pod(input, term.scale, model_source);
            std::uint32_t shifted = 0;
            std::uint32_t switched = 0;
            read_pod(input, shifted, model_source);
            read_pod(input, switched, model_source);
            term.shifted = shifted != 0U;
            term.switched = switched != 0U;
            forcefield.nonbonded_terms.push_back(std::move(term));
        }

        if (header.version >= 3U) {
            std::uint64_t override_count = 0;
            read_pod(input, override_count, model_source);
            forcefield.pair_overrides.reserve(static_cast<std::size_t>(override_count));
            for (std::size_t i = 0; i < static_cast<std::size_t>(override_count); ++i) {
                hpcmd::core::ForcefieldPairOverride override_pair;
                read_pod(input, override_pair.type_i, model_source);
                read_pod(input, override_pair.type_j, model_source);
                override_pair.kind = read_string(input, model_source);
                read_pod(input, override_pair.sigma_nm, model_source);
                read_pod(input, override_pair.epsilon_kjmol, model_source);
                read_pod(input, override_pair.lambda, model_source);
                read_pod(input, override_pair.cutoff_nm, model_source);
                std::uint32_t has_sigma = 0;
                std::uint32_t has_epsilon = 0;
                std::uint32_t has_lambda = 0;
                std::uint32_t has_cutoff = 0;
                read_pod(input, has_sigma, model_source);
                read_pod(input, has_epsilon, model_source);
                read_pod(input, has_lambda, model_source);
                read_pod(input, has_cutoff, model_source);
                override_pair.has_sigma = has_sigma != 0U;
                override_pair.has_epsilon = has_epsilon != 0U;
                override_pair.has_lambda = has_lambda != 0U;
                override_pair.has_cutoff = has_cutoff != 0U;
                forcefield.pair_overrides.push_back(std::move(override_pair));
            }
        }
        if (header.version >= 6U) {
            forcefield.pair_table_hash = read_string(input, model_source);
            std::uint32_t exclusion_policy = 0;
            read_pod(input, exclusion_policy, model_source);
            forcefield.nonbonded_exclusion_policy =
                exclusion_policy == 1U
                    ? hpcmd::core::NonbondedExclusionPolicy::kExclude12Only
                    : hpcmd::core::NonbondedExclusionPolicy::kExclude12And13;
            read_pod(input, forcefield.chain_bond_k_kjmol_nm2, model_source);
            read_pod(input, forcefield.chain_bond_r0_nm, model_source);
            std::uint64_t pair_count = 0;
            read_pod(input, pair_count, model_source);
            forcefield.pair_parameters.reserve(static_cast<std::size_t>(pair_count));
            for (std::size_t i = 0; i < static_cast<std::size_t>(pair_count); ++i) {
                hpcmd::core::ForcefieldPairParameter pair;
                read_pod(input, pair.type_i, model_source);
                read_pod(input, pair.type_j, model_source);
                pair.kind = read_string(input, model_source);
                read_pod(input, pair.sigma_nm, model_source);
                read_pod(input, pair.epsilon_kjmol, model_source);
                read_pod(input, pair.nu, model_source);
                read_pod(input, pair.mu, model_source);
                read_pod(input, pair.cutoff_nm, model_source);
                forcefield.pair_parameters.push_back(std::move(pair));
            }
            if (header.version >= 7U) {
                std::uint32_t softcore_scheme = 0;
                read_pod(input, softcore_scheme, model_source);
                forcefield.alchemical_softcore.scheme =
                    softcore_scheme == 1U
                        ? hpcmd::core::AlchemicalSoftcoreScheme::kBeutlerR6
                        : hpcmd::core::AlchemicalSoftcoreScheme::kLegacyR2;
                read_pod(input, forcefield.alchemical_softcore.alpha, model_source);
                read_pod(input, forcefield.alchemical_softcore.radial_power, model_source);
                read_pod(input, forcefield.alchemical_softcore.lambda_power, model_source);
            }
        }

        std::uint64_t angle_count = 0;
        read_pod(input, angle_count, model_source);
        angles.reserve(static_cast<std::size_t>(angle_count));
        for (std::size_t i = 0; i < static_cast<std::size_t>(angle_count); ++i) {
            hpcmd::core::Angle angle;
            std::uint64_t ai = 0;
            std::uint64_t aj = 0;
            std::uint64_t ak = 0;
            read_pod(input, ai, model_source);
            read_pod(input, aj, model_source);
            read_pod(input, ak, model_source);
            angle.i = static_cast<std::size_t>(ai);
            angle.j = static_cast<std::size_t>(aj);
            angle.k = static_cast<std::size_t>(ak);
            read_pod(input, angle.force_constant, model_source);
            read_pod(input, angle.equilibrium_angle_rad, model_source);
            angles.push_back(angle);
        }

        std::uint64_t dihedral_count = 0;
        read_pod(input, dihedral_count, model_source);
        dihedrals.reserve(static_cast<std::size_t>(dihedral_count));
        for (std::size_t i = 0; i < static_cast<std::size_t>(dihedral_count); ++i) {
            hpcmd::core::Dihedral dihedral;
            std::uint64_t di = 0;
            std::uint64_t dj = 0;
            std::uint64_t dk = 0;
            std::uint64_t dl = 0;
            read_pod(input, di, model_source);
            read_pod(input, dj, model_source);
            read_pod(input, dk, model_source);
            read_pod(input, dl, model_source);
            dihedral.i = static_cast<std::size_t>(di);
            dihedral.j = static_cast<std::size_t>(dj);
            dihedral.k = static_cast<std::size_t>(dk);
            dihedral.l = static_cast<std::size_t>(dl);
            read_pod(input, dihedral.force_constant, model_source);
            read_pod(input, dihedral.periodicity, model_source);
            read_pod(input, dihedral.phase_rad, model_source);
            dihedrals.push_back(dihedral);
        }

        if (header.version >= 8U) {
            const auto encoded_bond_kinds = read_u32_vector(input, model_source);
            bond_kinds.reserve(encoded_bond_kinds.size());
            for (const auto encoded : encoded_bond_kinds) {
                if (encoded > static_cast<std::uint32_t>(hpcmd::core::BondKind::kOther)) {
                    throw std::runtime_error(
                        "PROMETHEUS model contains an unknown bond kind: " + model_source.string());
                }
                bond_kinds.push_back(static_cast<hpcmd::core::BondKind>(encoded));
            }
            bond_group_ids = read_u32_vector(input, model_source);
            particle_residue_indices = read_u32_vector(input, model_source);
            particle_domain_ids = read_u32_vector(input, model_source);
            chain_labels = read_string_vector(input, model_source);
            chain_assembly_ids = read_size_vector(input, model_source);
            restraint_group_names = read_string_vector(input, model_source);
            structure_source_files = read_string_vector(input, model_source);
            structure_source_hashes = read_string_vector(input, model_source);
            read_pod(input, forcefield.ionic_strength_mM, model_source);
            read_pod(input, forcefield.electrostatic_temperature_K, model_source);
            read_pod(input, forcefield.relative_permittivity, model_source);
            read_pod(input, forcefield.solution_pH, model_source);
            forcefield.charge_termini = read_string(input, model_source);
        }
    }

    if (input.peek() != std::ifstream::traits_type::eof()) {
        throw std::runtime_error("PROMETHEUS model contains unexpected trailing bytes: " + model_source.string());
    }

    model.particles.resize(particle_count);
    model.initial_state.resize(particle_count);
    const auto metadata = normalize_metadata(model);
    const auto chain_counts = chain_counts_from_map(metadata.chain_species, metadata.species.size());
    for (std::size_t species_index = 0; species_index < metadata.species.size(); ++species_index) {
        if (metadata.species[species_index].name.empty()) {
            throw std::runtime_error("PROMETHEUS model species name must not be empty.");
        }
        (void)chain_counts[species_index];
    }
    for (const auto& bond : model.bonds) {
        if (bond.i >= particle_count || bond.j >= particle_count) {
            throw std::runtime_error("PROMETHEUS model bond index is outside the particle range.");
        }
    }

    model.species = metadata.species;
    model.chain_species = metadata.chain_species;
    populate_model_from_arrays(model, runtime, mass, sigma, hydropathy, charge, x, y, z);
    if (header.version >= 2U) {
        if (particle_type_id.size() != particle_count) {
            throw std::runtime_error("PROMETHEUS model type_id vector size does not match particle count.");
        }
        if (const std::string error = hpcmd::core::removed_hps_forcefield_error(
                forcefield, "PROMETHEUS model " + model_source.string());
            !error.empty()) {
            throw std::runtime_error(error);
        }
        model.forcefield = std::move(forcefield);
        model.particles.type_id = std::move(particle_type_id);
        model.residue_names = std::move(residue_names);
        model.bead_names = std::move(bead_names);
        model.angles = std::move(angles);
        model.dihedrals = std::move(dihedrals);
        model.bond_kinds = std::move(bond_kinds);
        model.bond_group_ids = std::move(bond_group_ids);
        model.particle_residue_indices = std::move(particle_residue_indices);
        model.particle_domain_ids = std::move(particle_domain_ids);
        model.chain_labels = std::move(chain_labels);
        model.chain_assembly_ids = std::move(chain_assembly_ids);
        model.restraint_group_names = std::move(restraint_group_names);
        model.structure_source_files = std::move(structure_source_files);
        model.structure_source_hashes = std::move(structure_source_hashes);
        (void)normalize_metadata(model);
    }
    return model;
}

void write_model_file(
    const std::filesystem::path& path,
    const Model& model) {
    const auto metadata = normalize_metadata(model);

    const auto parent = path.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent);
    }
    const auto temp_path = temp_output_path(path);
    std::ofstream output(temp_path, std::ios::binary | std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open PROMETHEUS model output: " + temp_path.string());
    }

    ModelFileHeader header{};
    std::memcpy(header.magic, kModelMagic, sizeof(kModelMagic));
    header.version = kModelVersion;
    header.endian_marker = kEndianMarker;
    header.particle_count = static_cast<std::uint64_t>(model.particle_count());
    header.chain_count = static_cast<std::uint64_t>(model.chain_count);
    header.species_count = static_cast<std::uint64_t>(metadata.species.size());
    header.bond_count = static_cast<std::uint64_t>(model.bonds.size());
    header.box_ax = model.box.a.x;
    header.box_ay = model.box.a.y;
    header.box_az = model.box.a.z;
    header.box_bx = model.box.b.x;
    header.box_by = model.box.b.y;
    header.box_bz = model.box.b.z;
    header.box_cx = model.box.c.x;
    header.box_cy = model.box.c.y;
    header.box_cz = model.box.c.z;
    write_pod(output, header);

    write_string(output, model.name);
    write_size_vector(output, model.chain_offsets);
    write_size_vector(output, metadata.chain_species);
    for (const auto& species : metadata.species) {
        write_string(output, species.name);
        write_string(output, species.sequence);
    }
    for (const auto& bond : model.bonds) {
        write_pod(output, static_cast<std::uint64_t>(bond.i));
        write_pod(output, static_cast<std::uint64_t>(bond.j));
        write_pod(output, bond.force_constant);
        write_pod(output, bond.equilibrium_distance);
    }
    write_double_array(output, model.particles.mass.data(), model.particle_count());
    write_double_array(output, model.particles.sigma.data(), model.particle_count());
    write_double_array(output, model.particles.hydropathy.data(), model.particle_count());
    write_double_array(output, model.particles.charge.data(), model.particle_count());
    write_double_array(output, model.initial_state.x.data(), model.particle_count());
    write_double_array(output, model.initial_state.y.data(), model.particle_count());
    write_double_array(output, model.initial_state.z.data(), model.particle_count());
    write_string(output, model.forcefield.id);
    write_string(output, model.forcefield.hash);
    write_string(output, model.forcefield.source_path);
    write_string(output, model.forcefield.mixing_rule);
    write_pod(output, model.forcefield.hps_epsilon_kjmol);
    write_pod(output, model.forcefield.debye_screening_length_nm);
    write_pod(output, model.forcefield.debye_electrostatic_coeff);
    write_pod(output, model.forcefield.electrostatic_scale);
    write_string(output, model.forcefield.model);
    write_string(output, model.forcefield.parameter_set);
    write_string(output, model.forcefield.representation);
    write_string(output, model.forcefield.residue_table_hash);
    write_string(output, model.forcefield.parameter_source);
    write_string(output, model.forcefield.charge_policy);
    write_pod(output, static_cast<std::uint32_t>(model.forcefield.has_elastic_network ? 1U : 0U));
    write_string(output, model.forcefield.parameter_source_file);
    write_string(output, model.forcefield.parameter_source_hash);
    write_string(output, model.forcefield.parameter_source_date);
    write_string_vector(output, model.forcefield.type_names);
    write_u32_vector(output, model.particles.type_id);
    write_string_vector(output, model.residue_names);
    write_string_vector(output, model.bead_names);

    write_pod(output, static_cast<std::uint64_t>(model.forcefield.nonbonded_terms.size()));
    for (const auto& term : model.forcefield.nonbonded_terms) {
        write_string(output, term.name);
        write_string(output, term.kind);
        write_string(output, term.mixing_rule);
        write_pod(output, term.cutoff_nm);
        write_pod(output, term.switch_distance_nm);
        write_pod(output, term.scale);
        write_pod(output, static_cast<std::uint32_t>(term.shifted ? 1U : 0U));
        write_pod(output, static_cast<std::uint32_t>(term.switched ? 1U : 0U));
    }

    write_pod(output, static_cast<std::uint64_t>(model.forcefield.pair_overrides.size()));
    for (const auto& override_pair : model.forcefield.pair_overrides) {
        write_pod(output, override_pair.type_i);
        write_pod(output, override_pair.type_j);
        write_string(output, override_pair.kind);
        write_pod(output, override_pair.sigma_nm);
        write_pod(output, override_pair.epsilon_kjmol);
        write_pod(output, override_pair.lambda);
        write_pod(output, override_pair.cutoff_nm);
        write_pod(output, static_cast<std::uint32_t>(override_pair.has_sigma ? 1U : 0U));
        write_pod(output, static_cast<std::uint32_t>(override_pair.has_epsilon ? 1U : 0U));
        write_pod(output, static_cast<std::uint32_t>(override_pair.has_lambda ? 1U : 0U));
        write_pod(output, static_cast<std::uint32_t>(override_pair.has_cutoff ? 1U : 0U));
    }
    write_string(output, model.forcefield.pair_table_hash);
    write_pod(
        output,
        static_cast<std::uint32_t>(model.forcefield.nonbonded_exclusion_policy));
    write_pod(output, model.forcefield.chain_bond_k_kjmol_nm2);
    write_pod(output, model.forcefield.chain_bond_r0_nm);
    write_pod(output, static_cast<std::uint64_t>(model.forcefield.pair_parameters.size()));
    for (const auto& pair : model.forcefield.pair_parameters) {
        write_pod(output, pair.type_i);
        write_pod(output, pair.type_j);
        write_string(output, pair.kind);
        write_pod(output, pair.sigma_nm);
        write_pod(output, pair.epsilon_kjmol);
        write_pod(output, pair.nu);
        write_pod(output, pair.mu);
        write_pod(output, pair.cutoff_nm);
    }
    write_pod(
        output,
        static_cast<std::uint32_t>(model.forcefield.alchemical_softcore.scheme));
    write_pod(output, model.forcefield.alchemical_softcore.alpha);
    write_pod(output, model.forcefield.alchemical_softcore.radial_power);
    write_pod(output, model.forcefield.alchemical_softcore.lambda_power);

    write_pod(output, static_cast<std::uint64_t>(model.angles.size()));
    for (const auto& angle : model.angles) {
        write_pod(output, static_cast<std::uint64_t>(angle.i));
        write_pod(output, static_cast<std::uint64_t>(angle.j));
        write_pod(output, static_cast<std::uint64_t>(angle.k));
        write_pod(output, angle.force_constant);
        write_pod(output, angle.equilibrium_angle_rad);
    }
    write_pod(output, static_cast<std::uint64_t>(model.dihedrals.size()));
    for (const auto& dihedral : model.dihedrals) {
        write_pod(output, static_cast<std::uint64_t>(dihedral.i));
        write_pod(output, static_cast<std::uint64_t>(dihedral.j));
        write_pod(output, static_cast<std::uint64_t>(dihedral.k));
        write_pod(output, static_cast<std::uint64_t>(dihedral.l));
        write_pod(output, dihedral.force_constant);
        write_pod(output, dihedral.periodicity);
        write_pod(output, dihedral.phase_rad);
    }
    std::vector<std::uint32_t> encoded_bond_kinds;
    encoded_bond_kinds.reserve(model.bond_kinds.size());
    for (const auto kind : model.bond_kinds) {
        encoded_bond_kinds.push_back(static_cast<std::uint32_t>(kind));
    }
    write_u32_vector(output, encoded_bond_kinds);
    write_u32_vector(output, model.bond_group_ids);
    write_u32_vector(output, model.particle_residue_indices);
    write_u32_vector(output, model.particle_domain_ids);
    write_string_vector(output, model.chain_labels);
    write_size_vector(output, model.chain_assembly_ids);
    write_string_vector(output, model.restraint_group_names);
    write_string_vector(output, model.structure_source_files);
    write_string_vector(output, model.structure_source_hashes);
    write_pod(output, model.forcefield.ionic_strength_mM);
    write_pod(output, model.forcefield.electrostatic_temperature_K);
    write_pod(output, model.forcefield.relative_permittivity);
    write_pod(output, model.forcefield.solution_pH);
    write_string(output, model.forcefield.charge_termini);
    output.flush();
    output.close();
    replace_file_atomically(temp_path, path);
}

void write_model_json(
    const std::filesystem::path& path,
    const Model& model,
    const ModelJsonOptions& options) {
    const auto metadata = normalize_metadata(model);
    const auto chain_counts = chain_counts_from_map(metadata.chain_species, metadata.species.size());

    const auto parent = path.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent);
    }
    const auto temp_path = temp_output_path(path);
    std::ofstream output(temp_path, std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open PROMETHEUS model JSON output: " + temp_path.string());
    }

    output << "{\n";
    output << "  \"format\": \"PROMETHEUS_MODEL_JSON\",\n";
    output << "  \"version\": " << kModelVersion << ",\n";
    if (!options.source_spec_path.empty()) {
        output << "  \"source_spec\": \"" << json_escape(options.source_spec_path) << "\",\n";
    }
    if (!options.source_spec_hash.empty()) {
        output << "  \"source_spec_hash\": \"" << json_escape(options.source_spec_hash) << "\",\n";
    }
    if (!options.source_export_path.empty()) {
        output << "  \"source_export\": \"" << json_escape(options.source_export_path) << "\",\n";
    }
    if (!options.source_forcefield_path.empty()) {
        output << "  \"source_forcefield\": \"" << json_escape(options.source_forcefield_path) << "\",\n";
    }
    output << "  \"model\": {\n";
    output << "    \"name\": \"" << json_escape(model.name) << "\",\n";
    output << "    \"particle_count\": " << model.particle_count() << ",\n";
    output << "    \"chain_count\": " << model.chain_count << ",\n";
    output << "    \"species_count\": " << metadata.species.size() << ",\n";
    output << "    \"bond_count\": " << model.bonds.size() << ",\n";
    output << "    \"angle_count\": " << model.angles.size() << ",\n";
    output << "    \"dihedral_count\": " << model.dihedrals.size() << ",\n";
    output << "    \"restraint_group_count\": " << model.restraint_group_names.size() << ",\n";
    output << "    \"forcefield\": {\n";
    output << "      \"id\": \"" << json_escape(model.forcefield.id) << "\",\n";
    output << "      \"hash\": \"" << json_escape(model.forcefield.hash) << "\",\n";
    output << "      \"source_path\": \"" << json_escape(model.forcefield.source_path) << "\",\n";
    output << "      \"model\": \"" << json_escape(model.forcefield.model) << "\",\n";
    output << "      \"parameter_set\": \"" << json_escape(model.forcefield.parameter_set) << "\",\n";
    output << "      \"representation\": \"" << json_escape(model.forcefield.representation) << "\",\n";
    output << "      \"residue_table_hash\": \"" << json_escape(model.forcefield.residue_table_hash) << "\",\n";
    output << "      \"parameter_source\": \"" << json_escape(model.forcefield.parameter_source) << "\",\n";
    output << "      \"parameter_source_file\": \"" << json_escape(model.forcefield.parameter_source_file) << "\",\n";
    output << "      \"parameter_source_hash\": \"" << json_escape(model.forcefield.parameter_source_hash) << "\",\n";
    output << "      \"parameter_source_date\": \"" << json_escape(model.forcefield.parameter_source_date) << "\",\n";
    output << "      \"charge_policy\": \"" << json_escape(model.forcefield.charge_policy) << "\",\n";
    output << "      \"has_elastic_network\": " << (model.forcefield.has_elastic_network ? "true" : "false") << ",\n";
    output << "      \"mixing_rule\": \"" << json_escape(model.forcefield.mixing_rule) << "\",\n";
    output << "      \"hps_epsilon_kjmol\": " << std::setprecision(17) << model.forcefield.hps_epsilon_kjmol << ",\n";
    output << "      \"debye_screening_length_nm\": " << std::setprecision(17) << model.forcefield.debye_screening_length_nm << ",\n";
    output << "      \"debye_electrostatic_coeff\": " << std::setprecision(17) << model.forcefield.debye_electrostatic_coeff << ",\n";
    output << "      \"electrostatic_scale\": " << std::setprecision(17) << model.forcefield.electrostatic_scale << ",\n";
    output << "      \"ionic_strength_mM\": " << std::setprecision(17)
           << model.forcefield.ionic_strength_mM << ",\n";
    output << "      \"electrostatic_temperature_K\": " << std::setprecision(17)
           << model.forcefield.electrostatic_temperature_K << ",\n";
    output << "      \"relative_permittivity\": " << std::setprecision(17)
           << model.forcefield.relative_permittivity << ",\n";
    output << "      \"solution_pH\": " << std::setprecision(17)
           << model.forcefield.solution_pH << ",\n";
    output << "      \"charge_termini\": \""
           << json_escape(model.forcefield.charge_termini) << "\",\n";
    output << "      \"pair_table_hash\": \"" << json_escape(model.forcefield.pair_table_hash) << "\",\n";
    output << "      \"exclusion_policy\": \""
           << (model.forcefield.nonbonded_exclusion_policy ==
                       hpcmd::core::NonbondedExclusionPolicy::kExclude12Only
                   ? "exclude_12_only"
                   : "exclude_12_13")
           << "\",\n";
    output << "      \"chain_bond_k_kjmol_nm2\": " << std::setprecision(17)
           << model.forcefield.chain_bond_k_kjmol_nm2 << ",\n";
    output << "      \"chain_bond_r0_nm\": " << std::setprecision(17)
           << model.forcefield.chain_bond_r0_nm << ",\n";
    output << "      \"alchemical_softcore_scheme\": \""
           << (model.forcefield.alchemical_softcore.scheme ==
                   hpcmd::core::AlchemicalSoftcoreScheme::kBeutlerR6
                   ? "beutler_r6"
                   : "legacy_r2")
           << "\",\n";
    output << "      \"alchemical_softcore_alpha\": " << std::setprecision(17)
           << model.forcefield.alchemical_softcore.alpha << ",\n";
    output << "      \"alchemical_softcore_radial_power\": "
           << model.forcefield.alchemical_softcore.radial_power << ",\n";
    output << "      \"alchemical_softcore_lambda_power\": "
           << model.forcefield.alchemical_softcore.lambda_power << ",\n";
    output << "      \"type_names\": [";
    for (std::size_t i = 0; i < model.forcefield.type_names.size(); ++i) {
        if (i != 0) {
            output << ", ";
        }
        output << '"' << json_escape(model.forcefield.type_names[i]) << '"';
    }
    output << "],\n";
    output << "      \"nonbonded_terms\": [\n";
    for (std::size_t i = 0; i < model.forcefield.nonbonded_terms.size(); ++i) {
        const auto& term = model.forcefield.nonbonded_terms[i];
        output << "        {\n";
        output << "          \"name\": \"" << json_escape(term.name) << "\",\n";
        output << "          \"kind\": \"" << json_escape(term.kind) << "\",\n";
        output << "          \"mixing_rule\": \"" << json_escape(term.mixing_rule) << "\",\n";
        output << "          \"cutoff_nm\": " << std::setprecision(17) << term.cutoff_nm << ",\n";
        output << "          \"switch_distance_nm\": " << std::setprecision(17) << term.switch_distance_nm << ",\n";
        output << "          \"scale\": " << std::setprecision(17) << term.scale << ",\n";
        output << "          \"shifted\": " << (term.shifted ? "true" : "false") << ",\n";
        output << "          \"switched\": " << (term.switched ? "true" : "false") << "\n";
        output << "        }" << (i + 1 == model.forcefield.nonbonded_terms.size() ? "\n" : ",\n");
    }
    output << "      ],\n";
    output << "      \"pair_parameters\": [\n";
    for (std::size_t i = 0; i < model.forcefield.pair_parameters.size(); ++i) {
        const auto& pair = model.forcefield.pair_parameters[i];
        output << "        {\n";
        output << "          \"type_i\": " << pair.type_i << ",\n";
        output << "          \"type_j\": " << pair.type_j << ",\n";
        output << "          \"kind\": \"" << json_escape(pair.kind) << "\",\n";
        output << "          \"sigma_nm\": " << std::setprecision(17) << pair.sigma_nm << ",\n";
        output << "          \"epsilon_kjmol\": " << std::setprecision(17) << pair.epsilon_kjmol << ",\n";
        output << "          \"nu\": " << std::setprecision(17) << pair.nu << ",\n";
        output << "          \"mu\": " << std::setprecision(17) << pair.mu << ",\n";
        output << "          \"cutoff_nm\": " << std::setprecision(17) << pair.cutoff_nm << "\n";
        output << "        }" << (i + 1 == model.forcefield.pair_parameters.size() ? "\n" : ",\n");
    }
    output << "      ],\n";
    output << "      \"pair_overrides\": [\n";
    for (std::size_t i = 0; i < model.forcefield.pair_overrides.size(); ++i) {
        const auto& override_pair = model.forcefield.pair_overrides[i];
        output << "        {\n";
        output << "          \"type_i\": " << override_pair.type_i << ",\n";
        output << "          \"type_j\": " << override_pair.type_j << ",\n";
        output << "          \"kind\": \"" << json_escape(override_pair.kind) << "\",\n";
        output << "          \"sigma_nm\": " << std::setprecision(17) << override_pair.sigma_nm << ",\n";
        output << "          \"epsilon_kjmol\": " << std::setprecision(17) << override_pair.epsilon_kjmol << ",\n";
        output << "          \"lambda\": " << std::setprecision(17) << override_pair.lambda << ",\n";
        output << "          \"cutoff_nm\": " << std::setprecision(17) << override_pair.cutoff_nm << ",\n";
        output << "          \"has_sigma\": " << (override_pair.has_sigma ? "true" : "false") << ",\n";
        output << "          \"has_epsilon\": " << (override_pair.has_epsilon ? "true" : "false") << ",\n";
        output << "          \"has_lambda\": " << (override_pair.has_lambda ? "true" : "false") << ",\n";
        output << "          \"has_cutoff\": " << (override_pair.has_cutoff ? "true" : "false") << "\n";
        output << "        }" << (i + 1 == model.forcefield.pair_overrides.size() ? "\n" : ",\n");
    }
    output << "      ]\n";
    output << "    },\n";
    output << "    \"box\": {\n";
    output << "      \"a\": " << json_vec3(model.box.a) << ",\n";
    output << "      \"b\": " << json_vec3(model.box.b) << ",\n";
    output << "      \"c\": " << json_vec3(model.box.c) << "\n";
    output << "    },\n";
    output << "    \"species\": [\n";
    for (std::size_t i = 0; i < metadata.species.size(); ++i) {
        const auto& species = metadata.species[i];
        output << "      {\n";
        output << "        \"index\": " << i << ",\n";
        output << "        \"name\": \"" << json_escape(species.name) << "\",\n";
        output << "        \"sequence\": \"" << json_escape(species.sequence) << "\",\n";
        output << "        \"chain_count\": " << chain_counts[i] << "\n";
        output << "      }" << (i + 1 == metadata.species.size() ? "\n" : ",\n");
    }
    output << "    ],\n";
    output << "    \"chain_offsets\": [";
    for (std::size_t i = 0; i < model.chain_offsets.size(); ++i) {
        if (i != 0) {
            output << ", ";
        }
        output << model.chain_offsets[i];
    }
    output << "],\n";
    output << "    \"chain_species\": [";
    for (std::size_t i = 0; i < metadata.chain_species.size(); ++i) {
        if (i != 0) {
            output << ", ";
        }
        output << metadata.chain_species[i];
    }
    output << "],\n";
    output << "    \"chain_labels\": [";
    for (std::size_t i = 0; i < model.chain_labels.size(); ++i) {
        if (i != 0) {
            output << ", ";
        }
        output << '"' << json_escape(model.chain_labels[i]) << '"';
    }
    output << "],\n";
    output << "    \"chain_assembly_ids\": [";
    for (std::size_t i = 0; i < model.chain_assembly_ids.size(); ++i) {
        if (i != 0) {
            output << ", ";
        }
        output << model.chain_assembly_ids[i];
    }
    output << "],\n";
    output << "    \"restraint_groups\": [";
    for (std::size_t i = 0; i < model.restraint_group_names.size(); ++i) {
        if (i != 0) {
            output << ", ";
        }
        output << '"' << json_escape(model.restraint_group_names[i]) << '"';
    }
    output << "],\n";
    output << "    \"structure_sources\": [\n";
    for (std::size_t i = 0; i < model.structure_source_files.size(); ++i) {
        output << "      {\"path\": \"" << json_escape(model.structure_source_files[i])
               << "\", \"hash\": \"" << json_escape(model.structure_source_hashes[i]) << "\"}"
               << (i + 1U == model.structure_source_files.size() ? "\n" : ",\n");
    }
    output << "    ],\n";
    output << "    \"particles\": [\n";
    for (std::size_t i = 0; i < model.particle_count(); ++i) {
        output << "      {\n";
        output << "        \"index\": " << i << ",\n";
        output << "        \"mass\": " << std::setprecision(17) << model.particles.mass[i] << ",\n";
        output << "        \"sigma\": " << std::setprecision(17) << model.particles.sigma[i] << ",\n";
        output << "        \"hydropathy\": " << std::setprecision(17) << model.particles.hydropathy[i] << ",\n";
        output << "        \"charge\": " << std::setprecision(17) << model.particles.charge[i] << ",\n";
        output << "        \"type_id\": "
               << (i < model.particles.type_id.size() ? model.particles.type_id[i] : 0U) << ",\n";
        output << "        \"residue\": \""
               << json_escape(i < model.residue_names.size() ? model.residue_names[i] : std::string{}) << "\",\n";
        output << "        \"bead\": \""
               << json_escape(i < model.bead_names.size() ? model.bead_names[i] : std::string{}) << "\",\n";
        output << "        \"position\": " << json_vec3(Vec3d{
            model.initial_state.x[i],
            model.initial_state.y[i],
            model.initial_state.z[i]}) << ",\n";
        output << "        \"residue_index\": "
               << (i < model.particle_residue_indices.size()
                       ? model.particle_residue_indices[i]
                       : 0U)
               << ",\n";
        output << "        \"domain_id\": ";
        if (i < model.particle_domain_ids.size() &&
            model.particle_domain_ids[i] != hpcmd::core::kNoRestraintGroup) {
            output << model.particle_domain_ids[i] << "\n";
        } else {
            output << "null\n";
        }
        output << "      }" << (i + 1 == model.particle_count() ? "\n" : ",\n");
    }
    output << "    ],\n";
    output << "    \"bonds\": [\n";
    for (std::size_t i = 0; i < model.bonds.size(); ++i) {
        const auto& bond = model.bonds[i];
        output << "      {\n";
        output << "        \"i\": " << bond.i << ",\n";
        output << "        \"j\": " << bond.j << ",\n";
        output << "        \"force_constant\": " << std::setprecision(17) << bond.force_constant << ",\n";
        output << "        \"equilibrium_distance\": " << std::setprecision(17) << bond.equilibrium_distance << ",\n";
        const auto kind = i < model.bond_kinds.size()
            ? model.bond_kinds[i]
            : hpcmd::core::BondKind::kOther;
        output << "        \"kind\": \"" << bond_kind_name(kind) << "\",\n";
        output << "        \"group_id\": ";
        if (i < model.bond_group_ids.size() &&
            model.bond_group_ids[i] != hpcmd::core::kNoRestraintGroup) {
            output << model.bond_group_ids[i] << "\n";
        } else {
            output << "null\n";
        }
        output << "      }" << (i + 1 == model.bonds.size() ? "\n" : ",\n");
    }
    output << "    ],\n";
    output << "    \"angles\": [\n";
    for (std::size_t i = 0; i < model.angles.size(); ++i) {
        const auto& angle = model.angles[i];
        output << "      {\n";
        output << "        \"i\": " << angle.i << ",\n";
        output << "        \"j\": " << angle.j << ",\n";
        output << "        \"k\": " << angle.k << ",\n";
        output << "        \"force_constant\": " << std::setprecision(17) << angle.force_constant << ",\n";
        output << "        \"equilibrium_angle_rad\": " << std::setprecision(17) << angle.equilibrium_angle_rad << "\n";
        output << "      }" << (i + 1 == model.angles.size() ? "\n" : ",\n");
    }
    output << "    ],\n";
    output << "    \"dihedrals\": [\n";
    for (std::size_t i = 0; i < model.dihedrals.size(); ++i) {
        const auto& dihedral = model.dihedrals[i];
        output << "      {\n";
        output << "        \"i\": " << dihedral.i << ",\n";
        output << "        \"j\": " << dihedral.j << ",\n";
        output << "        \"k\": " << dihedral.k << ",\n";
        output << "        \"l\": " << dihedral.l << ",\n";
        output << "        \"force_constant\": " << std::setprecision(17) << dihedral.force_constant << ",\n";
        output << "        \"periodicity\": " << std::setprecision(17) << dihedral.periodicity << ",\n";
        output << "        \"phase_rad\": " << std::setprecision(17) << dihedral.phase_rad << "\n";
        output << "      }" << (i + 1 == model.dihedrals.size() ? "\n" : ",\n");
    }
    output << "    ]\n";
    output << "  }";
    if (!options.init_report_json.empty()) {
        output << ",\n  \"init_report\": " << options.init_report_json << '\n';
    } else {
        output << '\n';
    }
    output << "}\n";

    if (!output) {
        throw std::runtime_error("Failed while writing PROMETHEUS model JSON: " + path.string());
    }
    output.flush();
    output.close();
    replace_file_atomically(temp_path, path);
}

void write_model_bundle(
    const std::filesystem::path& model_path,
    const Model& model,
    const ModelJsonOptions& options) {
    write_model_file(model_path, model);
    write_model_json(default_model_json_path(model_path), model, options);
}

}  // namespace hpcmd::io
