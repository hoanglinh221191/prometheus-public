#include "hpcmd/interop/openmm_bridge.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "hpcmd/init/forcefield_params.hpp"
#include "hpcmd/io/model_io.hpp"
#include "hpcmd/md/langevin_integrator.hpp"
#include "hpcmd/md/force_registry.hpp"
#include "hpcmd/md/pair_enumerator.hpp"
#include "hpcmd/md/scaffold_forces.hpp"

namespace hpcmd::interop {
namespace {

using hpcmd::core::Bond;
using hpcmd::core::Box;
using hpcmd::core::Vec3d;

struct OpenMmParticleRecord {
    std::size_t index = 0;
    std::size_t chain = 0;
    double mass = 0.0;
    double sigma = 0.0;
    double hydropathy = 0.0;
    double charge = 0.0;
    Vec3d position{};
    std::uint32_t type_id = 0U;
    std::string type_name{};
    bool has_type_id = false;
};

struct OpenMmRawModel {
    std::string name{"openmm_export"};
    Box box{};
    std::size_t chain_count = 0;
    std::size_t particle_count = 0;
    std::size_t bond_count = 0;
    std::vector<OpenMmParticleRecord> particles{};
    std::vector<Bond> bonds{};
    OpenMmReferenceEnergy reference{};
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

[[nodiscard]] std::vector<std::string> split_csv(const std::string& text) {
    std::vector<std::string> fields;
    std::stringstream stream(text);
    std::string field;
    while (std::getline(stream, field, ',')) {
        fields.push_back(trim(field));
    }
    return fields;
}

[[nodiscard]] bool looks_like_header(const std::vector<std::string>& fields) {
    if (fields.empty()) {
        return false;
    }
    return std::any_of(fields.front().begin(), fields.front().end(), [](unsigned char c) {
        return std::isalpha(c) != 0;
    });
}

[[nodiscard]] Vec3d parse_vec3_csv(const std::string& text, const char* field_name) {
    const auto parts = split_csv(text);
    if (parts.size() != 3) {
        throw std::runtime_error(std::string("Expected 3 comma-separated values for ") + field_name);
    }
    return Vec3d{std::stod(parts[0]), std::stod(parts[1]), std::stod(parts[2])};
}

[[nodiscard]] std::string json_key(const std::string& key) {
    return "\"" + key + "\"";
}

[[nodiscard]] bool has_json_key(const std::string& text, const std::string& key) {
    return text.find(json_key(key)) != std::string::npos;
}

[[nodiscard]] std::size_t skip_ws(const std::string& text, std::size_t pos) {
    while (pos < text.size() &&
           std::isspace(static_cast<unsigned char>(text[pos])) != 0) {
        ++pos;
    }
    return pos;
}

[[nodiscard]] std::size_t find_colon_after_key(
    const std::string& text,
    const std::string& key,
    std::size_t start_pos = 0) {
    const std::size_t key_pos = text.find(json_key(key), start_pos);
    if (key_pos == std::string::npos) {
        throw std::runtime_error("OpenMM export JSON is missing key: " + key);
    }
    const std::size_t colon = text.find(':', key_pos + key.size() + 2);
    if (colon == std::string::npos) {
        throw std::runtime_error("OpenMM export JSON key has no value: " + key);
    }
    return colon;
}

[[nodiscard]] std::string extract_balanced(
    const std::string& text,
    std::size_t open_pos,
    char open_char,
    char close_char) {
    if (open_pos >= text.size() || text[open_pos] != open_char) {
        throw std::runtime_error("OpenMM export JSON has malformed structure.");
    }

    std::size_t depth = 0;
    bool in_string = false;
    bool escaped = false;
    for (std::size_t pos = open_pos; pos < text.size(); ++pos) {
        const char ch = text[pos];
        if (in_string) {
            if (escaped) {
                escaped = false;
            } else if (ch == '\\') {
                escaped = true;
            } else if (ch == '"') {
                in_string = false;
            }
            continue;
        }
        if (ch == '"') {
            in_string = true;
            continue;
        }
        if (ch == open_char) {
            ++depth;
            continue;
        }
        if (ch == close_char) {
            --depth;
            if (depth == 0) {
                return text.substr(open_pos, pos - open_pos + 1);
            }
        }
    }

    throw std::runtime_error("OpenMM export JSON has an unterminated structure.");
}

[[nodiscard]] std::string extract_array_for_key(
    const std::string& text,
    const std::string& key) {
    const std::size_t colon = find_colon_after_key(text, key);
    const std::size_t value_pos = skip_ws(text, colon + 1);
    return extract_balanced(text, value_pos, '[', ']');
}

[[nodiscard]] std::string extract_object_for_key(
    const std::string& text,
    const std::string& key) {
    const std::size_t colon = find_colon_after_key(text, key);
    const std::size_t value_pos = skip_ws(text, colon + 1);
    return extract_balanced(text, value_pos, '{', '}');
}

[[nodiscard]] std::string parse_string_for_key(
    const std::string& text,
    const std::string& key) {
    const std::size_t colon = find_colon_after_key(text, key);
    std::size_t pos = skip_ws(text, colon + 1);
    if (pos >= text.size() || text[pos] != '"') {
        throw std::runtime_error("OpenMM export JSON key is not a string: " + key);
    }
    ++pos;

    std::string value;
    bool escaped = false;
    for (; pos < text.size(); ++pos) {
        const char ch = text[pos];
        if (escaped) {
            switch (ch) {
                case 'n':
                    value += '\n';
                    break;
                case 'r':
                    value += '\r';
                    break;
                case 't':
                    value += '\t';
                    break;
                default:
                    value += ch;
                    break;
            }
            escaped = false;
            continue;
        }
        if (ch == '\\') {
            escaped = true;
            continue;
        }
        if (ch == '"') {
            return value;
        }
        value += ch;
    }
    throw std::runtime_error("OpenMM export JSON has an unterminated string: " + key);
}

[[nodiscard]] std::string parse_number_token_for_key(
    const std::string& text,
    const std::string& key) {
    const std::size_t colon = find_colon_after_key(text, key);
    std::size_t begin = skip_ws(text, colon + 1);
    std::size_t end = begin;
    while (end < text.size()) {
        const char ch = text[end];
        if ((ch >= '0' && ch <= '9') || ch == '-' || ch == '+' ||
            ch == '.' || ch == 'e' || ch == 'E') {
            ++end;
            continue;
        }
        break;
    }
    if (begin == end) {
        throw std::runtime_error("OpenMM export JSON key is not numeric: " + key);
    }
    return text.substr(begin, end - begin);
}

[[nodiscard]] double parse_double_for_key(
    const std::string& text,
    const std::string& key) {
    return std::stod(parse_number_token_for_key(text, key));
}

[[nodiscard]] std::size_t parse_size_for_key(
    const std::string& text,
    const std::string& key) {
    const auto value = static_cast<std::uint64_t>(std::stoull(parse_number_token_for_key(text, key)));
    if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::runtime_error("OpenMM export JSON integer is too large: " + key);
    }
    return static_cast<std::size_t>(value);
}

[[nodiscard]] double parse_double_any(
    const std::string& text,
    const std::vector<std::string>& keys) {
    for (const std::string& key : keys) {
        if (has_json_key(text, key)) {
            return parse_double_for_key(text, key);
        }
    }
    throw std::runtime_error("OpenMM export JSON is missing a numeric alias.");
}

[[nodiscard]] std::size_t parse_size_any(
    const std::string& text,
    const std::vector<std::string>& keys) {
    for (const std::string& key : keys) {
        if (has_json_key(text, key)) {
            return parse_size_for_key(text, key);
        }
    }
    throw std::runtime_error("OpenMM export JSON is missing an integer alias.");
}

[[nodiscard]] std::vector<double> parse_number_array(const std::string& array_text) {
    std::vector<double> values;
    std::size_t pos = 1;
    while (pos + 1 < array_text.size()) {
        pos = skip_ws(array_text, pos);
        if (pos >= array_text.size() || array_text[pos] == ']') {
            break;
        }
        if (array_text[pos] == '[') {
            const std::string nested = extract_balanced(array_text, pos, '[', ']');
            const auto nested_values = parse_number_array(nested);
            values.insert(values.end(), nested_values.begin(), nested_values.end());
            pos += nested.size();
        } else {
            const std::size_t begin = pos;
            while (pos < array_text.size()) {
                const char ch = array_text[pos];
                if ((ch >= '0' && ch <= '9') || ch == '-' || ch == '+' ||
                    ch == '.' || ch == 'e' || ch == 'E') {
                    ++pos;
                    continue;
                }
                break;
            }
            if (begin == pos) {
                throw std::runtime_error("OpenMM export JSON array contains a non-numeric value.");
            }
            values.push_back(std::stod(array_text.substr(begin, pos - begin)));
        }
        pos = skip_ws(array_text, pos);
        if (pos < array_text.size() && array_text[pos] == ',') {
            ++pos;
        }
    }
    return values;
}

[[nodiscard]] Vec3d parse_vec3_array_for_key(
    const std::string& text,
    const std::string& key) {
    const auto values = parse_number_array(extract_array_for_key(text, key));
    if (values.size() != 3) {
        throw std::runtime_error("OpenMM export JSON vector must contain exactly 3 numbers: " + key);
    }
    return Vec3d{values[0], values[1], values[2]};
}

[[nodiscard]] std::vector<std::string> extract_objects_from_array(const std::string& array_text) {
    std::vector<std::string> objects;
    std::size_t pos = 1;
    while (pos + 1 < array_text.size()) {
        pos = skip_ws(array_text, pos);
        if (pos >= array_text.size() || array_text[pos] == ']') {
            break;
        }
        if (array_text[pos] != '{') {
            throw std::runtime_error("OpenMM export JSON array contains a non-object value.");
        }
        const std::string object = extract_balanced(array_text, pos, '{', '}');
        objects.push_back(object);
        pos += object.size();
        pos = skip_ws(array_text, pos);
        if (pos < array_text.size() && array_text[pos] == ',') {
            ++pos;
        }
    }
    return objects;
}

[[nodiscard]] std::string read_text_file(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input.is_open()) {
        throw std::runtime_error("Unable to open OpenMM bridge file: " + path.string());
    }
    return std::string(
        std::istreambuf_iterator<char>(input),
        std::istreambuf_iterator<char>());
}

void assign_reference_value(
    OpenMmReferenceEnergy& reference,
    std::string key,
    double value) {
    key = lowercase(trim(std::move(key)));
    if (key == "bond" || key == "bond_kjmol" || key == "bond_potential_kjmol") {
        reference.bond_kjmol = value;
        reference.has_bond = true;
    } else if (key == "hps" || key == "hps_kjmol" || key == "hps_potential_kjmol" ||
               key == "wang_frenkel" || key == "mpipi_wf") {
        reference.hps_kjmol = value;
        reference.has_hps = true;
    } else if (key == "debye" || key == "debye_kjmol" || key == "debye_potential_kjmol") {
        reference.debye_kjmol = value;
        reference.has_debye = true;
    } else if (key == "potential" || key == "potential_kjmol" ||
               key == "total" || key == "total_potential_kjmol") {
        reference.potential_kjmol = value;
        reference.has_potential = true;
    }
}

[[nodiscard]] OpenMmReferenceEnergy parse_reference_json(const std::string& text) {
    const std::string object =
        has_json_key(text, "reference_energy_kjmol")
            ? extract_object_for_key(text, "reference_energy_kjmol")
            : text;

    OpenMmReferenceEnergy reference;
    if (has_json_key(object, "bond")) {
        assign_reference_value(reference, "bond", parse_double_for_key(object, "bond"));
    }
    if (has_json_key(object, "hps")) {
        assign_reference_value(reference, "hps", parse_double_for_key(object, "hps"));
    }
    if (has_json_key(object, "debye")) {
        assign_reference_value(reference, "debye", parse_double_for_key(object, "debye"));
    }
    if (has_json_key(object, "potential")) {
        assign_reference_value(reference, "potential", parse_double_for_key(object, "potential"));
    }
    return reference;
}

void parse_reference_csv_line(
    OpenMmReferenceEnergy& reference,
    const std::string& line) {
    if (line.find('=') != std::string::npos) {
        const auto equal_pos = line.find('=');
        assign_reference_value(
            reference,
            line.substr(0, equal_pos),
            std::stod(trim(line.substr(equal_pos + 1))));
        return;
    }

    const auto fields = split_csv(line);
    if (fields.size() < 2) {
        return;
    }
    const std::string first = lowercase(fields[0]);
    const std::string second = lowercase(fields[1]);
    if (first == "term" || second == "value" || second == "value_kjmol") {
        return;
    }
    assign_reference_value(reference, fields[0], std::stod(fields[1]));
}

[[nodiscard]] OpenMmReferenceEnergy parse_reference_text(const std::string& text) {
    const std::string trimmed = trim(text);
    if (!trimmed.empty() && trimmed.front() == '{') {
        return parse_reference_json(trimmed);
    }

    OpenMmReferenceEnergy reference;
    std::stringstream stream(text);
    std::string line;
    while (std::getline(stream, line)) {
        const auto comment_pos = line.find('#');
        if (comment_pos != std::string::npos) {
            line.resize(comment_pos);
        }
        line = trim(std::move(line));
        if (!line.empty()) {
            parse_reference_csv_line(reference, line);
        }
    }
    return reference;
}

void parse_export_meta_file(const std::filesystem::path& path, OpenMmRawModel& raw) {
    std::ifstream input(path);
    if (!input.is_open()) {
        throw std::runtime_error("Missing OpenMM export meta file: " + path.string());
    }

    std::string line;
    while (std::getline(input, line)) {
        const auto comment_pos = line.find('#');
        if (comment_pos != std::string::npos) {
            line.resize(comment_pos);
        }
        line = trim(std::move(line));
        if (line.empty()) {
            continue;
        }

        const auto equal_pos = line.find('=');
        if (equal_pos == std::string::npos) {
            throw std::runtime_error("Invalid OpenMM export meta line: " + line);
        }
        const std::string key = lowercase(trim(line.substr(0, equal_pos)));
        const std::string value = trim(line.substr(equal_pos + 1));
        if (key == "format") {
            continue;
        }
        if (key == "name") {
            raw.name = value;
        } else if (key == "chain_count" || key == "chains") {
            raw.chain_count = static_cast<std::size_t>(std::stoull(value));
        } else if (key == "particle_count" || key == "particles") {
            raw.particle_count = static_cast<std::size_t>(std::stoull(value));
        } else if (key == "bond_count" || key == "bonds") {
            raw.bond_count = static_cast<std::size_t>(std::stoull(value));
        } else if (key == "box_a" || key == "box_a_nm") {
            raw.box.a = parse_vec3_csv(value, "box_a");
        } else if (key == "box_b" || key == "box_b_nm") {
            raw.box.b = parse_vec3_csv(value, "box_b");
        } else if (key == "box_c" || key == "box_c_nm") {
            raw.box.c = parse_vec3_csv(value, "box_c");
        } else {
            throw std::runtime_error("Unknown OpenMM export meta key: " + key);
        }
    }
}

void parse_particles_csv_file(const std::filesystem::path& path, OpenMmRawModel& raw) {
    std::ifstream input(path);
    if (!input.is_open()) {
        throw std::runtime_error("Missing OpenMM particle table: " + path.string());
    }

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

        const auto fields = split_csv(line);
        if (looks_like_header(fields)) {
            continue;
        }
        if (fields.size() < 9 || fields.size() > 11) {
            throw std::runtime_error(
                "OpenMM particles.csv line " + std::to_string(line_number) +
                " must contain 9-11 fields: index,chain,mass,sigma,hydropathy,charge,x,y,z[,type_id[,type_name]]");
        }

        OpenMmParticleRecord record;
        record.index = static_cast<std::size_t>(std::stoull(fields[0]));
        record.chain = static_cast<std::size_t>(std::stoull(fields[1]));
        record.mass = std::stod(fields[2]);
        record.sigma = std::stod(fields[3]);
        record.hydropathy = std::stod(fields[4]);
        record.charge = std::stod(fields[5]);
        record.position.x = std::stod(fields[6]);
        record.position.y = std::stod(fields[7]);
        record.position.z = std::stod(fields[8]);
        if (fields.size() >= 10 && !fields[9].empty()) {
            record.type_id = static_cast<std::uint32_t>(std::stoul(fields[9]));
            record.has_type_id = true;
        }
        if (fields.size() >= 11) {
            record.type_name = fields[10];
        }
        raw.particles.push_back(record);
    }
    raw.particle_count = raw.particles.size();
}

void parse_bonds_csv_file(const std::filesystem::path& path, OpenMmRawModel& raw) {
    std::ifstream input(path);
    if (!input.is_open()) {
        throw std::runtime_error("Missing OpenMM bond table: " + path.string());
    }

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

        const auto fields = split_csv(line);
        if (looks_like_header(fields)) {
            continue;
        }
        if (fields.size() != 4) {
            throw std::runtime_error(
                "OpenMM bonds.csv line " + std::to_string(line_number) +
                " must contain 4 fields: i,j,k,r0");
        }

        Bond bond;
        bond.i = static_cast<std::size_t>(std::stoull(fields[0]));
        bond.j = static_cast<std::size_t>(std::stoull(fields[1]));
        bond.force_constant = std::stod(fields[2]);
        bond.equilibrium_distance = std::stod(fields[3]);
        raw.bonds.push_back(bond);
    }
    raw.bond_count = raw.bonds.size();
}

void parse_json_particles(const std::string& text, OpenMmRawModel& raw) {
    const auto objects = extract_objects_from_array(extract_array_for_key(text, "particles"));
    raw.particles.reserve(objects.size());
    for (const std::string& object : objects) {
        OpenMmParticleRecord record;
        record.index = parse_size_for_key(object, "index");
        record.chain = parse_size_any(object, {"chain", "chain_index"});
        record.mass = parse_double_any(object, {"mass", "mass_da"});
        record.sigma = parse_double_any(object, {"sigma", "sigma_nm"});
        record.hydropathy = parse_double_for_key(object, "hydropathy");
        record.charge = parse_double_any(object, {"charge", "charge_e"});
        record.position = parse_vec3_array_for_key(object, "position_nm");
        if (has_json_key(object, "type_id")) {
            record.type_id = static_cast<std::uint32_t>(parse_size_for_key(object, "type_id"));
            record.has_type_id = true;
        }
        if (has_json_key(object, "type_name")) {
            record.type_name = parse_string_for_key(object, "type_name");
        }
        raw.particles.push_back(record);
    }
    raw.particle_count = raw.particles.size();
}

void parse_json_bonds(const std::string& text, OpenMmRawModel& raw) {
    if (!has_json_key(text, "bonds")) {
        raw.bond_count = 0;
        return;
    }
    const auto objects = extract_objects_from_array(extract_array_for_key(text, "bonds"));
    raw.bonds.reserve(objects.size());
    for (const std::string& object : objects) {
        Bond bond;
        bond.i = parse_size_for_key(object, "i");
        bond.j = parse_size_for_key(object, "j");
        bond.force_constant = parse_double_any(object, {"k", "k_kj_mol_nm2", "force_constant"});
        bond.equilibrium_distance = parse_double_any(object, {"r0", "r0_nm", "equilibrium_distance"});
        raw.bonds.push_back(bond);
    }
    raw.bond_count = raw.bonds.size();
}

[[nodiscard]] OpenMmRawModel parse_json_export(const std::filesystem::path& path) {
    const std::string text = read_text_file(path);
    OpenMmRawModel raw;
    if (has_json_key(text, "name")) {
        raw.name = parse_string_for_key(text, "name");
    }
    if (has_json_key(text, "box_nm")) {
        const auto values = parse_number_array(extract_array_for_key(text, "box_nm"));
        if (values.size() != 9) {
            throw std::runtime_error("OpenMM export JSON box_nm must contain 9 numbers.");
        }
        raw.box.a = Vec3d{values[0], values[1], values[2]};
        raw.box.b = Vec3d{values[3], values[4], values[5]};
        raw.box.c = Vec3d{values[6], values[7], values[8]};
    } else if (has_json_key(text, "box")) {
        const std::string box = extract_object_for_key(text, "box");
        raw.box.a = parse_vec3_array_for_key(box, "a");
        raw.box.b = parse_vec3_array_for_key(box, "b");
        raw.box.c = parse_vec3_array_for_key(box, "c");
    } else {
        throw std::runtime_error("OpenMM export JSON requires box_nm or box.");
    }

    parse_json_particles(text, raw);
    parse_json_bonds(text, raw);
    if (has_json_key(text, "reference_energy_kjmol")) {
        raw.reference = parse_reference_json(text);
    }
    return raw;
}

void validate_raw_model(OpenMmRawModel& raw) {
    if (raw.name.empty()) {
        raw.name = "openmm_export";
    }
    if (raw.particles.empty()) {
        throw std::runtime_error("OpenMM export contains zero particles.");
    }

    std::sort(raw.particles.begin(), raw.particles.end(), [](const auto& lhs, const auto& rhs) {
        return lhs.index < rhs.index;
    });

    std::size_t observed_chain_count = 0;
    std::size_t previous_chain = 0;
    for (std::size_t i = 0; i < raw.particles.size(); ++i) {
        const auto& particle = raw.particles[i];
        if (particle.index != i) {
            throw std::runtime_error("OpenMM export particle indices must be contiguous and start at 0.");
        }
        if (i == 0) {
            if (particle.chain != 0) {
                throw std::runtime_error("OpenMM export chain ids must start at 0.");
            }
            previous_chain = particle.chain;
            observed_chain_count = 1;
        } else if (particle.chain != previous_chain) {
            if (particle.chain != previous_chain + 1) {
                throw std::runtime_error("OpenMM export chain ids must advance contiguously.");
            }
            previous_chain = particle.chain;
            ++observed_chain_count;
        }
    }

    raw.particle_count = raw.particles.size();
    raw.bond_count = raw.bonds.size();
    if (raw.chain_count == 0) {
        raw.chain_count = observed_chain_count;
    }
    if (raw.chain_count != observed_chain_count) {
        throw std::runtime_error("OpenMM export chain count does not match particle table.");
    }

    for (const Bond& bond : raw.bonds) {
        if (bond.i >= raw.particle_count || bond.j >= raw.particle_count) {
            throw std::runtime_error("OpenMM export bond index is outside particle range.");
        }
    }
}

[[nodiscard]] OpenMmRawModel read_directory_export(const std::filesystem::path& input) {
    OpenMmRawModel raw;
    const std::filesystem::path openmm_meta = input / "openmm_export.meta";
    const std::filesystem::path model_meta = input / "model.meta";
    if (std::filesystem::exists(openmm_meta)) {
        parse_export_meta_file(openmm_meta, raw);
    } else if (std::filesystem::exists(model_meta)) {
        parse_export_meta_file(model_meta, raw);
    } else {
        throw std::runtime_error(
            "OpenMM export directory requires openmm_export.meta or model.meta: " +
            input.string());
    }

    parse_particles_csv_file(input / "particles.csv", raw);
    parse_bonds_csv_file(input / "bonds.csv", raw);

    const std::filesystem::path reference_path = input / kOpenMmReferenceFileName;
    if (std::filesystem::exists(reference_path)) {
        raw.reference = read_openmm_reference(reference_path);
    }
    return raw;
}

[[nodiscard]] OpenMmRawModel read_openmm_export(const std::filesystem::path& input) {
    OpenMmRawModel raw =
        std::filesystem::is_directory(input) ? read_directory_export(input) : parse_json_export(input);
    validate_raw_model(raw);
    return raw;
}

[[nodiscard]] bool has_reference_terms(const OpenMmReferenceEnergy& reference) {
    return reference.has_bond || reference.has_hps ||
           reference.has_debye || reference.has_potential;
}

[[nodiscard]] std::filesystem::path make_reference_output_path(
    const std::filesystem::path& model_path) {
    std::filesystem::path reference_path = model_path;
    reference_path.replace_extension();
    reference_path += ".openmm_reference.csv";
    return reference_path;
}

void write_reference_csv(
    const std::filesystem::path& path,
    const OpenMmReferenceEnergy& reference) {
    std::ofstream output(path, std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to write OpenMM reference file: " + path.string());
    }
    output << "term,value_kjmol\n";
    if (reference.has_bond) {
        output << "bond," << std::setprecision(17) << reference.bond_kjmol << '\n';
    }
    if (reference.has_hps) {
        output << "hps," << std::setprecision(17) << reference.hps_kjmol << '\n';
    }
    if (reference.has_debye) {
        output << "debye," << std::setprecision(17) << reference.debye_kjmol << '\n';
    }
    if (reference.has_potential) {
        output << "potential," << std::setprecision(17) << reference.potential_kjmol << '\n';
    }
}

[[nodiscard]] hpcmd::core::Model build_model_from_raw(const OpenMmRawModel& raw) {
    hpcmd::core::Model model;
    model.name = raw.name;
    model.box = raw.box;
    model.chain_count = raw.chain_count;
    model.bonds = raw.bonds;
    model.species.push_back(hpcmd::core::ModelSpecies{"openmm_import", {}});
    model.chain_species.assign(model.chain_count, 0);

    model.particles.resize(raw.particle_count);
    model.initial_state.resize(raw.particle_count);
    model.chain_offsets.reserve(model.chain_count + 1);
    model.chain_offsets.push_back(0);

    std::size_t previous_chain = 0;
    for (std::size_t i = 0; i < raw.particles.size(); ++i) {
        const auto& particle = raw.particles[i];
        model.particles.mass[i] = particle.mass;
        model.particles.sigma[i] = particle.sigma;
        model.particles.hydropathy[i] = particle.hydropathy;
        model.particles.charge[i] = particle.charge;
        model.particles.type_id[i] = particle.type_id;
        model.initial_state.x[i] = particle.position.x;
        model.initial_state.y[i] = particle.position.y;
        model.initial_state.z[i] = particle.position.z;
        model.initial_state.vx[i] = 0.0F;
        model.initial_state.vy[i] = 0.0F;
        model.initial_state.vz[i] = 0.0F;
        model.initial_state.fx[i] = 0.0F;
        model.initial_state.fy[i] = 0.0F;
        model.initial_state.fz[i] = 0.0F;
        if (i == 0) {
            previous_chain = particle.chain;
        } else if (particle.chain != previous_chain) {
            model.chain_offsets.push_back(i);
            previous_chain = particle.chain;
        }
    }
    model.chain_offsets.push_back(raw.particle_count);

    for (std::size_t i = raw.particle_count; i < model.particles.padded_count; ++i) {
        model.particles.mass[i] = 0.0;
        model.particles.sigma[i] = 0.0;
        model.particles.hydropathy[i] = 0.0;
        model.particles.charge[i] = 0.0;
        model.initial_state.x[i] = 0.0F;
        model.initial_state.y[i] = 0.0F;
        model.initial_state.z[i] = 0.0F;
        model.initial_state.vx[i] = 0.0F;
        model.initial_state.vy[i] = 0.0F;
        model.initial_state.vz[i] = 0.0F;
        model.initial_state.fx[i] = 0.0F;
        model.initial_state.fy[i] = 0.0F;
        model.initial_state.fz[i] = 0.0F;
    }

    if (model.chain_offsets.size() != model.chain_count + 1) {
        throw std::runtime_error("OpenMM export chain offsets do not match chain count.");
    }
    return model;
}

void compare_term(
    const char*,
    bool enabled,
    double reference,
    double computed,
    double tolerance,
    OpenMmValidationResult& result) {
    if (!enabled) {
        return;
    }
    const double diff = std::abs(computed - reference);
    result.max_abs_diff_kjmol = std::max(result.max_abs_diff_kjmol, diff);
    const double scaled_tolerance = std::max(tolerance, std::abs(reference) * tolerance);
    if (diff > scaled_tolerance) {
        result.ok = false;
    }
}

}  // namespace

OpenMmConvertResult convert_openmm_export(
    const std::filesystem::path& input,
    const std::filesystem::path& output_model_path) {
    return convert_openmm_export(input, output_model_path, OpenMmConvertOptions{});
}

OpenMmConvertResult convert_openmm_export(
    const std::filesystem::path& input,
    const std::filesystem::path& output_model_path,
    const OpenMmConvertOptions& options) {
    OpenMmRawModel raw = read_openmm_export(input);
    auto model = build_model_from_raw(raw);
    hpcmd::io::ModelJsonOptions json_options;
    json_options.source_export_path = input.string();
    if (!options.source_forcefield_path.empty()) {
        const auto parsed_forcefield =
            hpcmd::init::read_forcefield_params(options.source_forcefield_path);
        model.forcefield = parsed_forcefield.metadata;
        for (std::size_t particle = 0; particle < raw.particles.size(); ++particle) {
            const auto& record = raw.particles[particle];
            std::uint32_t type_id = record.type_id;
            if (!record.has_type_id && !record.type_name.empty()) {
                const auto found = std::find(
                    model.forcefield.type_names.begin(),
                    model.forcefield.type_names.end(),
                    record.type_name);
                if (found == model.forcefield.type_names.end()) {
                    throw std::runtime_error("OpenMM export particle type_name is outside selected forcefield type table.");
                }
                type_id = static_cast<std::uint32_t>(
                    std::distance(model.forcefield.type_names.begin(), found));
            }
            if (!record.has_type_id && record.type_name.empty()) {
                continue;
            }
            if (type_id >= model.forcefield.type_names.size()) {
                throw std::runtime_error("OpenMM export particle type_id is outside selected forcefield type table.");
            }
            model.particles.type_id[particle] = type_id;
        }
        json_options.source_forcefield_path = options.source_forcefield_path.string();
    } else {
        // Without -ff the export keeps its per-particle parameters and runs with
        // the HPS-KR (Ashbaugh-Hatch) terms; the builtin residue table is not used.
        auto metadata = hpcmd::init::make_hps_kr_forcefield().metadata;
        metadata.id = "openmm_export_hps_kr";
        metadata.hash.clear();
        metadata.residue_table_hash.clear();
        metadata.parameter_source_hash.clear();
        metadata.parameter_source_file = "OpenMM export per-particle parameters";
        metadata.type_names.clear();
        model.forcefield = std::move(metadata);
    }
    hpcmd::io::write_model_bundle(output_model_path, model, json_options);

    OpenMmConvertResult result;
    result.output_model_path = output_model_path;
    result.output_json_path = hpcmd::io::default_model_json_path(output_model_path);
    result.particles = raw.particle_count;
    result.chains = raw.chain_count;
    result.bonds = raw.bond_count;
    result.reference_written = has_reference_terms(raw.reference);
    if (result.reference_written) {
        result.reference_path = make_reference_output_path(output_model_path);
        write_reference_csv(result.reference_path, raw.reference);
    }
    return result;
}

OpenMmReferenceEnergy read_openmm_reference(
    const std::filesystem::path& reference_path) {
    OpenMmReferenceEnergy reference = parse_reference_text(read_text_file(reference_path));
    if (!has_reference_terms(reference)) {
        throw std::runtime_error("OpenMM reference file contains no recognized energy terms.");
    }
    return reference;
}

OpenMmValidationResult validate_openmm_reference(
    const hpcmd::core::Model& model,
    const OpenMmReferenceEnergy& reference,
    double tolerance_kjmol) {
    auto state = hpcmd::md::clone_soa_state(model.initial_state);
    hpcmd::md::PairTileEnumerator pair_enumerator(hpcmd::md::force_plan_pair_cutoff_nm(model));
    const auto summary =
        hpcmd::md::compute_scaffold_forces(model, state, pair_enumerator);

    OpenMmValidationResult result;
    result.ok = true;
    result.tolerance_kjmol = tolerance_kjmol;
    result.reference = reference;
    result.computed.has_bond = reference.has_bond;
    result.computed.has_hps = reference.has_hps;
    result.computed.has_debye = reference.has_debye;
    result.computed.has_potential = reference.has_potential;
    result.computed.bond_kjmol = summary.bond_potential_kjmol;
    result.computed.hps_kjmol = summary.hps_potential_kjmol;
    result.computed.debye_kjmol = summary.debye_potential_kjmol;
    result.computed.potential_kjmol = summary.potential_energy_kjmol;

    compare_term("bond", reference.has_bond, reference.bond_kjmol, result.computed.bond_kjmol, tolerance_kjmol, result);
    compare_term("hps", reference.has_hps, reference.hps_kjmol, result.computed.hps_kjmol, tolerance_kjmol, result);
    compare_term("debye", reference.has_debye, reference.debye_kjmol, result.computed.debye_kjmol, tolerance_kjmol, result);
    compare_term("potential", reference.has_potential, reference.potential_kjmol, result.computed.potential_kjmol, tolerance_kjmol, result);
    return result;
}

OpenMmValidationResult validate_openmm_reference(
    const hpcmd::core::Model& model,
    const std::filesystem::path& reference_path,
    double tolerance_kjmol) {
    return validate_openmm_reference(model, read_openmm_reference(reference_path), tolerance_kjmol);
}

}  // namespace hpcmd::interop
