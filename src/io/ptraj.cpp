#include "hpcmd/io/ptraj.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <type_traits>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

namespace hpcmd::io {
namespace {

inline constexpr std::array<char, 8> kRecordMagic = {'P', 'T', 'R', 'A', 'J', 'R', 'E', 'C'};
inline constexpr std::uint32_t kRecordTypeFrame = 1U;
inline constexpr std::uint32_t kRecordTypeCommit = 2U;

struct PtrajRecordPrefix {
    char magic[8];
    std::uint32_t record_type = 0;
    std::uint32_t flags = 0;
    std::uint64_t total_bytes = 0;
    std::uint64_t payload_bytes = 0;
    std::uint64_t sequence_id = 0;
    std::uint64_t payload_crc64 = 0;
    std::uint32_t header_crc32 = 0;
    std::uint32_t reserved0 = 0;
    std::uint64_t reserved1 = 0;
};
static_assert(sizeof(PtrajRecordPrefix) == 64U);

struct PtrajRecordTrailer {
    char magic[8];
    std::uint32_t record_type = 0;
    std::uint32_t reserved0 = 0;
    std::uint64_t total_bytes = 0;
    std::uint64_t payload_crc64 = 0;
    std::uint64_t reserved1[4]{};
};
static_assert(sizeof(PtrajRecordTrailer) == 64U);

struct PtrajFramePayloadHeader {
    std::uint64_t frame_index = 0;
    std::uint64_t iteration = 0;
    std::uint64_t step = 0;
    double time_ps = 0.0;
    double target_temperature_k = 0.0;
    std::uint64_t replica_slot = 0;
    std::uint64_t temperature_index = 0;
    std::uint64_t walker_id = 0;
    std::uint32_t phase_code = 0;
    std::uint32_t reserved0 = 0;
    std::uint64_t particle_count = 0;
    std::uint64_t plane_stride_floats = 0;
    std::uint64_t reserved1[5]{};
};
static_assert(sizeof(PtrajFramePayloadHeader) == 128U);

struct PtrajCommitPayload {
    std::uint64_t commit_index = 0;
    std::uint64_t committed_frame_count = 0;
    std::uint64_t warmup_steps_completed = 0;
    std::uint64_t production_steps_completed = 0;
    std::uint64_t iterations_completed = 0;
    double time_ps = 0.0;
    std::uint64_t replica_slot = 0;
    std::uint64_t temperature_index = 0;
    std::uint64_t walker_id = 0;
    double target_temperature_k = 0.0;
    std::uint64_t previous_commit_offset = 0;
    std::uint32_t commit_kind = 0;
    std::uint32_t reserved0 = 0;
    std::uint64_t reserved1[4]{};
};
static_assert(sizeof(PtrajCommitPayload) == 128U);

[[nodiscard]] constexpr std::uint64_t round_up_u64(
    std::uint64_t value,
    std::uint64_t alignment) noexcept {
    return alignment == 0U ? value : ((value + alignment - 1U) / alignment) * alignment;
}

[[nodiscard]] std::string lowercase(std::string value) {
    std::transform(
        value.begin(),
        value.end(),
        value.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

[[nodiscard]] std::string trim(std::string text) {
    auto not_space = [](unsigned char c) { return std::isspace(c) == 0; };
    text.erase(text.begin(), std::find_if(text.begin(), text.end(), not_space));
    text.erase(std::find_if(text.rbegin(), text.rend(), not_space).base(), text.end());
    return text;
}

[[nodiscard]] std::string trim_trailing_spaces(std::string text) {
    while (!text.empty() && (text.back() == ' ' || text.back() == '\0' || text.back() == '\n' || text.back() == '\r' || text.back() == '\t')) {
        text.pop_back();
    }
    return text;
}

[[nodiscard]] std::uint32_t phase_code_from_name(const std::string& phase) {
    const std::string lowered = lowercase(phase);
    if (lowered == "initial") {
        return 0U;
    }
    if (lowered == "warmup") {
        return 1U;
    }
    if (lowered == "production") {
        return 2U;
    }
    throw std::runtime_error("Unsupported PTRAJ frame phase: " + phase);
}

[[nodiscard]] std::string phase_name_from_code(std::uint32_t phase_code) {
    switch (phase_code) {
        case 0U:
            return "initial";
        case 1U:
            return "warmup";
        case 2U:
            return "production";
        default:
            throw std::runtime_error("Unsupported PTRAJ phase code: " + std::to_string(phase_code));
    }
}

[[nodiscard]] std::string role_name(PtrajRole role) {
    return role == PtrajRole::kRemdSlot ? "remd_slot" : "single";
}

[[nodiscard]] PtrajRole role_from_name(const std::string& value) {
    const std::string lowered = lowercase(value);
    if (lowered == "remd_slot") {
        return PtrajRole::kRemdSlot;
    }
    if (lowered == "single") {
        return PtrajRole::kSingle;
    }
    throw std::runtime_error("Unsupported PTRAJ trajectory role: " + value);
}

[[maybe_unused]] [[nodiscard]] std::string commit_kind_name(PtrajCommitKind kind) {
    return kind == PtrajCommitKind::kFinalClose ? "final_close" : "periodic";
}

[[nodiscard]] PtrajCommitKind commit_kind_from_u32(std::uint32_t kind) {
    switch (kind) {
        case static_cast<std::uint32_t>(PtrajCommitKind::kPeriodic):
            return PtrajCommitKind::kPeriodic;
        case static_cast<std::uint32_t>(PtrajCommitKind::kFinalClose):
            return PtrajCommitKind::kFinalClose;
        default:
            throw std::runtime_error("Unsupported PTRAJ commit kind: " + std::to_string(kind));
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

template <typename T>
void hash_append(std::uint64_t& hash, const T& value) {
    const auto* bytes = reinterpret_cast<const unsigned char*>(&value);
    for (std::size_t i = 0; i < sizeof(T); ++i) {
        hash ^= static_cast<std::uint64_t>(bytes[i]);
        hash *= 1099511628211ULL;
    }
}

void hash_append_string(std::uint64_t& hash, const std::string& value) {
    for (const char ch : value) {
        hash ^= static_cast<std::uint64_t>(static_cast<unsigned char>(ch));
        hash *= 1099511628211ULL;
    }
}

[[nodiscard]] std::string timestamp_utc_now() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t now_time = std::chrono::system_clock::to_time_t(now);
    std::tm utc{};
#ifdef _WIN32
    gmtime_s(&utc, &now_time);
#else
    gmtime_r(&now_time, &utc);
#endif
    std::ostringstream stream;
    stream << std::put_time(&utc, "%Y-%m-%dT%H:%M:%SZ");
    return stream.str();
}

[[nodiscard]] std::array<std::uint32_t, 256> make_crc32_table() {
    std::array<std::uint32_t, 256> table{};
    for (std::uint32_t i = 0; i < table.size(); ++i) {
        std::uint32_t value = i;
        for (std::size_t bit = 0; bit < 8; ++bit) {
            value = (value & 1U) != 0U ? (0xEDB88320U ^ (value >> 1U)) : (value >> 1U);
        }
        table[i] = value;
    }
    return table;
}

[[nodiscard]] std::array<std::uint64_t, 256> make_crc64_table() {
    std::array<std::uint64_t, 256> table{};
    constexpr std::uint64_t polynomial = 0xC96C5795D7870F42ULL;
    for (std::uint64_t i = 0; i < table.size(); ++i) {
        std::uint64_t value = i;
        for (std::size_t bit = 0; bit < 8; ++bit) {
            value = (value & 1ULL) != 0ULL ? (polynomial ^ (value >> 1ULL)) : (value >> 1ULL);
        }
        table[static_cast<std::size_t>(i)] = value;
    }
    return table;
}

[[nodiscard]] std::uint32_t crc32_update_raw(
    std::uint32_t state,
    const void* data,
    std::size_t size) {
    static const auto table = make_crc32_table();
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < size; ++i) {
        state = table[(state ^ bytes[i]) & 0xFFU] ^ (state >> 8U);
    }
    return state;
}

[[nodiscard]] std::uint64_t crc64_update_raw(
    std::uint64_t state,
    const void* data,
    std::size_t size) {
    static const auto table = make_crc64_table();
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < size; ++i) {
        state = table[(state ^ bytes[i]) & 0xFFU] ^ (state >> 8U);
    }
    return state;
}

[[nodiscard]] std::uint32_t crc32_compute(const void* data, std::size_t size) {
    return ~crc32_update_raw(0xFFFFFFFFU, data, size);
}

[[nodiscard]] std::uint64_t crc64_compute(const void* data, std::size_t size) {
    return ~crc64_update_raw(0xFFFFFFFFFFFFFFFFULL, data, size);
}

template <typename T>
[[nodiscard]] T parse_numeric_value(const std::string& text, const std::string& key) {
    const std::string needle = "\"" + key + "\"";
    const auto key_pos = text.find(needle);
    if (key_pos == std::string::npos) {
        throw std::runtime_error("PTRAJ header is missing key: " + key);
    }
    const auto colon = text.find(':', key_pos + needle.size());
    if (colon == std::string::npos) {
        throw std::runtime_error("PTRAJ header key has no value: " + key);
    }
    std::size_t begin = colon + 1;
    while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin])) != 0) {
        ++begin;
    }
    std::size_t end = begin;
    while (end < text.size()) {
        const char ch = text[end];
        if (std::isdigit(static_cast<unsigned char>(ch)) == 0 &&
            ch != '-' &&
            ch != '+' &&
            ch != '.' &&
            ch != 'e' &&
            ch != 'E') {
            break;
        }
        ++end;
    }
    const std::string token = trim(text.substr(begin, end - begin));
    if constexpr (std::is_same_v<T, std::uint64_t> || std::is_same_v<T, std::size_t>) {
        return static_cast<T>(std::stoull(token));
    } else if constexpr (std::is_same_v<T, std::uint32_t>) {
        return static_cast<std::uint32_t>(std::stoul(token));
    } else {
        return static_cast<T>(std::stod(token));
    }
}

[[nodiscard]] bool has_json_key(const std::string& text, const std::string& key) {
    return text.find("\"" + key + "\"") != std::string::npos;
}

[[nodiscard]] bool parse_bool_value(const std::string& text, const std::string& key) {
    const std::string needle = "\"" + key + "\"";
    const auto key_pos = text.find(needle);
    const auto colon = key_pos == std::string::npos ? std::string::npos : text.find(':', key_pos + needle.size());
    if (colon == std::string::npos) {
        throw std::runtime_error("PTRAJ header key has no value: " + key);
    }
    std::size_t begin = colon + 1;
    while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin])) != 0) {
        ++begin;
    }
    if (text.compare(begin, 4, "true") == 0) {
        return true;
    }
    if (text.compare(begin, 5, "false") == 0) {
        return false;
    }
    throw std::runtime_error("PTRAJ header key is not a boolean: " + key);
}

[[nodiscard]] std::size_t frame_plane_count(bool has_velocities) noexcept {
    return has_velocities ? 6U : 3U;
}

[[nodiscard]] std::string parse_string_value(const std::string& text, const std::string& key) {
    const std::string needle = "\"" + key + "\"";
    const auto key_pos = text.find(needle);
    if (key_pos == std::string::npos) {
        throw std::runtime_error("PTRAJ header is missing key: " + key);
    }
    const auto colon = text.find(':', key_pos + needle.size());
    if (colon == std::string::npos) {
        throw std::runtime_error("PTRAJ header key has no value: " + key);
    }
    const auto first_quote = text.find('"', colon + 1);
    if (first_quote == std::string::npos) {
        throw std::runtime_error("PTRAJ header key is not a string: " + key);
    }
    std::string value;
    bool escaping = false;
    for (std::size_t i = first_quote + 1; i < text.size(); ++i) {
        const char ch = text[i];
        if (escaping) {
            switch (ch) {
                case '\\':
                case '"':
                case '/':
                    value += ch;
                    break;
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
            escaping = false;
            continue;
        }
        if (ch == '\\') {
            escaping = true;
            continue;
        }
        if (ch == '"') {
            return value;
        }
        value += ch;
    }
    throw std::runtime_error("PTRAJ header string is unterminated: " + key);
}

[[nodiscard]] std::array<double, 3> parse_double_triplet(
    const std::string& object_text,
    const std::string& key) {
    const std::string needle = "\"" + key + "\"";
    const auto key_pos = object_text.find(needle);
    if (key_pos == std::string::npos) {
        throw std::runtime_error("PTRAJ header box is missing key: " + key);
    }
    const auto array_begin = object_text.find('[', key_pos + needle.size());
    const auto array_end = object_text.find(']', array_begin);
    if (array_begin == std::string::npos || array_end == std::string::npos) {
        throw std::runtime_error("PTRAJ header box array is malformed: " + key);
    }
    std::array<double, 3> values{};
    std::stringstream stream(object_text.substr(array_begin + 1, array_end - array_begin - 1));
    std::string token;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (!std::getline(stream, token, ',')) {
            throw std::runtime_error("PTRAJ header box array is truncated: " + key);
        }
        values[i] = std::stod(trim(token));
    }
    return values;
}

[[nodiscard]] std::string extract_object_value(const std::string& text, const std::string& key) {
    const std::string needle = "\"" + key + "\"";
    const auto key_pos = text.find(needle);
    if (key_pos == std::string::npos) {
        throw std::runtime_error("PTRAJ header is missing object key: " + key);
    }
    const auto object_begin = text.find('{', key_pos + needle.size());
    if (object_begin == std::string::npos) {
        throw std::runtime_error("PTRAJ header object is missing opening brace: " + key);
    }
    std::size_t depth = 0;
    bool in_string = false;
    bool escaping = false;
    for (std::size_t i = object_begin; i < text.size(); ++i) {
        const char ch = text[i];
        if (in_string) {
            if (escaping) {
                escaping = false;
            } else if (ch == '\\') {
                escaping = true;
            } else if (ch == '"') {
                in_string = false;
            }
            continue;
        }
        if (ch == '"') {
            in_string = true;
            continue;
        }
        if (ch == '{') {
            ++depth;
        } else if (ch == '}') {
            --depth;
            if (depth == 0) {
                return text.substr(object_begin, i - object_begin + 1);
            }
        }
    }
    throw std::runtime_error("PTRAJ header object is unterminated: " + key);
}

[[nodiscard]] PtrajHeader parse_ptraj_header_text(
    const std::string& json_text,
    std::uint64_t header_region_bytes) {
    PtrajHeader header;
    header.version = parse_numeric_value<std::uint32_t>(json_text, "version");
    header.header_region_bytes = header_region_bytes;
    header.payload_alignment_bytes =
        parse_numeric_value<std::uint32_t>(json_text, "payload_alignment_bytes");
    header.record_alignment_bytes =
        parse_numeric_value<std::uint32_t>(json_text, "record_alignment_bytes");
    header.particle_count = parse_numeric_value<std::size_t>(json_text, "particle_count");
    header.chain_count = parse_numeric_value<std::size_t>(json_text, "chain_count");
    header.plane_stride_floats = parse_numeric_value<std::size_t>(json_text, "plane_stride_floats");
    header.plane_stride_bytes = parse_numeric_value<std::size_t>(json_text, "plane_stride_bytes");
    header.frame_payload_bytes = parse_numeric_value<std::size_t>(json_text, "frame_payload_bytes");
    header.frame_record_total_bytes =
        parse_numeric_value<std::size_t>(json_text, "frame_record_total_bytes");
    // Version 1 always carried velocities, whatever its header said.
    header.has_velocities =
        header.version < kPtrajVersionPositionsOnly || !has_json_key(json_text, "has_velocities")
            ? true
            : parse_bool_value(json_text, "has_velocities");
    if (header.version > kPtrajVersionPositionsOnly) {
        throw std::runtime_error("PTRAJ version " + std::to_string(header.version) + " is newer than this build reads.");
    }
    if (header.frame_payload_bytes !=
        sizeof(PtrajFramePayloadHeader) + frame_plane_count(header.has_velocities) * header.plane_stride_bytes) {
        throw std::runtime_error("PTRAJ header frame size does not match its plane layout.");
    }
    header.trajectory_role = role_from_name(parse_string_value(json_text, "trajectory_role"));
    if (has_json_key(json_text, "slot_index")) {
        header.slot_index = parse_numeric_value<std::size_t>(json_text, "slot_index");
    }
    header.model_name = parse_string_value(json_text, "model_name");
    header.model_fingerprint_u64 =
        parse_numeric_value<std::uint64_t>(json_text, "model_fingerprint_u64");
    if (has_json_key(json_text, "forcefield_id")) {
        header.forcefield_id = parse_string_value(json_text, "forcefield_id");
    }
    if (has_json_key(json_text, "forcefield_hash")) {
        header.forcefield_hash = parse_string_value(json_text, "forcefield_hash");
    }
    if (has_json_key(json_text, "forcefield_source")) {
        header.forcefield_source = parse_string_value(json_text, "forcefield_source");
    }
    header.timestep_fs = parse_numeric_value<double>(json_text, "timestep_fs");
    header.save_interval_steps = parse_numeric_value<std::size_t>(json_text, "save_interval_steps");
    header.build = parse_string_value(json_text, "build");
    header.created_at_utc = parse_string_value(json_text, "created_at_utc");
    header.raw_json = json_text;

    const std::string box_object = extract_object_value(json_text, "box");
    const auto a = parse_double_triplet(box_object, "a");
    const auto b = parse_double_triplet(box_object, "b");
    const auto c = parse_double_triplet(box_object, "c");
    header.box.a = {a[0], a[1], a[2]};
    header.box.b = {b[0], b[1], b[2]};
    header.box.c = {c[0], c[1], c[2]};
    return header;
}

[[nodiscard]] std::string build_header_json(
    const PtrajHeader& header,
    std::uint64_t header_region_bytes) {
    std::ostringstream output;
    output << "{\n";
    output << "  \"format\": \"PROMETHEUS_TRAJECTORY\",\n";
    output << "  \"version\": " << header.version << ",\n";
    output << "  \"endianness\": \"little\",\n";
    output << "  \"header_region_bytes\": " << header_region_bytes << ",\n";
    output << "  \"payload_alignment_bytes\": " << header.payload_alignment_bytes << ",\n";
    output << "  \"record_alignment_bytes\": " << header.record_alignment_bytes << ",\n";
    output << "  \"scalar\": \"f32\",\n";
    output << "  \"has_velocities\": " << (header.has_velocities ? "true" : "false") << ",\n";
    output << "  \"particle_count\": " << header.particle_count << ",\n";
    output << "  \"chain_count\": " << header.chain_count << ",\n";
    output << "  \"plane_stride_floats\": " << header.plane_stride_floats << ",\n";
    output << "  \"plane_stride_bytes\": " << header.plane_stride_bytes << ",\n";
    output << "  \"frame_payload_bytes\": " << header.frame_payload_bytes << ",\n";
    output << "  \"frame_record_total_bytes\": " << header.frame_record_total_bytes << ",\n";
    output << "  \"trajectory_role\": \"" << role_name(header.trajectory_role) << "\",\n";
    if (header.slot_index.has_value()) {
        output << "  \"slot_index\": " << *header.slot_index << ",\n";
    }
    output << "  \"model_name\": \"" << json_escape(header.model_name) << "\",\n";
    output << "  \"model_fingerprint_u64\": " << header.model_fingerprint_u64 << ",\n";
    output << "  \"forcefield_id\": \"" << json_escape(header.forcefield_id) << "\",\n";
    output << "  \"forcefield_hash\": \"" << json_escape(header.forcefield_hash) << "\",\n";
    output << "  \"forcefield_source\": \"" << json_escape(header.forcefield_source) << "\",\n";
    output << "  \"box\": {\n";
    output << "    \"a\": ["
           << std::setprecision(17) << header.box.a.x << ','
           << std::setprecision(17) << header.box.a.y << ','
           << std::setprecision(17) << header.box.a.z << "],\n";
    output << "    \"b\": ["
           << std::setprecision(17) << header.box.b.x << ','
           << std::setprecision(17) << header.box.b.y << ','
           << std::setprecision(17) << header.box.b.z << "],\n";
    output << "    \"c\": ["
           << std::setprecision(17) << header.box.c.x << ','
           << std::setprecision(17) << header.box.c.y << ','
           << std::setprecision(17) << header.box.c.z << "]\n";
    output << "  },\n";
    output << "  \"timestep_fs\": " << std::setprecision(17) << header.timestep_fs << ",\n";
    output << "  \"save_interval_steps\": " << header.save_interval_steps << ",\n";
    output << "  \"coordinate_units\": \"nm\",\n";
    if (header.has_velocities) {
        output << "  \"velocity_units\": \"nm/ps\",\n";
    }
    output << "  \"build\": \"" << json_escape(header.build) << "\",\n";
    output << "  \"created_at_utc\": \"" << json_escape(header.created_at_utc) << "\"\n";
    output << "}\n";
    return output.str();
}

[[nodiscard]] PtrajHeader finalize_header_region(PtrajHeader header) {
    std::uint64_t header_region_bytes = 0;
    for (;;) {
        const std::string json = build_header_json(header, header_region_bytes);
        const std::uint64_t padded_total =
            round_up_u64(8U + static_cast<std::uint64_t>(json.size()), kPtrajPayloadAlignmentBytes);
        const std::uint64_t next_header_region = padded_total - 8U;
        if (next_header_region == header_region_bytes && json.size() <= next_header_region) {
            header.header_region_bytes = header_region_bytes;
            header.raw_json = json;
            return header;
        }
        header_region_bytes = next_header_region;
    }
}

template <typename T>
void read_pod_at(
    std::ifstream& input,
    std::uint64_t offset,
    T& value,
    const std::filesystem::path& path) {
    input.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    input.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!input) {
        throw std::runtime_error("Failed while reading PTRAJ file: " + path.string());
    }
}

[[nodiscard]] std::uint64_t file_size_bytes(const std::filesystem::path& path) {
    return std::filesystem::exists(path)
        ? static_cast<std::uint64_t>(std::filesystem::file_size(path))
        : 0U;
}

[[nodiscard]] FILE* open_binary_file(const std::filesystem::path& path, bool append_existing) {
#ifdef _WIN32
    const wchar_t* mode = append_existing ? L"r+b" : L"w+b";
    return _wfopen(path.c_str(), mode);
#else
    return std::fopen(path.c_str(), append_existing ? "r+b" : "w+b");
#endif
}

void file_write_exact(
    FILE* file,
    const void* data,
    std::size_t size,
    const std::filesystem::path& path) {
    if (size == 0U) {
        return;
    }
    if (std::fwrite(data, 1U, size, file) != size) {
        throw std::runtime_error("Failed while writing PTRAJ file: " + path.string());
    }
}

[[nodiscard]] std::uint64_t file_tell(FILE* file, const std::filesystem::path& path) {
#ifdef _WIN32
    const auto position = _ftelli64(file);
#else
    const auto position = ftello(file);
#endif
    if (position < 0) {
        throw std::runtime_error("Failed while querying PTRAJ position: " + path.string());
    }
    return static_cast<std::uint64_t>(position);
}

void file_seek(
    FILE* file,
    std::uint64_t offset,
    int origin,
    const std::filesystem::path& path) {
#ifdef _WIN32
    const int rc = _fseeki64(file, static_cast<__int64>(offset), origin);
#else
    const int rc = fseeko(file, static_cast<off_t>(offset), origin);
#endif
    if (rc != 0) {
        throw std::runtime_error("Failed while seeking PTRAJ file: " + path.string());
    }
}

void file_flush(FILE* file, const std::filesystem::path& path) {
    if (std::fflush(file) != 0) {
        throw std::runtime_error("Failed while flushing PTRAJ file: " + path.string());
    }
}

void file_flush_durable(FILE* file, const std::filesystem::path& path) {
    file_flush(file, path);
#ifdef _WIN32
    const int fd = _fileno(file);
    if (fd < 0 || _commit(fd) != 0) {
        throw std::runtime_error("Failed while durably flushing PTRAJ file: " + path.string());
    }
#else
    const int fd = fileno(file);
    if (fd < 0 || fsync(fd) != 0) {
        throw std::runtime_error("Failed while durably flushing PTRAJ file: " + path.string());
    }
#endif
}

void resize_file_to(const std::filesystem::path& path, std::uint64_t size_bytes) {
    std::error_code error;
    std::filesystem::resize_file(path, size_bytes, error);
    if (error) {
        throw std::runtime_error(
            "Failed to resize PTRAJ file: " + path.string() + " (" + error.message() + ")");
    }
}

[[nodiscard]] PtrajRecordPrefix make_prefix(
    std::uint32_t record_type,
    std::uint32_t flags,
    std::uint64_t total_bytes,
    std::uint64_t payload_bytes,
    std::uint64_t sequence_id,
    std::uint64_t payload_crc64) {
    PtrajRecordPrefix prefix{};
    std::memcpy(prefix.magic, kRecordMagic.data(), kRecordMagic.size());
    prefix.record_type = record_type;
    prefix.flags = flags;
    prefix.total_bytes = total_bytes;
    prefix.payload_bytes = payload_bytes;
    prefix.sequence_id = sequence_id;
    prefix.payload_crc64 = payload_crc64;
    prefix.header_crc32 = 0U;
    prefix.header_crc32 = crc32_compute(&prefix, sizeof(prefix));
    return prefix;
}

[[nodiscard]] PtrajRecordTrailer make_trailer(
    std::uint32_t record_type,
    std::uint64_t total_bytes,
    std::uint64_t payload_crc64) {
    PtrajRecordTrailer trailer{};
    std::memcpy(trailer.magic, kRecordMagic.data(), kRecordMagic.size());
    trailer.record_type = record_type;
    trailer.total_bytes = total_bytes;
    trailer.payload_crc64 = payload_crc64;
    return trailer;
}

[[nodiscard]] bool magic_matches(const char* value) {
    return std::memcmp(value, kRecordMagic.data(), kRecordMagic.size()) == 0;
}

[[nodiscard]] bool verify_prefix_crc(const PtrajRecordPrefix& prefix) {
    PtrajRecordPrefix copy = prefix;
    const std::uint32_t expected = copy.header_crc32;
    copy.header_crc32 = 0U;
    return crc32_compute(&copy, sizeof(copy)) == expected;
}

// Absolute 1e-9 near zero, relative 1e-12 above 1000: a time of 1e9 ps (1 ms) has a double
// resolution of about 1e-7 ps, finer than any absolute tolerance could follow.
[[nodiscard]] bool nearly_equal(double lhs, double rhs) {
    return std::abs(lhs - rhs) <= std::max(1.0e-9, 1.0e-12 * std::max(std::abs(lhs), std::abs(rhs)));
}

[[nodiscard]] bool resume_progress_is_zero(const PtrajResumeExpectation& expected) {
    return expected.warmup_steps_completed == 0U &&
           expected.production_steps_completed == 0U &&
           expected.iterations_completed == 0U &&
           nearly_equal(expected.time_ps, 0.0);
}

[[nodiscard]] PtrajHeader read_ptraj_header_internal(
    const std::filesystem::path& path,
    std::uint64_t* payload_begin_offset = nullptr) {
    const std::uint64_t file_size = file_size_bytes(path);
    if (file_size < 8U) {
        throw std::runtime_error("PTRAJ file is too small: " + path.string());
    }
    std::ifstream input(path, std::ios::binary);
    if (!input.is_open()) {
        throw std::runtime_error("Unable to open PTRAJ file: " + path.string());
    }
    std::uint64_t header_region_bytes = 0;
    read_pod_at(input, 0, header_region_bytes, path);
    if (file_size < 8U + header_region_bytes) {
        throw std::runtime_error("PTRAJ header region is truncated: " + path.string());
    }
    std::string header_region(static_cast<std::size_t>(header_region_bytes), '\0');
    input.seekg(8, std::ios::beg);
    input.read(header_region.data(), static_cast<std::streamsize>(header_region.size()));
    if (!input) {
        throw std::runtime_error("Failed while reading PTRAJ header region: " + path.string());
    }
    const std::string json_text = trim_trailing_spaces(header_region);
    if (parse_string_value(json_text, "format") != "PROMETHEUS_TRAJECTORY") {
        throw std::runtime_error("Input file is not a PROMETHEUS trajectory: " + path.string());
    }
    PtrajHeader header = parse_ptraj_header_text(json_text, header_region_bytes);
    if (payload_begin_offset != nullptr) {
        *payload_begin_offset = 8U + header_region_bytes;
    }
    return header;
}

[[nodiscard]] std::optional<PtrajCommitMetadata> read_commit_record_at(
    const std::filesystem::path& path,
    std::uint64_t record_offset,
    const PtrajHeader& header,
    std::uint64_t payload_begin_offset) {
    const std::uint64_t file_size = file_size_bytes(path);
    if (record_offset < payload_begin_offset ||
        record_offset + sizeof(PtrajRecordPrefix) + sizeof(PtrajCommitPayload) + sizeof(PtrajRecordTrailer) > file_size) {
        return std::nullopt;
    }

    std::ifstream input(path, std::ios::binary);
    if (!input.is_open()) {
        throw std::runtime_error("Unable to open PTRAJ file: " + path.string());
    }

    PtrajRecordPrefix prefix{};
    read_pod_at(input, record_offset, prefix, path);
    if (!magic_matches(prefix.magic) ||
        prefix.record_type != kRecordTypeCommit ||
        prefix.payload_bytes != sizeof(PtrajCommitPayload) ||
        prefix.total_bytes != sizeof(PtrajRecordPrefix) + sizeof(PtrajCommitPayload) + sizeof(PtrajRecordTrailer) ||
        !verify_prefix_crc(prefix)) {
        return std::nullopt;
    }

    PtrajCommitPayload payload{};
    read_pod_at(input, record_offset + sizeof(PtrajRecordPrefix), payload, path);
    const std::uint64_t payload_crc = crc64_compute(&payload, sizeof(payload));
    if (payload_crc != prefix.payload_crc64) {
        return std::nullopt;
    }

    PtrajRecordTrailer trailer{};
    read_pod_at(
        input,
        record_offset + sizeof(PtrajRecordPrefix) + sizeof(PtrajCommitPayload),
        trailer,
        path);
    if (!magic_matches(trailer.magic) ||
        trailer.record_type != prefix.record_type ||
        trailer.total_bytes != prefix.total_bytes ||
        trailer.payload_crc64 != prefix.payload_crc64) {
        return std::nullopt;
    }

    PtrajCommitMetadata commit{};
    commit.commit_index = static_cast<std::size_t>(payload.commit_index);
    commit.committed_frame_count = static_cast<std::size_t>(payload.committed_frame_count);
    commit.warmup_steps_completed = static_cast<std::size_t>(payload.warmup_steps_completed);
    commit.production_steps_completed = static_cast<std::size_t>(payload.production_steps_completed);
    commit.iterations_completed = static_cast<std::size_t>(payload.iterations_completed);
    commit.time_ps = payload.time_ps;
    commit.replica_slot = static_cast<std::size_t>(payload.replica_slot);
    commit.temperature_index = static_cast<std::size_t>(payload.temperature_index);
    commit.walker_id = static_cast<std::size_t>(payload.walker_id);
    commit.target_temperature_k = payload.target_temperature_k;
    commit.previous_commit_offset = payload.previous_commit_offset;
    if (payload.commit_kind != static_cast<std::uint32_t>(PtrajCommitKind::kPeriodic) &&
        payload.commit_kind != static_cast<std::uint32_t>(PtrajCommitKind::kFinalClose)) {
        return std::nullopt;  // a kind this build does not know cannot be resumed from
    }
    commit.commit_kind = commit_kind_from_u32(payload.commit_kind);
    commit.record_offset = record_offset;
    commit.record_total_bytes = prefix.total_bytes;
    (void)header;
    return commit;
}

[[nodiscard]] bool commit_matches_expected(
    const PtrajCommitMetadata& commit,
    const PtrajResumeExpectation& expected) {
    return
        commit.warmup_steps_completed == expected.warmup_steps_completed &&
        commit.production_steps_completed == expected.production_steps_completed &&
        commit.iterations_completed == expected.iterations_completed &&
        nearly_equal(commit.time_ps, expected.time_ps) &&
        commit.replica_slot == expected.replica_slot &&
        commit.temperature_index == expected.temperature_index &&
        commit.walker_id == expected.walker_id &&
        nearly_equal(commit.target_temperature_k, expected.target_temperature_k);
}

[[nodiscard]] std::uint64_t payload_crc64_at(
    std::ifstream& input,
    std::uint64_t offset,
    std::uint64_t bytes,
    const std::filesystem::path& path) {
    std::vector<char> buffer(static_cast<std::size_t>(std::min<std::uint64_t>(bytes, 1ULL << 20U)));
    std::uint64_t state = 0xFFFFFFFFFFFFFFFFULL;
    input.clear();
    input.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    for (std::uint64_t left = bytes; left > 0U;) {
        const auto chunk = static_cast<std::size_t>(std::min<std::uint64_t>(left, buffer.size()));
        input.read(buffer.data(), static_cast<std::streamsize>(chunk));
        if (!input) {
            throw std::runtime_error("PTRAJ record payload is truncated: " + path.string());
        }
        state = crc64_update_raw(state, buffer.data(), chunk);
        left -= chunk;
    }
    return ~state;
}

// Walks back from record_end over COMMIT records to the newest frame and returns its step. The
// whole frame is checked against its CRC: a resume continues after it, and a COMMIT that reached
// the disk before its frames (no sync in between) must not be taken as a valid restart point.
[[nodiscard]] std::optional<std::size_t> last_frame_step_before(
    const std::filesystem::path& path,
    std::uint64_t record_end,
    std::uint64_t payload_begin_offset) {
    std::ifstream input(path, std::ios::binary);
    if (!input.is_open()) {
        throw std::runtime_error("Unable to open PTRAJ file: " + path.string());
    }
    while (record_end >= payload_begin_offset + sizeof(PtrajRecordPrefix) + sizeof(PtrajRecordTrailer)) {
        PtrajRecordTrailer trailer{};
        read_pod_at(input, record_end - sizeof(PtrajRecordTrailer), trailer, path);
        if (!magic_matches(trailer.magic) ||
            trailer.total_bytes < sizeof(PtrajRecordPrefix) + sizeof(PtrajRecordTrailer) ||
            trailer.total_bytes > record_end - payload_begin_offset) {
            throw std::runtime_error("PTRAJ record trailer is corrupted: " + path.string());
        }
        const std::uint64_t record_offset = record_end - trailer.total_bytes;
        if (trailer.record_type == kRecordTypeFrame) {
            PtrajRecordPrefix prefix{};
            read_pod_at(input, record_offset, prefix, path);
            if (!magic_matches(prefix.magic) ||
                !verify_prefix_crc(prefix) ||
                prefix.record_type != kRecordTypeFrame ||
                prefix.total_bytes != trailer.total_bytes) {
                throw std::runtime_error("PTRAJ frame prefix is corrupted: " + path.string());
            }
            if (prefix.payload_bytes + sizeof(PtrajRecordPrefix) + sizeof(PtrajRecordTrailer) > prefix.total_bytes ||
                trailer.payload_crc64 != prefix.payload_crc64 ||
                payload_crc64_at(input, record_offset + sizeof(PtrajRecordPrefix), prefix.payload_bytes, path) !=
                    prefix.payload_crc64) {
                throw std::runtime_error(
                    "PTRAJ frame before the resume COMMIT fails its CRC (written but not on disk when the "
                    "COMMIT was): " + path.string());
            }
            PtrajFramePayloadHeader frame_header{};
            read_pod_at(input, record_offset + sizeof(PtrajRecordPrefix), frame_header, path);
            return static_cast<std::size_t>(frame_header.step);
        }
        record_end = record_offset;
    }
    return std::nullopt;
}

void write_header_region(FILE* file, const PtrajHeader& header, const std::filesystem::path& path) {
    const std::uint64_t header_region_bytes = header.header_region_bytes;
    file_write_exact(file, &header_region_bytes, sizeof(header_region_bytes), path);
    std::string padded = header.raw_json;
    padded.resize(static_cast<std::size_t>(header_region_bytes), ' ');
    file_write_exact(file, padded.data(), padded.size(), path);
    file_flush(file, path);
}

template <typename Buffer>
void fill_plane_buffer(
    std::vector<float>& buffer,
    std::size_t particle_count,
    const Buffer& source) {
    const std::size_t stride = buffer.size();
    for (std::size_t i = 0; i < particle_count; ++i) {
        buffer[i] = static_cast<float>(source[i]);
    }
    for (std::size_t i = particle_count; i < stride; ++i) {
        buffer[i] = 0.0F;
    }
}

template <typename PayloadType>
void write_fixed_payload_record(
    FILE* file,
    const std::filesystem::path& path,
    std::uint32_t record_type,
    std::uint32_t flags,
    std::uint64_t sequence_id,
    const PayloadType& payload) {
    const std::uint64_t payload_crc = crc64_compute(&payload, sizeof(payload));
    const std::uint64_t total_bytes =
        sizeof(PtrajRecordPrefix) + sizeof(payload) + sizeof(PtrajRecordTrailer);
    const PtrajRecordPrefix prefix =
        make_prefix(record_type, flags, total_bytes, sizeof(payload), sequence_id, payload_crc);
    const PtrajRecordTrailer trailer = make_trailer(record_type, total_bytes, payload_crc);
    file_write_exact(file, &prefix, sizeof(prefix), path);
    file_write_exact(file, &payload, sizeof(payload), path);
    file_write_exact(file, &trailer, sizeof(trailer), path);
}

}  // namespace

bool is_ptraj_path(const std::filesystem::path& path) {
    return lowercase(path.extension().string()) == ".ptraj";
}

std::uint64_t compute_ptraj_model_fingerprint(const hpcmd::core::Model& model) {
    std::uint64_t hash = 1469598103934665603ULL;
    hash_append_string(hash, model.name);
    hash_append_string(hash, model.forcefield.id);
    hash_append_string(hash, model.forcefield.hash);
    hash_append_string(hash, model.forcefield.model);
    hash_append_string(hash, model.forcefield.parameter_set);
    hash_append_string(hash, model.forcefield.representation);
    hash_append_string(hash, model.forcefield.residue_table_hash);
    if (model.forcefield.ionic_strength_mM > 0.0 ||
        model.forcefield.electrostatic_temperature_K > 0.0 ||
        model.forcefield.relative_permittivity > 0.0 ||
        model.forcefield.solution_pH >= 0.0 ||
        model.forcefield.charge_termini != "unspecified") {
        hash_append(hash, model.forcefield.ionic_strength_mM);
        hash_append(hash, model.forcefield.electrostatic_temperature_K);
        hash_append(hash, model.forcefield.relative_permittivity);
        hash_append(hash, model.forcefield.solution_pH);
        hash_append_string(hash, model.forcefield.charge_termini);
    }
    hash_append_string(hash, model.forcefield.pair_table_hash);
    hash_append_string(hash, model.forcefield.mixing_rule);
    hash_append(hash, model.forcefield.nonbonded_exclusion_policy);
    hash_append(hash, model.forcefield.hps_epsilon_kjmol);
    hash_append(hash, model.forcefield.debye_screening_length_nm);
    hash_append(hash, model.forcefield.debye_electrostatic_coeff);
    hash_append(hash, model.forcefield.electrostatic_scale);
    hash_append(hash, model.forcefield.alchemical_softcore.scheme);
    hash_append(hash, model.forcefield.alchemical_softcore.alpha);
    hash_append(hash, model.forcefield.alchemical_softcore.radial_power);
    hash_append(hash, model.forcefield.alchemical_softcore.lambda_power);
    hash_append(hash, model.chain_count);
    hash_append(hash, model.box.a.x);
    hash_append(hash, model.box.a.y);
    hash_append(hash, model.box.a.z);
    hash_append(hash, model.box.b.x);
    hash_append(hash, model.box.b.y);
    hash_append(hash, model.box.b.z);
    hash_append(hash, model.box.c.x);
    hash_append(hash, model.box.c.y);
    hash_append(hash, model.box.c.z);
    for (std::size_t i = 0; i < model.chain_offsets.size(); ++i) {
        hash_append(hash, model.chain_offsets[i]);
    }
    if (!model.chain_assembly_ids.empty()) {
        hash_append(hash, model.chain_assembly_ids.size());
        for (const auto assembly_id : model.chain_assembly_ids) {
            hash_append(hash, assembly_id);
        }
    }
    for (std::size_t i = 0; i < model.particle_count(); ++i) {
        hash_append(hash, model.particles.mass[i]);
        hash_append(hash, model.particles.sigma[i]);
        hash_append(hash, model.particles.hydropathy[i]);
        hash_append(hash, model.particles.charge[i]);
        const std::uint32_t type_id =
            i < model.particles.type_id.size() ? model.particles.type_id[i] : 0U;
        hash_append(hash, type_id);
        if (i < model.residue_names.size()) {
            hash_append_string(hash, model.residue_names[i]);
        }
        if (i < model.bead_names.size()) {
            hash_append_string(hash, model.bead_names[i]);
        }
    }
    for (const auto& bond : model.bonds) {
        hash_append(hash, bond.i);
        hash_append(hash, bond.j);
        hash_append(hash, bond.force_constant);
        hash_append(hash, bond.equilibrium_distance);
    }
    if (!model.bond_kinds.empty()) {
        hash_append(hash, model.bond_kinds.size());
        for (const auto kind : model.bond_kinds) {
            hash_append(hash, kind);
        }
    }
    if (!model.bond_group_ids.empty()) {
        hash_append(hash, model.bond_group_ids.size());
        for (const auto group_id : model.bond_group_ids) {
            hash_append(hash, group_id);
        }
    }
    if (!model.particle_residue_indices.empty()) {
        hash_append(hash, model.particle_residue_indices.size());
        for (const auto residue_index : model.particle_residue_indices) {
            hash_append(hash, residue_index);
        }
    }
    for (const auto& angle : model.angles) {
        hash_append(hash, angle.i);
        hash_append(hash, angle.j);
        hash_append(hash, angle.k);
        hash_append(hash, angle.force_constant);
        hash_append(hash, angle.equilibrium_angle_rad);
    }
    for (const auto& dihedral : model.dihedrals) {
        hash_append(hash, dihedral.i);
        hash_append(hash, dihedral.j);
        hash_append(hash, dihedral.k);
        hash_append(hash, dihedral.l);
        hash_append(hash, dihedral.force_constant);
        hash_append(hash, dihedral.periodicity);
        hash_append(hash, dihedral.phase_rad);
    }
    for (const auto& term : model.forcefield.nonbonded_terms) {
        hash_append_string(hash, term.name);
        hash_append_string(hash, term.kind);
        hash_append_string(hash, term.mixing_rule);
        hash_append(hash, term.cutoff_nm);
        hash_append(hash, term.switch_distance_nm);
        hash_append(hash, term.scale);
        hash_append(hash, term.shifted);
        hash_append(hash, term.switched);
    }
    for (const auto& override_pair : model.forcefield.pair_overrides) {
        hash_append(hash, override_pair.type_i);
        hash_append(hash, override_pair.type_j);
        hash_append_string(hash, override_pair.kind);
        hash_append(hash, override_pair.sigma_nm);
        hash_append(hash, override_pair.epsilon_kjmol);
        hash_append(hash, override_pair.lambda);
        hash_append(hash, override_pair.cutoff_nm);
        hash_append(hash, override_pair.has_sigma);
        hash_append(hash, override_pair.has_epsilon);
        hash_append(hash, override_pair.has_lambda);
        hash_append(hash, override_pair.has_cutoff);
    }
    for (const auto& pair : model.forcefield.pair_parameters) {
        hash_append(hash, pair.type_i);
        hash_append(hash, pair.type_j);
        hash_append_string(hash, pair.kind);
        hash_append(hash, pair.sigma_nm);
        hash_append(hash, pair.epsilon_kjmol);
        hash_append(hash, pair.nu);
        hash_append(hash, pair.mu);
        hash_append(hash, pair.cutoff_nm);
    }
    return hash;
}

PtrajHeader make_ptraj_header(
    const hpcmd::core::Model& model,
    PtrajRole role,
    std::optional<std::size_t> slot_index,
    double timestep_fs,
    std::size_t save_interval_steps,
    const std::string& build,
    bool include_velocities) {
    PtrajHeader header;
    header.version = include_velocities ? kPtrajVersion : kPtrajVersionPositionsOnly;
    header.has_velocities = include_velocities;
    header.trajectory_role = role;
    header.slot_index = slot_index;
    header.particle_count = model.particle_count();
    header.chain_count = model.chain_count;
    header.plane_stride_floats =
        static_cast<std::size_t>(round_up_u64(static_cast<std::uint64_t>(model.particle_count()), 16U));
    header.plane_stride_bytes = header.plane_stride_floats * sizeof(float);
    header.frame_payload_bytes =
        sizeof(PtrajFramePayloadHeader) + frame_plane_count(include_velocities) * header.plane_stride_bytes;
    header.frame_record_total_bytes =
        sizeof(PtrajRecordPrefix) + header.frame_payload_bytes + sizeof(PtrajRecordTrailer);
    header.model_name = model.name;
    header.model_fingerprint_u64 = compute_ptraj_model_fingerprint(model);
    header.forcefield_id = model.forcefield.id;
    header.forcefield_hash = model.forcefield.hash;
    header.forcefield_source = model.forcefield.source_path;
    header.box = model.box;
    header.timestep_fs = timestep_fs;
    header.save_interval_steps = std::max<std::size_t>(1, save_interval_steps);
    header.build = build;
    header.created_at_utc = timestamp_utc_now();
    return finalize_header_region(std::move(header));
}

PtrajWriter::PtrajWriter(
    std::filesystem::path path,
    PtrajHeader header,
    bool append_existing,
    std::size_t next_frame_index,
    std::size_t next_commit_index,
    std::uint64_t previous_commit_offset)
    : path_(std::move(path)),
      header_(std::move(header)),
      plane_buffer_(header_.plane_stride_floats, 0.0F),
      next_frame_index_(next_frame_index),
      next_commit_index_(next_commit_index),
      previous_commit_offset_(previous_commit_offset) {
    const auto parent = path_.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent);
    }

    file_ = open_binary_file(path_, append_existing);
    if (file_ == nullptr) {
        throw std::runtime_error("Unable to open PTRAJ file: " + path_.string());
    }
    if (!append_existing) {
        write_header_region(static_cast<FILE*>(file_), header_, path_);
    } else {
        file_seek(static_cast<FILE*>(file_), 0U, SEEK_END, path_);
    }
}

PtrajWriter::~PtrajWriter() {
    close();
}

void PtrajWriter::write_frame(
    const hpcmd::core::SoAState& state,
    const PtrajFrameMetadata& metadata) {
    if (closed_) {
        throw std::runtime_error("Cannot write to a closed PTRAJ trajectory.");
    }
    if (state.particle_count < header_.particle_count) {
        throw std::runtime_error("PTRAJ state particle count is smaller than header particle count.");
    }

    PtrajFramePayloadHeader frame_header{};
    frame_header.frame_index = next_frame_index_;
    frame_header.iteration = metadata.iteration;
    frame_header.step = metadata.step;
    frame_header.time_ps = metadata.time_ps;
    frame_header.target_temperature_k = metadata.target_temperature_k;
    frame_header.replica_slot = metadata.replica_slot;
    frame_header.temperature_index = metadata.temperature_index;
    frame_header.walker_id = metadata.walker_id;
    frame_header.phase_code = phase_code_from_name(metadata.phase);
    frame_header.particle_count = header_.particle_count;
    frame_header.plane_stride_floats = header_.plane_stride_floats;

    std::uint64_t payload_crc_state =
        crc64_update_raw(0xFFFFFFFFFFFFFFFFULL, &frame_header, sizeof(frame_header));
    auto append_plane_crc = [&](const auto& source) {
        fill_plane_buffer(plane_buffer_, header_.particle_count, source);
        payload_crc_state =
            crc64_update_raw(payload_crc_state, plane_buffer_.data(), header_.plane_stride_bytes);
    };
    append_plane_crc(state.x);
    append_plane_crc(state.y);
    append_plane_crc(state.z);
    if (header_.has_velocities) {
        append_plane_crc(state.vx);
        append_plane_crc(state.vy);
        append_plane_crc(state.vz);
    }

    const std::uint64_t payload_crc = ~payload_crc_state;
    const PtrajRecordPrefix prefix =
        make_prefix(
            kRecordTypeFrame,
            frame_header.phase_code,
            sizeof(PtrajRecordPrefix) + header_.frame_payload_bytes + sizeof(PtrajRecordTrailer),
            header_.frame_payload_bytes,
            frame_header.frame_index,
            payload_crc);
    const PtrajRecordTrailer trailer =
        make_trailer(kRecordTypeFrame, prefix.total_bytes, payload_crc);

    file_write_exact(static_cast<FILE*>(file_), &prefix, sizeof(prefix), path_);
    file_write_exact(static_cast<FILE*>(file_), &frame_header, sizeof(frame_header), path_);
    auto write_plane = [&](const auto& source) {
        fill_plane_buffer(plane_buffer_, header_.particle_count, source);
        file_write_exact(
            static_cast<FILE*>(file_),
            plane_buffer_.data(),
            header_.plane_stride_bytes,
            path_);
    };
    write_plane(state.x);
    write_plane(state.y);
    write_plane(state.z);
    if (header_.has_velocities) {
        write_plane(state.vx);
        write_plane(state.vy);
        write_plane(state.vz);
    }
    file_write_exact(static_cast<FILE*>(file_), &trailer, sizeof(trailer), path_);

    ++next_frame_index_;
}

PtrajCommitMetadata PtrajWriter::write_commit(
    const PtrajCommitMetadata& metadata,
    bool durable_flush) {
    if (closed_) {
        throw std::runtime_error("Cannot write a COMMIT to a closed PTRAJ trajectory.");
    }

    PtrajCommitPayload payload{};
    payload.commit_index = next_commit_index_;
    payload.committed_frame_count = next_frame_index_;
    payload.warmup_steps_completed = metadata.warmup_steps_completed;
    payload.production_steps_completed = metadata.production_steps_completed;
    payload.iterations_completed = metadata.iterations_completed;
    payload.time_ps = metadata.time_ps;
    payload.replica_slot = metadata.replica_slot;
    payload.temperature_index = metadata.temperature_index;
    payload.walker_id = metadata.walker_id;
    payload.target_temperature_k = metadata.target_temperature_k;
    payload.previous_commit_offset = previous_commit_offset_;
    payload.commit_kind = static_cast<std::uint32_t>(metadata.commit_kind);

    const std::uint64_t record_offset = file_tell(static_cast<FILE*>(file_), path_);
    write_fixed_payload_record(
        static_cast<FILE*>(file_),
        path_,
        kRecordTypeCommit,
        payload.commit_kind,
        payload.commit_index,
        payload);
    if (durable_flush) {
        file_flush_durable(static_cast<FILE*>(file_), path_);
    } else {
        file_flush(static_cast<FILE*>(file_), path_);
    }

    PtrajCommitMetadata written = metadata;
    written.commit_index = next_commit_index_;
    written.committed_frame_count = next_frame_index_;
    written.previous_commit_offset = previous_commit_offset_;
    written.record_offset = record_offset;
    written.record_total_bytes =
        sizeof(PtrajRecordPrefix) + sizeof(PtrajCommitPayload) + sizeof(PtrajRecordTrailer);
    previous_commit_offset_ = record_offset;
    ++next_commit_index_;
    return written;
}

void PtrajWriter::close() noexcept {
    if (closed_) {
        return;
    }
    if (file_ != nullptr) {
        std::fclose(static_cast<FILE*>(file_));
        file_ = nullptr;
    }
    closed_ = true;
}

const PtrajHeader& PtrajWriter::header() const noexcept {
    return header_;
}

const std::filesystem::path& PtrajWriter::path() const noexcept {
    return path_;
}

std::size_t PtrajWriter::frame_count() const noexcept {
    return next_frame_index_;
}

std::size_t PtrajWriter::commit_count() const noexcept {
    return next_commit_index_;
}

std::uint64_t PtrajWriter::previous_commit_offset() const noexcept {
    return previous_commit_offset_;
}

PtrajInspectionResult inspect_ptraj(const std::filesystem::path& path) {
    PtrajInspectionResult result;
    result.exists = std::filesystem::exists(path);
    if (!result.exists) {
        return result;
    }

    result.file_size_bytes = file_size_bytes(path);
    result.header = read_ptraj_header_internal(path, &result.payload_begin_offset);

    const std::uint64_t aligned_end =
        result.payload_begin_offset +
        ((result.file_size_bytes - result.payload_begin_offset) / kPtrajRecordAlignmentBytes) *
            kPtrajRecordAlignmentBytes;
    const std::uint64_t first_record_end = result.payload_begin_offset + sizeof(PtrajRecordTrailer);
    const std::uint64_t commit_record_bytes =
        sizeof(PtrajRecordPrefix) + sizeof(PtrajCommitPayload) + sizeof(PtrajRecordTrailer);
    std::ifstream input(path, std::ios::binary);
    if (!input.is_open()) {
        throw std::runtime_error("Unable to open PTRAJ file: " + path.string());
    }
    // Walk back from the end to the newest COMMIT. Records are contiguous, so a complete frame
    // trailer lets the walk jump over the whole frame instead of probing it 64 bytes at a time.
    std::uint64_t record_end = aligned_end;
    while (record_end >= first_record_end) {
        PtrajRecordTrailer trailer{};
        read_pod_at(input, record_end - sizeof(PtrajRecordTrailer), trailer, path);
        if (magic_matches(trailer.magic) && trailer.total_bytes <= record_end - result.payload_begin_offset) {
            if (trailer.record_type == kRecordTypeCommit && trailer.total_bytes >= commit_record_bytes) {
                const std::uint64_t record_offset = record_end - trailer.total_bytes;
                const auto commit =
                    read_commit_record_at(path, record_offset, result.header, result.payload_begin_offset);
                if (commit.has_value()) {
                    result.last_commit = commit;
                    result.last_valid_record_end_offset = record_offset + commit->record_total_bytes;
                    break;
                }
            } else if (trailer.record_type == kRecordTypeFrame &&
                       trailer.total_bytes == result.header.frame_record_total_bytes) {
                // A prefix has the same magic, type and total_bytes fields as a trailer. When the file
                // ends inside a frame, the prefix of that partial frame sits 64 bytes past the end of the
                // previous record and would pass as a trailer, putting every later jump 64 bytes off the
                // record boundaries. Jump only when the record start holds a matching prefix.
                PtrajRecordPrefix prefix{};
                read_pod_at(input, record_end - trailer.total_bytes, prefix, path);
                if (magic_matches(prefix.magic) && verify_prefix_crc(prefix) &&
                    prefix.record_type == kRecordTypeFrame && prefix.total_bytes == trailer.total_bytes &&
                    prefix.payload_crc64 == trailer.payload_crc64) {
                    record_end -= trailer.total_bytes;
                    continue;
                }
            }
        }
        if (record_end < first_record_end + kPtrajRecordAlignmentBytes) {
            break;
        }
        record_end -= kPtrajRecordAlignmentBytes;
    }

    result.recoverable = result.last_commit.has_value();
    result.dirty_tail_bytes =
        result.file_size_bytes -
        (result.last_commit.has_value()
             ? result.last_commit->record_offset + result.last_commit->record_total_bytes
             : result.payload_begin_offset);
    result.clean_close =
        result.last_commit.has_value() &&
        result.last_commit->commit_kind == PtrajCommitKind::kFinalClose &&
        result.dirty_tail_bytes == 0U;
    if (!result.last_commit.has_value()) {
        result.last_valid_record_end_offset = result.payload_begin_offset;
    }
    return result;
}

PtrajRecoveryAction prepare_ptraj_for_resume(
    const std::filesystem::path& path,
    const PtrajResumeExpectation& expected) {
    PtrajRecoveryAction action;
    action.inspection = inspect_ptraj(path);
    if (!action.inspection.exists) {
        // A new file would start at frame 0 and silently lose everything before the restart step.
        if (!resume_progress_is_zero(expected)) {
            throw std::runtime_error(
                "PTRAJ file is missing, but the run resumes after step " +
                std::to_string(expected.warmup_steps_completed + expected.production_steps_completed) +
                ": " + path.string() + ". Restore it, or start a new run in an empty directory.");
        }
        return action;
    }

    if (!action.inspection.last_commit.has_value()) {
        if (resume_progress_is_zero(expected)) {
            action.truncate_to_offset = action.inspection.payload_begin_offset;
            action.next_frame_index = 0U;
            action.next_commit_index = 0U;
            action.previous_commit_offset = 0U;
            // The writer appends at the end of the file: an uncommitted tail must go first.
            if (action.inspection.file_size_bytes != action.truncate_to_offset) {
                resize_file_to(path, action.truncate_to_offset);
                action.truncated = true;
            }
            return action;
        }
        throw std::runtime_error(
            "PTRAJ file has no valid COMMIT to match resume progress: " + path.string());
    }

    std::optional<PtrajCommitMetadata> matched = action.inspection.last_commit;
    while (matched.has_value() && !commit_matches_expected(*matched, expected)) {
        if (matched->previous_commit_offset == 0U) {
            matched.reset();
            break;
        }
        matched = read_commit_record_at(
            path,
            matched->previous_commit_offset,
            action.inspection.header,
            action.inspection.payload_begin_offset);
    }
    if (!matched.has_value()) {
        throw std::runtime_error(
            "No matching PTRAJ COMMIT was found for the requested restart progress: " + path.string());
    }

    action.truncate_to_offset = matched->record_offset + matched->record_total_bytes;
    action.next_frame_index = matched->committed_frame_count;
    action.next_commit_index = matched->commit_index + 1U;
    action.previous_commit_offset = matched->record_offset;
    action.last_frame_step = last_frame_step_before(
        path,
        matched->record_offset,
        action.inspection.payload_begin_offset);
    if (action.truncate_to_offset != action.inspection.file_size_bytes) {
        resize_file_to(path, action.truncate_to_offset);
        action.truncated = true;
    }
    return action;
}

void read_ptraj_frames(
    const std::filesystem::path& path,
    const PtrajFrameCallback& on_frame) {
    const PtrajInspectionResult inspection = inspect_ptraj(path);
    if (!inspection.exists) {
        throw std::runtime_error("PTRAJ file does not exist: " + path.string());
    }

    // Up to the newest COMMIT. Without one the file is still being written, or its run was cut
    // before the first checkpoint: every complete record is read and the cut tail is skipped.
    const bool committed = inspection.last_commit.has_value();
    const std::uint64_t read_limit =
        committed
            ? inspection.last_commit->record_offset + inspection.last_commit->record_total_bytes
            : inspection.file_size_bytes;

    std::ifstream input(path, std::ios::binary);
    if (!input.is_open()) {
        throw std::runtime_error("Unable to open PTRAJ file: " + path.string());
    }

    const std::size_t particle_count = inspection.header.particle_count;
    const std::size_t stride = inspection.header.plane_stride_floats;
    const std::size_t stride_bytes = inspection.header.plane_stride_bytes;
    std::vector<float> scratch(stride, 0.0F);
    const bool has_velocities = inspection.header.has_velocities;
    std::vector<float> x(particle_count, 0.0F);
    std::vector<float> y(particle_count, 0.0F);
    std::vector<float> z(particle_count, 0.0F);
    std::vector<float> vx(has_velocities ? particle_count : 0U, 0.0F);
    std::vector<float> vy(has_velocities ? particle_count : 0U, 0.0F);
    std::vector<float> vz(has_velocities ? particle_count : 0U, 0.0F);

    for (std::uint64_t offset = inspection.payload_begin_offset;
         offset + sizeof(PtrajRecordPrefix) + sizeof(PtrajRecordTrailer) <= read_limit;) {
        PtrajRecordPrefix prefix{};
        read_pod_at(input, offset, prefix, path);
        if (!magic_matches(prefix.magic) || !verify_prefix_crc(prefix)) {
            throw std::runtime_error("PTRAJ record prefix is corrupted: " + path.string());
        }
        if (offset + prefix.total_bytes > read_limit) {
            if (!committed) {
                break;
            }
            throw std::runtime_error("PTRAJ record overruns committed extent: " + path.string());
        }

        if (prefix.record_type == kRecordTypeFrame) {
            if (prefix.payload_bytes != inspection.header.frame_payload_bytes) {
                throw std::runtime_error("PTRAJ frame payload size does not match header: " + path.string());
            }
            PtrajFramePayloadHeader frame_header{};
            read_pod_at(input, offset + sizeof(PtrajRecordPrefix), frame_header, path);
            std::uint64_t payload_crc_state =
                crc64_update_raw(0xFFFFFFFFFFFFFFFFULL, &frame_header, sizeof(frame_header));

            auto read_plane = [&](std::uint64_t plane_offset, std::vector<float>& axis) {
                input.seekg(static_cast<std::streamoff>(plane_offset), std::ios::beg);
                input.read(reinterpret_cast<char*>(scratch.data()), static_cast<std::streamsize>(stride_bytes));
                if (!input) {
                    throw std::runtime_error("PTRAJ plane payload is truncated: " + path.string());
                }
                payload_crc_state = crc64_update_raw(payload_crc_state, scratch.data(), stride_bytes);
                std::copy_n(scratch.begin(), particle_count, axis.begin());
            };

            const std::uint64_t plane_base = offset + sizeof(PtrajRecordPrefix) + sizeof(PtrajFramePayloadHeader);
            read_plane(plane_base + 0U * stride_bytes, x);
            read_plane(plane_base + 1U * stride_bytes, y);
            read_plane(plane_base + 2U * stride_bytes, z);
            if (has_velocities) {
                read_plane(plane_base + 3U * stride_bytes, vx);
                read_plane(plane_base + 4U * stride_bytes, vy);
                read_plane(plane_base + 5U * stride_bytes, vz);
            }

            const std::uint64_t payload_crc = ~payload_crc_state;
            if (payload_crc != prefix.payload_crc64) {
                throw std::runtime_error("PTRAJ frame CRC mismatch: " + path.string());
            }
            PtrajRecordTrailer trailer{};
            read_pod_at(input, offset + prefix.total_bytes - sizeof(PtrajRecordTrailer), trailer, path);
            if (!magic_matches(trailer.magic) ||
                trailer.record_type != prefix.record_type ||
                trailer.total_bytes != prefix.total_bytes ||
                trailer.payload_crc64 != prefix.payload_crc64) {
                throw std::runtime_error("PTRAJ frame trailer mismatch: " + path.string());
            }

            PtrajFrameMetadata metadata;
            metadata.frame_index = static_cast<std::size_t>(frame_header.frame_index);
            metadata.phase = phase_name_from_code(frame_header.phase_code);
            metadata.iteration = static_cast<std::size_t>(frame_header.iteration);
            metadata.step = static_cast<std::size_t>(frame_header.step);
            metadata.time_ps = frame_header.time_ps;
            metadata.replica_slot = static_cast<std::size_t>(frame_header.replica_slot);
            metadata.temperature_index = static_cast<std::size_t>(frame_header.temperature_index);
            metadata.walker_id = static_cast<std::size_t>(frame_header.walker_id);
            metadata.target_temperature_k = frame_header.target_temperature_k;
            if (on_frame) {
                on_frame(metadata, x, y, z, vx, vy, vz);
            }
        } else if (prefix.record_type == kRecordTypeCommit) {
            const auto commit = read_commit_record_at(path, offset, inspection.header, inspection.payload_begin_offset);
            if (!commit.has_value()) {
                throw std::runtime_error("PTRAJ commit record is corrupted: " + path.string());
            }
        } else {
            throw std::runtime_error("Unsupported PTRAJ record type: " + std::to_string(prefix.record_type));
        }

        offset += prefix.total_bytes;
    }
}

}  // namespace hpcmd::io
