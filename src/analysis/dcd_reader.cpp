#include "hpcmd/analysis/dcd_reader.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace hpcmd::analysis {
namespace {

template <typename T>
void read_pod(std::ifstream& input, T& value, const std::filesystem::path& path) {
    input.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!input) {
        throw std::runtime_error("Failed while reading DCD file: " + path.string());
    }
}

[[nodiscard]] std::vector<char> read_record(
    std::ifstream& input,
    const std::filesystem::path& path) {
    std::uint32_t byte_count = 0;
    read_pod(input, byte_count, path);
    std::vector<char> payload(byte_count, '\0');
    if (byte_count != 0) {
        input.read(payload.data(), static_cast<std::streamsize>(payload.size()));
        if (!input) {
            throw std::runtime_error("DCD record payload is truncated: " + path.string());
        }
    }
    std::uint32_t trailer = 0;
    read_pod(input, trailer, path);
    if (trailer != byte_count) {
        throw std::runtime_error("DCD record marker mismatch: " + path.string());
    }
    return payload;
}

[[nodiscard]] std::int32_t read_i32_at(const std::vector<char>& payload, std::size_t offset) {
    std::int32_t value = 0;
    std::memcpy(&value, payload.data() + offset, sizeof(value));
    return value;
}

[[nodiscard]] float read_f32_at(const std::vector<char>& payload, std::size_t offset) {
    float value = 0.0F;
    std::memcpy(&value, payload.data() + offset, sizeof(value));
    return value;
}

[[nodiscard]] DcdHeader read_header_internal(
    std::ifstream& input,
    const std::filesystem::path& path) {
    const auto header_record = read_record(input, path);
    if (header_record.size() != 84U) {
        throw std::runtime_error("Unsupported DCD header size: " + path.string());
    }
    if (std::memcmp(header_record.data(), "CORD", 4) != 0) {
        throw std::runtime_error("DCD file was not created by the supported writer: " + path.string());
    }

    const auto title_record = read_record(input, path);
    if (title_record.size() < sizeof(std::int32_t)) {
        throw std::runtime_error("DCD title record is malformed: " + path.string());
    }

    const auto atom_record = read_record(input, path);
    if (atom_record.size() != sizeof(std::int32_t)) {
        throw std::runtime_error("DCD atom-count record is malformed: " + path.string());
    }

    DcdHeader header;
    header.frame_count = static_cast<std::size_t>(std::max(read_i32_at(header_record, 4), 0));
    header.start_step = static_cast<std::size_t>(std::max(read_i32_at(header_record, 8), 0));
    header.save_interval_steps = static_cast<std::size_t>(std::max(read_i32_at(header_record, 12), 1));
    header.timestep_akma = static_cast<double>(read_f32_at(header_record, 44));
    header.atom_count = static_cast<std::size_t>(std::max(read_i32_at(atom_record, 0), 0));
    if (header.atom_count == 0) {
        throw std::runtime_error("DCD atom-count is zero: " + path.string());
    }
    return header;
}

}  // namespace

DcdHeader read_dcd_header(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input.is_open()) {
        throw std::runtime_error("Unable to open DCD file: " + path.string());
    }
    return read_header_internal(input, path);
}

void read_dcd_frames(
    const std::filesystem::path& path,
    const DcdFrameCallback& on_frame) {
    std::ifstream input(path, std::ios::binary);
    if (!input.is_open()) {
        throw std::runtime_error("Unable to open DCD file: " + path.string());
    }
    const auto header = read_header_internal(input, path);
    std::vector<float> x(header.atom_count, 0.0F);
    std::vector<float> y(header.atom_count, 0.0F);
    std::vector<float> z(header.atom_count, 0.0F);

    std::size_t frame_index = 0;
    while (true) {
        std::uint32_t byte_count = 0;
        input.read(reinterpret_cast<char*>(&byte_count), sizeof(byte_count));
        if (!input) {
            break;
        }
        const std::uint32_t expected_bytes =
            static_cast<std::uint32_t>(header.atom_count * sizeof(float));
        if (byte_count != expected_bytes) {
            throw std::runtime_error("Unexpected DCD frame record size: " + path.string());
        }

        auto read_axis = [&](std::vector<float>& axis, bool first_axis) {
            if (!first_axis) {
                input.read(reinterpret_cast<char*>(&byte_count), sizeof(byte_count));
                if (!input || byte_count != expected_bytes) {
                    throw std::runtime_error("Unexpected DCD axis record size: " + path.string());
                }
            }
            input.read(
                reinterpret_cast<char*>(axis.data()),
                static_cast<std::streamsize>(axis.size() * sizeof(float)));
            if (!input) {
                throw std::runtime_error("DCD axis payload is truncated: " + path.string());
            }
            std::uint32_t trailer = 0;
            read_pod(input, trailer, path);
            if (trailer != expected_bytes) {
                throw std::runtime_error("DCD axis trailer mismatch: " + path.string());
            }
        };

        read_axis(x, true);
        read_axis(y, false);
        read_axis(z, false);

        if (on_frame) {
            on_frame(frame_index, x, y, z);
        }
        ++frame_index;
    }
}

}  // namespace hpcmd::analysis
