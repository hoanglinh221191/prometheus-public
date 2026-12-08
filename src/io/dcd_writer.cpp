#include "hpcmd/io/dcd_writer.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace hpcmd::io {
namespace {

void write_i32(char* destination, std::int32_t value) {
    std::memcpy(destination, &value, sizeof(value));
}

void write_f32(char* destination, float value) {
    std::memcpy(destination, &value, sizeof(value));
}

[[nodiscard]] std::string make_title_line(std::string text) {
    if (text.size() > 80) {
        text.resize(80);
    }
    if (text.size() < 80) {
        text.append(80 - text.size(), ' ');
    }
    return text;
}

}  // namespace

DcdWriter::DcdWriter(
    std::filesystem::path path,
    std::size_t atom_count,
    double timestep_fs,
    std::size_t save_interval_steps,
    std::size_t start_step,
    std::string title)
    : path_(std::move(path)),
      atom_count_(atom_count),
      save_interval_steps_(std::max<std::size_t>(1, save_interval_steps)),
      start_step_(start_step),
      timestep_akma_(static_cast<float>(fs_to_akma(timestep_fs))),
      title_(std::move(title)) {
    if (atom_count_ == 0) {
        throw std::runtime_error("DCD writer requires at least one atom.");
    }

    const auto parent = path_.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent);
    }

    stream_.open(path_, std::ios::binary | std::ios::out | std::ios::trunc);
    if (!stream_.is_open()) {
        throw std::runtime_error("Unable to open DCD trajectory file: " + path_.string());
    }

    write_header();
}

DcdWriter::~DcdWriter() {
    try {
        close();
    } catch (...) {
    }
}

void DcdWriter::write_frame(const hpcmd::core::SoAState& state) {
    if (closed_) {
        throw std::runtime_error("Cannot write to a closed DCD trajectory.");
    }
    if (state.particle_count < atom_count_) {
        throw std::runtime_error("DCD frame particle count is smaller than header atom count.");
    }

    const std::uint32_t record_bytes =
        static_cast<std::uint32_t>(atom_count_ * sizeof(float));
    std::vector<float> frame(atom_count_);

    for (std::size_t i = 0; i < atom_count_; ++i) {
        frame[i] = static_cast<float>(state.x[i]);
    }
    write_record(frame.data(), record_bytes);

    for (std::size_t i = 0; i < atom_count_; ++i) {
        frame[i] = static_cast<float>(state.y[i]);
    }
    write_record(frame.data(), record_bytes);

    for (std::size_t i = 0; i < atom_count_; ++i) {
        frame[i] = static_cast<float>(state.z[i]);
    }
    write_record(frame.data(), record_bytes);

    ++frame_count_;
}

void DcdWriter::flush_checkpoint() {
    if (closed_) {
        return;
    }
    stream_.flush();
    if (!stream_) {
        throw std::runtime_error("Failed while flushing DCD trajectory: " + path_.string());
    }

    const auto position = stream_.tellp();
    if (position < 0) {
        throw std::runtime_error("Failed while checkpointing DCD trajectory: " + path_.string());
    }

    const std::int32_t frame_count_i32 = static_cast<std::int32_t>(frame_count_);
    stream_.seekp(8, std::ios::beg);
    stream_.write(
        reinterpret_cast<const char*>(&frame_count_i32),
        sizeof(frame_count_i32));
    stream_.seekp(position, std::ios::beg);
    stream_.flush();
    if (!stream_) {
        throw std::runtime_error("Failed while checkpointing DCD trajectory: " + path_.string());
    }
}

void DcdWriter::close() {
    if (closed_) {
        return;
    }

    if (stream_.is_open()) {
        flush_checkpoint();
        stream_.close();
    }
    closed_ = true;
}

std::size_t DcdWriter::frame_count() const noexcept {
    return frame_count_;
}

const std::filesystem::path& DcdWriter::path() const noexcept {
    return path_;
}

void DcdWriter::write_header() {
    std::array<char, 84> header{};
    std::memcpy(header.data(), "CORD", 4);
    write_i32(header.data() + 4, 0);
    write_i32(
        header.data() + 8,
        static_cast<std::int32_t>(std::min<std::size_t>(
            start_step_,
            static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))));
    write_i32(
        header.data() + 12,
        static_cast<std::int32_t>(std::min<std::size_t>(
            save_interval_steps_,
            static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))));
    write_i32(header.data() + 16, 0);
    write_i32(header.data() + 40, 0);
    write_f32(header.data() + 44, timestep_akma_);
    write_i32(header.data() + 48, 0);
    write_i32(header.data() + 80, 24);

    write_record(header.data(), static_cast<std::uint32_t>(header.size()));

    const std::int32_t title_count = 2;
    std::string line_one = make_title_line("Created by PROMETHEUS");
    std::string line_two = make_title_line(title_);
    std::vector<char> title_block(sizeof(std::int32_t) + 160U, '\0');
    write_i32(title_block.data(), title_count);
    std::memcpy(title_block.data() + sizeof(std::int32_t), line_one.data(), line_one.size());
    std::memcpy(
        title_block.data() + sizeof(std::int32_t) + 80,
        line_two.data(),
        line_two.size());
    write_record(
        title_block.data(),
        static_cast<std::uint32_t>(title_block.size()));

    const std::int32_t atom_count_i32 = static_cast<std::int32_t>(atom_count_);
    write_record(&atom_count_i32, sizeof(atom_count_i32));
}

void DcdWriter::patch_frame_count() {
    std::fstream patch_stream(path_, std::ios::binary | std::ios::in | std::ios::out);
    if (!patch_stream.is_open()) {
        throw std::runtime_error("Unable to reopen DCD trajectory for header patch: " + path_.string());
    }

    const std::int32_t frame_count_i32 = static_cast<std::int32_t>(frame_count_);
    patch_stream.seekp(8, std::ios::beg);
    patch_stream.write(
        reinterpret_cast<const char*>(&frame_count_i32),
        sizeof(frame_count_i32));
}

void DcdWriter::write_record(const void* data, std::uint32_t byte_count) {
    stream_.write(reinterpret_cast<const char*>(&byte_count), sizeof(byte_count));
    stream_.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(byte_count));
    stream_.write(reinterpret_cast<const char*>(&byte_count), sizeof(byte_count));
    if (!stream_) {
        throw std::runtime_error("Failed while writing DCD trajectory: " + path_.string());
    }
}

double DcdWriter::fs_to_akma(double timestep_fs) noexcept {
    constexpr double kAkmaPerPs = 20.45482949774598;
    return timestep_fs * 0.001 * kAkmaPerPs;
}

}  // namespace hpcmd::io
