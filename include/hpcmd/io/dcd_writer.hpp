#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>

#include "hpcmd/core/soa_state.hpp"

namespace hpcmd::io {

class DcdWriter {
public:
    DcdWriter(
        std::filesystem::path path,
        std::size_t atom_count,
        double timestep_fs,
        std::size_t save_interval_steps,
        std::size_t start_step = 0,
        std::string title = "PROMETHEUS single-replica MD");

    DcdWriter(const DcdWriter&) = delete;
    DcdWriter& operator=(const DcdWriter&) = delete;
    DcdWriter(DcdWriter&&) = delete;
    DcdWriter& operator=(DcdWriter&&) = delete;

    ~DcdWriter();

    void write_frame(const hpcmd::core::SoAState& state);
    void flush_checkpoint();
    void close();

    [[nodiscard]] std::size_t frame_count() const noexcept;
    [[nodiscard]] const std::filesystem::path& path() const noexcept;

private:
    void write_header();
    void patch_frame_count();
    void write_record(const void* data, std::uint32_t byte_count);
    static double fs_to_akma(double timestep_fs) noexcept;

    std::filesystem::path path_{};
    std::ofstream stream_{};
    std::size_t atom_count_ = 0;
    std::size_t save_interval_steps_ = 1;
    std::size_t start_step_ = 0;
    std::size_t frame_count_ = 0;
    float timestep_akma_ = 0.0F;
    std::string title_{};
    bool closed_ = false;
};

}  // namespace hpcmd::io
