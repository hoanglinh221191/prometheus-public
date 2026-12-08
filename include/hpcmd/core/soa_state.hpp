#pragma once

#include <cstddef>

#include "hpcmd/core/version.hpp"
#include "hpcmd/memory/aligned_buffer.hpp"

namespace hpcmd::core {

[[nodiscard]] std::size_t padded_particle_count(std::size_t particle_count);

struct SoAState {
    SoAState() = default;
    SoAState(const SoAState&) = delete;
    SoAState& operator=(const SoAState&) = delete;
    SoAState(SoAState&&) noexcept = default;
    SoAState& operator=(SoAState&&) noexcept = default;

    std::size_t particle_count = 0;
    std::size_t padded_count = 0;

    hpcmd::memory::AlignedBuffer<double, kAlignmentBytes> x;
    hpcmd::memory::AlignedBuffer<double, kAlignmentBytes> y;
    hpcmd::memory::AlignedBuffer<double, kAlignmentBytes> z;
    hpcmd::memory::AlignedBuffer<double, kAlignmentBytes> vx;
    hpcmd::memory::AlignedBuffer<double, kAlignmentBytes> vy;
    hpcmd::memory::AlignedBuffer<double, kAlignmentBytes> vz;
    hpcmd::memory::AlignedBuffer<double, kAlignmentBytes> fx;
    hpcmd::memory::AlignedBuffer<double, kAlignmentBytes> fy;
    hpcmd::memory::AlignedBuffer<double, kAlignmentBytes> fz;

    void resize(std::size_t requested_particles);
    void zero_forces();
    [[nodiscard]] bool is_fully_aligned() const noexcept;
};

}  // namespace hpcmd::core
