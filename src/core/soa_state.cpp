#include "hpcmd/core/soa_state.hpp"

#include <algorithm>

namespace hpcmd::core {

std::size_t padded_particle_count(std::size_t particle_count) {
    const std::size_t remainder = particle_count % kMaxSimdDoubleLaneCount;
    if (remainder == 0) {
        return particle_count;
    }
    return particle_count + (kMaxSimdDoubleLaneCount - remainder);
}

void SoAState::resize(std::size_t requested_particles) {
    particle_count = requested_particles;
    padded_count = padded_particle_count(requested_particles);

    x.resize(padded_count);
    y.resize(padded_count);
    z.resize(padded_count);
    vx.resize(padded_count);
    vy.resize(padded_count);
    vz.resize(padded_count);
    fx.resize(padded_count);
    fy.resize(padded_count);
    fz.resize(padded_count);
}

void SoAState::zero_forces() {
    std::fill_n(fx.data(), padded_count, 0.0);
    std::fill_n(fy.data(), padded_count, 0.0);
    std::fill_n(fz.data(), padded_count, 0.0);
}

bool SoAState::is_fully_aligned() const noexcept {
    using hpcmd::memory::is_aligned;
    return is_aligned<kAlignmentBytes>(x.data()) &&
           is_aligned<kAlignmentBytes>(y.data()) &&
           is_aligned<kAlignmentBytes>(z.data()) &&
           is_aligned<kAlignmentBytes>(vx.data()) &&
           is_aligned<kAlignmentBytes>(vy.data()) &&
           is_aligned<kAlignmentBytes>(vz.data()) &&
           is_aligned<kAlignmentBytes>(fx.data()) &&
           is_aligned<kAlignmentBytes>(fy.data()) &&
           is_aligned<kAlignmentBytes>(fz.data());
}

}  // namespace hpcmd::core
