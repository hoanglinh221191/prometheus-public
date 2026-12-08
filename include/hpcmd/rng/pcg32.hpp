#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <utility>

namespace hpcmd::rng {

class Pcg32 {
public:
    Pcg32() {
        seed(0x853C49E6748FEA9BULL, 0xDA3E39CB94B95BDBULL);
    }

    Pcg32(std::uint64_t initstate, std::uint64_t initseq) {
        seed(initstate, initseq);
    }

    void seed(std::uint64_t initstate, std::uint64_t initseq) {
        state_ = 0U;
        increment_ = (initseq << 1U) | 1U;
        static_cast<void>(next_u32());
        state_ += initstate;
        static_cast<void>(next_u32());
    }

    [[nodiscard]] std::uint32_t next_u32() noexcept {
        const std::uint64_t oldstate = state_;
        state_ = oldstate * 6364136223846793005ULL + increment_;
        const std::uint32_t xorshifted =
            static_cast<std::uint32_t>(((oldstate >> 18U) ^ oldstate) >> 27U);
        const std::uint32_t rot = static_cast<std::uint32_t>(oldstate >> 59U);
        return (xorshifted >> rot) | (xorshifted << ((-rot) & 31U));
    }

    [[nodiscard]] double next_unit_double() noexcept {
        constexpr double scale =
            1.0 / (static_cast<double>(std::numeric_limits<std::uint32_t>::max()) + 1.0);
        return static_cast<double>(next_u32()) * scale;
    }

    [[nodiscard]] std::pair<double, double> next_normal_pair() noexcept {
        double u1 = next_unit_double();
        const double u2 = next_unit_double();

        // A zero draw stands for the bin [0, 2^-32): use its midpoint. DBL_MIN gave a 37.6 sigma
        // variate about once per 4e9 draws; the midpoint gives 6.8 sigma, inside the sampled range.
        if (u1 <= 0.0) {
            u1 = 0.5 / (static_cast<double>(std::numeric_limits<std::uint32_t>::max()) + 1.0);
        }

        const double radius = std::sqrt(-2.0 * std::log(u1));
        const double angle = 2.0 * std::numbers::pi_v<double> * u2;
        return {radius * std::cos(angle), radius * std::sin(angle)};
    }

    [[nodiscard]] std::uint64_t state() const noexcept {
        return state_;
    }

    [[nodiscard]] std::uint64_t stream() const noexcept {
        return increment_;
    }

    void restore_state(std::uint64_t raw_state, std::uint64_t raw_stream) noexcept {
        state_ = raw_state;
        increment_ = raw_stream | 1ULL;
    }

private:
    std::uint64_t state_ = 0U;
    std::uint64_t increment_ = 0U;
};

}  // namespace hpcmd::rng
