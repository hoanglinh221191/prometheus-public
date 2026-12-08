#include "hpcmd/md/finite_checks.hpp"

#include <cmath>
#include <sstream>

namespace hpcmd::md {

FiniteCheckResult check_state_finite(
    const hpcmd::core::Model& model,
    const hpcmd::core::SoAState& state) {
    const std::size_t count = model.particle_count();
    for (std::size_t i = 0; i < count; ++i) {
        const double values[] = {
            state.x[i], state.y[i], state.z[i],
            state.vx[i], state.vy[i], state.vz[i],
            state.fx[i], state.fy[i], state.fz[i],
        };
        for (const double value : values) {
            if (!std::isfinite(value)) {
                std::ostringstream stream;
                stream << "Non-finite state detected at particle " << i;
                return FiniteCheckResult{false, stream.str()};
            }
        }
    }
    return FiniteCheckResult{};
}

}  // namespace hpcmd::md
