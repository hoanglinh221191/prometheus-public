#pragma once

#include <cstddef>

namespace hpcmd::core {

struct Vec3d {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

struct Box {
    Vec3d a{0.0, 0.0, 0.0};
    Vec3d b{0.0, 0.0, 0.0};
    Vec3d c{0.0, 0.0, 0.0};
};

struct Bond {
    std::size_t i = 0;
    std::size_t j = 0;
    double force_constant = 0.0;
    double equilibrium_distance = 0.0;
};

}  // namespace hpcmd::core
