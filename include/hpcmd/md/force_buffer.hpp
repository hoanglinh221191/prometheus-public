#pragma once

namespace hpcmd::md {

struct ForceBufferView {
    double* fx = nullptr;
    double* fy = nullptr;
    double* fz = nullptr;
};

}  // namespace hpcmd::md
