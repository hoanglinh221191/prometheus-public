// Write the last frame of one REMD slot trajectory as CSV for illustrations: chains made whole along
// their bonds, the slab centred at Lz/2 (circular mean of z over all beads), each chain's centre of mass
// wrapped into the box.
//
//   dump_frame traj.ptraj out.csv
// columns: chain, bead, x, y, z (nm); first line comment with the box and frame time.
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

#include "hpcmd/core/pbc.hpp"
#include "hpcmd/io/ptraj.hpp"

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: dump_frame traj.ptraj out.csv\n";
        return 2;
    }
    const auto inspection = hpcmd::io::inspect_ptraj(argv[1]);
    const auto box = hpcmd::core::orthorhombic_box_lengths(inspection.header.box);
    const std::size_t chains = inspection.header.chain_count;
    std::vector<float> X, Y, Z;
    double time_ps = 0.0;
    hpcmd::io::read_ptraj_frames(argv[1], [&](const hpcmd::io::PtrajFrameMetadata& m, const std::vector<float>& x,
                                              const std::vector<float>& y, const std::vector<float>& z,
                                              const std::vector<float>&, const std::vector<float>&,
                                              const std::vector<float>&) {
        X = x; Y = y; Z = z; time_ps = m.time_ps;
    });
    const std::size_t n = X.size(), per = n / chains;
    const double L[3] = {box.x, box.y, box.z};
    std::vector<double> p[3] = {std::vector<double>(X.begin(), X.end()), std::vector<double>(Y.begin(), Y.end()),
                                std::vector<double>(Z.begin(), Z.end())};
    // whole chains
    for (std::size_t c = 0; c < chains; ++c) {
        for (std::size_t i = c * per + 1; i < (c + 1) * per; ++i) {
            for (int d = 0; d < 3; ++d) {
                double dd = p[d][i] - p[d][i - 1];
                p[d][i] -= L[d] * std::round(dd / L[d]);
            }
        }
    }
    // slab centre from the circular mean of z
    const double two_pi = 2.0 * std::acos(-1.0);
    double cs = 0, sn = 0;
    for (std::size_t i = 0; i < n; ++i) { cs += std::cos(two_pi * Z[i] / L[2]); sn += std::sin(two_pi * Z[i] / L[2]); }
    const double zc = std::atan2(sn, cs) / two_pi * L[2];
    const double shift[3] = {0.0, 0.0, 0.5 * L[2] - zc};
    std::ofstream out(argv[2]);
    out << "# box " << L[0] << ' ' << L[1] << ' ' << L[2] << " time_ps " << std::setprecision(10) << time_ps << '\n';
    out << "chain,bead,x,y,z\n";
    for (std::size_t c = 0; c < chains; ++c) {
        double com[3] = {0, 0, 0};
        for (std::size_t i = c * per; i < (c + 1) * per; ++i)
            for (int d = 0; d < 3; ++d) com[d] += p[d][i] + shift[d];
        double off[3];
        for (int d = 0; d < 3; ++d) { com[d] /= per; off[d] = -L[d] * std::floor(com[d] / L[d]); }
        for (std::size_t i = c * per; i < (c + 1) * per; ++i) {
            out << c << ',' << i - c * per;
            for (int d = 0; d < 3; ++d) out << ',' << std::setprecision(6) << p[d][i] + shift[d] + off[d];
            out << '\n';
        }
    }
    std::cerr << "frame at " << time_ps << " ps, " << chains << " chains of " << per << " beads\n";
    return 0;
}
