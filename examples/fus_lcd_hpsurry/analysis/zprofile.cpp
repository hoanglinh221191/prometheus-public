// Per-frame z structure of one PROMETHEUS REMD slot trajectory (.ptraj).
//
//   zprofile traj.ptraj out_prefix window_ps
//
// Each frame is centred on the circular centre of mass along z, so a drifting slab is not smeared
// by time averaging. Per frame it writes the order parameter |<exp(2 pi i z / Lz)>|; N times its
// square is S(q_min) at q_min = 2 pi / Lz, which needs no centring. Per window it writes the
// centred bead-density profile.
//
// Engine builds up to f7150a4 write the resume step twice per slot on every REMD resume (fixed in
// 8f54fa3). Only the first frame of each step is kept; the dropped steps are listed on stderr.
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "hpcmd/core/pbc.hpp"
#include "hpcmd/io/ptraj.hpp"

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: zprofile traj.ptraj out_prefix window_ps\n";
        return 2;
    }
    const std::filesystem::path path = argv[1];
    const std::string prefix = argv[2];
    const double window_ps = std::stod(argv[3]);

    const auto inspection = hpcmd::io::inspect_ptraj(path);
    const auto lengths = hpcmd::core::orthorhombic_box_lengths(inspection.header.box);
    const double lz = lengths.z;
    const double area = lengths.x * lengths.y;
    constexpr double kBin = 1.0;
    const int bins = static_cast<int>(std::floor(lz / kBin));
    const double bw = lz / bins;
    const double two_pi = 2.0 * std::acos(-1.0);
    std::cerr << "box " << lengths.x << " " << lengths.y << " " << lz << " bins " << bins << "\n";

    std::ofstream frames(prefix + "_frames.csv");
    frames << "step,time_ps,temperature_index,walker_id,center_z_nm,order_param,rho_core,rho_far,"
              "frac_in_core10nm\n";
    std::map<long, std::vector<double>> sums;
    std::map<long, int> counts;
    std::set<std::size_t> seen;
    std::size_t dropped = 0;

    std::vector<double> hist(bins);
    hpcmd::io::read_ptraj_frames(
        path,
        [&](const hpcmd::io::PtrajFrameMetadata& meta,
            const std::vector<float>&,
            const std::vector<float>&,
            const std::vector<float>& z,
            const std::vector<float>&,
            const std::vector<float>&,
            const std::vector<float>&) {
            if (!seen.insert(meta.step).second) {
                ++dropped;
                std::cerr << "duplicate step " << meta.step << " dropped\n";
                return;
            }
            const std::size_t n = z.size();
            double c = 0.0, s = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                const double th = two_pi * z[i] / lz;
                c += std::cos(th);
                s += std::sin(th);
            }
            const double order = std::sqrt(c * c + s * s) / static_cast<double>(n);
            double center = std::atan2(s, c) / two_pi * lz;
            if (center < 0) center += lz;
            std::fill(hist.begin(), hist.end(), 0.0);
            std::size_t core = 0;
            for (std::size_t i = 0; i < n; ++i) {
                double dz = z[i] - center;
                dz -= lz * std::round(dz / lz);
                if (std::abs(dz) < 5.0) ++core;
                int b = static_cast<int>(std::floor((dz + 0.5 * lz) / bw));
                if (b < 0) b = 0;
                if (b >= bins) b = bins - 1;
                hist[b] += 1.0;
            }
            double rho_core = 0.0, rho_far = 0.0;
            int n_core = 0, n_far = 0;
            for (int b = 0; b < bins; ++b) {
                const double zc = -0.5 * lz + (b + 0.5) * bw;
                const double rho = hist[b] / (area * bw);
                if (std::abs(zc) < 5.0) { rho_core += rho; ++n_core; }
                if (std::abs(zc) > 20.0) { rho_far += rho; ++n_far; }
            }
            rho_core /= std::max(1, n_core);
            rho_far /= std::max(1, n_far);
            frames << meta.step << ',' << std::setprecision(10) << meta.time_ps << ','
                   << meta.temperature_index << ',' << meta.walker_id << ',' << center << ',' << order
                   << ',' << rho_core << ',' << rho_far << ','
                   << static_cast<double>(core) / static_cast<double>(n) << '\n';
            const long w = static_cast<long>(std::floor(meta.time_ps / window_ps));
            auto& acc = sums[w];
            if (acc.empty()) acc.assign(bins, 0.0);
            for (int b = 0; b < bins; ++b) acc[b] += hist[b] / (area * bw);
            ++counts[w];
        });

    std::ofstream prof(prefix + "_profile.csv");
    prof << "window_start_ps,frames,dz_nm,bead_density_nm3\n";
    for (const auto& [w, acc] : sums) {
        for (int b = 0; b < bins; ++b) {
            prof << std::setprecision(10) << w * window_ps << ',' << counts[w] << ','
                 << (-0.5 * lz + (b + 0.5) * bw) << ',' << acc[b] / counts[w] << '\n';
        }
    }
    std::cerr << "frames kept " << seen.size() << ", duplicates dropped " << dropped << "\n";
    return 0;
}
