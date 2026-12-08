// Per-frame droplet structure of one PROMETHEUS REMD slot trajectory (.ptraj) in a periodic box.
//
//   droplet traj.ptraj out_prefix window_ps beads_per_chain contact_nm
//
// Chains are clustered by contact: two chains belong to one cluster when any bead pair of them is
// closer than contact_nm (minimum image). The largest cluster is the droplet. Its centre is the
// circular mean of its beads along each axis, which is exact for a compact cluster across the
// periodic boundaries. Per frame: cluster sizes, the droplet's radius of gyration and the bead
// densities near its centre and far from it. Per window: the radial bead-density profile about the
// centre, for all beads and for the beads outside the droplet. Shell volumes are the volumes of the
// points of the box at that minimum-image distance (spheres up to L/2, a grid count beyond).
//
// Duplicate steps (a frame written twice across a resume) are kept once; they are listed on stderr.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <vector>

#include "hpcmd/core/pbc.hpp"
#include "hpcmd/io/ptraj.hpp"

namespace {

struct UnionFind {
    std::vector<int> parent;
    explicit UnionFind(int n) : parent(static_cast<std::size_t>(n)) { std::iota(parent.begin(), parent.end(), 0); }
    int find(int a) {
        while (parent[static_cast<std::size_t>(a)] != a) {
            parent[static_cast<std::size_t>(a)] = parent[static_cast<std::size_t>(parent[static_cast<std::size_t>(a)])];
            a = parent[static_cast<std::size_t>(a)];
        }
        return a;
    }
    void unite(int a, int b) {
        a = find(a);
        b = find(b);
        if (a != b) parent[static_cast<std::size_t>(std::max(a, b))] = std::min(a, b);
    }
};

// Volume of the points of an L x L x L periodic box whose minimum-image distance to a point lies in
// each bin [b * dr, (b + 1) * dr).
std::vector<double> shell_volumes(double box, double dr, int bins) {
    std::vector<double> volume(static_cast<std::size_t>(bins), 0.0);
    const double pi = std::acos(-1.0);
    const double half = 0.5 * box;
    constexpr int kGrid = 320;
    const double h = box / kGrid;
    std::vector<double> counted(static_cast<std::size_t>(bins), 0.0);
    for (int i = 0; i < kGrid; ++i) {
        const double x = -half + (i + 0.5) * h;
        for (int j = 0; j < kGrid; ++j) {
            const double y = -half + (j + 0.5) * h;
            for (int k = 0; k < kGrid; ++k) {
                const double z = -half + (k + 0.5) * h;
                const int b = static_cast<int>(std::sqrt(x * x + y * y + z * z) / dr);
                if (b < bins) counted[static_cast<std::size_t>(b)] += h * h * h;
            }
        }
    }
    for (int b = 0; b < bins; ++b) {
        const double r0 = b * dr, r1 = (b + 1) * dr;
        volume[static_cast<std::size_t>(b)] =
            r1 <= half ? 4.0 / 3.0 * pi * (r1 * r1 * r1 - r0 * r0 * r0) : counted[static_cast<std::size_t>(b)];
    }
    return volume;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 6) {
        std::cerr << "usage: droplet traj.ptraj out_prefix window_ps beads_per_chain contact_nm\n";
        return 2;
    }
    const std::filesystem::path path = argv[1];
    const std::string prefix = argv[2];
    const double window_ps = std::stod(argv[3]);
    const int per_chain = std::stoi(argv[4]);
    const double contact = std::stod(argv[5]);

    const auto inspection = hpcmd::io::inspect_ptraj(path);
    const auto lengths = hpcmd::core::orthorhombic_box_lengths(inspection.header.box);
    if (std::abs(lengths.x - lengths.y) > 1e-9 || std::abs(lengths.x - lengths.z) > 1e-9) {
        std::cerr << "droplet: the box must be cubic\n";
        return 2;
    }
    const double box = lengths.x;
    const double two_pi = 2.0 * std::acos(-1.0);
    constexpr double kDr = 0.5;
    const int bins = static_cast<int>(std::ceil(0.5 * std::sqrt(3.0) * box / kDr));
    const auto volume = shell_volumes(box, kDr, bins);
    const int cells = std::max(3, static_cast<int>(std::floor(box / contact)));
    const double cell = box / cells;
    std::cerr << "box " << box << " nm, " << bins << " shells of " << kDr << " nm, " << cells << "^3 cells of " << cell
              << " nm, contact " << contact << " nm\n";

    std::ofstream frames(prefix + "_frames.csv");
    frames << "step,time_ps,temperature_index,walker_id,largest_chains,second_chains,clusters,free_chains,"
              "rg_largest_nm,rho_r5,rho_r22\n";
    std::map<long, std::vector<double>> sum_all, sum_out;
    std::map<long, int> counts;
    std::set<std::size_t> seen;
    std::size_t dropped = 0;

    std::vector<int> head, next, chain_of;
    std::vector<double> wx, wy, wz, hist_all(static_cast<std::size_t>(bins)), hist_out(static_cast<std::size_t>(bins));
    hpcmd::io::read_ptraj_frames(
        path,
        [&](const hpcmd::io::PtrajFrameMetadata& meta,
            const std::vector<float>& x,
            const std::vector<float>& y,
            const std::vector<float>& z,
            const std::vector<float>&,
            const std::vector<float>&,
            const std::vector<float>&) {
            if (!seen.insert(meta.step).second) {
                ++dropped;
                std::cerr << "duplicate step " << meta.step << " dropped\n";
                return;
            }
            const int n = static_cast<int>(z.size());
            const int chains = n / per_chain;
            if (chains * per_chain != n) {
                throw std::runtime_error("bead count is not a multiple of beads_per_chain");
            }
            wx.resize(static_cast<std::size_t>(n));
            wy.resize(static_cast<std::size_t>(n));
            wz.resize(static_cast<std::size_t>(n));
            head.assign(static_cast<std::size_t>(cells) * cells * cells, -1);
            next.assign(static_cast<std::size_t>(n), -1);
            auto wrap = [&](double v) { return v - box * std::floor(v / box); };
            auto cell_of = [&](double v) { return std::min(cells - 1, static_cast<int>(v / cell)); };
            for (int i = 0; i < n; ++i) {
                wx[static_cast<std::size_t>(i)] = wrap(x[static_cast<std::size_t>(i)]);
                wy[static_cast<std::size_t>(i)] = wrap(y[static_cast<std::size_t>(i)]);
                wz[static_cast<std::size_t>(i)] = wrap(z[static_cast<std::size_t>(i)]);
                const int c = (cell_of(wx[static_cast<std::size_t>(i)]) * cells + cell_of(wy[static_cast<std::size_t>(i)])) * cells +
                              cell_of(wz[static_cast<std::size_t>(i)]);
                next[static_cast<std::size_t>(i)] = head[static_cast<std::size_t>(c)];
                head[static_cast<std::size_t>(c)] = i;
            }

            // Contact clusters of chains.
            UnionFind uf(chains);
            const double c2 = contact * contact;
            for (int cx = 0; cx < cells; ++cx) {
                for (int cy = 0; cy < cells; ++cy) {
                    for (int cz = 0; cz < cells; ++cz) {
                        const int home = (cx * cells + cy) * cells + cz;
                        for (int i = head[static_cast<std::size_t>(home)]; i >= 0; i = next[static_cast<std::size_t>(i)]) {
                            const int ci = i / per_chain;
                            for (int ox = -1; ox <= 1; ++ox) {
                                for (int oy = -1; oy <= 1; ++oy) {
                                    for (int oz = -1; oz <= 1; ++oz) {
                                        const int nc = (((cx + ox + cells) % cells) * cells + (cy + oy + cells) % cells) * cells +
                                                       (cz + oz + cells) % cells;
                                        for (int j = head[static_cast<std::size_t>(nc)]; j >= 0; j = next[static_cast<std::size_t>(j)]) {
                                            const int cj = j / per_chain;
                                            if (j <= i || cj == ci) continue;
                                            double dx = wx[static_cast<std::size_t>(i)] - wx[static_cast<std::size_t>(j)];
                                            double dy = wy[static_cast<std::size_t>(i)] - wy[static_cast<std::size_t>(j)];
                                            double dz = wz[static_cast<std::size_t>(i)] - wz[static_cast<std::size_t>(j)];
                                            dx -= box * std::round(dx / box);
                                            dy -= box * std::round(dy / box);
                                            dz -= box * std::round(dz / box);
                                            if (dx * dx + dy * dy + dz * dz < c2) uf.unite(ci, cj);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            std::map<int, int> size;
            for (int c = 0; c < chains; ++c) ++size[uf.find(c)];
            int largest_root = -1, largest = 0, second = 0, free_chains = 0;
            for (const auto& [root, s] : size) {
                if (s == 1) ++free_chains;
                if (s > largest) {
                    second = largest;
                    largest = s;
                    largest_root = root;
                } else if (s > second) {
                    second = s;
                }
            }

            // Droplet centre: circular mean along each axis over the beads of the largest cluster.
            double cxs = 0, cxc = 0, cys = 0, cyc = 0, czs = 0, czc = 0;
            for (int i = 0; i < n; ++i) {
                if (uf.find(i / per_chain) != largest_root) continue;
                const auto u = static_cast<std::size_t>(i);
                cxc += std::cos(two_pi * wx[u] / box); cxs += std::sin(two_pi * wx[u] / box);
                cyc += std::cos(two_pi * wy[u] / box); cys += std::sin(two_pi * wy[u] / box);
                czc += std::cos(two_pi * wz[u] / box); czs += std::sin(two_pi * wz[u] / box);
            }
            const double ox = std::atan2(cxs, cxc) / two_pi * box;
            const double oy = std::atan2(cys, cyc) / two_pi * box;
            const double oz = std::atan2(czs, czc) / two_pi * box;

            std::fill(hist_all.begin(), hist_all.end(), 0.0);
            std::fill(hist_out.begin(), hist_out.end(), 0.0);
            double rg2 = 0.0;
            int in_largest = 0;
            for (int i = 0; i < n; ++i) {
                const auto u = static_cast<std::size_t>(i);
                double dx = wx[u] - ox, dy = wy[u] - oy, dz = wz[u] - oz;
                dx -= box * std::round(dx / box);
                dy -= box * std::round(dy / box);
                dz -= box * std::round(dz / box);
                const double r2 = dx * dx + dy * dy + dz * dz;
                const int b = std::min(bins - 1, static_cast<int>(std::sqrt(r2) / kDr));
                hist_all[static_cast<std::size_t>(b)] += 1.0;
                if (uf.find(i / per_chain) == largest_root) {
                    rg2 += r2;
                    ++in_largest;
                } else {
                    hist_out[static_cast<std::size_t>(b)] += 1.0;
                }
            }
            double n5 = 0, v5 = 0, n22 = 0, v22 = 0;
            for (int b = 0; b < bins; ++b) {
                const double r0 = b * kDr;
                if (r0 + kDr <= 5.0) { n5 += hist_all[static_cast<std::size_t>(b)]; v5 += volume[static_cast<std::size_t>(b)]; }
                if (r0 >= 22.0) { n22 += hist_all[static_cast<std::size_t>(b)]; v22 += volume[static_cast<std::size_t>(b)]; }
            }
            frames << meta.step << ',' << std::setprecision(10) << meta.time_ps << ',' << meta.temperature_index << ','
                   << meta.walker_id << ',' << largest << ',' << second << ',' << size.size() << ',' << free_chains << ','
                   << std::sqrt(rg2 / std::max(1, in_largest)) << ',' << n5 / v5 << ',' << n22 / v22 << '\n';
            const long w = static_cast<long>(std::floor(meta.time_ps / window_ps));
            auto& acc_all = sum_all[w];
            auto& acc_out = sum_out[w];
            if (acc_all.empty()) {
                acc_all.assign(static_cast<std::size_t>(bins), 0.0);
                acc_out.assign(static_cast<std::size_t>(bins), 0.0);
            }
            for (int b = 0; b < bins; ++b) {
                acc_all[static_cast<std::size_t>(b)] += hist_all[static_cast<std::size_t>(b)] / volume[static_cast<std::size_t>(b)];
                acc_out[static_cast<std::size_t>(b)] += hist_out[static_cast<std::size_t>(b)] / volume[static_cast<std::size_t>(b)];
            }
            ++counts[w];
        });

    std::ofstream prof(prefix + "_profile.csv");
    prof << "window_start_ps,frames,r_nm,shell_volume_nm3,bead_density_nm3,outside_density_nm3\n";
    for (const auto& [w, acc] : sum_all) {
        for (int b = 0; b < bins; ++b) {
            const auto u = static_cast<std::size_t>(b);
            prof << std::setprecision(10) << w * window_ps << ',' << counts[w] << ',' << (b + 0.5) * kDr << ','
                 << volume[u] << ',' << acc[u] / counts[w] << ',' << sum_out[w][u] / counts[w] << '\n';
        }
    }
    std::cerr << "frames kept " << seen.size() << ", duplicates dropped " << dropped << "\n";
    return 0;
}
