// Export what the replica-exchange checks need from a PROMETHEUS REMD output directory:
// per-slot production potential energies (thinned, one row per sampled step, duplicate steps from
// resumes dropped) and per-pair exchange counts, both restricted to a time window.
//
//   remd_export OUT_DIR T0_PS T1_PS THIN PREFIX
// writes PREFIX_energies.csv (time_ps, U_000 ... U_K-1) and PREFIX_exchange.csv
// (pair, T_lower, T_upper, attempts, accepted, mean_exponent).
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "hpcmd/io/pstat.hpp"
#include "hpcmd/remd/exchange.hpp"

int main(int argc, char** argv) {
    if (argc < 6) {
        std::cerr << "usage: remd_export OUT_DIR T0_PS T1_PS THIN PREFIX\n";
        return 2;
    }
    const std::filesystem::path out = argv[1];
    const double t0 = std::stod(argv[2]);
    const double t1 = std::stod(argv[3]);
    const std::size_t thin = std::stoul(argv[4]);
    const std::string prefix = argv[5];

    std::vector<std::filesystem::path> slots;
    for (const auto& entry : std::filesystem::directory_iterator(out)) {
        if (entry.is_directory() && entry.path().filename().string().rfind("replica_", 0) == 0) {
            slots.push_back(entry.path() / "stat.pstat");
        }
    }
    std::sort(slots.begin(), slots.end());
    const std::size_t k = slots.size();

    // step -> energies per slot
    std::map<std::size_t, std::vector<double>> rows;
    std::map<std::size_t, double> times;
    std::size_t dropped = 0;
    for (std::size_t s = 0; s < k; ++s) {
        std::set<std::size_t> seen;
        std::size_t n = 0;
        hpcmd::io::for_each_pstat_thermo_sample(slots[s], [&](const hpcmd::io::PstatThermoSample& rec) {
            const auto& smp = rec.sample;
            if (smp.phase != hpcmd::md::ThermoPhase::kProduction) return;
            if (!seen.insert(smp.step).second) { ++dropped; return; }
            if (smp.time_ps < t0 || smp.time_ps >= t1) return;
            if ((n++ % thin) != 0) return;
            auto& row = rows[smp.step];
            if (row.empty()) row.assign(k, std::numeric_limits<double>::quiet_NaN());
            row[s] = smp.potential_energy_kjmol;
            times[smp.step] = smp.time_ps;
        });
        std::cerr << slots[s].parent_path().filename().string() << ": " << n << " samples in window\n";
    }
    std::ofstream e(prefix + "_energies.csv");
    e << "time_ps";
    for (std::size_t s = 0; s < k; ++s) e << ",U_" << std::setw(3) << std::setfill('0') << s;
    e << std::setfill(' ') << '\n';
    std::size_t complete = 0;
    for (const auto& [step, row] : rows) {
        bool ok = true;
        for (double v : row) ok = ok && v == v;
        if (!ok) continue;
        ++complete;
        e << std::setprecision(10) << times[step];
        for (double v : row) e << ',' << std::setprecision(10) << v;
        e << '\n';
    }
    std::cerr << "rows written " << complete << ", duplicate steps dropped " << dropped << "\n";

    // exchange attempts in the window (iteration end time from the attempt's temperatures is not
    // stored, so the window is mapped through the thermo samples: iteration -> time)
    std::map<std::size_t, double> iter_time;
    hpcmd::io::for_each_pstat_thermo_sample(slots[0], [&](const hpcmd::io::PstatThermoSample& rec) {
        if (rec.sample.phase == hpcmd::md::ThermoPhase::kProduction) iter_time[rec.sample.iteration] = rec.sample.time_ps;
    });
    struct Pair { double tl = 0, tu = 0; std::size_t att = 0, acc = 0; double expo = 0; };
    std::map<std::size_t, Pair> pairs;
    std::size_t outside = 0;
    hpcmd::io::for_each_pstat_exchange_attempt(out / "remd_global.pstat", [&](const hpcmd::remd::ExchangeAttempt& a) {
        auto it = iter_time.lower_bound(a.iteration);
        if (it == iter_time.end()) { ++outside; return; }
        if (it->second < t0 || it->second >= t1) { ++outside; return; }
        auto& p = pairs[a.lower_temperature_index];
        p.tl = a.lower_temperature_k; p.tu = a.upper_temperature_k;
        ++p.att; if (a.decision.accepted) ++p.acc;
        p.expo += a.decision.exponent;
    });
    std::ofstream x(prefix + "_exchange.csv");
    x << "pair,T_lower,T_upper,attempts,accepted,mean_exponent\n";
    for (const auto& [i, p] : pairs) {
        x << i << ',' << std::setprecision(8) << p.tl << ',' << p.tu << ',' << p.att << ',' << p.acc << ','
          << (p.att ? p.expo / static_cast<double>(p.att) : 0.0) << '\n';
    }
    std::cerr << "exchange pairs " << pairs.size() << ", attempts outside the window " << outside << "\n";
    return 0;
}
