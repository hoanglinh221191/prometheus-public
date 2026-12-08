#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <chrono>
#include <thread>
#include <filesystem>
#include <fstream>
#include <array>
#include <bit>
#include <iomanip>
#include <limits>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#include "hpcmd/app/arguments.hpp"
#include "hpcmd/app/cli.hpp"
#include "hpcmd/app/memory_guard.hpp"
#include "hpcmd/app/prometheus_logger.hpp"
#include "hpcmd/app/resource_tracker.hpp"
#include "hpcmd/analysis/analyze.hpp"
#include "hpcmd/analysis/mbar.hpp"
#include "hpcmd/core/cpu_features.hpp"
#include "hpcmd/core/model.hpp"
#include "hpcmd/core/pbc.hpp"
#include "hpcmd/core/sha256.hpp"
#include "hpcmd/core/soa_state.hpp"
#include "hpcmd/core/version.hpp"
#include "hpcmd/exec/jthread_executor.hpp"
#include "hpcmd/exec/placement.hpp"
#include "hpcmd/exec/replica_plan.hpp"
#include "hpcmd/fe/alchemical.hpp"
#include "hpcmd/init/forcefield_params.hpp"
#include "hpcmd/init/model_init.hpp"
#include "hpcmd/interop/openmm_bridge.hpp"
#include "hpcmd/interop/trajectory_export.hpp"
#include "hpcmd/io/dcd_writer.hpp"
#include "hpcmd/io/model_io.hpp"
#include "hpcmd/io/atomic_file.hpp"
#include "hpcmd/io/pstat.hpp"
#include "hpcmd/io/ptraj.hpp"
#include "hpcmd/io/restart_io.hpp"
#include "hpcmd/memory/aligned_buffer.hpp"
#include "hpcmd/md/alchemical_forces.hpp"
#include "hpcmd/md/abf.hpp"
#include "hpcmd/md/bond_forces.hpp"
#include "hpcmd/md/cv.hpp"
#include "hpcmd/md/debye_forces.hpp"
#include "hpcmd/md/debye_exp_lut.hpp"
#include "hpcmd/md/force_registry.hpp"
#include "hpcmd/md/hps_debye_fused_forces.hpp"
#include "hpcmd/md/langevin_integrator.hpp"
#include "hpcmd/md/minimizer.hpp"
#include "hpcmd/md/native_pair_evaluator.hpp"
#include "hpcmd/md/pair_enumerator.hpp"
#include "hpcmd/md/preview_runner.hpp"
#include "hpcmd/md/scaffold_forces.hpp"
#include "hpcmd/remd/exchange.hpp"
#include "hpcmd/remd/remd_manifest.hpp"
#include "hpcmd/remd/remd_runner.hpp"
#include "hpcmd/rng/pcg32.hpp"

namespace {

void expect(bool condition, std::string_view message) {
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

[[nodiscard]] std::filesystem::path unique_smoke_path(std::string_view prefix) {
    return std::filesystem::path("out") / std::filesystem::path(prefix) /
           ("case_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
}

[[nodiscard]] std::filesystem::path smoke_output_path(std::string_view name) {
    return std::filesystem::path("out") / std::filesystem::path(name);
}

hpcmd::core::Model build_two_particle_bond_model() {
    hpcmd::core::Model model;
    model.name = "bond_test";
    model.box.a = {5.0, 0.0, 0.0};
    model.box.b = {0.0, 5.0, 0.0};
    model.box.c = {0.0, 0.0, 5.0};
    model.chain_count = 1;
    model.chain_offsets = {0, 2};
    model.particles.resize(2);
    model.initial_state.resize(2);

    model.particles.mass[0] = 100.0;
    model.particles.mass[1] = 100.0;
    model.particles.mass[2] = 0.0;
    model.particles.mass[3] = 0.0;

    model.initial_state.x[0] = 0.0;
    model.initial_state.y[0] = 0.0;
    model.initial_state.z[0] = 0.0;
    model.initial_state.x[1] = 1.1;
    model.initial_state.y[1] = 0.0;
    model.initial_state.z[1] = 0.0;

    model.initial_state.vx[0] = 0.0;
    model.initial_state.vy[0] = 0.0;
    model.initial_state.vz[0] = 0.0;
    model.initial_state.vx[1] = 0.0;
    model.initial_state.vy[1] = 0.0;
    model.initial_state.vz[1] = 0.0;

    model.initial_state.x[2] = 0.0;
    model.initial_state.y[2] = 0.0;
    model.initial_state.z[2] = 0.0;
    model.initial_state.x[3] = 0.0;
    model.initial_state.y[3] = 0.0;
    model.initial_state.z[3] = 0.0;

    model.bonds.push_back(hpcmd::core::Bond{0, 1, 100.0, 1.0});
    return model;
}

hpcmd::core::Model build_four_particle_hps_model() {
    hpcmd::core::Model model;
    model.name = "hps_test";
    model.box.a = {5.0, 0.0, 0.0};
    model.box.b = {0.0, 5.0, 0.0};
    model.box.c = {0.0, 0.0, 5.0};
    model.chain_count = 1;
    model.chain_offsets = {0, 4};
    model.particles.resize(4);
    model.initial_state.resize(4);

    for (std::size_t i = 0; i < model.initial_state.padded_count; ++i) {
        model.particles.mass[i] = (i < 4) ? 100.0 : 0.0;
        model.particles.sigma[i] = (i < 4) ? 0.6 : 0.0;
        model.particles.hydropathy[i] = (i < 4) ? 0.5 : 0.0;
        model.particles.charge[i] = 0.0;

        model.initial_state.x[i] = 0.0;
        model.initial_state.y[i] = 0.0;
        model.initial_state.z[i] = 0.0;
        model.initial_state.vx[i] = 0.0;
        model.initial_state.vy[i] = 0.0;
        model.initial_state.vz[i] = 0.0;
    }

    model.initial_state.x[0] = 0.0;
    model.initial_state.x[1] = 0.5;
    model.initial_state.x[2] = 1.0;
    model.initial_state.x[3] = 1.5;
    model.bonds.push_back(hpcmd::core::Bond{0, 1, 100.0, 0.5});
    model.bonds.push_back(hpcmd::core::Bond{1, 2, 100.0, 0.5});
    model.bonds.push_back(hpcmd::core::Bond{2, 3, 100.0, 0.5});
    return model;
}

hpcmd::core::Model build_four_particle_debye_model() {
    hpcmd::core::Model model = build_four_particle_hps_model();
    model.name = "debye_test";
    for (std::size_t i = 0; i < model.initial_state.padded_count; ++i) {
        model.particles.charge[i] = 0.0;
    }
    model.particles.charge[0] = 1.0;
    model.particles.charge[3] = -1.0;
    return model;
}

hpcmd::core::Model build_minimizable_two_chain_model() {
    hpcmd::core::Model model;
    model.name = "minimizer_test";
    model.box.a = {5.0, 0.0, 0.0};
    model.box.b = {0.0, 5.0, 0.0};
    model.box.c = {0.0, 0.0, 5.0};
    model.chain_count = 2;
    model.chain_offsets = {0, 2, 4};
    model.species.push_back({"minimizer_species", "AG"});
    model.chain_species = {0, 0};
    model.particles.resize(4);
    model.initial_state.resize(4);

    for (std::size_t i = 0; i < model.initial_state.padded_count; ++i) {
        model.particles.mass[i] = (i < 4) ? 100.0 : 0.0;
        model.particles.sigma[i] = (i < 4) ? 0.6 : 0.0;
        model.particles.hydropathy[i] = (i < 4) ? 0.5 : 0.0;
        model.particles.charge[i] = 0.0;

        model.initial_state.x[i] = 0.0;
        model.initial_state.y[i] = 0.0;
        model.initial_state.z[i] = 0.0;
        model.initial_state.vx[i] = 0.0;
        model.initial_state.vy[i] = 0.0;
        model.initial_state.vz[i] = 0.0;
    }

    model.initial_state.x[0] = 0.0;
    model.initial_state.x[1] = 0.5;
    model.initial_state.x[2] = 0.65;
    model.initial_state.x[3] = 1.15;
    model.bonds.push_back(hpcmd::core::Bond{0, 1, 100.0, 0.5});
    model.bonds.push_back(hpcmd::core::Bond{2, 3, 100.0, 0.5});
    return model;
}

// Random charge-rich periodic system (~65% charged, some fractional) with particles
// at least 0.5 nm apart, some placed outside the primary image.
hpcmd::core::Model build_charge_rich_periodic_model() {
    const std::size_t particles = 480;
    const std::size_t chain_length = 8;
    const std::array<double, 3> box_lengths{14.0, 9.0, 20.0};
    hpcmd::core::Model model;
    model.name = "charged_cell_list";
    model.box.a = {box_lengths[0], 0.0, 0.0};
    model.box.b = {0.0, box_lengths[1], 0.0};
    model.box.c = {0.0, 0.0, box_lengths[2]};
    model.chain_count = particles / chain_length;
    for (std::size_t chain = 0; chain <= model.chain_count; ++chain) {
        model.chain_offsets.push_back(chain * chain_length);
    }
    model.particles.resize(particles);
    model.initial_state.resize(particles);
    std::uint64_t seed = 0x9E3779B97F4A7C15ULL;
    const auto next_unit = [&]() {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>(seed >> 11U) * 0x1.0p-53;
    };
    for (std::size_t particle = 0; particle < model.initial_state.padded_count; ++particle) {
        model.particles.mass[particle] = 0.0;
        model.particles.sigma[particle] = 0.0;
        model.particles.hydropathy[particle] = 0.0;
        model.particles.charge[particle] = 0.0;
        model.initial_state.x[particle] = 0.0;
        model.initial_state.y[particle] = 0.0;
        model.initial_state.z[particle] = 0.0;
        model.initial_state.vx[particle] = 0.0;
        model.initial_state.vy[particle] = 0.0;
        model.initial_state.vz[particle] = 0.0;
    }
    for (std::size_t particle = 0; particle < particles; ++particle) {
        model.particles.mass[particle] = 100.0;
        model.particles.sigma[particle] = 0.45 + 0.2 * next_unit();
        model.particles.hydropathy[particle] = next_unit();
        const double charge_draw = next_unit();
        model.particles.charge[particle] =
            charge_draw < 0.3 ? 1.0 : (charge_draw < 0.55 ? -1.0 : (charge_draw < 0.65 ? 0.25 : 0.0));
        for (;;) {
            const double x = (next_unit() * 1.2 - 0.1) * box_lengths[0];
            const double y = (next_unit() * 1.2 - 0.1) * box_lengths[1];
            const double z = (next_unit() * 1.2 - 0.1) * box_lengths[2];
            bool clear = true;
            for (std::size_t other = 0; other < particle && clear; ++other) {
                double dx = x - model.initial_state.x[other];
                double dy = y - model.initial_state.y[other];
                double dz = z - model.initial_state.z[other];
                dx -= box_lengths[0] * std::nearbyint(dx / box_lengths[0]);
                dy -= box_lengths[1] * std::nearbyint(dy / box_lengths[1]);
                dz -= box_lengths[2] * std::nearbyint(dz / box_lengths[2]);
                clear = dx * dx + dy * dy + dz * dz >= 0.25;
            }
            if (clear) {
                model.initial_state.x[particle] = x;
                model.initial_state.y[particle] = y;
                model.initial_state.z[particle] = z;
                break;
            }
        }
    }
    return model;
}

using FusedHpsDebyeKernel = decltype(&hpcmd::md::compute_hps_debye_fused_forces_avx2_range);

// Fused Ashbaugh-Hatch + Debye kernel against the generic CG path on the same pairlist.
void expect_fused_matches_generic(
    const hpcmd::core::Model& model,
    std::size_t tile_width,
    FusedHpsDebyeKernel kernel,
    const std::string& label,
    double tolerance) {
    hpcmd::md::PairTileEnumerator pairs(
        hpcmd::md::force_plan_pair_cutoff_nm(model),
        hpcmd::md::kDefaultNeighborSkinNm,
        tile_width,
        hpcmd::core::PairlistMode::kAuto,
        true);
    auto generic_state = hpcmd::md::clone_soa_state(model.initial_state);
    auto fused_state = hpcmd::md::clone_soa_state(model.initial_state);
    const auto& tiles = pairs.tile_pairs(model, generic_state);
    generic_state.zero_forces();
    fused_state.zero_forces();
    const auto generic = hpcmd::md::compute_cg_nonbonded_forces_range(
        model,
        generic_state,
        hpcmd::md::ForceBufferView{
            generic_state.fx.data(), generic_state.fy.data(), generic_state.fz.data()},
        tiles,
        0,
        tiles.size(),
        tile_width);
    const auto fused = kernel(
        model,
        fused_state,
        hpcmd::md::ForceBufferView{
            fused_state.fx.data(), fused_state.fy.data(), fused_state.fz.data()},
        tiles,
        0,
        tiles.size(),
        true);
    expect(generic.hps_potential_kjmol != 0.0 && generic.debye_potential_kjmol != 0.0,
           label + ": fixture should have AH and Debye energy");
    // The fused kernel counts every in-range lane as a Debye pair; the generic path
    // counts charged pairs only.
    expect(generic.hps_pairs == fused.hps_pairs &&
               generic.debye_pairs == fused.charged_debye_lanes,
           label + ": pair count mismatch");
    const auto close = [&](double lhs, double rhs, double scale) {
        return std::abs(lhs - rhs) <= tolerance * std::max(1.0, scale);
    };
    expect(close(generic.hps_potential_kjmol, fused.hps_potential_kjmol,
                 std::abs(generic.hps_potential_kjmol)),
           label + ": AH energy mismatch");
    expect(close(generic.debye_potential_kjmol, fused.debye_potential_kjmol,
                 std::abs(generic.debye_potential_kjmol)),
           label + ": Debye energy mismatch");
    for (std::size_t particle = 0; particle < model.particle_count(); ++particle) {
        const double scale = std::abs(generic_state.fx[particle]) +
            std::abs(generic_state.fy[particle]) + std::abs(generic_state.fz[particle]);
        expect(close(generic_state.fx[particle], fused_state.fx[particle], scale) &&
                   close(generic_state.fy[particle], fused_state.fy[particle], scale) &&
                   close(generic_state.fz[particle], fused_state.fz[particle], scale),
               label + ": force mismatch");
    }
}

hpcmd::core::Model build_eight_particle_tile_model() {
    hpcmd::core::Model model;
    model.name = "tile_test";
    model.box.a = {100.0, 0.0, 0.0};
    model.box.b = {0.0, 100.0, 0.0};
    model.box.c = {0.0, 0.0, 100.0};
    model.chain_count = 2;
    model.chain_offsets = {0, 4, 8};
    model.particles.resize(8);
    model.initial_state.resize(8);

    for (std::size_t i = 0; i < model.initial_state.padded_count; ++i) {
        model.particles.mass[i] = (i < 8) ? 100.0 : 0.0;
        model.particles.sigma[i] = (i < 8) ? 0.6 : 0.0;
        model.particles.hydropathy[i] = (i < 8) ? 0.5 : 0.0;
        model.particles.charge[i] = 0.0;
        model.initial_state.x[i] = 0.0;
        model.initial_state.y[i] = 0.0;
        model.initial_state.z[i] = 0.0;
        model.initial_state.vx[i] = 0.0;
        model.initial_state.vy[i] = 0.0;
        model.initial_state.vz[i] = 0.0;
    }

    model.initial_state.x[0] = 0.0;
    model.initial_state.x[1] = 10.0;
    model.initial_state.x[2] = 20.0;
    model.initial_state.x[3] = 30.0;
    model.initial_state.x[4] = 40.0;
    model.initial_state.x[5] = 50.0;
    model.initial_state.x[6] = 60.0;
    model.initial_state.x[7] = 1.5;
    return model;
}

[[nodiscard]] double parse_json_scalar(
    const std::filesystem::path& path,
    std::string_view key) {
    std::ifstream input(path);
    const std::string text{
        std::istreambuf_iterator<char>(input),
        std::istreambuf_iterator<char>()};
    const std::string needle = "\"" + std::string(key) + "\"";
    const auto key_pos = text.find(needle);
    expect(key_pos != std::string::npos, "JSON scalar key missing");
    const auto colon = text.find(':', key_pos);
    expect(colon != std::string::npos, "JSON scalar key malformed");
    return std::stod(text.substr(colon + 1U));
}

[[nodiscard]] std::string read_text_file(const std::filesystem::path& path) {
    std::ifstream input(path);
    expect(static_cast<bool>(input), "Unable to open text file");
    return std::string{
        std::istreambuf_iterator<char>(input),
        std::istreambuf_iterator<char>()};
}

// Sets (value != nullptr) or clears an environment variable for an in-process CLI run.
void set_test_environment(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value == nullptr ? "" : value);
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

[[nodiscard]] hpcmd::core::Model build_named_forcefield_fixture_model(
    const hpcmd::init::ParsedForcefield& forcefield,
    std::string_view name,
    std::string_view sequence,
    bool dense_layout) {
    constexpr std::size_t kChains = 4U;
    hpcmd::core::Model model;
    model.name = std::string(name);
    model.forcefield = forcefield.metadata;
    const double box_nm = dense_layout ? 12.0 : 30.0;
    model.box.a = {box_nm, 0.0, 0.0};
    model.box.b = {0.0, box_nm, 0.0};
    model.box.c = {0.0, 0.0, box_nm};
    model.chain_count = kChains;
    model.species.push_back({std::string(name) + "_species", std::string(sequence)});
    model.chain_species.assign(kChains, 0U);
    model.chain_offsets.reserve(kChains + 1U);
    for (std::size_t chain = 0; chain <= kChains; ++chain) {
        model.chain_offsets.push_back(chain * sequence.size());
    }
    const std::size_t particle_count = kChains * sequence.size();
    model.particles.resize(particle_count);
    model.initial_state.resize(particle_count);
    model.residue_names.resize(particle_count);
    model.bead_names.resize(particle_count);

    for (std::size_t i = 0; i < model.initial_state.padded_count; ++i) {
        model.particles.mass[i] = 0.0;
        model.particles.sigma[i] = 0.0;
        model.particles.hydropathy[i] = 0.0;
        model.particles.charge[i] = 0.0;
        model.initial_state.x[i] = 0.0;
        model.initial_state.y[i] = 0.0;
        model.initial_state.z[i] = 0.0;
        model.initial_state.vx[i] = 0.0;
        model.initial_state.vy[i] = 0.0;
        model.initial_state.vz[i] = 0.0;
    }

    const double bond_k =
        model.forcefield.chain_bond_k_kjmol_nm2 > 0.0 ? model.forcefield.chain_bond_k_kjmol_nm2 : 8033.0;
    const double bond_r0 =
        model.forcefield.chain_bond_r0_nm > 0.0 ? model.forcefield.chain_bond_r0_nm : 0.38;
    for (std::size_t chain = 0; chain < kChains; ++chain) {
        const double base_x = dense_layout ? 2.0 + 0.55 * static_cast<double>(chain % 2U)
                                           : 3.0 + 10.0 * static_cast<double>(chain % 2U);
        const double base_y = dense_layout ? 2.0 + 0.55 * static_cast<double>(chain / 2U)
                                           : 3.0 + 10.0 * static_cast<double>(chain / 2U);
        const double base_z = dense_layout ? 2.0 : 1.0 + 0.20 * static_cast<double>(chain);
        for (std::size_t residue = 0; residue < sequence.size(); ++residue) {
            const char code = static_cast<char>(sequence[residue]);
            const auto type_it = forcefield.residue_to_type.find(code);
            expect(type_it != forcefield.residue_to_type.end(), "Named fixture residue missing from forcefield");
            const std::size_t type_id = type_it->second;
            expect(type_id < forcefield.particle_params.size(), "Named fixture type id out of range");
            const auto& param = forcefield.particle_params[type_id];
            const std::size_t particle = chain * sequence.size() + residue;
            model.particles.type_id[particle] = static_cast<std::uint32_t>(type_id);
            model.particles.mass[particle] = param.mass;
            model.particles.sigma[particle] = param.sigma;
            model.particles.hydropathy[particle] = param.hydropathy;
            model.particles.charge[particle] = param.charge;
            model.initial_state.x[particle] = static_cast<float>(base_x);
            model.initial_state.y[particle] = static_cast<float>(base_y);
            model.initial_state.z[particle] = static_cast<float>(base_z + bond_r0 * static_cast<double>(residue));
            model.residue_names[particle] = std::string(1U, code);
            model.bead_names[particle] = param.type_name.empty() ? std::string(1U, code) : param.type_name;
            if (residue + 1U < sequence.size()) {
                model.bonds.push_back(
                    hpcmd::core::Bond{particle, particle + 1U, bond_k, bond_r0});
            }
        }
    }
    return model;
}

struct NamedForcefieldFixtureMetrics {
    double largest_cluster_fraction = 0.0;
    double contact_pair_fraction = 0.0;
    double potential_kjmol = 0.0;
};

[[nodiscard]] NamedForcefieldFixtureMetrics run_named_forcefield_fixture_smoke(
    const hpcmd::init::ParsedForcefield& forcefield,
    std::string_view tag,
    std::string_view sequence,
    bool dense_layout,
    const std::filesystem::path& root) {
    const auto fixture_dir = root / std::string(tag);
    const auto model_path = fixture_dir / "model.pmodel";
    const auto traj_path = fixture_dir / "traj.ptraj";
    const auto analysis_dir = fixture_dir / "analysis";
    std::filesystem::create_directories(fixture_dir);
    auto model = build_named_forcefield_fixture_model(forcefield, tag, sequence, dense_layout);

    hpcmd::io::write_model_bundle(model_path, model);
    const auto roundtrip = hpcmd::io::load_model_from_path(model_path, hpcmd::core::RuntimeConfig{});
    expect(roundtrip.forcefield.id == forcefield.metadata.id, "Named fixture model forcefield id lost");
    expect(roundtrip.forcefield.parameter_set == forcefield.metadata.parameter_set,
           "Named fixture model parameter set lost");
    if (!forcefield.metadata.residue_table_hash.empty()) {
        expect(roundtrip.forcefield.residue_table_hash == forcefield.metadata.residue_table_hash,
               "Named fixture residue table hash lost");
    }
    if (!forcefield.metadata.pair_table_hash.empty()) {
        expect(roundtrip.forcefield.pair_table_hash == forcefield.metadata.pair_table_hash,
               "Named fixture pair table hash lost");
    }
    expect(roundtrip.forcefield.alchemical_softcore.scheme == forcefield.metadata.alchemical_softcore.scheme,
           "Named fixture soft-core metadata lost");

    auto energy_state = hpcmd::md::clone_soa_state(model.initial_state);
    const auto force_summary = hpcmd::md::compute_scaffold_forces(model, energy_state);
    expect(std::isfinite(force_summary.potential_energy_kjmol), "Named fixture potential is not finite");
    expect(std::isfinite(force_summary.hps_potential_kjmol), "Named fixture nonbonded energy is not finite");
    expect(std::isfinite(force_summary.debye_potential_kjmol), "Named fixture Debye energy is not finite");
    expect(std::isfinite(force_summary.max_force_norm), "Named fixture force norm is not finite");

    {
        const auto header = hpcmd::io::make_ptraj_header(
            model,
            hpcmd::io::PtrajRole::kSingle,
            std::nullopt,
            1.0,
            1,
            std::string(hpcmd::core::kProjectBuildNumber));
        hpcmd::io::PtrajWriter writer(traj_path, header);
        writer.write_frame(
            model.initial_state,
            hpcmd::io::PtrajFrameMetadata{0, "production", 0, 0, 0.0, 0, 0, 0, 300.0});
        auto shifted = hpcmd::md::clone_soa_state(model.initial_state);
        for (std::size_t i = 0; i < shifted.particle_count; ++i) {
            shifted.z[i] += 0.01F;
        }
        writer.write_frame(
            shifted,
            hpcmd::io::PtrajFrameMetadata{1, "production", 1, 1, 0.001, 0, 0, 0, 300.0});
        writer.write_commit(
            hpcmd::io::PtrajCommitMetadata{
                0,
                2,
                0,
                1,
                1,
                0.001,
                0,
                0,
                0,
                300.0,
                0,
                hpcmd::io::PtrajCommitKind::kFinalClose,
            },
            true);
        writer.close();
    }

    const auto analysis = hpcmd::analysis::analyze_single_trajectory(model, traj_path, analysis_dir);
    expect(analysis.frames == 2U, "Named fixture analysis frame count mismatch");
    expect(std::filesystem::exists(analysis_dir / "analysis_summary.json"),
           "Named fixture analysis summary missing");
    expect(std::filesystem::exists(analysis_dir / "cluster_timeseries.csv"),
           "Named fixture cluster timeseries missing");
    return NamedForcefieldFixtureMetrics{
        parse_json_scalar(analysis_dir / "analysis_summary.json", "mean_largest_cluster_fraction"),
        parse_json_scalar(analysis_dir / "analysis_summary.json", "mean_contact_pair_fraction"),
        force_summary.potential_energy_kjmol,
    };
}

}  // namespace

struct AshbaughHatchReference {
    double energy = 0.0;
    double force_over_r = 0.0;
};

// Independent unshifted Ashbaugh-Hatch pair (Dignon et al. 2018, eq. 2).
[[nodiscard]] AshbaughHatchReference ashbaugh_hatch_reference(
    double sigma,
    double lambda,
    double epsilon,
    double r,
    double cutoff) {
    if (r > cutoff) {
        return {};
    }
    const double sr6 = std::pow(sigma / r, 6.0);
    const double lj = 4.0 * epsilon * (sr6 * sr6 - sr6);
    const double lj_force_over_r = 4.0 * epsilon * (-12.0 * sr6 * sr6 + 6.0 * sr6) / (r * r);
    if (r <= std::pow(2.0, 1.0 / 6.0) * sigma) {
        return AshbaughHatchReference{lj + (1.0 - lambda) * epsilon, lj_force_over_r};
    }
    return AshbaughHatchReference{lambda * lj, lambda * lj_force_over_r};
}

[[nodiscard]] hpcmd::core::Model build_hps_kr_two_bead_model(
    char residue_a,
    char residue_b,
    double distance_nm) {
    const auto forcefield = hpcmd::init::make_hps_kr_forcefield();
    hpcmd::core::Model model;
    model.name = "hps_kr_two_bead";
    model.box.a = {20.0, 0.0, 0.0};
    model.box.b = {0.0, 20.0, 0.0};
    model.box.c = {0.0, 0.0, 20.0};
    model.chain_count = 2;
    model.chain_offsets = {0, 1, 2};
    model.forcefield = forcefield.metadata;
    model.particles.resize(2);
    model.initial_state.resize(2);
    for (std::size_t i = 0; i < model.initial_state.padded_count; ++i) {
        model.particles.mass[i] = 0.0;
        model.particles.sigma[i] = 0.0;
        model.particles.hydropathy[i] = 0.0;
        model.particles.charge[i] = 0.0;
        model.initial_state.x[i] = 0.0;
        model.initial_state.y[i] = 0.0;
        model.initial_state.z[i] = 0.0;
        model.initial_state.vx[i] = 0.0;
        model.initial_state.vy[i] = 0.0;
        model.initial_state.vz[i] = 0.0;
    }
    const std::array<char, 2> residues{residue_a, residue_b};
    for (std::size_t i = 0; i < residues.size(); ++i) {
        const std::size_t type = forcefield.residue_to_type.at(residues[i]);
        const auto& param = forcefield.particle_params.at(type);
        model.particles.type_id[i] = static_cast<std::uint32_t>(type);
        model.particles.mass[i] = param.mass;
        model.particles.sigma[i] = param.sigma;
        model.particles.hydropathy[i] = param.hydropathy;
    }
    model.initial_state.x[0] = 5.0;
    model.initial_state.x[1] = 5.0 + distance_nm;
    return model;
}

void expect_pair_matches_reference(
    double energy,
    double fx0,
    double fx1,
    const AshbaughHatchReference& expected,
    double distance_nm,
    const std::string& label) {
    const double energy_tolerance = 1.0e-9 * std::max(1.0, std::abs(expected.energy));
    const double expected_fx0 = expected.force_over_r * distance_nm;
    const double force_tolerance = 1.0e-9 * std::max(1.0, std::abs(expected_fx0));
    expect(
        std::abs(energy - expected.energy) < energy_tolerance,
        label + ": HPS-KR energy does not match Ashbaugh-Hatch reference");
    expect(
        std::abs(fx0 - expected_fx0) < force_tolerance &&
            std::abs(fx1 + expected_fx0) < force_tolerance,
        label + ": HPS-KR force does not match Ashbaugh-Hatch reference");
}

// Regression for the removed (1 - lambda) * LJ kernel: every HPS-KR path must
// reproduce the Ashbaugh-Hatch two-bead energy and force.
void check_hps_kr_matches_ashbaugh_hatch(const hpcmd::core::CpuFeatures& features) {
    const auto forcefield = hpcmd::init::make_hps_kr_forcefield();
    const double epsilon = forcefield.metadata.hps_epsilon_kjmol;
    const double cutoff = forcefield.metadata.nonbonded_terms.front().cutoff_nm;
    struct PairCase {
        char a;
        char b;
    };
    // P-P (lambda 1) lost its repulsive core under the legacy kernel, R-R
    // (lambda 0) must be pure WCA, S-G checks the arithmetic lambda mixing.
    const std::array<PairCase, 4> cases{{{'P', 'P'}, {'R', 'R'}, {'Y', 'Y'}, {'S', 'G'}}};
    for (const auto& pair_case : cases) {
        const auto& param_a =
            forcefield.particle_params.at(forcefield.residue_to_type.at(pair_case.a));
        const auto& param_b =
            forcefield.particle_params.at(forcefield.residue_to_type.at(pair_case.b));
        const double sigma = 0.5 * (param_a.sigma + param_b.sigma);
        const double lambda = 0.5 * (param_a.hydropathy + param_b.hydropathy);
        const double rmin = std::pow(2.0, 1.0 / 6.0) * sigma;
        const std::array<double, 6> distances{
            0.9 * rmin, 1.05 * rmin, 1.3 * rmin, 2.0 * rmin, 1.95, 2.05};
        for (const double r : distances) {
            const std::string label =
                std::string("HPS-KR ") + pair_case.a + "-" + pair_case.b + " r=" + std::to_string(r);
            const auto expected = ashbaugh_hatch_reference(sigma, lambda, epsilon, r, cutoff);
            constexpr double kStep = 1.0e-6;
            const double numeric_force =
                (ashbaugh_hatch_reference(sigma, lambda, epsilon, r + kStep, cutoff).energy -
                 ashbaugh_hatch_reference(sigma, lambda, epsilon, r - kStep, cutoff).energy) /
                (2.0 * kStep);
            expect(
                std::abs(expected.force_over_r * r - numeric_force) <
                    1.0e-5 * std::max(1.0, std::abs(numeric_force)),
                label + ": Ashbaugh-Hatch reference force is not -dU/dr");

            auto model = build_hps_kr_two_bead_model(pair_case.a, pair_case.b, r);
            expect(
                hpcmd::md::can_use_fused_hps_debye(model),
                label + ": HPS-KR model should use the fused kernel");
            const double search_cutoff = hpcmd::md::force_plan_pair_cutoff_nm(model);

            {
                hpcmd::md::PairTileEnumerator pairs(search_cutoff);
                auto state = hpcmd::md::clone_soa_state(model.initial_state);
                const auto& tiles = pairs.tile_pairs(model, state);
                state.zero_forces();
                const auto generic = hpcmd::md::compute_cg_nonbonded_forces(
                    model, state, tiles, hpcmd::md::kPairTileWidth);
                expect_pair_matches_reference(
                    generic.hps_potential_kjmol, state.fx[0], state.fx[1], expected, r, label + " generic");
                const auto energy_only = hpcmd::md::compute_cg_nonbonded_energy_only(
                    model, state, tiles, hpcmd::md::kPairTileWidth);
                expect(
                    std::abs(energy_only.hps_potential_kjmol - expected.energy) <
                        1.0e-9 * std::max(1.0, std::abs(expected.energy)),
                    label + " generic energy-only: HPS-KR energy does not match Ashbaugh-Hatch reference");
            }
            {
                hpcmd::md::PairTileEnumerator pairs(
                    search_cutoff,
                    hpcmd::md::kDefaultNeighborSkinNm,
                    hpcmd::core::kAvx2DoubleLaneCount,
                    hpcmd::core::PairlistMode::kAuto,
                    true);
                auto state = hpcmd::md::clone_soa_state(model.initial_state);
                const auto& tiles = pairs.tile_pairs(model, state);
                state.zero_forces();
                const auto fused = hpcmd::md::compute_hps_debye_fused_forces_avx2_range(
                    model,
                    state,
                    hpcmd::md::ForceBufferView{state.fx.data(), state.fy.data(), state.fz.data()},
                    tiles,
                    0,
                    tiles.size());
                expect_pair_matches_reference(
                    fused.hps_potential_kjmol, state.fx[0], state.fx[1], expected, r, label + " fused AVX2");
            }
#if HPCMD_ENABLE_AVX512_BACKEND
            if (hpcmd::core::supports_avx512_runtime(features)) {
                hpcmd::md::PairTileEnumerator pairs(
                    search_cutoff,
                    hpcmd::md::kDefaultNeighborSkinNm,
                    hpcmd::core::kAvx512DoubleLaneCount,
                    hpcmd::core::PairlistMode::kAuto,
                    true);
                auto state = hpcmd::md::clone_soa_state(model.initial_state);
                const auto& tiles = pairs.tile_pairs(model, state);
                state.zero_forces();
                const auto fused = hpcmd::md::compute_hps_debye_fused_forces_avx512_range(
                    model,
                    state,
                    hpcmd::md::ForceBufferView{state.fx.data(), state.fy.data(), state.fz.data()},
                    tiles,
                    0,
                    tiles.size());
                expect_pair_matches_reference(
                    fused.hps_potential_kjmol, state.fx[0], state.fx[1], expected, r, label + " fused AVX-512");
            }
#else
            (void)features;
#endif
            {
                auto alchemical_model = build_hps_kr_two_bead_model(pair_case.a, pair_case.b, r);
                alchemical_model.alchemical.enabled = true;
                alchemical_model.alchemical.tagged_chain = 0;
                alchemical_model.alchemical.lambda_nb = 1.0;
                alchemical_model.alchemical.lambda_elec = 1.0;
                hpcmd::md::PairTileEnumerator pairs(search_cutoff);
                auto state = hpcmd::md::clone_soa_state(alchemical_model.initial_state);
                const auto& tiles = pairs.tile_pairs(alchemical_model, state);
                const auto alchemical = hpcmd::md::compute_alchemical_energy_only(
                    alchemical_model, state, tiles, hpcmd::md::kPairTileWidth);
                expect(
                    std::abs(alchemical.hps_potential_kjmol - expected.energy) <
                        1.0e-9 * std::max(1.0, std::abs(expected.energy)),
                    label + " alchemical: HPS-KR energy does not match Ashbaugh-Hatch reference");
            }
            if (pair_case.a == 'P' && r < rmin) {
                // The legacy kernel gave lambda=1 pairs zero force at every distance.
                expect(expected.force_over_r < 0.0, label + ": lambda=1 pairs must keep their repulsive core");
            }
            if (pair_case.a == 'R' && r > rmin) {
                expect(std::abs(expected.energy) < 1.0e-12, label + ": lambda=0 pairs must be pure WCA");
            }
        }
    }
}

// Regression for the Debye force that came out as r(nm) * (-dU/dr) on the fused, generic
// and alchemical paths: every path must return minus the gradient of its own energy and
// the analytic Debye-Hueckel force. Comparing fused with generic cannot see a shared error.
void check_debye_force_matches_energy_gradient(const hpcmd::core::CpuFeatures& features) {
    struct PathEval {
        double energy = 0.0;
        double fx1 = 0.0;
    };
    enum class DebyePath { kGeneric, kFusedAvx2, kFusedAvx512, kAlchemical, kStandaloneAvx2, kStandaloneAvx512 };
    // R-R has lambda = 0 in HPS-KR, so there is no Ashbaugh-Hatch term beyond r_min = 0.736 nm.
    const auto make_model = [](double r) {
        auto model = build_hps_kr_two_bead_model('R', 'R', r);
        model.particles.charge[0] = 1.0;
        model.particles.charge[1] = -1.0;
        return model;
    };
    const auto evaluate = [&](DebyePath path, double r) {
        auto model = make_model(r);
        auto state = hpcmd::md::clone_soa_state(model.initial_state);
        state.zero_forces();
        const hpcmd::md::ForceBufferView view{state.fx.data(), state.fy.data(), state.fz.data()};
        const double search_cutoff = hpcmd::md::force_plan_pair_cutoff_nm(model);
        PathEval eval;
        switch (path) {
        case DebyePath::kGeneric: {
            hpcmd::md::PairTileEnumerator pairs(search_cutoff);
            const auto& tiles = pairs.tile_pairs(model, state);
            eval.energy = hpcmd::md::compute_cg_nonbonded_forces(
                model, state, tiles, hpcmd::md::kPairTileWidth).potential_energy_kjmol;
            break;
        }
        case DebyePath::kFusedAvx2:
        case DebyePath::kFusedAvx512: {
            const bool avx512 = path == DebyePath::kFusedAvx512;
            hpcmd::md::PairTileEnumerator pairs(
                search_cutoff,
                hpcmd::md::kDefaultNeighborSkinNm,
                avx512 ? hpcmd::core::kAvx512DoubleLaneCount : hpcmd::core::kAvx2DoubleLaneCount,
                hpcmd::core::PairlistMode::kAuto,
                true);
            const auto& tiles = pairs.tile_pairs(model, state);
            eval.energy = (avx512
                ? hpcmd::md::compute_hps_debye_fused_forces_avx512_range(
                      model, state, view, tiles, 0, tiles.size())
                : hpcmd::md::compute_hps_debye_fused_forces_avx2_range(
                      model, state, view, tiles, 0, tiles.size())).potential_energy_kjmol;
            break;
        }
        case DebyePath::kAlchemical: {
            model.alchemical.enabled = true;
            model.alchemical.tagged_chain = 0;
            model.alchemical.lambda_nb = 1.0;
            model.alchemical.lambda_elec = 1.0;
            hpcmd::md::PairTileEnumerator pairs(search_cutoff);
            const auto& tiles = pairs.tile_pairs(model, state);
            eval.energy = hpcmd::md::compute_alchemical_forces(
                model, state, tiles, hpcmd::md::kPairTileWidth).potential_energy_kjmol;
            break;
        }
        case DebyePath::kStandaloneAvx2:
            eval.energy = hpcmd::md::compute_debye_forces_avx2(model, state).potential_energy_kjmol;
            break;
        case DebyePath::kStandaloneAvx512:
            eval.energy = hpcmd::md::compute_debye_forces_avx512(model, state).potential_energy_kjmol;
            break;
        }
        eval.fx1 = state.fx[1];
        return eval;
    };

    struct PathCase {
        DebyePath path;
        const char* name;
        bool uses_exp_mode;
    };
    std::vector<PathCase> path_cases{
        {DebyePath::kGeneric, "generic", false},
        {DebyePath::kFusedAvx2, "fused AVX2", true},
        {DebyePath::kAlchemical, "alchemical", false},
        {DebyePath::kStandaloneAvx2, "standalone AVX2", false},
    };
#if HPCMD_ENABLE_AVX512_BACKEND
    if (hpcmd::core::supports_avx512_runtime(features)) {
        path_cases.push_back({DebyePath::kFusedAvx512, "fused AVX-512", true});
        path_cases.push_back({DebyePath::kStandaloneAvx512, "standalone AVX-512", false});
    }
#else
    (void)features;
#endif

    const auto metadata = make_model(1.0).forcefield;
    const double screening = metadata.debye_screening_length_nm;
    const double coeff = metadata.debye_electrostatic_coeff * metadata.electrostatic_scale;
    const hpcmd::core::DebyeExpMode saved_mode = hpcmd::md::debye_exp_mode();
    constexpr double kStep = 1.0e-6;
    for (const auto mode : {hpcmd::core::DebyeExpMode::kStd, hpcmd::core::DebyeExpMode::kLut}) {
        hpcmd::md::set_debye_exp_mode(mode);
        const bool exact = mode == hpcmd::core::DebyeExpMode::kStd;
        for (const auto& path_case : path_cases) {
            if (!exact && !path_case.uses_exp_mode) {
                continue;
            }
            for (const double r : {0.8, 1.0, 1.5, 2.0, 2.4}) {
                const std::string label = std::string("Debye ") + path_case.name +
                    (exact ? " std" : " lut") + " r=" + std::to_string(r);
                const PathEval mid = evaluate(path_case.path, r);
                // Force on the -1 bead at +x from the +1 bead: -dU/dr for U = c q0 q1 exp(-r/l)/r.
                const double analytic =
                    -coeff * std::exp(-r / screening) * (1.0 / r) * (1.0 / screening + 1.0 / r);
                const double scale = std::max(1.0, std::abs(analytic));
                expect(
                    std::abs(mid.fx1 - analytic) < (exact ? 1.0e-6 : 1.0e-4) * scale,
                    label + ": force is not the analytic Debye-Hueckel force");
                if (exact) {
                    const double numeric =
                        -(evaluate(path_case.path, r + kStep).energy -
                          evaluate(path_case.path, r - kStep).energy) /
                        (2.0 * kStep);
                    expect(
                        std::abs(mid.fx1 - numeric) < 1.0e-6 * scale,
                        label + ": force is not -dE/dr of the path's own energy");
                }
            }
        }
    }
    hpcmd::md::set_debye_exp_mode(saved_mode);
}

int main() {
    expect(
        hpcmd::core::sha256_hex("abc") ==
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        "Native SHA-256 known-answer test mismatch");
    hpcmd::memory::AlignedBuffer<double, hpcmd::core::kAlignmentBytes> buffer(8);
    expect(buffer.size() == 8, "AlignedBuffer size mismatch");
    expect(
        hpcmd::memory::is_aligned<hpcmd::core::kAlignmentBytes>(buffer.data()),
        "AlignedBuffer alignment mismatch");

    hpcmd::core::SoAState state;
    state.resize(5);
    expect(state.particle_count == 5, "SoAState particle_count mismatch");
    expect(state.padded_count == 8, "SoAState padded_count mismatch");
    expect(state.is_fully_aligned(), "SoAState should be fully aligned");

    hpcmd::exec::JThreadExecutor executor(3);
    std::vector<int> values(9, 0);
    executor.parallel_for(0, values.size(), [&values](hpcmd::exec::IndexRange range) {
        for (std::size_t i = range.begin; i < range.end; ++i) {
            values[i] = 1;
        }
    });
    expect(std::accumulate(values.begin(), values.end(), 0) == 9, "Executor parallel_for failed");

    const auto features = hpcmd::core::query_cpu_features();
    const auto description = features.describe();
    expect(!description.empty(), "CPU feature description should not be empty");

    const auto placement = hpcmd::exec::detect_placement_summary();
    expect(placement.logical_cores >= 1, "Placement summary must report at least one logical core");

    hpcmd::rng::Pcg32 rng_a(123U, 456U);
    hpcmd::rng::Pcg32 rng_b(123U, 456U);
    expect(rng_a.next_u32() == rng_b.next_u32(), "PCG32 reproducibility mismatch");
    const auto normal_pair = rng_a.next_normal_pair();
    expect(std::isfinite(normal_pair.first), "PCG32 gaussian sample first value is not finite");
    expect(std::isfinite(normal_pair.second), "PCG32 gaussian sample second value is not finite");

    char arg0[] = "prometheus";
    char arg1[] = "-run";
    char arg2[] = "-threads";
    char arg3[] = "192";
    char arg4[] = "-threads-per-replica";
    char arg5[] = "8";
    char arg6[] = "-simd";
    char arg7[] = "prefer_avx512";
    char arg8[] = "-log";
    char arg9[] = "session.log";
    char arg10[] = "-status-log-interval-steps";
    char arg11[] = "777";
    char arg12[] = "-platform";
    char arg13[] = "generic";
    char arg14[] = "-terminal-progress-interval-percent";
    char arg15[] = "0.25";
    char arg16[] = "-no-terminal-progress";
    char arg17[] = "-pairlist-skin-nm";
    char arg18[] = "0.50";
    char arg19[] = "-pairlist-mode";
    char arg20[] = "legacy";
    char arg21[] = "-debye-exp";
    char arg22[] = "lut";
    char* argv[] = {
        arg0,
        arg1,
        arg2,
        arg3,
        arg4,
        arg5,
        arg6,
        arg7,
        arg8,
        arg9,
        arg10,
        arg11,
        arg12,
        arg13,
        arg14,
        arg15,
        arg16,
        arg17,
        arg18,
        arg19,
        arg20,
        arg21,
        arg22};

    hpcmd::app::Arguments arguments;
    expect(arguments.parse_arguments(23, argv) == 0, "Argument parser failed for CLI argv");
    expect(arguments.command == hpcmd::app::CommandKind::kRun, "Command kind mismatch");
    expect(arguments.runtime.worker_threads == 192, "Runtime worker thread count mismatch");
    expect(arguments.runtime.threads_per_replica == 8, "Threads-per-replica mismatch");
    expect(
        arguments.runtime.simd_backend == hpcmd::core::SimdBackendPreference::kPreferAvx512,
        "SIMD backend preference mismatch");
    expect(
        arguments.runtime.platform_policy == hpcmd::core::RuntimePlatformPolicy::kGeneric,
        "Platform policy parser mismatch");
    expect(arguments.output.log_name == "session.log", "Log name mismatch");
    expect(arguments.output.status_log_interval_steps == 777, "Status log interval parser mismatch");
    expect(
        std::abs(arguments.output.terminal_progress_interval_percent - 0.25) < 1.0e-12,
        "Terminal progress interval parser mismatch");
    expect(!arguments.output.terminal_progress, "Terminal progress parser mismatch");
    expect(std::abs(arguments.md.pairlist_skin_nm - 0.50) < 1.0e-12, "Pairlist skin parser mismatch");
    expect(
        arguments.md.pairlist_mode == hpcmd::core::PairlistMode::kLegacy,
        "Pairlist mode parser mismatch");
    expect(
        arguments.md.debye_exp_mode == hpcmd::core::DebyeExpMode::kLut,
        "Debye exp mode parser mismatch");
    expect(hpcmd::core::kProjectName == std::string_view("PROMETHEUS"), "Project name mismatch");
    expect(arguments.build.size() == 8, "Build number should be YYYYMMDD");
    expect(arguments.build == std::string(hpcmd::core::kProjectBuildNumber), "Argument build mismatch");
    expect(
        std::all_of(arguments.build.begin(), arguments.build.end(), [](char c) {
            return c >= '0' && c <= '9';
        }),
        "Build number should contain digits only");

    hpcmd::app::PrometheusLogger logger;
    arguments.log_summary(logger);

    const auto run_config = arguments.make_run_config();
    expect(run_config.runtime.worker_threads == 192, "RunConfig worker thread count mismatch");
    expect(
        run_config.runtime.platform_policy == hpcmd::core::RuntimePlatformPolicy::kGeneric,
        "RunConfig platform policy mismatch");
    expect(
        std::abs(run_config.output.terminal_progress_interval_percent - 0.25) < 1.0e-12,
        "RunConfig terminal progress interval mismatch");
    expect(run_config.output.status_log_interval_steps == 777, "RunConfig status interval mismatch");
    expect(!run_config.output.terminal_progress, "RunConfig terminal progress mismatch");
    expect(std::abs(run_config.md.pairlist_skin_nm - 0.50) < 1.0e-12, "RunConfig pairlist skin mismatch");
    expect(
        run_config.md.pairlist_mode == hpcmd::core::PairlistMode::kLegacy,
        "RunConfig pairlist mode mismatch");
    expect(
        run_config.md.debye_exp_mode == hpcmd::core::DebyeExpMode::kLut,
        "RunConfig Debye exp mode mismatch");
    expect(
        run_config.remd.replicas == arguments.remd.replicas,
        "RunConfig replica count mismatch");
    {
        char invalid0[] = "prometheus";
        char invalid1[] = "-cv";
        char invalid2[] = "chain-rg";
        char invalid3[] = "-cv-chain";
        char invalid4[] = "0";
        char invalid5[] = "-cv-axis";
        char invalid6[] = "q";
        char* invalid_argv[] = {invalid0, invalid1, invalid2, invalid3, invalid4, invalid5, invalid6};
        hpcmd::app::Arguments invalid_args;
        bool rejected_invalid_axis = false;
        try {
            (void)invalid_args.parse_arguments(7, invalid_argv);
        } catch (const std::exception&) {
            rejected_invalid_axis = true;
        }
        expect(rejected_invalid_axis, "Invalid CV axis should be rejected");
    }
    {
        char invalid0[] = "prometheus";
        char invalid1[] = "-bias";
        char invalid2[] = "harmonic";
        char invalid3[] = "-bias-k-kjmol-nm2";
        char invalid4[] = "1.0";
        char* invalid_argv[] = {invalid0, invalid1, invalid2, invalid3, invalid4};
        hpcmd::app::Arguments invalid_args;
        bool rejected_bias_without_cv = false;
        try {
            (void)invalid_args.parse_arguments(5, invalid_argv);
        } catch (const std::exception&) {
            rejected_bias_without_cv = true;
        }
        expect(rejected_bias_without_cv, "Bias without CV should be rejected");
    }
    {
        char abf_arg0[] = "prometheus";
        char abf_arg1[] = "-cv";
        char abf_arg2[] = "chain-com-axis";
        char abf_arg3[] = "-cv-chain";
        char abf_arg4[] = "0";
        char abf_arg5[] = "-bias";
        char abf_arg6[] = "abf";
        char abf_arg7[] = "-abf-min-nm";
        char abf_arg8[] = "0.0";
        char abf_arg9[] = "-abf-max-nm";
        char abf_arg10[] = "2.0";
        char abf_arg11[] = "-abf-bin-width-nm";
        char abf_arg12[] = "0.5";
        char abf_arg13[] = "-abf-min-samples";
        char abf_arg14[] = "2";
        char abf_arg15[] = "-abf-force-cap-kjmol-nm";
        char abf_arg16[] = "2.5";
        char abf_arg17[] = "-abf-window-id";
        char abf_arg18[] = "1";
        char abf_arg19[] = "-abf-window-count";
        char abf_arg20[] = "3";
        char abf_arg21[] = "-abf-window-label";
        char abf_arg22[] = "middle";
        char* abf_argv[] = {
            abf_arg0, abf_arg1, abf_arg2, abf_arg3, abf_arg4, abf_arg5,
            abf_arg6, abf_arg7, abf_arg8, abf_arg9, abf_arg10, abf_arg11,
            abf_arg12, abf_arg13, abf_arg14, abf_arg15, abf_arg16,
            abf_arg17, abf_arg18, abf_arg19, abf_arg20, abf_arg21, abf_arg22};
        hpcmd::app::Arguments abf_args;
        expect(abf_args.parse_arguments(23, abf_argv) == 0, "ABF CLI should parse valid range");
        expect(abf_args.bias.kind == hpcmd::core::BiasKind::kAbf, "ABF CLI bias kind mismatch");
        expect(std::abs(abf_args.abf.min_nm) < 1.0e-12, "ABF min range mismatch");
        expect(std::abs(abf_args.abf.max_nm - 2.0) < 1.0e-12, "ABF max range mismatch");
        expect(std::abs(abf_args.abf.bin_width_nm - 0.5) < 1.0e-12, "ABF bin width mismatch");
        expect(abf_args.abf.min_samples == 2U, "ABF min sample mismatch");
        expect(std::abs(abf_args.abf.force_cap_kjmol_nm - 2.5) < 1.0e-12, "ABF force cap mismatch");
        expect(abf_args.abf.window_id == 1U, "ABF window id mismatch");
        expect(abf_args.abf.window_count == 3U, "ABF window count mismatch");
        expect(abf_args.abf.window_label == "middle", "ABF window label mismatch");
    }
    {
        hpcmd::core::AbfConfig abf_config;
        abf_config.min_nm = -1.0;
        abf_config.max_nm = 1.0;
        abf_config.bin_width_nm = 0.5;
        abf_config.min_samples = 2;
        abf_config.force_cap_kjmol_nm = 2.5;
        auto abf_state = hpcmd::md::AbfState::from_config(abf_config);
        expect(abf_state.bin_count() == 4U, "ABF bin count mismatch");
        const auto first = abf_state.observe_sample(-0.75, -2.0);
        expect(first.in_range && first.bin_index == 0U, "ABF first sample bin mismatch");
        expect(first.samples == 1U, "ABF first sample count mismatch");
        expect(std::abs(first.mean_force_kjmol_per_nm - 2.0) < 1.0e-12, "ABF mean force sign mismatch");
        expect(first.applied_bias_force_kjmol_per_nm == 0.0, "ABF should gate bins below min samples");
        const auto second = abf_state.observe_sample(-0.70, -4.0);
        expect(second.in_range && second.samples == 2U, "ABF second sample count mismatch");
        expect(std::abs(second.mean_force_kjmol_per_nm - 3.0) < 1.0e-12, "ABF Welford mean mismatch");
        expect(std::abs(second.applied_bias_force_kjmol_per_nm - 2.5) < 1.0e-12, "ABF force cap mismatch");
        const auto outside = abf_state.observe_sample(1.5, -10.0);
        expect(!outside.in_range && outside.out_of_range_samples == 1U, "ABF out-of-range accounting mismatch");
        const auto pmf = hpcmd::md::integrate_abf_pmf(abf_state.snapshot_bins());
        expect(pmf.size() == 4U, "ABF PMF bin count mismatch");
        expect(std::abs(pmf.front().pmf_kjmol) < 1.0e-12, "ABF PMF should be zeroed at first bin");
    }
    const auto large_machine_plan =
        hpcmd::exec::build_replica_execution_plan(run_config.runtime, run_config.remd);
    expect(large_machine_plan.active_replicas == 24, "Large machine plan should run 24 replicas concurrently");
    expect(large_machine_plan.waves == 1, "Large machine plan should finish in one wave");

    hpcmd::core::RuntimeConfig laptop_runtime = run_config.runtime;
    laptop_runtime.worker_threads = 8;
    laptop_runtime.threads_per_replica = 1;
    const auto laptop_plan =
        hpcmd::exec::build_replica_execution_plan(laptop_runtime, run_config.remd);
    expect(laptop_plan.active_replicas == 8, "8-core machine should schedule 8 replicas concurrently");
    expect(laptop_plan.waves == 3, "24 replicas on 8 cores should require 3 waves");
    expect(laptop_plan.batched, "8-core plan should use batched execution");

    laptop_runtime.max_active_replicas = 4;
    const auto capped_laptop_plan =
        hpcmd::exec::build_replica_execution_plan(laptop_runtime, run_config.remd);
    expect(capped_laptop_plan.active_replicas == 4, "Active replica cap should be honored");
    expect(capped_laptop_plan.waves == 6, "Replica cap should expand wave count");
    const auto second_wave = hpcmd::exec::replica_range_for_wave(capped_laptop_plan, 1);
    expect(second_wave.begin == 4 && second_wave.end == 8, "Wave indexing mismatch");

    expect(run_config.runtime.min_particles_per_thread == hpcmd::core::kDefaultMinParticlesPerThread,
           "Min particles/thread should default to the runtime constant");
    expect(hpcmd::exec::particle_capped_team_threads(192, 28224, 256) == 110,
           "28k particles at 256/thread should cap 192 threads at 110");
    expect(hpcmd::exec::particle_capped_team_threads(192, 54400, 256) == 192,
           "54k particles at 256/thread should keep 192 threads");
    expect(hpcmd::exec::particle_capped_team_threads(16, 100, 256) == 1,
           "Tiny systems should keep one thread");
    expect(hpcmd::exec::particle_capped_team_threads(16, 100, 0) == 16,
           "min-particles-per-thread=0 should disable the cap");
    {
        char cap0[] = "prometheus";
        char cap1[] = "-min-particles-per-thread";
        char cap2[] = "0";
        char* cap_argv[] = {cap0, cap1, cap2};
        hpcmd::app::Arguments cap_arguments;
        expect(cap_arguments.parse_arguments(3, cap_argv) == 0, "Argument parser failed for thread cap");
        expect(cap_arguments.make_run_config().runtime.min_particles_per_thread == 0,
               "-min-particles-per-thread parser mismatch");
    }

    {
        const auto cli_status_root = unique_smoke_path("out_cli_status_smoke");
        const auto cli_model_path = cli_status_root / "model.pmodel";
        const auto cli_output_dir = cli_status_root / "run";
        std::filesystem::create_directories(cli_status_root);
        hpcmd::io::write_model_bundle(cli_model_path, build_two_particle_bond_model());

        hpcmd::app::Arguments cli_status_args;
        cli_status_args.command = hpcmd::app::CommandKind::kRun;
        cli_status_args.interop.model_dir = cli_model_path.string();
        cli_status_args.output.directory = cli_output_dir.string();
        cli_status_args.output.status_log_interval_steps = 1;
        cli_status_args.output.statistics_interval_steps = 1;
        cli_status_args.output.trajectory_interval_steps = 1;
        cli_status_args.output.terminal_progress = false;
        cli_status_args.runtime.platform_policy = hpcmd::core::RuntimePlatformPolicy::kGeneric;
        cli_status_args.remd.replicas = 1;
        cli_status_args.remd.iterations = 1;
        cli_status_args.md.warmup_steps = 1;
        cli_status_args.md.steps_per_iteration = 1;
        cli_status_args.md.checkpoint_interval_steps = 1;
        cli_status_args.md.minimize_steps = 0;

        hpcmd::app::PrometheusLogger cli_status_logger;
        const auto cli_log_path = cli_status_args.default_log_path();
        cli_status_logger.attach_file(cli_log_path);
        expect(
            hpcmd::app::run_cli(cli_status_args, cli_status_logger) == 0,
            "CLI status smoke run failed");

        std::ifstream cli_log_input(cli_log_path);
        const std::string cli_log_text(
            (std::istreambuf_iterator<char>(cli_log_input)),
            std::istreambuf_iterator<char>());
        expect(cli_log_text.find("[STATUS]") != std::string::npos, "Runtime status line missing from log");
        expect(cli_log_text.find("does not align with warmup") == std::string::npos,
               "Aligned stat interval must not warn");
        expect(cli_log_text.find("ns/day(slot)") != std::string::npos, "ns/day missing from status log");
        expect(cli_log_text.find("steps/day(slot)") != std::string::npos, "steps/day missing from status log");
        expect(cli_log_text.find("ms/step(slot)") != std::string::npos, "ms/step missing from status log");
        {
            std::ifstream run_config_input(cli_output_dir / "run_config.json");
            const std::string run_config_text(
                (std::istreambuf_iterator<char>(run_config_input)),
                std::istreambuf_iterator<char>());
            expect(run_config_text.find("\"initial_velocities\": \"maxwell-boltzmann\"") != std::string::npos,
                   "run_config.json must record the Maxwell-Boltzmann start");
        }
        const auto cli_status_path = cli_output_dir / "run_status.json";
        expect(std::filesystem::exists(cli_status_path), "run_status.json missing");
        std::ifstream cli_status_input(cli_status_path);
        const std::string cli_status_text(
            (std::istreambuf_iterator<char>(cli_status_input)),
            std::istreambuf_iterator<char>());
        expect(
            cli_status_text.find("\"format\": \"PROMETHEUS_RUN_STATUS\"") != std::string::npos,
            "run_status.json format marker missing");
        expect(
            cli_status_text.find("\"steps_per_day_slot\"") != std::string::npos,
            "run_status.json steps/day metric missing");
        expect(
            cli_status_text.find("\"ms_per_step_slot\"") != std::string::npos,
            "run_status.json ms/step metric missing");
    }
    {
        // warmup 3 + k * 2 is never a multiple of 2: only the final stat record would be written.
        const auto misaligned_root = unique_smoke_path("out_cli_stat_misaligned_smoke");
        const auto model_path = misaligned_root / "model.pmodel";
        std::filesystem::create_directories(misaligned_root);
        hpcmd::io::write_model_bundle(model_path, build_two_particle_bond_model());
        char stat_arg0[] = "prometheus";
        char stat_arg1[] = "run";
        char stat_arg2[] = "-initial-velocities";
        char stat_arg3[] = "zero";
        char* stat_argv[] = {stat_arg0, stat_arg1, stat_arg2, stat_arg3};
        hpcmd::app::Arguments args;
        expect(args.parse_arguments(4, stat_argv) == 0, "Argument parser failed for -initial-velocities");
        expect(args.make_run_config().md.initial_velocities == hpcmd::core::InitialVelocityKind::kZero,
               "-initial-velocities=zero parser mismatch");
        args.command = hpcmd::app::CommandKind::kRun;
        args.interop.model_dir = model_path.string();
        args.output.directory = (misaligned_root / "run").string();
        args.output.statistics_interval_steps = 2;
        args.output.terminal_progress = false;
        args.runtime.platform_policy = hpcmd::core::RuntimePlatformPolicy::kGeneric;
        args.remd.replicas = 1;
        args.remd.iterations = 4;
        args.md.warmup_steps = 3;
        args.md.steps_per_iteration = 2;
        args.md.checkpoint_interval_steps = 2;
        args.md.minimize_steps = 0;
        hpcmd::app::PrometheusLogger stat_logger;
        const auto log_path = args.default_log_path();
        stat_logger.attach_file(log_path);
        expect(hpcmd::app::run_cli(args, stat_logger) == 0, "Misaligned stat interval run failed");
        std::ifstream log_input(log_path);
        const std::string log_text(
            (std::istreambuf_iterator<char>(log_input)),
            std::istreambuf_iterator<char>());
        expect(log_text.find("does not align with warmup 3 + k * 2 steps: only 0 of 4") != std::string::npos,
               "Misaligned stat interval must warn");
    }
    {
        const auto cli_remd_root = unique_smoke_path("out_cli_remd_performance_smoke");
        const auto cli_model_path = cli_remd_root / "model.pmodel";
        const auto cli_output_dir = cli_remd_root / "run";
        std::filesystem::create_directories(cli_remd_root);
        hpcmd::io::write_model_bundle(cli_model_path, build_two_particle_bond_model());

        hpcmd::app::Arguments cli_remd_args;
        cli_remd_args.command = hpcmd::app::CommandKind::kRun;
        cli_remd_args.interop.model_dir = cli_model_path.string();
        cli_remd_args.output.directory = cli_output_dir.string();
        cli_remd_args.output.status_log_interval_steps = 1;
        cli_remd_args.output.statistics_interval_steps = 1;
        cli_remd_args.output.trajectory_interval_steps = 1;
        cli_remd_args.output.terminal_progress = false;
        cli_remd_args.runtime.platform_policy = hpcmd::core::RuntimePlatformPolicy::kGeneric;
        cli_remd_args.runtime.worker_threads = 2;
        cli_remd_args.runtime.threads_per_replica = 1;
        cli_remd_args.remd.replicas = 2;
        cli_remd_args.remd.iterations = 1;
        cli_remd_args.remd.t_min_k = 300.0;
        cli_remd_args.remd.t_max_k = 330.0;
        cli_remd_args.md.warmup_steps = 0;
        cli_remd_args.md.steps_per_iteration = 1;
        cli_remd_args.md.checkpoint_interval_steps = 1;
        cli_remd_args.md.minimize_steps = 0;

        hpcmd::app::PrometheusLogger cli_remd_logger;
        cli_remd_logger.attach_file(cli_remd_args.default_log_path());
        expect(
            hpcmd::app::run_cli(cli_remd_args, cli_remd_logger) == 0,
            "CLI REMD performance smoke run failed");
        const auto review_path = cli_output_dir / "remd_performance_review.json";
        expect(std::filesystem::exists(review_path), "REMD performance review JSON missing");
        std::ifstream review_input(review_path);
        const std::string review_text(
            (std::istreambuf_iterator<char>(review_input)),
            std::istreambuf_iterator<char>());
        expect(
            review_text.find("\"format\": \"PROMETHEUS_REMD_PERFORMANCE_REVIEW\"") != std::string::npos,
            "REMD performance review format marker missing");
        expect(
            review_text.find("\"slot_ms_per_step\"") != std::string::npos,
            "REMD performance review slot ms/step missing");
        expect(
            review_text.find("\"exchange_wall_seconds\"") != std::string::npos,
            "REMD performance review exchange timing missing");
        expect(
            review_text.find("\"nonbonded_kernel\"") != std::string::npos,
            "REMD performance review kernel marker missing");
        expect(
            review_text.find("\"force_reduce_fraction\"") != std::string::npos,
            "REMD performance review reduction fraction missing");
        expect(
            review_text.find("\"debye_exp_mode\"") != std::string::npos,
            "REMD performance review Debye mode missing");
    }
    {
        // Extending a finished run resumes from its final_close COMMIT, written after the
        // last frame. A periodic resume is simulated by swapping in the restart files of an
        // identical shorter run. Both must leave one frame and one sample per step.
        const auto resume_root = unique_smoke_path("out_cli_resume_unique_smoke");
        const auto model_path = resume_root / "model.pmodel";
        std::filesystem::create_directories(resume_root);
        hpcmd::io::write_model_bundle(model_path, build_two_particle_bond_model());

        const auto run_case = [&](hpcmd::app::CommandKind command,
                                  std::size_t replicas,
                                  std::size_t iterations,
                                  const std::filesystem::path& output_dir,
                                  const std::filesystem::path& restart_path,
                                  bool expect_success = true) {
            hpcmd::app::Arguments args;
            args.command = command;
            args.interop.model_dir = model_path.string();
            args.interop.restart_path = restart_path.string();
            args.output.directory = output_dir.string();
            args.output.statistics_interval_steps = 2;
            args.output.trajectory_interval_steps = 2;
            args.output.terminal_progress = false;
            args.runtime.platform_policy = hpcmd::core::RuntimePlatformPolicy::kGeneric;
            args.runtime.worker_threads = replicas;
            args.runtime.threads_per_replica = 1;
            args.remd.replicas = replicas;
            args.remd.iterations = iterations;
            args.remd.t_min_k = 300.0;
            args.remd.t_max_k = 330.0;
            args.md.warmup_steps = 4;
            args.md.steps_per_iteration = 2;
            args.md.checkpoint_interval_steps = 4;
            args.md.minimize_steps = 0;
            hpcmd::app::PrometheusLogger case_logger;
            case_logger.attach_file(args.default_log_path());
            int exit_code = 1;
            if (expect_success) {
                exit_code = hpcmd::app::run_cli(args, case_logger);
            } else {
                // run_cli logs a failed run and rethrows.
                try {
                    exit_code = hpcmd::app::run_cli(args, case_logger);
                } catch (const std::exception&) {
                    exit_code = 1;
                }
            }
            expect(expect_success ? exit_code == 0 : exit_code != 0,
                   expect_success ? "CLI resume uniqueness smoke run failed"
                                  : "CLI run with an interrupted checkpoint should fail");
        };
        const auto expect_one_record_per_step =
            [](const std::filesystem::path& slot_dir,
               const std::vector<std::size_t>& expected_frame_steps,
               const std::vector<std::size_t>& expected_sample_steps) {
                std::vector<std::size_t> frame_steps;
                hpcmd::io::read_ptraj_frames(
                    slot_dir / "traj.ptraj",
                    [&](const hpcmd::io::PtrajFrameMetadata& metadata, const auto&...) {
                        frame_steps.push_back(metadata.step);
                    });
                std::vector<std::size_t> thermo_steps;
                hpcmd::io::for_each_pstat_thermo_sample(
                    slot_dir / "stat.pstat",
                    [&](const hpcmd::io::PstatThermoSample& sample) { thermo_steps.push_back(sample.sample.step); });
                std::vector<std::size_t> force_term_steps;
                hpcmd::io::for_each_pstat_force_term_sample(
                    slot_dir / "stat.pstat",
                    [&](const hpcmd::io::PstatForceTermSample& sample) { force_term_steps.push_back(sample.step); });
                expect(frame_steps == expected_frame_steps, "Resume must leave one frame per step");
                expect(thermo_steps == expected_sample_steps, "Resume must leave one thermo sample per step");
                expect(force_term_steps == expected_sample_steps, "Resume must leave one force-term sample per step");
            };

        // Warmup 4, 2 steps/iteration, 2 -> 4 iterations; checkpoints at steps 4, 8 and 12.
        const std::vector<std::size_t> frame_steps{4, 6, 8, 10, 12};
        for (const std::size_t replicas : {std::size_t{1}, std::size_t{2}}) {
            const std::filesystem::path restart_name = replicas == 1 ? "restart.bin" : "remd_manifest.json";
            const std::vector<std::size_t> sample_steps =
                replicas == 1 ? std::vector<std::size_t>{0, 2, 4, 6, 8, 10, 12}
                              : std::vector<std::size_t>{0, 4, 6, 8, 10, 12};
            const auto label = "r" + std::to_string(replicas);

            const auto extended_dir = resume_root / (label + "_extended");
            run_case(hpcmd::app::CommandKind::kRun, replicas, 2, extended_dir, {});
            run_case(hpcmd::app::CommandKind::kResume, replicas, 4, extended_dir, extended_dir / restart_name);

            const auto periodic_dir = resume_root / (label + "_periodic");
            const auto short_dir = resume_root / (label + "_short");
            run_case(hpcmd::app::CommandKind::kRun, replicas, 4, periodic_dir, {});
            run_case(hpcmd::app::CommandKind::kRun, replicas, 2, short_dir, {});
            for (const auto& entry : std::filesystem::recursive_directory_iterator(short_dir)) {
                const auto name = entry.path().filename();
                // REMD restarts carry their step (restart.step8.bin); the manifest names them.
                const bool restart_file =
                    name.string().starts_with("restart") && name.extension() == ".bin";
                if (restart_file || name == "remd_manifest.json") {
                    std::filesystem::copy_file(
                        entry.path(),
                        periodic_dir / std::filesystem::relative(entry.path(), short_dir),
                        std::filesystem::copy_options::overwrite_existing);
                }
            }
            run_case(hpcmd::app::CommandKind::kResume, replicas, 4, periodic_dir, periodic_dir / restart_name);

            for (const auto& case_dir : {extended_dir, periodic_dir}) {
                if (replicas == 1) {
                    expect_one_record_per_step(case_dir, frame_steps, sample_steps);
                    continue;
                }
                for (const char* slot : {"replica_000", "replica_001"}) {
                    expect_one_record_per_step(case_dir / slot, frame_steps, sample_steps);
                }
            }
        }

        // A kill inside a REMD checkpoint, after the first replica's restart file and before the
        // manifest, must leave the previous checkpoint resumable. Before step-tagged restart
        // generations the new restart.bin replaced the old one and resume refused to start.
        {
            const auto killed_dir = resume_root / "r2_killed_checkpoint";
            set_test_environment("HPCMD_TEST_ABORT_CHECKPOINT_STEP", "8");
            run_case(hpcmd::app::CommandKind::kRun, 2, 4, killed_dir, {}, false);
            set_test_environment("HPCMD_TEST_ABORT_CHECKPOINT_STEP", nullptr);
            const auto manifest_text = read_text_file(killed_dir / "remd_manifest.json");
            expect(manifest_text.find("restart.step4.bin") != std::string::npos,
                   "The manifest must still name the step-4 restarts after the interrupted checkpoint");
            expect(std::filesystem::exists(killed_dir / "replica_000" / "restart.step8.bin") &&
                       !std::filesystem::exists(killed_dir / "replica_001" / "restart.step8.bin"),
                   "The interrupted checkpoint should have written exactly one step-8 restart");
            run_case(hpcmd::app::CommandKind::kResume, 2, 4, killed_dir, killed_dir / "remd_manifest.json");
            for (const char* slot : {"replica_000", "replica_001"}) {
                expect_one_record_per_step(killed_dir / slot, frame_steps, {0, 4, 6, 8, 10, 12});
                std::vector<std::string> restarts;
                for (const auto& entry : std::filesystem::directory_iterator(killed_dir / slot)) {
                    if (entry.path().extension() == ".bin") {
                        restarts.push_back(entry.path().filename().string());
                    }
                }
                expect(restarts == std::vector<std::string>{"restart.step12.bin"},
                       "Only the final restart generation should remain after the resumed run");
            }

            // REMD defaults: frames without velocities, no per-attempt reduced potentials in
            // temperature-only REMD, exchange attempts kept.
            const auto slot_inspection = hpcmd::io::inspect_ptraj(killed_dir / "replica_000" / "traj.ptraj");
            expect(!slot_inspection.header.has_velocities &&
                       slot_inspection.header.version == hpcmd::io::kPtrajVersionPositionsOnly,
                   "REMD frames should carry positions only by default");
            expect(hpcmd::io::read_pstat_reduced_potentials(killed_dir / "remd_global.pstat").empty(),
                   "Temperature-only REMD should not write per-attempt reduced potentials");
            expect(!hpcmd::io::read_pstat_exchange_attempts(killed_dir / "remd_global.pstat").empty(),
                   "Temperature-only REMD should still write its exchange attempts");
        }

        // A resume from a checkpoint inside an iteration. Warmup 4, 4 steps per iteration, 3
        // iterations, frames every 2 steps: an uninterrupted run writes frames at 4, 8, 12 and 16.
        // Checkpoints fall at 6 (inside the second iteration) and 12; the one at 12 is interrupted, so
        // the run resumes from 6, a frame step that no uninterrupted run writes.
        {
            const auto run_mid = [&](hpcmd::app::CommandKind command, const std::filesystem::path& output_dir,
                                     const std::filesystem::path& restart_path, bool expect_success) {
                hpcmd::app::Arguments args;
                args.command = command;
                args.interop.model_dir = model_path.string();
                args.interop.restart_path = restart_path.string();
                args.output.directory = output_dir.string();
                args.output.statistics_interval_steps = 2;
                args.output.trajectory_interval_steps = 2;
                args.output.terminal_progress = false;
                args.runtime.platform_policy = hpcmd::core::RuntimePlatformPolicy::kGeneric;
                args.runtime.worker_threads = 2;
                args.runtime.threads_per_replica = 1;
                args.remd.replicas = 2;
                args.remd.iterations = 3;
                args.remd.t_min_k = 300.0;
                args.remd.t_max_k = 330.0;
                args.md.warmup_steps = 4;
                args.md.steps_per_iteration = 4;
                args.md.checkpoint_interval_steps = 6;
                args.md.minimize_steps = 0;
                hpcmd::app::PrometheusLogger case_logger;
                case_logger.attach_file(args.default_log_path());
                int exit_code = 1;
                try {
                    exit_code = hpcmd::app::run_cli(args, case_logger);
                } catch (const std::exception&) {
                    exit_code = 1;
                }
                expect(expect_success ? exit_code == 0 : exit_code != 0,
                       expect_success ? "Mid-iteration resume smoke run failed"
                                      : "Mid-iteration resume smoke: the interrupted run should fail");
            };
            const auto mid_dir = resume_root / "r2_mid_iteration_checkpoint";
            set_test_environment("HPCMD_TEST_ABORT_CHECKPOINT_STEP", "12");
            run_mid(hpcmd::app::CommandKind::kRun, mid_dir, {}, false);
            set_test_environment("HPCMD_TEST_ABORT_CHECKPOINT_STEP", nullptr);
            expect(read_text_file(mid_dir / "remd_manifest.json").find("restart.step6.bin") != std::string::npos,
                   "The mid-iteration test should resume from its step-6 checkpoint");
            run_mid(hpcmd::app::CommandKind::kResume, mid_dir, mid_dir / "remd_manifest.json", true);
            for (const char* slot : {"replica_000", "replica_001"}) {
                std::vector<std::size_t> steps;
                hpcmd::io::read_ptraj_frames(
                    mid_dir / slot / "traj.ptraj",
                    [&](const hpcmd::io::PtrajFrameMetadata& metadata, const auto&...) { steps.push_back(metadata.step); });
                expect(steps == std::vector<std::size_t>{4, 8, 12, 16},
                       "A resume from a mid-iteration checkpoint should write the frames of an uninterrupted run");
            }
        }
    }

    hpcmd::md::set_debye_exp_mode(hpcmd::core::DebyeExpMode::kLut);
    const double debye_lut_value =
        hpcmd::md::fast_debye_exp(1.5, 1.0, 1.0e-6, 4.0);
    expect(
        std::abs(debye_lut_value - std::exp(-1.5)) < 1.0e-8,
        "Debye LUT exp approximation mismatch");
    const auto debye_lut_context =
        hpcmd::md::make_debye_kernel_context(1.0, 0.1, 4.0);
    const auto debye_lut_kernel = debye_lut_context.evaluate_r2(1.5 * 1.5);
    const double debye_energy_expected = std::exp(-1.5) / 1.5;
    const double debye_force_expected =
        -std::exp(-1.5) * (1.0 / (1.5 * 1.5)) * (1.0 + 1.0 / 1.5);
    expect(
        debye_lut_context.table_bins == hpcmd::md::DebyeR2ForceTable::bins(),
        "Debye force table should report LUT bins");
    expect(
        std::abs(debye_lut_kernel.energy_base - debye_energy_expected) <
            1.0e-5 * std::max(1.0, std::abs(debye_energy_expected)),
        "Debye force-table energy approximation mismatch");
    expect(
        std::abs(debye_lut_kernel.force_over_r_base - debye_force_expected) <
            1.0e-4 * std::max(1.0, std::abs(debye_force_expected)),
        "Debye force-table force approximation mismatch");
    hpcmd::md::set_debye_exp_mode(hpcmd::core::DebyeExpMode::kStd);
    const auto debye_std_context =
        hpcmd::md::make_debye_kernel_context(1.0, 0.1, 4.0);
    const auto debye_std_kernel = debye_std_context.evaluate_r2(1.5 * 1.5);
    expect(
        debye_std_context.table_bins == 0U &&
            std::abs(debye_std_kernel.energy_base - debye_energy_expected) < 1.0e-14 &&
            std::abs(debye_std_kernel.force_over_r_base - debye_force_expected) < 1.0e-14,
        "Debye std kernel context should stay exact");

    hpcmd::core::RemdConfig ladder_config;
    ladder_config.replicas = 4;
    ladder_config.t_min_k = 300.0;
    ladder_config.t_max_k = 600.0;
    const auto ladder = hpcmd::remd::make_geometric_temperature_ladder(ladder_config);
    expect(ladder.temperatures_k.size() == 4, "REMD ladder size mismatch");
    expect(std::abs(ladder.temperatures_k.front() - 300.0) < 1.0e-12, "REMD ladder min mismatch");
    expect(std::abs(ladder.temperatures_k.back() - 600.0) < 1.0e-12, "REMD ladder max mismatch");
    const double ratio_01 = ladder.temperatures_k[1] / ladder.temperatures_k[0];
    const double ratio_12 = ladder.temperatures_k[2] / ladder.temperatures_k[1];
    const double ratio_23 = ladder.temperatures_k[3] / ladder.temperatures_k[2];
    expect(std::abs(ratio_01 - ratio_12) < 1.0e-12, "REMD ladder ratio mismatch 0-1/1-2");
    expect(std::abs(ratio_12 - ratio_23) < 1.0e-12, "REMD ladder ratio mismatch 1-2/2-3");
    expect(ladder.beta_mol_per_kj[0] > ladder.beta_mol_per_kj[3], "REMD beta should decrease with T");

    const auto even_pairs =
        hpcmd::remd::make_exchange_pairs(5, hpcmd::remd::ExchangeParity::kEven);
    expect(even_pairs.size() == 2, "Even exchange pair count mismatch");
    expect(
        even_pairs[0].lower_temperature_index == 0 &&
            even_pairs[0].upper_temperature_index == 1 &&
            even_pairs[1].lower_temperature_index == 2 &&
            even_pairs[1].upper_temperature_index == 3,
        "Even exchange pairs mismatch");
    const auto odd_pairs =
        hpcmd::remd::make_exchange_pairs(5, hpcmd::remd::ExchangeParity::kOdd);
    expect(odd_pairs.size() == 2, "Odd exchange pair count mismatch");
    expect(
        odd_pairs[0].lower_temperature_index == 1 &&
            odd_pairs[0].upper_temperature_index == 2 &&
            odd_pairs[1].lower_temperature_index == 3 &&
            odd_pairs[1].upper_temperature_index == 4,
        "Odd exchange pairs mismatch");

    const auto favorable_exchange = hpcmd::remd::evaluate_temperature_exchange(
        20.0,
        10.0,
        300.0,
        600.0,
        0.999);
    expect(favorable_exchange.accepted, "Favorable REMD exchange should be accepted");
    expect(std::abs(favorable_exchange.probability - 1.0) < 1.0e-12, "Favorable exchange probability mismatch");
    const auto unfavorable_exchange = hpcmd::remd::evaluate_temperature_exchange(
        10.0,
        20.0,
        300.0,
        600.0,
        0.999);
    expect(!unfavorable_exchange.accepted, "Unfavorable REMD exchange should reject high random");
    expect(unfavorable_exchange.probability > 0.0 && unfavorable_exchange.probability < 1.0, "Unfavorable exchange probability mismatch");

    hpcmd::remd::WalkerAssignment assignment(4);
    expect(assignment.walker_for_slot(0) == 0, "Initial REMD walker assignment mismatch");
    std::vector<double> slot_potentials{20.0, 10.0, 30.0, 40.0};
    hpcmd::rng::Pcg32 exchange_rng(17U, 29U);
    const auto accepted_attempt = hpcmd::remd::attempt_temperature_exchange(
        7,
        0,
        hpcmd::remd::ExchangeParity::kEven,
        hpcmd::remd::ExchangePair{0, 1},
        ladder,
        slot_potentials,
        assignment,
        exchange_rng);
    expect(accepted_attempt.decision.accepted, "REMD exchange attempt should accept favorable swap");
    expect(accepted_attempt.lower_walker_id_before == 0, "REMD exchange lower walker before mismatch");
    expect(accepted_attempt.upper_walker_id_before == 1, "REMD exchange upper walker before mismatch");
    expect(accepted_attempt.lower_walker_id_after == 1, "REMD exchange lower walker after mismatch");
    expect(accepted_attempt.upper_walker_id_after == 0, "REMD exchange upper walker after mismatch");
    expect(
        std::abs(
            accepted_attempt.lower_velocity_scale -
            std::sqrt(ladder.temperatures_k[0] / ladder.temperatures_k[1])) < 1.0e-12,
        "REMD exchange lower velocity scale mismatch");
    expect(
        std::abs(
            accepted_attempt.upper_velocity_scale -
            std::sqrt(ladder.temperatures_k[1] / ladder.temperatures_k[0])) < 1.0e-12,
        "REMD exchange upper velocity scale mismatch");
    assignment.swap_slots(0, 1);
    expect(assignment.walker_for_slot(0) == 1, "REMD walker lower slot mismatch after swap");
    expect(assignment.walker_for_slot(1) == 0, "REMD walker upper slot mismatch after swap");
    expect(assignment.slot_for_walker(0) == 1, "REMD walker reverse map mismatch after swap");

    const auto exchange_log_path = smoke_output_path("out_remd_smoke") / "exchange_log.csv";
    std::filesystem::remove(exchange_log_path);
    hpcmd::remd::ExchangeLogWriter exchange_log(exchange_log_path);
    exchange_log.write_attempt(accepted_attempt);
    exchange_log.flush();
    std::ifstream exchange_log_input(exchange_log_path);
    std::string exchange_log_header;
    std::string exchange_log_row;
    std::getline(exchange_log_input, exchange_log_header);
    std::getline(exchange_log_input, exchange_log_row);
    expect(
        exchange_log_header.find("iteration,sweep,parity") == 0,
        "Exchange log header mismatch");
    expect(
        exchange_log_row.find("7,0,even,0,1,0,1") == 0,
        "Exchange log row mismatch");

    const auto pff_smoke_root = unique_smoke_path("out_pff_smoke");
    std::filesystem::create_directories(pff_smoke_root);
    const auto pff_path = pff_smoke_root / "params.pff";
    {
        std::ofstream pff(pff_path);
        pff << "[forcefield]\n";
        pff << "name=smoke_cg\n";
        pff << "mixing_rule=pair_table\n";
        pff << "hps_epsilon_kjmol=1.25\n";
        pff << "debye_screening_length_nm=0.75\n";
        pff << "electrostatic_scale=0.5\n\n";
        pff << "[particle_type]\n";
        pff << "name=AlaLike\n";
        pff << "residue=A\n";
        pff << "mass=71.0\n";
        pff << "sigma=0.42\n";
        pff << "hydropathy=0.35\n";
        pff << "charge=0.0\n\n";
        pff << "[particle_type]\n";
        pff << "name=GlyLike\n";
        pff << "residue=G\n";
        pff << "mass=57.0\n";
        pff << "sigma=0.38\n";
        pff << "hydropathy=0.10\n";
        pff << "charge=-0.25\n\n";
        pff << "[nonbonded]\n";
        pff << "name=ah\n";
        pff << "kind=ashbaugh_hatch\n";
        pff << "mixing_rule=pair_table\n";
        pff << "cutoff_nm=2.2\n";
        pff << "scale=0.8\n";
        pff << "shifted=true\n\n";
        pff << "[nonbonded]\n";
        pff << "name=dh\n";
        pff << "kind=debye_huckel\n";
        pff << "cutoff_nm=3.1\n";
        pff << "scale=0.5\n";
        pff << "\n[pair_override]\n";
        pff << "type_i=AlaLike\n";
        pff << "type_j=GlyLike\n";
        pff << "epsilon_kjmol=1.75\n";
        pff << "sigma_nm=0.49\n";
        pff << "lambda=0.45\n";
        pff << "cutoff_nm=2.8\n";
    }
    const auto parsed_pff = hpcmd::init::read_forcefield_params(pff_path);
    expect(parsed_pff.metadata.id == "smoke_cg", ".pff forcefield id mismatch");
    expect(!parsed_pff.metadata.hash.empty(), ".pff forcefield hash missing");
    expect(parsed_pff.metadata.type_names.size() == 2, ".pff type count mismatch");
    expect(parsed_pff.particle_params.size() == 2, ".pff particle parameter count mismatch");
    expect(parsed_pff.residue_to_type.at('A') == 0, ".pff residue A type mapping mismatch");
    expect(parsed_pff.residue_to_type.at('G') == 1, ".pff residue G type mapping mismatch");
    expect(parsed_pff.metadata.nonbonded_terms.size() == 2, ".pff nonbonded term count mismatch");
    expect(
        std::abs(parsed_pff.metadata.nonbonded_terms.back().cutoff_nm - 3.1) < 1.0e-12,
        ".pff nonbonded cutoff mismatch");
    expect(parsed_pff.metadata.pair_overrides.size() == 1, ".pff pair override count mismatch");
    expect(parsed_pff.metadata.pair_overrides.front().type_i == 0U, ".pff pair override type_i mismatch");
    expect(parsed_pff.metadata.pair_overrides.front().type_j == 1U, ".pff pair override type_j mismatch");
    expect(parsed_pff.metadata.pair_overrides.front().has_epsilon, ".pff pair override epsilon flag missing");

    const auto hps_urry_builtin = hpcmd::init::read_forcefield_params("hps_urry");
    const auto hps_urry_alias_builtin = hpcmd::init::read_forcefield_params("hps-urry");
    const auto hps_kr_builtin = hpcmd::init::read_forcefield_params("hps_kr");
    expect(hps_urry_builtin.metadata.id == "hps_urry", "HPS-Urry builtin id mismatch");
    expect(hps_urry_alias_builtin.metadata.hash == hps_urry_builtin.metadata.hash, "HPS-Urry alias hash mismatch");
    expect(hps_urry_builtin.metadata.model == "hps", "HPS-Urry model metadata mismatch");
    expect(hps_urry_builtin.metadata.parameter_set == "hps_urry", "HPS-Urry parameter set mismatch");
    expect(hps_urry_builtin.metadata.representation == "ca", "HPS-Urry representation mismatch");
    expect(
        hps_urry_builtin.metadata.parameter_source == "https://doi.org/10.1002/pro.4094",
        "HPS-Urry parameter source mismatch");
    expect(hps_urry_builtin.metadata.nonbonded_terms.size() == 2U, "HPS-Urry term count mismatch");
    {
        // Regy slab_builder HOOMD script: AH 2.0 nm and Debye-Huckel 3.5 nm for every pair.
        const auto& ah = hps_urry_builtin.metadata.nonbonded_terms.front();
        const auto& dh = hps_urry_builtin.metadata.nonbonded_terms.back();
        expect(ah.kind == "hps_urry", "HPS-Urry must use the hps_urry Ashbaugh-Hatch kind");
        expect(
            ah.shifted && std::abs(ah.cutoff_nm - 2.0) < 1.0e-12,
            "HPS-Urry AH term must be shifted with a 2.0 nm cutoff");
        expect(
            dh.kind == "debye_huckel" && dh.shifted && std::abs(dh.cutoff_nm - 3.5) < 1.0e-12,
            "HPS-Urry Debye-Huckel term must be shifted with a 3.5 nm cutoff");
        expect(
            hps_urry_builtin.metadata.hash.starts_with("builtin-hps-urry-rc2-"),
            "HPS-Urry hash must identify the 2.0 nm cutoff");
    }
    expect(
        hps_urry_builtin.metadata.nonbonded_exclusion_policy ==
            hpcmd::core::NonbondedExclusionPolicy::kExclude12Only,
        "HPS-Urry should exclude only directly bonded pairs");
    expect(
        std::abs(hps_urry_builtin.metadata.chain_bond_k_kjmol_nm2 - 8368.0) < 1.0e-12 &&
            std::abs(hps_urry_builtin.metadata.chain_bond_r0_nm - 0.38) < 1.0e-12,
        "HPS-Urry chain-bond defaults mismatch");
    expect(hps_urry_builtin.particle_params.size() == 20U, "HPS-Urry residue table size mismatch");
    expect(hps_urry_builtin.residue_to_type.size() == 20U, "HPS-Urry residue mapping size mismatch");
    expect(!hps_urry_builtin.metadata.residue_table_hash.empty(), "HPS-Urry residue table hash missing");
    expect(
        std::abs(hps_urry_builtin.particle_params.at(hps_urry_builtin.residue_to_type.at('W')).hydropathy - 0.92) < 1.0e-12,
        "HPS-Urry W lambda mismatch");
    expect(
        std::abs(hps_urry_builtin.particle_params.at(hps_urry_builtin.residue_to_type.at('K')).hydropathy - 0.302354) < 1.0e-12,
        "HPS-Urry K lambda mismatch");
    expect(
        std::abs(hps_urry_builtin.particle_params.at(hps_urry_builtin.residue_to_type.at('E')).hydropathy + 0.08) < 1.0e-12,
        "HPS-Urry E lambda mismatch");
    expect(hps_kr_builtin.metadata.id == "hps_kr", "HPS-KR builtin id mismatch");
    expect(
        hpcmd::init::read_forcefield_params("builtin:hps-kr").metadata.hash ==
            hps_kr_builtin.metadata.hash,
        "HPS-KR alias hash mismatch");
    expect(
        hps_kr_builtin.metadata.parameter_source == "https://doi.org/10.1371/journal.pcbi.1005941",
        "HPS-KR parameter source mismatch");
    expect(hps_kr_builtin.metadata.nonbonded_terms.size() == 2U, "HPS-KR term count mismatch");
    {
        const auto& ah = hps_kr_builtin.metadata.nonbonded_terms.front();
        const auto& dh = hps_kr_builtin.metadata.nonbonded_terms.back();
        expect(
            ah.kind == "hps_kr" && !ah.shifted && std::abs(ah.cutoff_nm - 2.0) < 1.0e-12,
            "HPS-KR Ashbaugh-Hatch term must be unshifted with a 2.0 nm cutoff");
        expect(
            dh.kind == "debye_huckel" && !dh.shifted && std::abs(dh.cutoff_nm - 3.5) < 1.0e-12,
            "HPS-KR Debye-Huckel term must be unshifted with a 3.5 nm cutoff");
    }
    expect(
        hps_kr_builtin.metadata.nonbonded_exclusion_policy ==
            hpcmd::core::NonbondedExclusionPolicy::kExclude12Only,
        "HPS-KR should exclude only directly bonded pairs");
    expect(
        std::abs(hps_kr_builtin.metadata.chain_bond_k_kjmol_nm2 - 8368.0) < 1.0e-12 &&
            std::abs(hps_kr_builtin.metadata.chain_bond_r0_nm - 0.38) < 1.0e-12,
        "HPS-KR chain-bond defaults mismatch");
    expect(hps_kr_builtin.particle_params.size() == 20U, "HPS-KR residue table size mismatch");
    {
        const auto kr = [&hps_kr_builtin](char residue) {
            return hps_kr_builtin.particle_params.at(hps_kr_builtin.residue_to_type.at(residue));
        };
        // Dignon 2018 S1 Table / S1 Data / S2 Data, including the entries the
        // removed legacy table had wrong (K lambda, H sigma, H charge, V mass).
        expect(std::abs(kr('K').hydropathy - 0.513514) < 1.0e-12, "HPS-KR K lambda mismatch");
        expect(std::abs(kr('H').sigma - 0.608) < 1.0e-12, "HPS-KR H sigma mismatch");
        expect(std::abs(kr('H').charge - 0.5) < 1.0e-12, "HPS-KR H charge mismatch");
        expect(std::abs(kr('V').mass - 99.07) < 1.0e-12, "HPS-KR V mass mismatch");
        expect(std::abs(kr('Y').hydropathy - 0.864865) < 1.0e-12, "HPS-KR Y lambda mismatch");
        expect(std::abs(kr('P').hydropathy - 1.0) < 1.0e-12, "HPS-KR P lambda mismatch");
        expect(std::abs(kr('R').hydropathy) < 1.0e-12, "HPS-KR R lambda mismatch");
    }
    for (const char* removed : {"hps_urry_legacy", "builtin:hps_tunable"}) {
        bool rejected = false;
        try {
            (void)hpcmd::init::read_forcefield_params(removed);
        } catch (const std::exception&) {
            rejected = true;
        }
        expect(rejected, "Removed legacy HPS forcefield token must be rejected");
    }
    {
        const auto removed_pff_path = pff_smoke_root / "removed_kind.pff";
        {
            std::ofstream removed_pff(removed_pff_path);
            removed_pff << "[forcefield]\nname=old_hps\n\n"
                        << "[particle_type]\nname=A\nresidue=A\nlambda=0.7\n\n"
                        << "[nonbonded]\nname=hps\nkind=hps_urry_legacy\ncutoff_nm=2.0\n";
        }
        bool rejected = false;
        try {
            (void)hpcmd::init::read_forcefield_params(removed_pff_path);
        } catch (const std::exception&) {
            rejected = true;
        }
        expect(rejected, ".pff with a removed legacy HPS kind must be rejected");

        const auto default_pff_path = pff_smoke_root / "default_terms.pff";
        {
            std::ofstream default_pff(default_pff_path);
            default_pff << "[forcefield]\nname=plain_hps\n\n"
                        << "[particle_type]\nname=A\nresidue=A\nlambda=0.7\n";
        }
        const auto default_terms = hpcmd::init::read_forcefield_params(default_pff_path);
        expect(
            !default_terms.metadata.nonbonded_terms.empty() &&
                default_terms.metadata.nonbonded_terms.front().kind == "hps_kr",
            ".pff without [nonbonded] should default to the HPS-KR Ashbaugh-Hatch term");
    }
    {
        const auto& w = hps_urry_builtin.particle_params.at(hps_urry_builtin.residue_to_type.at('W'));
        hpcmd::md::PairParameters ww;
        ww.sigma_nm = w.sigma;
        ww.epsilon_kjmol = hps_urry_builtin.metadata.hps_epsilon_kjmol;
        ww.lambda = w.hydropathy;
        ww.has_lambda = true;
        const double rmin = std::pow(2.0, 1.0 / 6.0) * w.sigma;
        const auto& ah_term = hps_urry_builtin.metadata.nonbonded_terms.front();
        const auto shifted_lj_at = [&](double cutoff) {
            const double sr6 = std::pow(w.sigma / cutoff, 6.0);
            return 4.0 * ww.epsilon_kjmol * (sr6 * sr6 - sr6);
        };
        const auto eval = hpcmd::md::evaluate_native_pair_term("hps_urry", ah_term, ww, w.hydropathy, rmin);
        const double expected = -ww.epsilon_kjmol * w.hydropathy - w.hydropathy * shifted_lj_at(2.0);
        expect(std::abs(eval.energy - expected) < 1.0e-10, "HPS-Urry W-W AH well-depth mismatch");
        expect(std::abs(eval.force_over_r) < 1.0e-10, "HPS-Urry W-W force should vanish at rmin");
        expect(
            std::abs(hpcmd::md::evaluate_native_pair_term("hps_urry", ah_term, ww, w.hydropathy, 2.0).energy) <
                1.0e-12,
            "HPS-Urry AH energy should vanish at the 2.0 nm cutoff");
        const auto beyond = hpcmd::md::evaluate_native_pair_term("hps_urry", ah_term, ww, w.hydropathy, 2.1);
        expect(beyond.energy == 0.0 && beyond.force_over_r == 0.0, "HPS-Urry W-W must be cut at 2.0 nm");

        // Kind ashbaugh_hatch keeps the HPS-SS LAMMPS per-pair cutoff 4 * sigma_ij.
        const auto per_pair = hpcmd::md::evaluate_native_pair_term("ashbaugh_hatch", ah_term, ww, w.hydropathy, 2.1);
        expect(
            per_pair.force_over_r != 0.0 &&
                std::abs(per_pair.energy - w.hydropathy * (shifted_lj_at(2.1) - shifted_lj_at(4.0 * w.sigma))) <
                    1.0e-12,
            "ashbaugh_hatch W-W must extend to 4*sigma");
        expect(
            std::abs(hpcmd::md::evaluate_native_pair_term(
                         "ashbaugh_hatch", ah_term, ww, w.hydropathy, 4.0 * w.sigma).energy) < 1.0e-12,
            "ashbaugh_hatch energy should vanish at 4*sigma");
    }
    {
        const auto& e = hps_urry_builtin.particle_params.at(hps_urry_builtin.residue_to_type.at('E'));
        hpcmd::md::PairParameters ee;
        ee.sigma_nm = e.sigma;
        ee.epsilon_kjmol = hps_urry_builtin.metadata.hps_epsilon_kjmol;
        ee.lambda = e.hydropathy;
        ee.has_lambda = true;
        const auto eval = hpcmd::md::evaluate_native_pair_term(
            "hps_urry",
            hps_urry_builtin.metadata.nonbonded_terms.front(),
            ee,
            e.hydropathy,
            2.0 * e.sigma);
        expect(eval.energy > 0.0, "HPS-Urry E-E negative lambda should retain its repulsive AH tail");

        auto matrix_model = build_minimizable_two_chain_model();
        matrix_model.forcefield = hps_urry_builtin.metadata;
        const auto e_type = static_cast<std::uint32_t>(hps_urry_builtin.residue_to_type.at('E'));
        for (std::size_t particle = 0; particle < matrix_model.particle_count(); ++particle) {
            matrix_model.particles.type_id[particle] = e_type;
            matrix_model.particles.hydropathy[particle] = e.hydropathy;
        }
        const auto matrix = hpcmd::md::build_pair_param_matrix(matrix_model);
        expect(
            std::abs(matrix.at(e_type, e_type).lambda + 0.08) < 1.0e-12,
            "HPS-Urry pair matrix must preserve negative E-E lambda");
    }

    const auto calvados3_builtin = hpcmd::init::read_forcefield_params("calvados3");
    expect(calvados3_builtin.metadata.id == "calvados3", "CALVADOS3 builtin id mismatch");
    expect(calvados3_builtin.metadata.model == "calvados", "CALVADOS3 model metadata mismatch");
    expect(calvados3_builtin.metadata.parameter_set == "calvados3", "CALVADOS3 parameter set mismatch");
    expect(calvados3_builtin.metadata.representation == "ca", "CALVADOS3 default representation mismatch");
    expect(!calvados3_builtin.metadata.residue_table_hash.empty(), "CALVADOS3 residue table hash missing");
    expect(calvados3_builtin.metadata.residue_table_hash == "fe8279e53fb9f262", "CALVADOS3 canonical table hash mismatch");
    expect(calvados3_builtin.metadata.parameter_source_file == "residues_CALVADOS3.csv", "CALVADOS3 source file missing");
    expect(
        calvados3_builtin.metadata.parameter_source ==
            "https://github.com/KULL-Centre/CALVADOS/blob/"
            "dc5beac158b72262f585947487c1dd8ef1602a18/"
            "examples/slab_IDR_MDP/input/residues_CALVADOS3.csv",
        "CALVADOS3 source revision mismatch");
    expect(
        calvados3_builtin.metadata.parameter_source_hash ==
            "sha256:dae71e1911c3a2a89e9c6b93391ceb787ce2dc43293b5e2667468231458f3a14",
        "CALVADOS3 source SHA-256 mismatch");
    expect(calvados3_builtin.metadata.parameter_source_date == "2026-03-06", "CALVADOS3 source date mismatch");
    expect(calvados3_builtin.metadata.nonbonded_terms.size() == 2, "CALVADOS3 nonbonded term count mismatch");
    expect(calvados3_builtin.metadata.nonbonded_terms.front().kind == "calvados", "CALVADOS3 AH term kind mismatch");
    expect(calvados3_builtin.metadata.nonbonded_terms.front().shifted, "CALVADOS3 AH term should be shifted");
    expect(
        std::abs(calvados3_builtin.metadata.chain_bond_k_kjmol_nm2 - 8033.0) < 1.0e-12 &&
            std::abs(calvados3_builtin.metadata.chain_bond_r0_nm - 0.38) < 1.0e-12,
        "CALVADOS3 backbone defaults mismatch");
    expect(
        calvados3_builtin.metadata.alchemical_softcore.scheme ==
            hpcmd::core::AlchemicalSoftcoreScheme::kBeutlerR6,
        "CALVADOS3 should default to Beutler r6 soft-core");
    expect(calvados3_builtin.residue_to_type.size() == 20, "CALVADOS3 residue table should cover 20 amino acids");
    expect(calvados3_builtin.residue_to_type.contains('W'), "CALVADOS3 residue table should include W");
    {
        // CALVADOS keeps lambda_ij = (lambda_i + lambda_j) / 2 unclamped; Trp-Trp has lambda > 1.
        const auto& w = calvados3_builtin.particle_params.at(calvados3_builtin.residue_to_type.at('W'));
        expect(w.hydropathy > 1.0, "CALVADOS3 Trp lambda should exceed 1");
        hpcmd::md::PairParameters ww;
        ww.sigma_nm = w.sigma;
        ww.epsilon_kjmol = calvados3_builtin.metadata.hps_epsilon_kjmol;
        const auto& ah_term = calvados3_builtin.metadata.nonbonded_terms.front();
        const double rc = ah_term.cutoff_nm;
        const double shift = std::pow(w.sigma / rc, 12.0) - std::pow(w.sigma / rc, 6.0);
        const double rmin = std::pow(2.0, 1.0 / 6.0) * w.sigma;
        const double eps = ww.epsilon_kjmol;
        const double lambda = w.hydropathy;
        const auto at_rmin = hpcmd::md::evaluate_native_pair_term("calvados", ah_term, ww, lambda, rmin);
        const double expected_rmin = eps * (4.0 * (0.25 - 0.5 - lambda * shift) + (1.0 - lambda));
        expect(std::abs(at_rmin.energy - expected_rmin) < 1.0e-12,
               "CALVADOS3 Trp-Trp AH well depth must use unclamped lambda");
        const double r_out = 1.3 * rmin;
        const double sr6 = std::pow(w.sigma / r_out, 6.0);
        const auto outside = hpcmd::md::evaluate_native_pair_term("calvados", ah_term, ww, lambda, r_out);
        expect(std::abs(outside.energy - eps * 4.0 * lambda * (sr6 * sr6 - sr6 - shift)) < 1.0e-12,
               "CALVADOS3 Trp-Trp AH tail must use unclamped lambda");
    }
    const auto mpipi2021_builtin = hpcmd::init::read_forcefield_params("mpipi2021");
    const auto mpipi_alias_builtin = hpcmd::init::read_forcefield_params("mpipi");
    expect(mpipi2021_builtin.metadata.id == "mpipi2021", "Mpipi builtin id mismatch");
    expect(mpipi_alias_builtin.metadata.hash == mpipi2021_builtin.metadata.hash, "Mpipi alias hash mismatch");
    expect(mpipi2021_builtin.metadata.model == "mpipi", "Mpipi model metadata mismatch");
    expect(mpipi2021_builtin.metadata.parameter_set == "mpipi2021", "Mpipi parameter set mismatch");
    expect(mpipi2021_builtin.metadata.type_names.size() == 40U, "Mpipi should expose 40 official atom types");
    expect(mpipi2021_builtin.particle_params.size() == 40U, "Mpipi residue row count mismatch");
    expect(mpipi2021_builtin.metadata.pair_parameters.size() == 820U, "Mpipi pair table row count mismatch");
    expect(!mpipi2021_builtin.metadata.pair_table_hash.empty(), "Mpipi pair table hash missing");
    expect(
        mpipi2021_builtin.metadata.alchemical_softcore.scheme ==
            hpcmd::core::AlchemicalSoftcoreScheme::kBeutlerR6,
        "Mpipi should default to Beutler r6 soft-core");
    expect(
        mpipi2021_builtin.metadata.nonbonded_exclusion_policy ==
            hpcmd::core::NonbondedExclusionPolicy::kExclude12Only,
        "Mpipi exclusion policy mismatch");
    expect(
        std::abs(mpipi2021_builtin.metadata.chain_bond_k_kjmol_nm2 - 8033.28) < 1.0e-12,
        "Mpipi chain bond force constant mismatch");
    expect(
        std::abs(mpipi2021_builtin.metadata.chain_bond_r0_nm - 0.381) < 1.0e-12,
        "Mpipi chain bond length mismatch");
    expect(mpipi2021_builtin.residue_to_type.at('M') == 0U, "Mpipi accessible residue mapping mismatch");
    expect(
        mpipi2021_builtin.residue_to_inaccessible_type.at('M') == 20U,
        "Mpipi inaccessible residue mapping mismatch");
    {
        const auto run_abf_runtime_smoke =
            [&](hpcmd::core::Model& model, const std::string& label) {
                model.name = label + "_abf_runtime_smoke";
                hpcmd::core::RunConfig abf_config;
                abf_config.runtime.worker_threads = 1;
                abf_config.runtime.threads_per_replica = 1;
                abf_config.md.minimize_steps = 0;
                abf_config.md.debye_exp_mode = hpcmd::core::DebyeExpMode::kStd;
                abf_config.md.warmup_steps = 0;
                abf_config.md.steps_per_iteration = 1;
                abf_config.md.checkpoint_interval_steps = 1;
                abf_config.remd.replicas = 1;
                abf_config.remd.iterations = 2;
                abf_config.remd.t_min_k = 300.0;
                abf_config.remd.t_max_k = 300.0;
                abf_config.cv.kind = hpcmd::core::RuntimeCvKind::kChainComAxis;
                abf_config.cv.chain = 0;
                abf_config.cv.chain_user_set = true;
                abf_config.cv.axis = 'x';
                abf_config.cv.stride_steps = 1;
                abf_config.bias.kind = hpcmd::core::BiasKind::kAbf;
                abf_config.abf.min_nm = -1.0;
                abf_config.abf.max_nm = 5.0;
                abf_config.abf.bin_width_nm = 1.0;
                abf_config.abf.min_samples = 1;
                abf_config.abf.force_cap_kjmol_nm = 500.0;
                abf_config.abf.state_stride_steps = 1;
                abf_config.abf.min_set = true;
                abf_config.abf.max_set = true;

                std::vector<hpcmd::md::ThermoSample> samples;
                const auto result = hpcmd::md::run_single_replica_md(
                    model,
                    abf_config,
                    [&](const hpcmd::md::ThermoSample& sample) {
                        samples.push_back(sample);
                    });
                expect(result.iterations_completed == 2U, label + " ABF runtime iteration mismatch");
                expect(!samples.empty(), label + " ABF runtime samples missing");
                const auto abf_sample = std::find_if(
                    samples.begin(),
                    samples.end(),
                    [](const hpcmd::md::ThermoSample& sample) {
                        return sample.bias_enabled &&
                               sample.bias_kind == hpcmd::core::BiasKind::kAbf &&
                               sample.abf_total_samples > 0U;
                    });
                expect(abf_sample != samples.end(), label + " ABF runtime did not update ABF bins");
                expect(
                    abf_sample != samples.end() &&
                        std::isfinite(abf_sample->cv_value_nm) &&
                        std::isfinite(abf_sample->abf_mean_force_kjmol_per_nm),
                    label + " ABF runtime sample should be finite");
            };

        auto hps_abf_model = build_minimizable_two_chain_model();
        run_abf_runtime_smoke(hps_abf_model, "hps");
        auto calvados_abf_model = build_minimizable_two_chain_model();
        calvados_abf_model.forcefield = calvados3_builtin.metadata;
        run_abf_runtime_smoke(calvados_abf_model, "calvados3");
        auto mpipi_abf_model = build_minimizable_two_chain_model();
        mpipi_abf_model.forcefield = mpipi2021_builtin.metadata;
        mpipi_abf_model.particles.type_id = {0U, 1U, 2U, 3U};
        run_abf_runtime_smoke(mpipi_abf_model, "mpipi2021");
        hpcmd::md::set_debye_exp_mode(hpcmd::core::DebyeExpMode::kStd);
    }
    {
        auto mpipi_model = build_minimizable_two_chain_model();
        mpipi_model.forcefield = mpipi2021_builtin.metadata;
        hpcmd::core::RunConfig mpipi_hrex_config;
        mpipi_hrex_config.remd.ensemble = hpcmd::core::EnsembleKind::kAlchemicalHrex;
        bool rejected = false;
        try {
            hpcmd::remd::validate_remd_forcefield_compatibility(mpipi_model, mpipi_hrex_config);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        expect(!rejected, "Mpipi alchemical HREX should use soft-core Wang-Frenkel");
        hpcmd::core::RunConfig mpipi_rest2_config;
        mpipi_rest2_config.remd.ensemble = hpcmd::core::EnsembleKind::kRest2;
        rejected = false;
        try {
            hpcmd::remd::validate_remd_forcefield_compatibility(mpipi_model, mpipi_rest2_config);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        expect(rejected, "Mpipi REST2 should remain unsupported");
    }
    {
        const auto named_fixture_root = unique_smoke_path("out_named_forcefield_fixture_smoke");
        const auto calvados_strong = run_named_forcefield_fixture_smoke(
            calvados3_builtin,
            "calvados3_llps_prone",
            "WWYY",
            true,
            named_fixture_root);
        const auto calvados_weak = run_named_forcefield_fixture_smoke(
            calvados3_builtin,
            "calvados3_weak_control",
            "GSGS",
            false,
            named_fixture_root);
        expect(calvados_strong.largest_cluster_fraction > calvados_weak.largest_cluster_fraction,
               "CALVADOS3 fixture strong/control largest-cluster proxy inverted");
        expect(calvados_strong.contact_pair_fraction > calvados_weak.contact_pair_fraction,
               "CALVADOS3 fixture strong/control contact proxy inverted");
        expect(std::isfinite(calvados_strong.potential_kjmol) &&
                   std::isfinite(calvados_weak.potential_kjmol),
               "CALVADOS3 fixture energies should be finite");

        const auto mpipi_strong = run_named_forcefield_fixture_smoke(
            mpipi2021_builtin,
            "mpipi2021_llps_prone",
            "WWYY",
            true,
            named_fixture_root);
        const auto mpipi_weak = run_named_forcefield_fixture_smoke(
            mpipi2021_builtin,
            "mpipi2021_weak_control",
            "GSGS",
            false,
            named_fixture_root);
        expect(mpipi_strong.largest_cluster_fraction > mpipi_weak.largest_cluster_fraction,
               "Mpipi2021 fixture strong/control largest-cluster proxy inverted");
        expect(mpipi_strong.contact_pair_fraction > mpipi_weak.contact_pair_fraction,
               "Mpipi2021 fixture strong/control contact proxy inverted");
        expect(std::isfinite(mpipi_strong.potential_kjmol) &&
                   std::isfinite(mpipi_weak.potential_kjmol),
               "Mpipi2021 fixture energies should be finite");
    }
    {
        const auto scan_template_root = unique_smoke_path("out_named_forcefield_scan_template_smoke");
        std::filesystem::create_directories(scan_template_root);
        auto write_scan_template = [&](const std::filesystem::path& path, std::string_view ff) {
            std::ofstream prom(path);
            prom << "[system]\n";
            prom << "name=" << ff << "_m4_template_smoke\n";
            prom << "bond_k=8033.28\n";
            prom << "bond_r0_nm=0.381\n";
            prom << "box_size_nm=12.0\n\n";
            prom << "[forcefield]\n";
            prom << "name=" << ff << "\n";
            prom << "param_file=" << ff << "\n\n";
            prom << "[packing]\n";
            prom << "chain_builder=zigzag\n";
            prom << "placement_mode=cubic_grid\n";
            prom << "chain_margin_nm=0.5\n";
            prom << "grid_margin_nm=0.5\n";
            prom << "random_rotate=false\n";
            prom << "jitter_nm=0.0\n";
            prom << "minimization_steps=0\n";
            prom << "minimization_max_displacement_nm=0.005\n";
            prom << "minimization_force_tolerance=500.0\n";
            prom << "overlap_scale=0.9\n";
            prom << "packing_retry_limit=10000\n\n";
            prom << "[species]\n";
            prom << "name=" << ff << "_template_chain\n";
            prom << "sequence=WWYYGGSS\n";
            prom << "chain_count=4\n";
        };
        const auto calvados_template = scan_template_root / "calvados3_template.prom";
        const auto mpipi_template = scan_template_root / "mpipi2021_template.prom";
        write_scan_template(calvados_template, "calvados3");
        write_scan_template(mpipi_template, "mpipi2021");
        const auto calvados_spec = hpcmd::init::read_init_spec(calvados_template);
        const auto calvados_build = hpcmd::init::build_model_from_spec(calvados_spec, 20260603U);
        expect(calvados_build.ok, "CALVADOS3 scan template should build");
        expect(calvados_build.model.forcefield.parameter_set == "calvados3",
               "CALVADOS3 scan template forcefield mismatch");
        expect(calvados_build.model.chain_count == 4U, "CALVADOS3 scan template chain count mismatch");
        expect(calvados_build.model.particle_count() == 32U, "CALVADOS3 scan template particle count mismatch");
        const auto mpipi_spec = hpcmd::init::read_init_spec(mpipi_template);
        const auto mpipi_build = hpcmd::init::build_model_from_spec(mpipi_spec, 20260603U);
        expect(mpipi_build.ok, "Mpipi2021 scan template should build");
        expect(mpipi_build.model.forcefield.parameter_set == "mpipi2021",
               "Mpipi2021 scan template forcefield mismatch");
        expect(mpipi_build.model.forcefield.pair_parameters.size() == 820U,
               "Mpipi2021 scan template pair table missing");
        expect(mpipi_build.model.chain_count == 4U, "Mpipi2021 scan template chain count mismatch");
        expect(mpipi_build.model.particle_count() == 32U, "Mpipi2021 scan template particle count mismatch");
    }
    {
        const auto bad_calvados_path = pff_smoke_root / "bad_calvados.pff";
        {
            std::ofstream bad(bad_calvados_path);
            bad << "[forcefield]\n";
            bad << "name=bad_calvados\n";
            bad << "model=calvados\n";
            bad << "parameter_set=calvados9\n";
            bad << "representation=ca\n";
        }
        bool rejected = false;
        try {
            (void)hpcmd::init::read_forcefield_params(bad_calvados_path);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        expect(rejected, "Unknown CALVADOS parameter set should be rejected");
    }
    {
        const auto custom_calvados_path = pff_smoke_root / "custom_calvados.pff";
        {
            std::ofstream custom(custom_calvados_path);
            custom << "[forcefield]\n";
            custom << "name=custom_calvados\n";
            custom << "model=calvados\n";
            custom << "parameter_set=calvados3\n";
            custom << "representation=ca\n";
        }
        const auto custom = hpcmd::init::read_forcefield_params(custom_calvados_path);
        expect(
            custom.metadata.alchemical_softcore.scheme ==
                    hpcmd::core::AlchemicalSoftcoreScheme::kBeutlerR6 &&
                custom.metadata.alchemical_softcore.radial_power == 6U &&
                custom.metadata.alchemical_softcore.lambda_power == 2U,
            "Named custom CALVADOS .pff should inherit production soft-core defaults");
    }
    {
        const auto bad_representation_path = pff_smoke_root / "bad_calvados_representation.pff";
        {
            std::ofstream bad(bad_representation_path);
            bad << "[forcefield]\n";
            bad << "name=bad_calvados\n";
            bad << "model=calvados\n";
            bad << "parameter_set=calvados3\n";
            bad << "representation=sidechain\n";
        }
        bool rejected = false;
        try {
            (void)hpcmd::init::read_forcefield_params(bad_representation_path);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        expect(rejected, "Invalid CALVADOS representation should be rejected");
    }
    {
        const auto incomplete_mpipi_path = pff_smoke_root / "incomplete_mpipi.pff";
        {
            std::ofstream bad(incomplete_mpipi_path);
            bad << "[forcefield]\n";
            bad << "name=mpipi2021\n";
            bad << "model=mpipi\n";
            bad << "parameter_set=mpipi2021\n";
        }
        bool rejected = false;
        try {
            (void)hpcmd::init::read_forcefield_params(incomplete_mpipi_path);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        expect(rejected, "Incomplete Mpipi .pff pair table should be rejected");
    }

    auto v2_force_model = build_minimizable_two_chain_model();
    v2_force_model.forcefield = parsed_pff.metadata;
    v2_force_model.particles.type_id = {0U, 1U, 0U, 1U};
    v2_force_model.residue_names = {"ALA", "GLY", "ALA", "GLY"};
    v2_force_model.bead_names = {"A0", "G1", "A2", "G3"};
    v2_force_model.angles.push_back(hpcmd::core::Angle{0, 1, 2, 10.0, 2.0});
    v2_force_model.dihedrals.push_back(hpcmd::core::Dihedral{0, 1, 2, 3, 0.5, 3.0, 0.0});
    const auto force_plan = hpcmd::md::make_force_plan(v2_force_model);
    expect(force_plan.forcefield_id == "smoke_cg", "Force plan forcefield id mismatch");
    expect(force_plan.nonbonded_terms.size() == 2, "Force plan nonbonded term count mismatch");
    expect(force_plan.has_short_range_pair, "Force plan should map Ashbaugh-Hatch onto a short-range pair term");
    expect(force_plan.has_debye_huckel, "Force plan Debye term missing");
    expect(std::abs(force_plan.max_pair_cutoff_nm - 3.1) < 1.0e-12, "Force plan cutoff mismatch");
    const auto pair_matrix = hpcmd::md::build_pair_param_matrix(v2_force_model);
    expect(pair_matrix.type_count >= 2, "Pair parameter matrix type count mismatch");
    expect(pair_matrix.at(0U, 1U).has_override, "Pair parameter matrix override missing");
    expect(std::abs(pair_matrix.at(0U, 1U).epsilon_kjmol - 1.75) < 1.0e-12, "Pair parameter override epsilon mismatch");

    const auto pfespec_path = pff_smoke_root / "transfer.pfespec";
    {
        std::ofstream spec(pfespec_path);
        spec << "[alchemical]\n";
        spec << "tagged_chain=0\n";
        spec << "mode=separate_box\n";
        spec << "standard_state_molar=1.0\n";
        spec << "softcore_alpha=0.7\n\n";
        spec << "[lambda_schedule]\n";
        spec << "preset=alchemical-default-32\n\n";
        spec << "[restraint]\n";
        spec << "type=com-flat-bottom\n";
        spec << "axis=z\n";
        spec << "k_kjmol_nm2=10.0\n";
        spec << "dense_center_nm=1.0\n";
        spec << "dilute_center_nm=3.0\n";
        spec << "half_width_nm=0.5\n\n";
        spec << "[separate_box]\n";
        spec << "dense_manifest=dense/remd_manifest.json\n";
        spec << "dilute_manifest=dilute/remd_manifest.json\n";
    }
    const auto fe_config = hpcmd::fe::read_alchemical_spec(pfespec_path);
    expect(fe_config.enabled, "Alchemical spec should enable FE mode");
    expect(fe_config.tagged_chain == 0U, "Alchemical tagged chain mismatch");
    expect(fe_config.reference_mode == "separate_box", "Alchemical mode mismatch");
    expect(std::abs(fe_config.softcore_alpha - 0.7) < 1.0e-12, "Alchemical softcore alpha mismatch");
    hpcmd::core::RemdConfig alchemical_remd_config;
    alchemical_remd_config.replicas = 4;
    alchemical_remd_config.ensemble = hpcmd::core::EnsembleKind::kAlchemicalHrex;
    const auto alchemical_plan = hpcmd::remd::make_replica_exchange_plan(alchemical_remd_config);
    expect(alchemical_plan.lambda_count == 4U, "Alchemical HREX lambda count mismatch");
    expect(std::abs(alchemical_plan.hamiltonian_states.back().lambda) < 1.0e-12, "Alchemical endpoint lambda mismatch");
    expect(
        std::abs(alchemical_plan.hamiltonian_states.front().debye_scale - 1.0) < 1.0e-12 &&
            std::abs(alchemical_plan.hamiltonian_states.front().hps_scale - 1.0) < 1.0e-12 &&
            std::abs(alchemical_plan.hamiltonian_states[1].debye_scale - 1.0 / 3.0) < 1.0e-12 &&
            std::abs(alchemical_plan.hamiltonian_states[1].hps_scale - 1.0) < 1.0e-12 &&
            std::abs(alchemical_plan.hamiltonian_states[2].debye_scale) < 1.0e-12 &&
            std::abs(alchemical_plan.hamiltonian_states[2].hps_scale - 2.0 / 3.0) < 1.0e-12 &&
            std::abs(alchemical_plan.hamiltonian_states.back().debye_scale) < 1.0e-12 &&
            std::abs(alchemical_plan.hamiltonian_states.back().hps_scale) < 1.0e-12,
        "Alchemical default schedule should decouple electrostatics before nonbonded interactions");
    const auto lambda_schedule_path = pff_smoke_root / "lambda_schedule.csv";
    {
        std::ofstream schedule(lambda_schedule_path);
        schedule << "lambda_index,lambda_elec,lambda_nb\n";
        schedule << "0,1.0,1.0\n";
        schedule << "1,0.8,1.0\n";
        schedule << "2,0.0,0.4\n";
        schedule << "3,0.0,0.0\n";
    }
    alchemical_remd_config.lambda_schedule_path = lambda_schedule_path.string();
    const auto custom_alchemical_plan =
        hpcmd::remd::make_replica_exchange_plan(alchemical_remd_config);
    expect(
        std::abs(custom_alchemical_plan.hamiltonian_states[1].debye_scale - 0.8) < 1.0e-12 &&
            std::abs(custom_alchemical_plan.hamiltonian_states[2].hps_scale - 0.4) < 1.0e-12 &&
            !custom_alchemical_plan.lambda_schedule_hash.empty(),
        "Custom alchemical schedule should override preset and expose a hash");
    const auto bad_lambda_schedule_path = pff_smoke_root / "bad_lambda_schedule.csv";
    {
        std::ofstream schedule(bad_lambda_schedule_path);
        schedule << "lambda_index,lambda_elec,lambda_nb\n";
        schedule << "0,1.0,1.0\n";
        schedule << "1,0.8,1.0\n";
        schedule << "2,0.0,0.4\n";
        schedule << "3,0.0,0.2\n";
    }
    alchemical_remd_config.lambda_schedule_path = bad_lambda_schedule_path.string();
    bool rejected_bad_lambda_schedule = false;
    try {
        (void)hpcmd::remd::make_replica_exchange_plan(alchemical_remd_config);
    } catch (const std::runtime_error&) {
        rejected_bad_lambda_schedule = true;
    }
    expect(rejected_bad_lambda_schedule, "Custom alchemical schedule must end at fully decoupled state");
    alchemical_remd_config.lambda_schedule_path = "missing_lambda_schedule_after_resume.csv";
    alchemical_remd_config.lambda_schedule_hash = custom_alchemical_plan.lambda_schedule_hash;
    alchemical_remd_config.resolved_lambda_states = custom_alchemical_plan.resolved_lambda_states;
    const auto resumed_alchemical_plan =
        hpcmd::remd::make_replica_exchange_plan(alchemical_remd_config);
    expect(
        resumed_alchemical_plan.lambda_schedule_hash == custom_alchemical_plan.lambda_schedule_hash &&
            std::abs(resumed_alchemical_plan.hamiltonian_states[2].hps_scale - 0.4) < 1.0e-12,
        "Resolved alchemical schedule should make resume independent of the source CSV");

    auto alchemical_model = build_minimizable_two_chain_model();
    hpcmd::fe::apply_alchemical_config_to_model(alchemical_model, fe_config, false);
    alchemical_model.alchemical.lambda_nb = 0.5;
    alchemical_model.alchemical.lambda_elec = 0.5;
    auto alchemical_state = hpcmd::md::clone_soa_state(alchemical_model.initial_state);
    hpcmd::md::PairTileEnumerator alchemical_pairs(3.0, 0.2);
    const auto& alchemical_tiles = alchemical_pairs.tile_pairs(alchemical_model, alchemical_state);
    alchemical_state.zero_forces();
    const auto alchemical_force = hpcmd::md::compute_alchemical_forces(
        alchemical_model,
        alchemical_state,
        alchemical_tiles,
        alchemical_pairs.tile_width());
    const auto alchemical_energy = hpcmd::md::compute_alchemical_energy_only(
        alchemical_model,
        alchemical_state,
        alchemical_tiles,
        alchemical_pairs.tile_width());
    expect(alchemical_force.tagged_particles == 2U, "Alchemical tagged particle count mismatch");
    expect(
        std::abs(alchemical_force.potential_energy_kjmol - alchemical_energy.potential_energy_kjmol) < 1.0e-8,
        "Alchemical energy-only path must match force path energy");
    {
        auto mpipi_alchemical_model = build_minimizable_two_chain_model();
        mpipi_alchemical_model.forcefield = mpipi2021_builtin.metadata;
        mpipi_alchemical_model.particles.type_id = {0U, 0U, 0U, 0U};
        hpcmd::fe::apply_alchemical_config_to_model(mpipi_alchemical_model, fe_config, false);
        mpipi_alchemical_model.alchemical.lambda_nb = 0.5;
        mpipi_alchemical_model.alchemical.lambda_elec = 0.5;
        auto mpipi_alchemical_state = hpcmd::md::clone_soa_state(mpipi_alchemical_model.initial_state);
        hpcmd::md::PairTileEnumerator mpipi_alchemical_pairs(
            hpcmd::md::force_plan_pair_cutoff_nm(mpipi_alchemical_model),
            0.2);
        const auto& mpipi_alchemical_tiles =
            mpipi_alchemical_pairs.tile_pairs(mpipi_alchemical_model, mpipi_alchemical_state);
        mpipi_alchemical_state.zero_forces();
        const auto mpipi_midpoint = hpcmd::md::compute_alchemical_forces(
            mpipi_alchemical_model,
            mpipi_alchemical_state,
            mpipi_alchemical_tiles,
            mpipi_alchemical_pairs.tile_width());
        expect(
            std::isfinite(mpipi_midpoint.hps_potential_kjmol) &&
                std::isfinite(mpipi_midpoint.dhdl_nb_kjmol) &&
                std::isfinite(mpipi_midpoint.max_pair_force_norm),
            "Mpipi soft-core Wang-Frenkel midpoint should remain finite");
        mpipi_alchemical_model.alchemical.lambda_nb = 0.0;
        const auto mpipi_decoupled = hpcmd::md::compute_alchemical_energy_only(
            mpipi_alchemical_model,
            mpipi_alchemical_state,
            mpipi_alchemical_tiles,
            mpipi_alchemical_pairs.tile_width());
        expect(
            std::abs(mpipi_decoupled.hps_potential_kjmol) < 1.0e-12,
            "Mpipi soft-core Wang-Frenkel endpoint should decouple nonbonded energy");
    }
    {
        hpcmd::core::ForcefieldTermDescriptor term;
        term.name = "mpipi_wf";
        term.kind = "wang_frenkel";
        term.cutoff_nm = 3.0;
        term.scale = 1.0;
        hpcmd::md::PairParameters pair;
        pair.sigma_nm = 1.0;
        pair.epsilon_kjmol = 2.0;
        pair.nu = 1.0;
        pair.mu = 2.0;
        pair.cutoff_nm = 3.0;
        pair.has_sigma = true;
        pair.has_epsilon = true;
        pair.has_cutoff = true;
        const hpcmd::core::AlchemicalSoftcoreConfig softcore{
            hpcmd::core::AlchemicalSoftcoreScheme::kBeutlerR6,
            0.5,
            6U,
            2U,
        };
        constexpr double r = 1.3;
        constexpr double lambda = 0.5;
        constexpr double epsilon = 1.0e-6;
        const auto evaluate = [&](double distance, double lambda_nb) {
            return hpcmd::md::evaluate_softcore_native_pair_term(
                "wang_frenkel",
                term,
                pair,
                0.0,
                distance,
                lambda_nb,
                softcore);
        };
        const auto midpoint = evaluate(r, lambda);
        const double finite_difference_dhdl =
            (evaluate(r, lambda + epsilon).energy -
             evaluate(r, lambda - epsilon).energy) /
            (2.0 * epsilon);
        const double finite_difference_dudr =
            (evaluate(r + epsilon, lambda).energy -
             evaluate(r - epsilon, lambda).energy) /
            (2.0 * epsilon);
        expect(
            std::abs(midpoint.dhdl - finite_difference_dhdl) < 1.0e-6,
            "Soft-core Wang-Frenkel analytic dhdl should match finite difference");
        expect(
            std::abs(midpoint.force_over_r * r - finite_difference_dudr) < 1.0e-6,
            "Soft-core Wang-Frenkel analytic force should match finite difference");
        const auto endpoint = evaluate(r, 0.0);
        const double endpoint_finite_difference = evaluate(r, epsilon).energy / epsilon;
        expect(std::abs(endpoint.energy) < 1.0e-12, "Soft-core endpoint energy should vanish");
        expect(
            std::abs(endpoint.dhdl - endpoint_finite_difference) < 1.0e-4,
            "Soft-core endpoint dhdl should retain the one-sided derivative");
    }
    {
        hpcmd::core::ForcefieldTermDescriptor term;
        term.name = "calvados_ah";
        term.kind = "calvados";
        term.cutoff_nm = 2.0;
        term.scale = 1.0;
        term.shifted = true;
        hpcmd::md::PairParameters pair;
        pair.sigma_nm = 0.618;
        pair.epsilon_kjmol = 0.8368;
        pair.lambda = 0.65;
        pair.has_sigma = true;
        pair.has_epsilon = true;
        pair.has_lambda = true;
        const hpcmd::core::AlchemicalSoftcoreConfig softcore{
            hpcmd::core::AlchemicalSoftcoreScheme::kBeutlerR6,
            0.5,
            6U,
            2U,
        };
        constexpr double r = 0.85;
        constexpr double lambda = 0.5;
        constexpr double epsilon = 1.0e-6;
        const auto evaluate = [&](double distance, double lambda_nb) {
            return hpcmd::md::evaluate_softcore_native_pair_term(
                "calvados",
                term,
                pair,
                0.65,
                distance,
                lambda_nb,
                softcore);
        };
        const auto midpoint = evaluate(r, lambda);
        const double finite_difference_dhdl =
            (evaluate(r, lambda + epsilon).energy -
             evaluate(r, lambda - epsilon).energy) /
            (2.0 * epsilon);
        const double finite_difference_dudr =
            (evaluate(r + epsilon, lambda).energy -
             evaluate(r - epsilon, lambda).energy) /
            (2.0 * epsilon);
        expect(
            std::abs(midpoint.dhdl - finite_difference_dhdl) < 1.0e-7,
            "Soft-core CALVADOS analytic dhdl should match finite difference");
        expect(
            std::abs(midpoint.force_over_r * r - finite_difference_dudr) < 1.0e-7,
            "Soft-core CALVADOS analytic force should match finite difference");
        const auto endpoint = evaluate(r, 0.0);
        expect(
            std::abs(endpoint.energy) < 1.0e-12 && std::abs(endpoint.dhdl) > 1.0e-8,
            "Soft-core CALVADOS endpoint should decouple energy but retain dhdl");
    }

    {
        auto cv_model = build_minimizable_two_chain_model();
        auto cv_state = hpcmd::md::clone_soa_state(cv_model.initial_state);
        cv_state.zero_forces();
        hpcmd::core::CvConfig cv_config;
        cv_config.kind = hpcmd::core::RuntimeCvKind::kChainComAxis;
        cv_config.chain = 0;
        cv_config.chain_user_set = true;
        cv_config.axis = 'x';
        cv_config.stride_steps = 1;
        hpcmd::core::BiasConfig bias_config;
        bias_config.kind = hpcmd::core::BiasKind::kHarmonic;
        bias_config.k_kjmol_nm2 = 40.0;
        bias_config.center_nm = 0.0;
        hpcmd::md::ScaffoldForceSummary cv_summary;
        hpcmd::md::apply_cv_bias_forces(cv_model, cv_state, cv_config, bias_config, cv_summary);
        expect(cv_summary.cv_enabled, "CV summary should be enabled");
        expect(cv_summary.bias_enabled, "Bias summary should be enabled");
        expect(std::abs(cv_summary.cv_value_nm - 0.25) < 1.0e-12, "Chain COM CV value mismatch");
        expect(std::abs(cv_summary.bias_energy_kjmol - 1.25) < 1.0e-12, "Harmonic bias energy mismatch");
        expect(cv_state.fx[0] < 0.0 && cv_state.fx[1] < 0.0, "Harmonic bias force direction mismatch");
    }

    auto make_pair_force_model = [](std::string kind, double distance_nm) {
        hpcmd::core::Model model;
        model.name = "pair_force_smoke";
        model.box.a = {10.0, 0.0, 0.0};
        model.box.b = {0.0, 10.0, 0.0};
        model.box.c = {0.0, 0.0, 10.0};
        model.chain_count = 2;
        model.chain_offsets = {0, 1, 2};
        model.particles.resize(2);
        model.initial_state.resize(2);
        model.forcefield.id = "pair_force_smoke";
        model.forcefield.hps_epsilon_kjmol = 2.0;
        model.forcefield.debye_screening_length_nm = 1.0;
        model.forcefield.debye_electrostatic_coeff = 2.0;
        model.forcefield.electrostatic_scale = 1.0;
        model.forcefield.type_names = {"A", "B"};
        model.forcefield.nonbonded_terms.push_back(
            hpcmd::core::ForcefieldTermDescriptor{kind, kind, "lorentz_berthelot", 3.0, 0.0, 1.0, false, false});
        model.particles.type_id = {0U, 1U};
        for (std::size_t i = 0; i < model.initial_state.padded_count; ++i) {
            model.particles.mass[i] = i < 2 ? 100.0 : 0.0;
            model.particles.sigma[i] = i < 2 ? 1.0 : 0.0;
            model.particles.hydropathy[i] = i < 2 ? 0.5 : 0.0;
            model.particles.charge[i] = 0.0;
            model.initial_state.x[i] = 0.0;
            model.initial_state.y[i] = 0.0;
            model.initial_state.z[i] = 0.0;
            model.initial_state.vx[i] = 0.0;
            model.initial_state.vy[i] = 0.0;
            model.initial_state.vz[i] = 0.0;
        }
        model.initial_state.x[1] = distance_nm;
        if (kind == "debye_huckel") {
            model.particles.charge[0] = 1.0;
            model.particles.charge[1] = -1.0;
        }
        return model;
    };

    {
        auto model = make_pair_force_model("lennard_jones", std::pow(2.0, 1.0 / 6.0));
        hpcmd::md::PairTileEnumerator pairs(hpcmd::md::force_plan_pair_cutoff_nm(model));
        auto pair_state = hpcmd::md::clone_soa_state(model.initial_state);
        const auto summary = hpcmd::md::compute_scaffold_forces(model, pair_state, pairs, 1);
        expect(std::abs(summary.hps_potential_kjmol + 2.0) < 1.0e-10, "LJ reference energy mismatch");
        expect(std::abs(pair_state.fx[0]) < 1.0e-8, "LJ force should vanish at rmin");
    }
    {
        auto model = make_pair_force_model("wca", 1.0);
        hpcmd::md::PairTileEnumerator pairs(hpcmd::md::force_plan_pair_cutoff_nm(model));
        auto pair_state = hpcmd::md::clone_soa_state(model.initial_state);
        const auto summary = hpcmd::md::compute_scaffold_forces(model, pair_state, pairs, 1);
        expect(std::abs(summary.hps_potential_kjmol - 2.0) < 1.0e-10, "WCA reference energy mismatch");
        expect(pair_state.fx[0] < 0.0 && pair_state.fx[1] > 0.0, "WCA force direction mismatch");
    }
    {
        auto model = make_pair_force_model("ashbaugh_hatch", std::pow(2.0, 1.0 / 6.0));
        hpcmd::md::PairTileEnumerator pairs(hpcmd::md::force_plan_pair_cutoff_nm(model));
        auto pair_state = hpcmd::md::clone_soa_state(model.initial_state);
        const auto summary = hpcmd::md::compute_scaffold_forces(model, pair_state, pairs, 1);
        expect(std::abs(summary.hps_potential_kjmol + 1.0) < 1.0e-10, "Ashbaugh-Hatch reference energy mismatch");
    }
    {
        auto model = make_pair_force_model("calvados", std::pow(2.0, 1.0 / 6.0));
        model.forcefield.nonbonded_terms.front().shifted = true;
        hpcmd::md::PairTileEnumerator pairs(hpcmd::md::force_plan_pair_cutoff_nm(model));
        auto pair_state = hpcmd::md::clone_soa_state(model.initial_state);
        const auto summary = hpcmd::md::compute_scaffold_forces(model, pair_state, pairs, 1);
        const double cutoff = model.forcefield.nonbonded_terms.front().cutoff_nm;
        const double sigma = 1.0;
        const double epsilon = 2.0;
        const double lambda = 0.5;
        const double sr = sigma / cutoff;
        const double lj_cutoff = 4.0 * epsilon * (std::pow(sr, 12.0) - std::pow(sr, 6.0));
        const double expected = -epsilon + epsilon * (1.0 - lambda) - lambda * lj_cutoff;
        expect(std::abs(summary.hps_potential_kjmol - expected) < 1.0e-10, "CALVADOS shifted AH energy mismatch");
    }
    {
        auto model = make_pair_force_model("wang_frenkel", 1.3);
        hpcmd::core::ForcefieldPairParameter pair;
        pair.type_i = 0U;
        pair.type_j = 1U;
        pair.kind = "wang_frenkel";
        pair.epsilon_kjmol = 2.0;
        pair.sigma_nm = 1.0;
        pair.nu = 1.0;
        pair.mu = 2.0;
        pair.cutoff_nm = 3.0;
        model.forcefield.pair_parameters.push_back(pair);
        hpcmd::md::PairTileEnumerator pairs(hpcmd::md::force_plan_pair_cutoff_nm(model));
        auto pair_state = hpcmd::md::clone_soa_state(model.initial_state);
        const auto summary = hpcmd::md::compute_scaffold_forces(model, pair_state, pairs, 1);
        const double p = 2.0 * pair.mu;
        const double q = 2.0 * pair.nu;
        const double rc_sigma = pair.cutoff_nm / pair.sigma_nm;
        const double alpha =
            2.0 * pair.nu * std::pow(rc_sigma, p) *
            std::pow(
                (1.0 + 2.0 * pair.nu) /
                    (2.0 * pair.nu * (std::pow(rc_sigma, p) - 1.0)),
                2.0 * pair.nu + 1.0);
        const double expected =
            pair.epsilon_kjmol * alpha *
            (std::pow(pair.sigma_nm / 1.3, p) - 1.0) *
            std::pow(std::pow(pair.cutoff_nm / 1.3, p) - 1.0, q);
        expect(std::abs(summary.hps_potential_kjmol - expected) < 1.0e-10, "Wang-Frenkel reference energy mismatch");
        expect(pair_state.fx[0] > 0.0 && pair_state.fx[1] < 0.0, "Wang-Frenkel force direction mismatch");
    }
    {
        auto model = make_pair_force_model("lennard_jones", 1.0);
        model.chain_count = 1;
        model.chain_offsets = {0U, 3U};
        model.particles.resize(3);
        model.initial_state.resize(3);
        model.particles.type_id = {0U, 0U, 0U};
        for (std::size_t i = 0; i < model.initial_state.padded_count; ++i) {
            model.particles.mass[i] = i < 3U ? 100.0 : 0.0;
            model.particles.sigma[i] = i < 3U ? 1.0 : 0.0;
            model.particles.hydropathy[i] = i < 3U ? 0.5 : 0.0;
            model.particles.charge[i] = 0.0;
            model.initial_state.x[i] = 0.5 * static_cast<double>(i);
        }
        hpcmd::md::PairTileEnumerator legacy_pairs(2.0);
        (void)legacy_pairs.tile_pairs(model, model.initial_state);
        expect(legacy_pairs.metrics().particle_pairs == 0U, "Legacy pairlist should exclude same-chain 1-3 pairs");
        model.forcefield.nonbonded_exclusion_policy =
            hpcmd::core::NonbondedExclusionPolicy::kExclude12Only;
        (void)legacy_pairs.tile_pairs(model, model.initial_state);
        expect(legacy_pairs.metrics().particle_pairs == 1U, "Mpipi pairlist should include same-chain 1-3 pairs");
    }
    {
        auto model = make_pair_force_model("debye_huckel", 1.0);
        hpcmd::md::PairTileEnumerator pairs(hpcmd::md::force_plan_pair_cutoff_nm(model));
        auto pair_state = hpcmd::md::clone_soa_state(model.initial_state);
        const auto summary = hpcmd::md::compute_scaffold_forces(model, pair_state, pairs, 1);
        expect(std::abs(summary.debye_potential_kjmol + 2.0 / std::exp(1.0)) < 1.0e-10, "Debye reference energy mismatch");
        expect(pair_state.fx[0] > 0.0 && pair_state.fx[1] < 0.0, "Debye force direction mismatch");
    }
    {
        auto model = make_pair_force_model("lennard_jones", 1.3);
        hpcmd::md::PairTileEnumerator energy_pairs(hpcmd::md::force_plan_pair_cutoff_nm(model));
        auto energy_state = hpcmd::md::clone_soa_state(model.initial_state);
        (void)energy_pairs.tile_pairs(model, energy_state);
        energy_state.fx[0] = 123.0;
        energy_state.fy[0] = -7.0;
        energy_state.fz[1] = 9.0;
        const auto energy_only =
            hpcmd::md::compute_scaffold_energy_only(model, energy_state, energy_pairs);
        expect(energy_pairs.has_cached_tile_pairs(), "Energy-only path should reuse a cached pairlist");
        expect(energy_state.fx[0] == 123.0 && energy_state.fy[0] == -7.0 && energy_state.fz[1] == 9.0,
               "Energy-only path must not mutate force buffers");

        hpcmd::md::PairTileEnumerator force_pairs(hpcmd::md::force_plan_pair_cutoff_nm(model));
        auto force_state = hpcmd::md::clone_soa_state(model.initial_state);
        const auto force_summary = hpcmd::md::compute_scaffold_forces(model, force_state, force_pairs, 1);
        expect(
            std::abs(energy_only.potential_energy_kjmol - force_summary.potential_energy_kjmol) < 1.0e-10,
            "Energy-only potential should match force path potential");
    }
    {
        auto fused_model = build_minimizable_two_chain_model();
        fused_model.particles.charge[0] = 1.0;
        fused_model.particles.charge[1] = -0.25;
        fused_model.particles.charge[2] = -1.0;
        fused_model.particles.charge[3] = 0.5;
        fused_model.particles.hydropathy[0] = 0.1;
        fused_model.particles.hydropathy[1] = 0.8;
        fused_model.particles.hydropathy[2] = 0.4;
        fused_model.particles.hydropathy[3] = 0.7;
        fused_model.initial_state.y[2] = 0.2;
        fused_model.initial_state.z[3] = -0.1;
        expect(
            hpcmd::md::can_use_fused_hps_debye(fused_model),
            "Default HPS-Debye model should use fused fast path");

        hpcmd::md::PairTileEnumerator fused_pairs(
            hpcmd::md::force_plan_pair_cutoff_nm(fused_model),
            hpcmd::md::kDefaultNeighborSkinNm,
            hpcmd::core::kAvx2DoubleLaneCount,
            hpcmd::core::PairlistMode::kAuto,
            true);
        auto generic_state = hpcmd::md::clone_soa_state(fused_model.initial_state);
        auto fused_state = hpcmd::md::clone_soa_state(fused_model.initial_state);
        const auto& fused_tiles = fused_pairs.tile_pairs(fused_model, generic_state);
        generic_state.zero_forces();
        fused_state.zero_forces();
        const auto generic = hpcmd::md::compute_cg_nonbonded_forces_range(
            fused_model,
            generic_state,
            hpcmd::md::ForceBufferView{
                generic_state.fx.data(),
                generic_state.fy.data(),
                generic_state.fz.data()},
            fused_tiles,
            0,
            fused_tiles.size(),
            hpcmd::core::kAvx2DoubleLaneCount);
        const auto fused = hpcmd::md::compute_hps_debye_fused_forces_avx2_range(
            fused_model,
            fused_state,
            hpcmd::md::ForceBufferView{
                fused_state.fx.data(),
                fused_state.fy.data(),
                fused_state.fz.data()},
            fused_tiles,
            0,
            fused_tiles.size());
        expect(
            std::abs(generic.hps_potential_kjmol - fused.hps_potential_kjmol) <
                1.0e-10 * std::max(1.0, std::abs(generic.hps_potential_kjmol)),
            "Fused HPS energy should match generic path");
        expect(
            std::abs(generic.debye_potential_kjmol - fused.debye_potential_kjmol) < 1.0e-10,
            "Fused Debye energy should match generic path");
        expect(generic.hps_pairs == fused.hps_pairs, "Fused HPS pair count mismatch");
        expect(generic.debye_pairs == fused.debye_pairs, "Fused Debye pair count mismatch");
        for (std::size_t particle = 0; particle < fused_model.particle_count(); ++particle) {
            const double force_scale = std::max(
                1.0,
                std::max(
                    std::max(std::abs(generic_state.fx[particle]), std::abs(fused_state.fx[particle])),
                    std::max(
                        std::max(std::abs(generic_state.fy[particle]), std::abs(fused_state.fy[particle])),
                        std::max(std::abs(generic_state.fz[particle]), std::abs(fused_state.fz[particle])))));
            const double force_tolerance = 1.0e-8 + 1.0e-12 * force_scale;
            if (std::abs(generic_state.fx[particle] - fused_state.fx[particle]) > force_tolerance ||
                std::abs(generic_state.fy[particle] - fused_state.fy[particle]) > force_tolerance ||
                std::abs(generic_state.fz[particle] - fused_state.fz[particle]) > force_tolerance) {
                std::ostringstream message;
                message << std::setprecision(17)
                        << "Fused force mismatch particle=" << particle
                        << " tolerance=" << force_tolerance
                        << " generic=(" << generic_state.fx[particle] << ","
                        << generic_state.fy[particle] << "," << generic_state.fz[particle]
                        << ") fused=(" << fused_state.fx[particle] << ","
                        << fused_state.fy[particle] << "," << fused_state.fz[particle] << ")";
                throw std::runtime_error(message.str());
            }
        }
        auto team_state = hpcmd::md::clone_soa_state(fused_model.initial_state);
        hpcmd::md::PairTileEnumerator team_pairs(
            hpcmd::md::force_plan_pair_cutoff_nm(fused_model),
            hpcmd::md::kDefaultNeighborSkinNm,
            hpcmd::core::kAvx2DoubleLaneCount,
            hpcmd::core::PairlistMode::kAuto,
            true);
        hpcmd::md::ScaffoldForceSummary team_summary;
        hpcmd::md::LangevinTeam fused_team(
            2,
            hpcmd::md::resolve_kernel_dispatch(hpcmd::core::ResolvedSimdBackend::kAvx2));
        fused_team.compute_forces(fused_model, team_state, team_pairs, team_summary);
        expect(
            team_summary.nonbonded_kernel == hpcmd::md::NonbondedKernelKind::kFusedHpsDebye,
            "LangevinTeam should use fused HPS-Debye path for eligible model");
        expect(
            std::abs(team_summary.hps_potential_kjmol - generic.hps_potential_kjmol) <
                    1.0e-10 * std::max(1.0, std::abs(generic.hps_potential_kjmol)) &&
                std::abs(team_summary.debye_potential_kjmol - generic.debye_potential_kjmol) < 1.0e-10,
            "LangevinTeam fused energies should match generic path");

        auto override_model = build_minimizable_two_chain_model();
        override_model.forcefield.pair_overrides.push_back(
            hpcmd::core::ForcefieldPairOverride{0, 0, "hps_kr", 0.6, 1.0, 0.0, 0.0, true, true, false, false});
        expect(
            !hpcmd::md::can_use_fused_hps_debye(override_model),
            "Pair override should force generic nonbonded path");
        auto switched_model = build_minimizable_two_chain_model();
        switched_model.forcefield.nonbonded_terms.push_back(
            hpcmd::core::ForcefieldTermDescriptor{
                "hps", "hps_kr", "lorentz_berthelot", hpcmd::md::kHpsCutoffNm, 1.5, 1.0, false, true});
        switched_model.forcefield.nonbonded_terms.push_back(
            hpcmd::core::ForcefieldTermDescriptor{
                "debye", "debye_huckel", "pair_table", hpcmd::md::kDebyeCutoffNm, 0.0, 1.0, false, false});
        expect(
            !hpcmd::md::can_use_fused_hps_debye(switched_model),
            "Switched term should force generic nonbonded path");
    }
    {
        // CALVADOS terms (unclamped lambda, AH shifted at 2 nm, Debye shifted at 4 nm) run on
        // the fused kernel and must match the generic path.
        const auto set_calvados_terms = [](hpcmd::core::Model& target, double ah_cutoff_nm) {
            target.forcefield.debye_screening_length_nm = 0.79;
            target.forcefield.nonbonded_terms = {
                hpcmd::core::ForcefieldTermDescriptor{
                    "ah", "calvados", "lorentz_berthelot", ah_cutoff_nm, 0.0, 1.0, true, false},
                hpcmd::core::ForcefieldTermDescriptor{
                    "dh", "debye_huckel", "pair_table", 4.0, 0.0, 1.0, true, false}};
        };
        auto calvados_model = build_charge_rich_periodic_model();
        set_calvados_terms(calvados_model, 2.0);
        for (std::size_t particle = 0; particle < calvados_model.particle_count(); particle += 7U) {
            calvados_model.particles.hydropathy[particle] = 1.0335;  // Trp, above the HPS-KR clamp
        }
        expect(hpcmd::md::can_use_fused_hps_debye(calvados_model),
               "CALVADOS terms should use the fused kernel");
        const auto fused_terms = hpcmd::md::fused_hps_debye_terms(calvados_model);
        expect(!fused_terms.clamp_lambda && fused_terms.hps_shifted &&
                   fused_terms.hps_nm == 2.0 && fused_terms.debye_nm == 4.0 &&
                   std::abs(fused_terms.debye_energy_shift - std::exp(-4.0 / 0.79) / 4.0) < 1.0e-15,
               "Fused CALVADOS term resolution mismatch");

        const auto check_fused_calvados = [&](
                std::size_t tile_width,
                FusedHpsDebyeKernel kernel,
                const std::string& label,
                double tolerance) {
            expect_fused_matches_generic(calvados_model, tile_width, kernel, label, tolerance);
        };
        check_fused_calvados(
            hpcmd::core::kAvx2DoubleLaneCount,
            &hpcmd::md::compute_hps_debye_fused_forces_avx2_range,
            "Fused CALVADOS AVX2",
            1.0e-10);
        // The default auto Debye mode reads a 65536-bin r^2 table.
        hpcmd::md::set_debye_exp_mode(hpcmd::core::DebyeExpMode::kLut);
        check_fused_calvados(
            hpcmd::core::kAvx2DoubleLaneCount,
            &hpcmd::md::compute_hps_debye_fused_forces_avx2_range,
            "Fused CALVADOS AVX2 Debye table",
            1.0e-6);
        hpcmd::md::set_debye_exp_mode(hpcmd::core::DebyeExpMode::kStd);
#if HPCMD_ENABLE_AVX512_BACKEND
        if (hpcmd::core::supports_avx512_runtime(hpcmd::core::query_cpu_features())) {
            check_fused_calvados(
                hpcmd::core::kAvx512DoubleLaneCount,
                &hpcmd::md::compute_hps_debye_fused_forces_avx512_range,
                "Fused CALVADOS AVX-512",
                1.0e-10);
        }
#endif

        auto no_cutoff_model = build_charge_rich_periodic_model();
        set_calvados_terms(no_cutoff_model, 0.0);
        expect(!hpcmd::md::can_use_fused_hps_debye(no_cutoff_model),
               "CALVADOS term without a cutoff should use the generic path");
        auto double_ah_model = build_charge_rich_periodic_model();
        set_calvados_terms(double_ah_model, 2.0);
        double_ah_model.forcefield.nonbonded_terms.push_back(
            hpcmd::core::ForcefieldTermDescriptor{
                "hps", "hps_kr", "lorentz_berthelot", 2.0, 0.0, 1.0, false, false});
        expect(!hpcmd::md::can_use_fused_hps_debye(double_ah_model),
               "Two Ashbaugh-Hatch terms should use the generic path");
    }
    {
        // ashbaugh_hatch (per-pair cutoff 4 * sigma_ij) and hps_urry (one 2.0 nm cutoff) run on
        // the fused kernel with unclamped lambda, like the reference ljlambda LAMMPS kernel.
        // Every fifth bead is Glu-like (HPS-Urry lambda -0.08), so the fixture has negative-lambda
        // pairs inside the cutoff.
        struct KindCase {
            const char* kind;
            double term_cutoff_nm;
            bool per_pair_cutoff;
        };
        for (const KindCase& kind_case : {KindCase{"ashbaugh_hatch", 2.712, true},
                                          KindCase{"hps_urry", 2.0, false}}) {
            const std::string label = std::string("Fused ") + kind_case.kind;
            auto model = build_charge_rich_periodic_model();
            model.forcefield.debye_screening_length_nm = 1.0;
            model.forcefield.nonbonded_terms = {
                hpcmd::core::ForcefieldTermDescriptor{
                    "ah", kind_case.kind, "lorentz_berthelot", kind_case.term_cutoff_nm, 0.0, 1.0, true, false},
                hpcmd::core::ForcefieldTermDescriptor{
                    "dh", "debye_huckel", "pair_table", 3.5, 0.0, 1.0, true, false}};
            for (std::size_t particle = 0; particle < model.particle_count(); particle += 5U) {
                model.particles.hydropathy[particle] = -0.08;
            }
            expect(hpcmd::md::can_use_fused_hps_debye(model), label + " should use the fused kernel");
            const auto terms = hpcmd::md::fused_hps_debye_terms(model);
            expect(!terms.clamp_lambda && terms.hps_shifted &&
                       terms.hps_cutoff_4sigma == kind_case.per_pair_cutoff,
                   label + ": fused term resolution mismatch");

            // The fixture must exercise what distinguishes the kinds: negative lambda_ij inside
            // the cutoff and, for ashbaugh_hatch, pairs on both sides of the 2.0 nm term cutoff.
            std::size_t negative_lambda_pairs = 0;
            std::size_t beyond_2nm_pairs = 0;
            std::size_t cut_below_2nm_pairs = 0;
            const std::array<double, 3> box{model.box.a.x, model.box.b.y, model.box.c.z};
            for (std::size_t i = 0; i < model.particle_count(); ++i) {
                for (std::size_t j = i + 1U; j < model.particle_count(); ++j) {
                    std::array<double, 3> d{
                        model.initial_state.x[j] - model.initial_state.x[i],
                        model.initial_state.y[j] - model.initial_state.y[i],
                        model.initial_state.z[j] - model.initial_state.z[i]};
                    for (std::size_t axis = 0; axis < 3U; ++axis) {
                        d[axis] -= box[axis] * std::nearbyint(d[axis] / box[axis]);
                    }
                    const double r = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                    const double four_sigma = 2.0 * (model.particles.sigma[i] + model.particles.sigma[j]);
                    const double cutoff = kind_case.per_pair_cutoff ? four_sigma : kind_case.term_cutoff_nm;
                    const double lambda = 0.5 * (model.particles.hydropathy[i] + model.particles.hydropathy[j]);
                    negative_lambda_pairs += (r <= cutoff && lambda < 0.0) ? 1U : 0U;
                    beyond_2nm_pairs += (r > 2.0 && r <= four_sigma) ? 1U : 0U;
                    cut_below_2nm_pairs += (r < 2.0 && r > four_sigma) ? 1U : 0U;
                }
            }
            expect(negative_lambda_pairs > 0U, label + ": fixture has no negative-lambda pair in range");
            if (kind_case.per_pair_cutoff) {
                expect(beyond_2nm_pairs > 0U && cut_below_2nm_pairs > 0U,
                       label + ": fixture does not straddle the 4*sigma cutoffs");
            }

            expect_fused_matches_generic(
                model,
                hpcmd::core::kAvx2DoubleLaneCount,
                &hpcmd::md::compute_hps_debye_fused_forces_avx2_range,
                label + " AVX2",
                1.0e-10);
#if HPCMD_ENABLE_AVX512_BACKEND
            if (hpcmd::core::supports_avx512_runtime(hpcmd::core::query_cpu_features())) {
                expect_fused_matches_generic(
                    model,
                    hpcmd::core::kAvx512DoubleLaneCount,
                    &hpcmd::md::compute_hps_debye_fused_forces_avx512_range,
                    label + " AVX-512",
                    1.0e-10);
            }
#endif
        }
        {
            // Clamping would zero the negative lambda_ij; the unclamped repulsive tail must remain.
            auto urry_model = build_charge_rich_periodic_model();
            auto clamped_model = build_charge_rich_periodic_model();
            for (std::size_t particle = 0; particle < urry_model.particle_count(); ++particle) {
                urry_model.particles.hydropathy[particle] = -0.08;
                clamped_model.particles.hydropathy[particle] = -0.08;
            }
            urry_model.forcefield.nonbonded_terms = {
                hpcmd::core::ForcefieldTermDescriptor{
                    "ah", "hps_urry", "lorentz_berthelot", 2.0, 0.0, 1.0, false, false},
                hpcmd::core::ForcefieldTermDescriptor{
                    "dh", "debye_huckel", "pair_table", 3.5, 0.0, 1.0, false, false}};
            clamped_model.forcefield.nonbonded_terms = urry_model.forcefield.nonbonded_terms;
            clamped_model.forcefield.nonbonded_terms.front().kind = "hps_kr";
            const auto fused_hps_energy = [](const hpcmd::core::Model& target) {
                hpcmd::md::PairTileEnumerator pairs(
                    hpcmd::md::force_plan_pair_cutoff_nm(target),
                    hpcmd::md::kDefaultNeighborSkinNm,
                    hpcmd::core::kAvx2DoubleLaneCount,
                    hpcmd::core::PairlistMode::kAuto,
                    true);
                auto target_state = hpcmd::md::clone_soa_state(target.initial_state);
                const auto& tiles = pairs.tile_pairs(target, target_state);
                target_state.zero_forces();
                return hpcmd::md::compute_hps_debye_fused_forces_avx2_range(
                    target,
                    target_state,
                    hpcmd::md::ForceBufferView{
                        target_state.fx.data(), target_state.fy.data(), target_state.fz.data()},
                    tiles,
                    0,
                    tiles.size()).hps_potential_kjmol;
            };
            const double urry_energy = fused_hps_energy(urry_model);
            const double clamped_energy = fused_hps_energy(clamped_model);
            // Only the WCA core (r < 2^(1/6) sigma) survives both; the tail adds repulsion.
            expect(urry_energy > clamped_energy + 1.0e-6,
                   "Fused hps_urry must keep the repulsive tail of negative-lambda pairs");
        }
    }
    {
        hpcmd::core::Model angle_model;
        angle_model.name = "angle_smoke";
        angle_model.box.a = {10.0, 0.0, 0.0};
        angle_model.box.b = {0.0, 10.0, 0.0};
        angle_model.box.c = {0.0, 0.0, 10.0};
        angle_model.chain_count = 1;
        angle_model.chain_offsets = {0, 3};
        angle_model.particles.resize(3);
        angle_model.initial_state.resize(3);
        for (std::size_t i = 0; i < angle_model.initial_state.padded_count; ++i) {
            angle_model.particles.mass[i] = i < 3 ? 100.0 : 0.0;
            angle_model.particles.sigma[i] = 0.5;
            angle_model.particles.hydropathy[i] = 0.0;
            angle_model.particles.charge[i] = 0.0;
        }
        angle_model.initial_state.x[0] = 1.0;
        angle_model.initial_state.y[2] = 1.0;
        const double pi = std::acos(-1.0);
        angle_model.angles.push_back(hpcmd::core::Angle{0, 1, 2, 6.0, pi / 3.0});
        hpcmd::md::PairTileEnumerator pairs(hpcmd::md::force_plan_pair_cutoff_nm(angle_model));
        auto angle_state = hpcmd::md::clone_soa_state(angle_model.initial_state);
        const auto summary = hpcmd::md::compute_scaffold_forces(angle_model, angle_state, pairs, 1);
        const double expected = 0.5 * 6.0 * (pi / 6.0) * (pi / 6.0);
        expect(std::abs(summary.angle_potential_kjmol - expected) < 1.0e-10, "Angle reference energy mismatch");
        expect(std::abs(angle_state.fy[0]) > 0.0, "Angle force should be nonzero");
        auto direct_angle_state = hpcmd::md::clone_soa_state(angle_model.initial_state);
        const auto direct_angle = hpcmd::md::compute_bond_forces_avx2(
            angle_model,
            direct_angle_state);
        auto periodic_angle_state = hpcmd::md::clone_soa_state(angle_model.initial_state);
        periodic_angle_state.x[0] = 0.8;
        periodic_angle_state.x[1] = 9.8;
        periodic_angle_state.x[2] = 9.8;
        const auto periodic_angle = hpcmd::md::compute_bond_forces_avx2(
            angle_model,
            periodic_angle_state);
        expect(
            std::abs(periodic_angle.angle_potential_kjmol - direct_angle.angle_potential_kjmol) < 1.0e-10,
            "Periodic angle minimum-image energy mismatch");
        for (std::size_t particle = 0; particle < 3; ++particle) {
            expect(
                std::abs(periodic_angle_state.fx[particle] - direct_angle_state.fx[particle]) < 1.0e-8 &&
                    std::abs(periodic_angle_state.fy[particle] - direct_angle_state.fy[particle]) < 1.0e-8 &&
                    std::abs(periodic_angle_state.fz[particle] - direct_angle_state.fz[particle]) < 1.0e-8,
                "Periodic angle minimum-image force mismatch");
        }
    }
    {
        hpcmd::core::Model dihedral_model;
        dihedral_model.name = "dihedral_smoke";
        dihedral_model.box.a = {10.0, 0.0, 0.0};
        dihedral_model.box.b = {0.0, 10.0, 0.0};
        dihedral_model.box.c = {0.0, 0.0, 10.0};
        dihedral_model.chain_count = 1;
        dihedral_model.chain_offsets = {0, 4};
        dihedral_model.particles.resize(4);
        dihedral_model.initial_state.resize(4);
        dihedral_model.forcefield.nonbonded_terms.push_back(
            hpcmd::core::ForcefieldTermDescriptor{"off", "lennard_jones", "lorentz_berthelot", 1.0, 0.0, 0.0, false, false});
        for (std::size_t i = 0; i < dihedral_model.initial_state.padded_count; ++i) {
            dihedral_model.particles.mass[i] = i < 4 ? 100.0 : 0.0;
            dihedral_model.particles.sigma[i] = 0.5;
            dihedral_model.particles.hydropathy[i] = 0.0;
            dihedral_model.particles.charge[i] = 0.0;
        }
        dihedral_model.initial_state.x[0] = 1.0;
        dihedral_model.initial_state.x[1] = 0.0;
        dihedral_model.initial_state.y[2] = 1.0;
        dihedral_model.initial_state.y[3] = 1.0;
        dihedral_model.initial_state.z[3] = 1.0;
        dihedral_model.dihedrals.push_back(hpcmd::core::Dihedral{0, 1, 2, 3, 1.5, 1.0, 0.0});
        hpcmd::md::PairTileEnumerator pairs(hpcmd::md::force_plan_pair_cutoff_nm(dihedral_model));
        auto dihedral_state = hpcmd::md::clone_soa_state(dihedral_model.initial_state);
        const auto summary = hpcmd::md::compute_scaffold_forces(dihedral_model, dihedral_state, pairs, 1);
        expect(summary.dihedral_potential_kjmol >= 0.0, "Dihedral energy should be finite nonnegative");
        expect(std::isfinite(dihedral_state.fx[0]) && std::isfinite(dihedral_state.fy[3]), "Dihedral force should be finite");
        auto direct_dihedral_state = hpcmd::md::clone_soa_state(dihedral_model.initial_state);
        const auto direct_dihedral = hpcmd::md::compute_bond_forces_avx2(
            dihedral_model,
            direct_dihedral_state);
        auto periodic_dihedral_state = hpcmd::md::clone_soa_state(dihedral_model.initial_state);
        periodic_dihedral_state.x[0] = 0.8;
        periodic_dihedral_state.x[1] = 9.8;
        periodic_dihedral_state.x[2] = 9.8;
        periodic_dihedral_state.x[3] = 9.8;
        const auto periodic_dihedral = hpcmd::md::compute_bond_forces_avx2(
            dihedral_model,
            periodic_dihedral_state);
        expect(
            std::abs(periodic_dihedral.dihedral_potential_kjmol -
                     direct_dihedral.dihedral_potential_kjmol) < 1.0e-10,
            "Periodic dihedral minimum-image energy mismatch");
        for (std::size_t particle = 0; particle < 4; ++particle) {
            expect(
                std::abs(periodic_dihedral_state.fx[particle] - direct_dihedral_state.fx[particle]) < 1.0e-7 &&
                    std::abs(periodic_dihedral_state.fy[particle] - direct_dihedral_state.fy[particle]) < 1.0e-7 &&
                    std::abs(periodic_dihedral_state.fz[particle] - direct_dihedral_state.fz[particle]) < 1.0e-7,
                "Periodic dihedral minimum-image force mismatch");
        }
    }

    hpcmd::core::RemdConfig hrex_config;
    hrex_config.replicas = 3;
    hrex_config.t_min_k = 300.0;
    hrex_config.t_max_k = 300.0;
    hrex_config.ensemble = hpcmd::core::EnsembleKind::kHamiltonianRemd;
    hrex_config.exchange_mode = hpcmd::core::ExchangeMode::kHamiltonian;
    const auto hrex_plan = hpcmd::remd::make_replica_exchange_plan(hrex_config);
    expect(hrex_plan.slots.size() == 3, "HREX plan slot count mismatch");
    expect(std::abs(hrex_plan.slots.front().lambda - 1.0) < 1.0e-12, "HREX cold lambda mismatch");
    expect(std::abs(hrex_plan.slots.back().lambda - 0.5) < 1.0e-12, "HREX hot lambda mismatch");
    hpcmd::remd::WalkerAssignment hrex_assignment(3);
    hpcmd::rng::Pcg32 hrex_rng(101U, 202U);
    const auto hrex_attempt = hpcmd::remd::attempt_replica_exchange_v2(
        3,
        0,
        hpcmd::remd::ExchangeParity::kEven,
        hpcmd::remd::ExchangePair{0, 1},
        hrex_plan,
        std::vector<double>{20.0, 10.0, 30.0},
        hrex_assignment,
        hrex_rng);
    expect(hrex_attempt.decision.probability > 0.0, "HREX probability should be finite positive");
    expect(std::abs(hrex_attempt.lower_velocity_scale - 1.0) < 1.0e-12, "Pure HREX should not rescale lower velocity");
    expect(std::abs(hrex_attempt.upper_velocity_scale - 1.0) < 1.0e-12, "Pure HREX should not rescale upper velocity");
    expect(
        hpcmd::remd::exchange_axis_for_sweep(hrex_plan, 0) == hpcmd::remd::ExchangeAxis::kHamiltonian,
        "HREX should schedule Hamiltonian-axis exchanges");
    const auto hrex_axis_pairs = hpcmd::remd::make_exchange_pairs_for_axis(
        hrex_plan,
        hpcmd::remd::ExchangeAxis::kHamiltonian,
        hpcmd::remd::ExchangeParity::kEven);
    expect(
        hrex_axis_pairs.size() == 1 &&
            hrex_axis_pairs[0].lower_temperature_index == 0 &&
            hrex_axis_pairs[0].upper_temperature_index == 1,
        "HREX Hamiltonian-axis pair schedule mismatch");
    hpcmd::rng::Pcg32 hrex_v3_rng(303U, 404U);
    const hpcmd::remd::ExchangeCrossEnergies hrex_cross{
        20.0,
        10.0,
        15.0,
        30.0,
    };
    const auto hrex_v3_attempt = hpcmd::remd::attempt_replica_exchange_v3(
        4,
        1,
        hpcmd::remd::ExchangeParity::kEven,
        hpcmd::remd::ExchangeAxis::kHamiltonian,
        hpcmd::remd::ExchangePair{0, 1},
        hrex_plan,
        hrex_cross,
        hrex_assignment,
        hrex_v3_rng);
    const double hrex_expected_exponent =
        (20.0 + 10.0 - 15.0 - 30.0) /
        (hpcmd::remd::kGasConstantKjMolK * 300.0);
    expect(
        std::abs(hrex_v3_attempt.decision.exponent - hrex_expected_exponent) < 1.0e-12,
        "HREX v3 cross-evaluation exponent mismatch");
    expect(std::abs(hrex_v3_attempt.lower_velocity_scale - 1.0) < 1.0e-12, "HREX v3 lower velocity scale mismatch");
    expect(std::abs(hrex_v3_attempt.upper_velocity_scale - 1.0) < 1.0e-12, "HREX v3 upper velocity scale mismatch");

    hpcmd::core::RemdConfig tlambda_config;
    tlambda_config.replicas = 4;
    tlambda_config.t_min_k = 300.0;
    tlambda_config.t_max_k = 360.0;
    tlambda_config.ensemble = hpcmd::core::EnsembleKind::kTemperatureLambdaRemd;
    tlambda_config.exchange_mode = hpcmd::core::ExchangeMode::kMixed;
    const auto tlambda_plan = hpcmd::remd::make_replica_exchange_plan(tlambda_config);
    expect(tlambda_plan.temperature_count == 2, "T-lambda temperature dimension mismatch");
    expect(tlambda_plan.lambda_count == 2, "T-lambda lambda dimension mismatch");
    expect(
        hpcmd::remd::exchange_axis_for_sweep(tlambda_plan, 0) == hpcmd::remd::ExchangeAxis::kTemperature,
        "T-lambda even ADI sweep should lock lambda and exchange temperature");
    expect(
        hpcmd::remd::exchange_axis_for_sweep(tlambda_plan, 1) == hpcmd::remd::ExchangeAxis::kHamiltonian,
        "T-lambda odd ADI sweep should lock temperature and exchange lambda");
    const auto tlambda_t_pairs = hpcmd::remd::make_exchange_pairs_for_axis(
        tlambda_plan,
        hpcmd::remd::ExchangeAxis::kTemperature,
        hpcmd::remd::ExchangeParity::kEven);
    expect(
        tlambda_t_pairs.size() == 2 &&
            tlambda_t_pairs[0].lower_temperature_index == 0 &&
            tlambda_t_pairs[0].upper_temperature_index == 2 &&
            tlambda_t_pairs[1].lower_temperature_index == 1 &&
            tlambda_t_pairs[1].upper_temperature_index == 3,
        "T-lambda temperature-axis ADI pairs mismatch");
    const auto tlambda_h_pairs = hpcmd::remd::make_exchange_pairs_for_axis(
        tlambda_plan,
        hpcmd::remd::ExchangeAxis::kHamiltonian,
        hpcmd::remd::ExchangeParity::kEven);
    expect(
        tlambda_h_pairs.size() == 2 &&
            tlambda_h_pairs[0].lower_temperature_index == 0 &&
            tlambda_h_pairs[0].upper_temperature_index == 1 &&
            tlambda_h_pairs[1].lower_temperature_index == 2 &&
            tlambda_h_pairs[1].upper_temperature_index == 3,
        "T-lambda Hamiltonian-axis ADI pairs mismatch");

    hpcmd::core::RunConfig remd_smoke_config = run_config;
    remd_smoke_config.runtime.worker_threads = 4;
    remd_smoke_config.runtime.threads_per_replica = 2;
    remd_smoke_config.remd.replicas = 3;
    remd_smoke_config.remd.iterations = 2;
    remd_smoke_config.remd.t_min_k = 280.0;
    remd_smoke_config.remd.t_max_k = 320.0;
    remd_smoke_config.md.warmup_steps = 2;
    remd_smoke_config.md.steps_per_iteration = 2;
    remd_smoke_config.md.minimize_steps = 2;
    remd_smoke_config.cv.kind = hpcmd::core::RuntimeCvKind::kChainRg;
    remd_smoke_config.cv.chain = 0;
    remd_smoke_config.cv.chain_user_set = true;
    remd_smoke_config.cv.stride_steps = 2;
    std::size_t remd_sample_count = 0;
    std::size_t remd_exchange_count = 0;
    std::size_t remd_frame_count = 0;
    bool saw_nontrivial_exchange_walkers = false;
    const auto remd_result = hpcmd::remd::run_remd(
        build_two_particle_bond_model(),
        remd_smoke_config,
        [&](const hpcmd::remd::ReplicaThermoSample& sample) {
            ++remd_sample_count;
            expect(sample.replica_index < remd_smoke_config.remd.replicas, "REMD sample replica index out of range");
            expect(sample.temperature_index < remd_smoke_config.remd.replicas, "REMD sample temperature index out of range");
            expect(sample.replica_index == sample.temperature_index, "REMD slot sample index mismatch");
            expect(sample.walker_id < remd_smoke_config.remd.replicas, "REMD sample walker id out of range");
            expect(sample.sample.cv_enabled, "REMD CV sampling should annotate thermo samples");
            expect(sample.sample.cv_kind == hpcmd::core::RuntimeCvKind::kChainRg, "REMD CV kind mismatch");
        },
        [&](const hpcmd::remd::ExchangeAttempt& attempt) {
            ++remd_exchange_count;
            expect(attempt.lower_temperature_index + 1 == attempt.upper_temperature_index, "REMD exchange pair should be adjacent");
            if (attempt.decision.accepted &&
                (attempt.lower_walker_id_before != attempt.lower_walker_id_after ||
                 attempt.upper_walker_id_before != attempt.upper_walker_id_after)) {
                saw_nontrivial_exchange_walkers = true;
            }
        },
        [&](const hpcmd::core::SoAState& frame_state, std::size_t replica_index, std::size_t, std::size_t) {
            ++remd_frame_count;
            expect(replica_index < remd_smoke_config.remd.replicas, "REMD frame replica index out of range");
            expect(frame_state.particle_count == build_two_particle_bond_model().particle_count(), "REMD frame state size mismatch");
        });
    expect(remd_result.replicas == 3, "REMD runner replica count mismatch");
    expect(remd_result.warmup_steps_completed == 2, "REMD runner warmup mismatch");
    expect(remd_result.production_steps_completed == 4, "REMD runner production step mismatch");
    expect(remd_result.iterations_completed == 2, "REMD runner iteration mismatch");
    expect(remd_result.exchange_attempts == 2, "REMD runner exchange attempt mismatch");
    expect(remd_result.accepted_exchanges <= remd_result.exchange_attempts, "REMD runner accepted exchange mismatch");
    expect(remd_result.trajectory_frames_written == 9, "REMD runner frame count mismatch");
    expect(remd_sample_count == 12, "REMD runner sample callback count mismatch");
    expect(remd_exchange_count == remd_result.exchange_attempts, "REMD runner exchange callback count mismatch");
    expect(remd_frame_count == remd_result.trajectory_frames_written, "REMD runner frame callback count mismatch");
    expect(remd_result.replica_results.size() == 3, "REMD runner result size mismatch");
    expect(remd_result.replica_results.front().replica_index == 0, "REMD cold slot should remain slot 0");
    if (remd_result.accepted_exchanges > 0) {
        expect(saw_nontrivial_exchange_walkers, "REMD accepted exchange should move walker ids across slots");
    }

    hpcmd::core::RunConfig hrex_run_config = remd_smoke_config;
    hrex_run_config.runtime.worker_threads = 3;
    hrex_run_config.runtime.threads_per_replica = 1;
    hrex_run_config.remd.replicas = 3;
    hrex_run_config.remd.iterations = 2;
    hrex_run_config.remd.t_min_k = 300.0;
    hrex_run_config.remd.t_max_k = 300.0;
    hrex_run_config.remd.ensemble = hpcmd::core::EnsembleKind::kHamiltonianRemd;
    hrex_run_config.remd.exchange_mode = hpcmd::core::ExchangeMode::kHamiltonian;
    hrex_run_config.md.warmup_steps = 0;
    hrex_run_config.md.steps_per_iteration = 1;
    hrex_run_config.md.minimize_steps = 0;
    std::size_t hrex_runtime_attempts = 0;
    std::size_t hrex_matrix_blocks = 0;
    const auto hrex_runtime_result = hpcmd::remd::run_remd(
        build_four_particle_hps_model(),
        hrex_run_config,
        {},
        [&](const hpcmd::remd::ExchangeAttempt& attempt) {
            ++hrex_runtime_attempts;
            expect(attempt.axis == hpcmd::remd::ExchangeAxis::kHamiltonian, "Runtime HREX should use Hamiltonian axis");
            expect(std::abs(attempt.lower_velocity_scale - 1.0) < 1.0e-12, "Runtime HREX should not rescale lower velocity");
            expect(std::abs(attempt.upper_velocity_scale - 1.0) < 1.0e-12, "Runtime HREX should not rescale upper velocity");
            expect(std::isfinite(attempt.decision.exponent), "Runtime HREX exponent should be finite");
        },
        {},
        {},
        [&](const hpcmd::remd::ReducedPotentialMatrixBlockView& block) {
            ++hrex_matrix_blocks;
            expect(
                block.target_lambda_index.size() == hrex_run_config.remd.replicas,
                "Runtime HREX matrix block should include all target states");
            expect(
                block.reduced_potential.size() == hrex_run_config.remd.replicas &&
                    std::all_of(
                        block.reduced_potential.begin(),
                        block.reduced_potential.end(),
                        [](double value) { return std::isfinite(value); }),
                "Runtime HREX matrix block reduced potentials must be finite");
        });
    expect(hrex_runtime_result.exchange_attempts == 2, "Runtime HREX attempt count mismatch");
    expect(hrex_runtime_attempts == hrex_runtime_result.exchange_attempts, "Runtime HREX callback count mismatch");
    expect(
        hrex_matrix_blocks == hrex_run_config.remd.replicas * hrex_run_config.remd.iterations,
        "Runtime HREX matrix block count mismatch");

    const auto remd_manifest_path = smoke_output_path("out_remd_smoke") / "remd_manifest.json";
    hpcmd::remd::RemdOutputFiles remd_output_files;
    remd_output_files.trajectory_format = "ptraj";
    remd_output_files.statistics_format = "pstat";
    remd_output_files.global_statistics = "remd_global.pstat";
    remd_output_files.replica_trajectories = {
        std::filesystem::path("replica_000") / "traj.ptraj",
        std::filesystem::path("replica_001") / "traj.ptraj",
        std::filesystem::path("replica_002") / "traj.ptraj"};
    remd_output_files.replica_restarts = {
        std::filesystem::path("replica_000") / "restart.bin",
        std::filesystem::path("replica_001") / "restart.bin",
        std::filesystem::path("replica_002") / "restart.bin"};
    remd_output_files.replica_statistics = {
        std::filesystem::path("replica_000") / "stat.pstat",
        std::filesystem::path("replica_001") / "stat.pstat",
        std::filesystem::path("replica_002") / "stat.pstat"};
    hpcmd::remd::write_remd_manifest(
        remd_manifest_path,
        build_two_particle_bond_model(),
        remd_smoke_config,
        remd_result,
        remd_output_files);
    std::ifstream remd_manifest_input(remd_manifest_path);
    const std::string remd_manifest_text(
        (std::istreambuf_iterator<char>(remd_manifest_input)),
        std::istreambuf_iterator<char>());
    expect(
        remd_manifest_text.find("\"format\": \"PROMETHEUS_REMD_MANIFEST\"") != std::string::npos,
        "REMD manifest format missing");
    expect(
        remd_manifest_text.find("\"version\": 6") != std::string::npos,
        "REMD manifest version missing");
    expect(
        remd_manifest_text.find("\"ensemble_kind\": \"temperature-remd\"") != std::string::npos,
        "REMD manifest ensemble kind missing");
    expect(
        remd_manifest_text.find("\"trajectory_format\": \"ptraj\"") != std::string::npos,
        "REMD manifest trajectory format missing");
    expect(
        remd_manifest_text.find("\"statistics_format\": \"pstat\"") != std::string::npos,
        "REMD manifest statistics format missing");
    expect(
        remd_manifest_text.find("\"cv_kind\": \"chain-rg\"") != std::string::npos,
        "REMD manifest CV config missing");
    expect(
        remd_manifest_text.find("\"replica_002/restart.bin\"") != std::string::npos,
        "REMD manifest replica restart missing");
    const auto remd_manifest_payload =
        hpcmd::remd::read_remd_manifest(remd_manifest_path, build_two_particle_bond_model());
    expect(remd_manifest_payload.replicas == 3, "REMD manifest reader replica count mismatch");
    expect(remd_manifest_payload.target_warmup_steps == 2, "REMD manifest reader warmup target mismatch");
    expect(remd_manifest_payload.iterations_completed == 2, "REMD manifest reader iteration mismatch");
    expect(
        remd_manifest_payload.checkpoint_interval_steps == remd_smoke_config.md.checkpoint_interval_steps,
        "REMD manifest reader checkpoint interval mismatch");
    expect(
        remd_manifest_payload.replica_records[2].restart == std::filesystem::path("replica_002") / "restart.bin",
        "REMD manifest reader replica restart path mismatch");
    expect(
        remd_manifest_payload.slot_to_walker.size() == remd_smoke_config.remd.replicas,
        "REMD manifest reader slot-to-walker size mismatch");
    expect(
        remd_manifest_payload.ensemble_kind == "temperature-remd",
        "REMD manifest reader ensemble kind mismatch");
    expect(
        remd_manifest_payload.lambda_values.size() == remd_smoke_config.remd.replicas,
        "REMD manifest reader lambda value count mismatch");
    expect(
        remd_manifest_payload.cv.kind == hpcmd::core::RuntimeCvKind::kChainRg &&
            remd_manifest_payload.cv.chain == 0U &&
            remd_manifest_payload.cv.stride_steps == 2U,
        "REMD manifest reader CV config mismatch");
    expect(
        remd_manifest_payload.hamiltonian_state_ids.size() == remd_smoke_config.remd.replicas,
        "REMD manifest reader Hamiltonian state count mismatch");
    expect(
        remd_manifest_payload.replica_records[0].temperature_index == 0,
        "REMD manifest reader cold slot index mismatch");
    expect(
        remd_manifest_payload.trajectory_format == "ptraj",
        "REMD manifest reader trajectory format mismatch");
    expect(
        remd_manifest_payload.statistics_format == "pstat",
        "REMD manifest reader statistics format mismatch");
    expect(
        remd_manifest_payload.replica_records[0].frame_index.empty(),
        "REMD manifest ptraj records should not require frame index");
    expect(
        remd_manifest_payload.replica_records[0].statistics == std::filesystem::path("replica_000") / "stat.pstat",
        "REMD manifest reader replica statistics path mismatch");

    const auto legacy_manifest_path = smoke_output_path("out_remd_smoke") / "remd_manifest_v1_legacy.json";
    {
        std::string legacy_text = remd_manifest_text;
        const std::string version_v6 = "\"version\": 6";
        const std::size_t version_pos = legacy_text.find(version_v6);
        expect(version_pos != std::string::npos, "REMD manifest version token missing");
        legacy_text.replace(version_pos, version_v6.size(), "\"version\": 1");
        std::ofstream legacy_output(legacy_manifest_path, std::ios::out | std::ios::trunc);
        legacy_output << legacy_text;
    }
    bool rejected_legacy_manifest = false;
    try {
        (void)hpcmd::remd::read_remd_manifest(legacy_manifest_path, build_two_particle_bond_model());
    } catch (const std::exception&) {
        rejected_legacy_manifest = true;
    }
    expect(rejected_legacy_manifest, "Legacy REMD manifest v1 should be rejected");

    hpcmd::core::RunConfig remd_accept_config = remd_smoke_config;
    remd_accept_config.remd.replicas = 2;
    remd_accept_config.remd.iterations = 4;
    remd_accept_config.remd.t_min_k = 300.0;
    remd_accept_config.remd.t_max_k = 300.0;
    remd_accept_config.md.warmup_steps = 1;
    remd_accept_config.md.steps_per_iteration = 1;
    std::vector<hpcmd::remd::ExchangeAttempt> remd_accept_attempts;
    const auto remd_accept_result = hpcmd::remd::run_remd(
        build_two_particle_bond_model(),
        remd_accept_config,
        {},
        [&](const hpcmd::remd::ExchangeAttempt& attempt) {
            remd_accept_attempts.push_back(attempt);
        });
    expect(remd_accept_result.exchange_attempts == 2, "REMD accept smoke exchange count mismatch");
    expect(
        remd_accept_result.accepted_exchanges == remd_accept_result.exchange_attempts,
        "REMD accept smoke should accept every exchange");
    bool walker_changed_slot = false;
    for (const auto& attempt : remd_accept_attempts) {
        if (attempt.lower_walker_id_before != attempt.lower_walker_id_after) {
            walker_changed_slot = true;
            break;
        }
    }
    expect(walker_changed_slot, "REMD accept smoke should move walkers across slots");

    hpcmd::core::RunConfig remd_partial_config = remd_smoke_config;
    remd_partial_config.remd.iterations = 1;
    const auto remd_partial = hpcmd::remd::run_remd(
        build_two_particle_bond_model(),
        remd_partial_config);
    hpcmd::remd::RemdContinuationState remd_continuation;
    remd_continuation.warmup_steps_completed = remd_partial.warmup_steps_completed;
    remd_continuation.production_steps_completed = remd_partial.production_steps_completed;
    remd_continuation.iterations_completed = remd_partial.iterations_completed;
    remd_continuation.time_ps = remd_partial.final_time_ps;
    remd_continuation.exchange_rng_state = remd_partial.exchange_rng_state;
    remd_continuation.exchange_rng_stream = remd_partial.exchange_rng_stream;
    remd_continuation.slot_to_walker = remd_partial.walker_assignment.slot_to_walker();
    remd_continuation.walker_to_slot = remd_partial.walker_assignment.walker_to_slot();
    for (const auto& replica : remd_partial.replica_results) {
        hpcmd::remd::RemdReplicaContinuationState restart_replica;
        restart_replica.replica_index = replica.replica_index;
        restart_replica.temperature_index = replica.temperature_index;
        restart_replica.walker_id = replica.walker_id;
        restart_replica.target_temperature_k = replica.target_temperature_k;
        restart_replica.state = hpcmd::md::clone_soa_state(replica.final_state);
        restart_replica.rng_state = replica.final_rng_state;
        restart_replica.rng_stream = replica.final_rng_stream;
        remd_continuation.replicas.push_back(std::move(restart_replica));
    }
    const auto remd_resumed = hpcmd::remd::resume_remd(
        build_two_particle_bond_model(),
        remd_smoke_config,
        remd_continuation);
    expect(remd_resumed.iterations_completed == remd_result.iterations_completed, "REMD resume iteration mismatch");
    expect(
        remd_resumed.production_steps_completed == remd_result.production_steps_completed,
        "REMD resume production step mismatch");
    expect(
        std::abs(remd_resumed.final_time_ps - remd_result.final_time_ps) < 1.0e-12,
        "REMD resume time mismatch");
    expect(remd_resumed.exchange_rng_state == remd_result.exchange_rng_state, "REMD resume exchange RNG state mismatch");
    expect(remd_resumed.exchange_rng_stream == remd_result.exchange_rng_stream, "REMD resume exchange RNG stream mismatch");
    for (std::size_t replica_index = 0; replica_index < remd_smoke_config.remd.replicas; ++replica_index) {
        expect(
            remd_resumed.walker_assignment.walker_for_slot(replica_index) ==
                remd_result.walker_assignment.walker_for_slot(replica_index),
            "REMD resume walker assignment mismatch");
        const auto& resumed_replica = remd_resumed.replica_results[replica_index];
        const auto& expected_replica = remd_result.replica_results[replica_index];
        expect(resumed_replica.walker_id == expected_replica.walker_id, "REMD resume walker id mismatch");
        expect(resumed_replica.final_rng_state == expected_replica.final_rng_state, "REMD resume replica RNG state mismatch");
        expect(resumed_replica.final_rng_stream == expected_replica.final_rng_stream, "REMD resume replica RNG stream mismatch");
        expect(
            std::abs(resumed_replica.final_state.x[0] - expected_replica.final_state.x[0]) < 1.0e-12,
            "REMD resume final x[0] mismatch");
        expect(
            std::abs(resumed_replica.final_state.vx[1] - expected_replica.final_state.vx[1]) < 1.0e-12,
            "REMD resume final vx[1] mismatch");
    }

    const auto bundle_smoke_root = unique_smoke_path("out_model_bundle_smoke");
    std::filesystem::create_directories(bundle_smoke_root);
    const auto bundle_model_path = bundle_smoke_root / "roundtrip.pmodel";
    auto bundle_model_source = build_minimizable_two_chain_model();
    bundle_model_source.name = "bundle_roundtrip_smoke";
    bundle_model_source.forcefield = parsed_pff.metadata;
    bundle_model_source.particles.type_id = {0U, 1U, 0U, 1U};
    bundle_model_source.residue_names = {"ALA", "GLY", "ALA", "GLY"};
    bundle_model_source.bead_names = {"A0", "G1", "A2", "G3"};
    bundle_model_source.angles.push_back(hpcmd::core::Angle{0, 1, 2, 10.0, 2.0});
    bundle_model_source.dihedrals.push_back(hpcmd::core::Dihedral{0, 1, 2, 3, 0.5, 3.0, 0.0});
    hpcmd::io::ModelJsonOptions bundle_json_options;
    bundle_json_options.source_spec_path = "fixture.prom";
    bundle_json_options.source_spec_hash = "sha256:fixture";
    bundle_json_options.source_forcefield_path = pff_path.string();
    hpcmd::io::write_model_bundle(bundle_model_path, bundle_model_source, bundle_json_options);
    const auto model = hpcmd::io::load_model_from_path(bundle_model_path, run_config.runtime);
    expect(model.name == "bundle_roundtrip_smoke", "Binary model name mismatch");
    expect(model.particle_count() == 4, "Binary model particle count mismatch");
    expect(model.chain_count == 2, "Binary model chain count mismatch");
    expect(model.bonds.size() == 2, "Binary model bond count mismatch");
    expect(model.forcefield.id == "smoke_cg", "Binary model forcefield id mismatch");
    expect(model.forcefield.hash == parsed_pff.metadata.hash, "Binary model forcefield hash mismatch");
    expect(model.particles.type_id.size() == 4, "Binary model particle type id count mismatch");
    expect(model.particles.type_id[1] == 1U, "Binary model particle type id mismatch");
    expect(model.residue_names.size() == 4, "Binary model residue metadata count mismatch");
    expect(model.bead_names.size() == 4, "Binary model bead metadata count mismatch");
    expect(model.angles.size() == 1, "Binary model angle roundtrip mismatch");
    expect(model.dihedrals.size() == 1, "Binary model dihedral roundtrip mismatch");
    expect(model.forcefield.pair_overrides.size() == 1, "Binary model pair override roundtrip mismatch");
    expect(model.initial_state.is_fully_aligned(), "Binary model state should be aligned");
    {
        auto legacy_model = build_minimizable_two_chain_model();
        legacy_model.forcefield.id = "hps_urry_legacy";
        legacy_model.forcefield.nonbonded_terms.push_back(hpcmd::core::ForcefieldTermDescriptor{
            "hps", "hps_urry_legacy", "lorentz_berthelot", 2.0, 0.0, 1.0, false, false});
        const auto legacy_model_path = bundle_smoke_root / "legacy_hps.pmodel";
        hpcmd::io::write_model_file(legacy_model_path, legacy_model);
        bool rejected = false;
        try {
            (void)hpcmd::io::load_model_from_path(legacy_model_path, run_config.runtime);
        } catch (const std::exception&) {
            rejected = true;
        }
        expect(rejected, "Models using the removed legacy HPS kernel must fail to load");
    }

    const auto calvados_model_path = bundle_smoke_root / "calvados3_roundtrip.pmodel";
    auto calvados_model_source = build_minimizable_two_chain_model();
    calvados_model_source.name = "calvados3_roundtrip_smoke";
    calvados_model_source.forcefield = calvados3_builtin.metadata;
    hpcmd::io::write_model_bundle(calvados_model_path, calvados_model_source);
    const auto calvados_model =
        hpcmd::io::load_model_from_path(calvados_model_path, run_config.runtime);
    expect(calvados_model.forcefield.id == "calvados3", "CALVADOS3 model roundtrip id mismatch");
    expect(calvados_model.forcefield.model == "calvados", "CALVADOS3 model roundtrip model mismatch");
    expect(calvados_model.forcefield.parameter_set == "calvados3", "CALVADOS3 model roundtrip parameter set mismatch");
    expect(calvados_model.forcefield.representation == "ca", "CALVADOS3 model roundtrip representation mismatch");
    expect(
        calvados_model.forcefield.residue_table_hash == calvados3_builtin.metadata.residue_table_hash,
        "CALVADOS3 model roundtrip residue table hash mismatch");
    expect(
        calvados_model.forcefield.parameter_source_hash == calvados3_builtin.metadata.parameter_source_hash,
        "CALVADOS3 model roundtrip source hash mismatch");
    expect(
        calvados_model.forcefield.parameter_source_file == "residues_CALVADOS3.csv",
        "CALVADOS3 model roundtrip source file mismatch");
    const auto mpipi_model_path = bundle_smoke_root / "mpipi2021_roundtrip.pmodel";
    auto mpipi_model_source = build_minimizable_two_chain_model();
    mpipi_model_source.name = "mpipi2021_roundtrip_smoke";
    mpipi_model_source.forcefield = mpipi2021_builtin.metadata;
    mpipi_model_source.particles.type_id = {0U, 20U, 2U, 22U};
    hpcmd::io::write_model_bundle(mpipi_model_path, mpipi_model_source);
    const auto mpipi_model =
        hpcmd::io::load_model_from_path(mpipi_model_path, run_config.runtime);
    expect(mpipi_model.forcefield.model == "mpipi", "Mpipi model roundtrip model mismatch");
    expect(mpipi_model.forcefield.pair_parameters.size() == 820U, "Mpipi pair table roundtrip mismatch");
    expect(
        mpipi_model.forcefield.pair_table_hash == mpipi2021_builtin.metadata.pair_table_hash,
        "Mpipi pair table hash roundtrip mismatch");
    expect(
        mpipi_model.forcefield.nonbonded_exclusion_policy ==
            hpcmd::core::NonbondedExclusionPolicy::kExclude12Only,
        "Mpipi exclusion policy roundtrip mismatch");
    expect(mpipi_model.particles.type_id[1] == 20U, "Mpipi particle type ID roundtrip mismatch");
    expect(
        mpipi_model.forcefield.alchemical_softcore.scheme ==
                hpcmd::core::AlchemicalSoftcoreScheme::kBeutlerR6 &&
            mpipi_model.forcefield.alchemical_softcore.radial_power == 6U &&
            mpipi_model.forcefield.alchemical_softcore.lambda_power == 2U,
        "Mpipi soft-core metadata roundtrip mismatch");
    auto mpipi_fingerprint_variant =
        hpcmd::io::load_model_from_path(mpipi_model_path, run_config.runtime);
    const auto mpipi_fingerprint = hpcmd::io::compute_ptraj_model_fingerprint(mpipi_model_source);
    mpipi_fingerprint_variant.forcefield.pair_parameters.front().epsilon_kjmol += 1.0e-6;
    expect(
        hpcmd::io::compute_ptraj_model_fingerprint(mpipi_fingerprint_variant) != mpipi_fingerprint,
        "Mpipi pair table must contribute to native IO model fingerprint");
    mpipi_fingerprint_variant =
        hpcmd::io::load_model_from_path(mpipi_model_path, run_config.runtime);
    mpipi_fingerprint_variant.forcefield.nonbonded_exclusion_policy =
        hpcmd::core::NonbondedExclusionPolicy::kExclude12And13;
    expect(
        hpcmd::io::compute_ptraj_model_fingerprint(mpipi_fingerprint_variant) != mpipi_fingerprint,
        "Mpipi exclusion policy must contribute to native IO model fingerprint");
    mpipi_fingerprint_variant =
        hpcmd::io::load_model_from_path(mpipi_model_path, run_config.runtime);
    mpipi_fingerprint_variant.forcefield.alchemical_softcore.alpha += 0.1;
    expect(
        hpcmd::io::compute_ptraj_model_fingerprint(mpipi_fingerprint_variant) != mpipi_fingerprint,
        "Alchemical soft-core metadata must contribute to native IO model fingerprint");

    expect(
        std::filesystem::exists(hpcmd::io::default_model_json_path(bundle_model_path)),
        "Binary model JSON sidecar missing");
    const auto bundle_model_json =
        read_text_file(hpcmd::io::default_model_json_path(bundle_model_path));
    expect(bundle_model_json.find("\"source_spec_hash\": \"sha256:fixture\"") !=
               std::string::npos,
           "Binary model JSON source-spec provenance hash missing");
    const auto ptraj_v2_header = hpcmd::io::make_ptraj_header(
        bundle_model_source,
        hpcmd::io::PtrajRole::kSingle,
        std::nullopt,
        10.0,
        1,
        std::string(hpcmd::core::kProjectBuildNumber));
    expect(ptraj_v2_header.forcefield_id == "smoke_cg", "PTRAJ header forcefield id mismatch");
    expect(ptraj_v2_header.forcefield_hash == parsed_pff.metadata.hash, "PTRAJ header forcefield hash mismatch");
    const auto pstat_v2_header = hpcmd::io::make_pstat_header(
        bundle_model_source,
        hpcmd::io::PstatRole::kSingle,
        std::nullopt,
        "smoke",
        10.0,
        1,
        1,
        std::string(hpcmd::core::kProjectBuildNumber));
    expect(pstat_v2_header.forcefield_id == "smoke_cg", "PSTAT header forcefield id mismatch");
    expect(pstat_v2_header.forcefield_hash == parsed_pff.metadata.hash, "PSTAT header forcefield hash mismatch");

    const auto init_smoke_root = unique_smoke_path("out_init_smoke");
    std::filesystem::create_directories(init_smoke_root);
    const auto init_spec_path = init_smoke_root / "system.prom";
    {
        std::ofstream spec(init_spec_path);
        spec << "[system]\n";
        spec << "name=init_smoke_model\n";
        spec << "bond_k=8368.0\n";
        spec << "bond_r0_nm=0.38\n";
        spec << "box_size_nm=12.0\n\n";
        spec << "[packing]\n";
        spec << "chain_builder=zigzag\n";
        spec << "placement_mode=cubic_grid\n";
        spec << "chain_margin_nm=1.0\n";
        spec << "grid_margin_nm=1.0\n";
        spec << "random_rotate=false\n";
        spec << "jitter_nm=0.0\n";
        spec << "minimization_steps=0\n";
        spec << "minimization_max_displacement_nm=0.01\n";
        spec << "minimization_force_tolerance=500.0\n";
        spec << "overlap_scale=0.9\n";
        spec << "packing_retry_limit=2000\n\n";
        spec << "[forcefield]\n";
        spec << "name=smoke_cg\n";
        spec << "param_file=" << std::filesystem::absolute(pff_path).string() << "\n\n";
        spec << "[species]\n";
        spec << "name=smoke_a\n";
        spec << "sequence=QSYGQQSYGA\n";
        spec << "chain_count=2\n";
    }
    const auto init_spec = hpcmd::init::read_init_spec(init_spec_path);
    expect(init_spec.species.size() == 1, "Init spec species count mismatch");
    expect(init_spec.species.front().chain_count == 2, "Init spec chain count mismatch");
    expect(
        init_spec.packing.chain_builder == hpcmd::init::InitChainBuilder::kZigzag,
        "Init spec chain builder mismatch");
    expect(
        init_spec.packing.placement_mode == hpcmd::init::InitPlacementMode::kCubicGrid,
        "Init spec placement mode mismatch");
    expect(!init_spec.packing.random_rotate, "Init spec random_rotate mismatch");
    expect(!init_spec.forcefield.param_file.empty(), "Init spec forcefield param_file missing");
    const auto init_build = hpcmd::init::build_model_from_spec(init_spec, 123456U);
    expect(init_build.ok, "Init builder should succeed");
    expect(init_build.report.success, "Init build report should succeed");
    expect(init_build.model.forcefield.id == "smoke_cg", "Init model forcefield id mismatch");
    expect(init_build.model.forcefield.hash == parsed_pff.metadata.hash, "Init model forcefield hash mismatch");
    expect(init_build.model.chain_count == 2, "Init model chain count mismatch");
    expect(init_build.model.particle_count() == 20, "Init model particle count mismatch");
    expect(init_build.model.bonds.size() == 18, "Init model bond count mismatch");
    expect(init_build.report.placement_grid_side == 2, "Init grid side mismatch");
    expect(std::abs(init_build.report.placement_spacing_nm - 6.0) < 1.0e-12, "Init grid spacing mismatch");
    expect(init_build.report.minimization_steps_completed == 0, "Init minimize step count mismatch");
    expect(std::abs(init_build.model.initial_state.x[0] - 1.898) < 1.0e-12, "Init zigzag residue 0 x mismatch");
    expect(std::abs(init_build.model.initial_state.y[0] - 2.848) < 1.0e-12, "Init zigzag residue 0 y mismatch");
    expect(std::abs(init_build.model.initial_state.z[0] - 3.0) < 1.0e-12, "Init zigzag residue 0 z mismatch");
    expect(std::abs(init_build.model.initial_state.x[1] - 2.278) < 1.0e-12, "Init zigzag residue 1 x mismatch");
    expect(std::abs(init_build.model.initial_state.x[2] - 2.658) < 1.0e-12, "Init zigzag residue 2 x mismatch");
    expect(std::abs(init_build.model.initial_state.x[10] - 7.898) < 1.0e-12, "Init grid second chain origin mismatch");

    const auto packed_slab_spec_path = init_smoke_root / "packed_slab.prom";
    {
        std::ofstream spec(packed_slab_spec_path);
        spec << "[system]\n";
        spec << "name=packed_slab_smoke\n";
        spec << "bond_k=8368.0\n";
        spec << "bond_r0_nm=0.38\n";
        spec << "box_x_nm=12.0\n";
        spec << "box_y_nm=12.0\n";
        spec << "box_z_nm=30.0\n\n";
        spec << "[packing]\n";
        spec << "chain_builder=archimedean_spiral\n";
        spec << "placement_mode=packed_slab\n";
        spec << "target_slab_protomer_concentration_mM=5.0\n";
        spec << "slab_center_z_nm=15.0\n";
        spec << "grid_margin_nm=0.0\n";
        spec << "random_rotate=true\n";
        spec << "minimization_steps=0\n";
        spec << "overlap_scale=1.0\n";
        spec << "packing_retry_limit=10000\n\n";
        spec << "[forcefield]\n";
        spec << "name=smoke_cg\n";
        spec << "param_file=" << std::filesystem::absolute(pff_path).string() << "\n\n";
        spec << "[species]\n";
        spec << "name=packed_smoke\n";
        spec << "sequence=QSYGQQSYGA\n";
        spec << "chain_count=8\n";
    }
    const auto packed_slab_spec = hpcmd::init::read_init_spec(packed_slab_spec_path);
    expect(
        packed_slab_spec.packing.placement_mode == hpcmd::init::InitPlacementMode::kPackedSlab,
        "Packed-slab placement mode mismatch");
    expect(
        packed_slab_spec.packing.chain_builder == hpcmd::init::InitChainBuilder::kArchimedeanSpiral,
        "Archimedean-spiral chain builder mismatch");
    expect(
        std::abs(packed_slab_spec.packing.target_slab_protomer_concentration_mM - 5.0) < 1.0e-12,
        "Packed-slab target concentration parse mismatch");
    const auto packed_slab_build = hpcmd::init::build_model_from_spec(packed_slab_spec, 112233U);
    expect(packed_slab_build.ok, "Particle-resolved packed-slab init should succeed");
    expect(packed_slab_build.model.chain_count == 8U, "Packed-slab chain count mismatch");
    expect(
        std::abs(packed_slab_build.report.slab_total_protomer_concentration_mM - 5.0) < 1.0e-12,
        "Packed-slab resolved concentration mismatch");
    expect(packed_slab_build.report.slab_volume_nm3 > 0.0,
           "Packed-slab volume must be reported");
    expect(packed_slab_build.report.slab_mass_concentration_g_L > 0.0,
           "Packed-slab mass concentration must be reported");
    expect(packed_slab_build.report.slab_particle_number_density_nm3 > 0.0,
           "Packed-slab particle density must be reported");
    expect(packed_slab_build.report.final_max_overlap_nm == 0.0,
           "Packed-slab placement must reject inter-chain particle overlap");
    for (std::size_t particle = 1; particle < 10U; ++particle) {
        double dx = packed_slab_build.model.initial_state.x[particle] -
            packed_slab_build.model.initial_state.x[particle - 1U];
        double dy = packed_slab_build.model.initial_state.y[particle] -
            packed_slab_build.model.initial_state.y[particle - 1U];
        double dz = packed_slab_build.model.initial_state.z[particle] -
            packed_slab_build.model.initial_state.z[particle - 1U];
        dx -= std::round(dx / 12.0) * 12.0;
        dy -= std::round(dy / 12.0) * 12.0;
        dz -= std::round(dz / 30.0) * 30.0;
        const double bond_distance_nm = std::sqrt(dx * dx + dy * dy + dz * dz);
        expect(std::abs(bond_distance_nm - 0.38) < 1.0e-10,
               "Archimedean-spiral backbone bond length mismatch");
    }
    const double packed_z_min = packed_slab_build.report.slab_center_z_nm -
        0.5 * packed_slab_build.report.slab_thickness_nm;
    const double packed_z_max = packed_slab_build.report.slab_center_z_nm +
        0.5 * packed_slab_build.report.slab_thickness_nm;
    for (std::size_t particle = 0; particle < packed_slab_build.model.particle_count(); ++particle) {
        expect(
            packed_slab_build.model.initial_state.z[particle] >= packed_z_min - 1.0e-12 &&
                packed_slab_build.model.initial_state.z[particle] <= packed_z_max + 1.0e-12,
            "Packed-slab particle escaped the requested initial slab");
    }

    auto saw_spec = init_spec;
    saw_spec.name = "excluded_volume_saw_smoke";
    saw_spec.box_size_nm = 100.0;
    saw_spec.packing.chain_builder = hpcmd::init::InitChainBuilder::kSelfAvoidingWalk;
    saw_spec.packing.overlap_scale = 1.0;
    saw_spec.species.front().sequence.clear();
    for (int repeat = 0; repeat < 16; ++repeat) {
        saw_spec.species.front().sequence += "QSYGQQSYGA";
    }
    saw_spec.species.front().chain_count = 1;
    const auto saw_build = hpcmd::init::build_model_from_spec(saw_spec, 246813579U);
    expect(saw_build.ok, "Excluded-volume self-avoiding walk should succeed");
    for (std::size_t particle_i = 0; particle_i < saw_build.model.particle_count(); ++particle_i) {
        for (std::size_t particle_j = particle_i + 2U;
             particle_j < saw_build.model.particle_count();
             ++particle_j) {
            const auto minimum_image = [](double delta, double box_length) {
                return delta - std::round(delta / box_length) * box_length;
            };
            const double dx = minimum_image(
                saw_build.model.initial_state.x[particle_j] - saw_build.model.initial_state.x[particle_i],
                100.0);
            const double dy = minimum_image(
                saw_build.model.initial_state.y[particle_j] - saw_build.model.initial_state.y[particle_i],
                100.0);
            const double dz = minimum_image(
                saw_build.model.initial_state.z[particle_j] - saw_build.model.initial_state.z[particle_i],
                100.0);
            const double distance_nm = std::sqrt(dx * dx + dy * dy + dz * dz);
            const double exclusion_nm = 0.5 *
                (saw_build.model.particles.sigma[particle_i] +
                 saw_build.model.particles.sigma[particle_j]);
            expect(
                distance_nm + 1.0e-12 >= exclusion_nm,
                "Self-avoiding walk must honor force-field excluded volume");
        }
    }

    const auto structured_pdb_path = init_smoke_root / "mini_dimer.pdb";
    {
        std::ofstream pdb(structured_pdb_path);
        auto write_atom = [&](int serial,
                              std::string_view atom,
                              std::string_view residue_name,
                              char chain,
                              int residue,
                              double x_angstrom,
                              double y_angstrom,
                              double z_angstrom,
                              std::string_view element) {
            pdb << std::left << std::setw(6) << "ATOM"
                << std::right << std::setw(5) << serial << ' '
                << std::left << std::setw(4) << atom << ' '
                << std::setw(3) << residue_name << ' ' << chain
                << std::right << std::setw(4) << residue << ' ' << "   "
                << std::fixed << std::setprecision(3)
                << std::setw(8) << x_angstrom
                << std::setw(8) << y_angstrom
                << std::setw(8) << z_angstrom
                << std::setw(6) << 1.0
                << std::setw(6) << 20.0
                << "          " << std::setw(2) << element << '\n';
        };
        int serial = 1;
        for (const char chain : std::array{'A', 'B'}) {
            const double y = chain == 'A' ? 0.0 : 2.5;
            for (int residue = 1; residue <= 3; ++residue) {
                const double x = static_cast<double>(residue - 1) * 3.8;
                const std::string_view residue_name = residue == 2 ? "HIS" : "ALA";
                write_atom(serial++, "N", residue_name, chain, residue, x - 1.0, y, 0.0, "N");
                write_atom(serial++, "CA", residue_name, chain, residue, x, y, 0.0, "C");
                write_atom(serial++, "C", residue_name, chain, residue, x + 1.0, y, 0.0, "C");
            }
        }
        pdb << "END\n";
    }
    const auto structured_spec_path = init_smoke_root / "structured.prom";
    {
        std::ofstream spec(structured_spec_path);
        spec << "[system]\n";
        spec << "name=structured_calvados3_smoke\n";
        spec << "box_size_nm=20.0\n\n";
        spec << "[packing]\n";
        spec << "placement_mode=cubic_grid\n";
        spec << "random_rotate=false\n";
        spec << "minimization_steps=0\n\n";
        spec << "[forcefield]\n";
        spec << "name=calvados3\n";
        spec << "param_file=calvados3\n";
        spec << "ionic_strength_mM=25\n";
        spec << "electrostatic_temperature_K=298.15\n";
        spec << "solution_pH=7.4\n";
        spec << "charge_termini=both\n\n";
        spec << "[species]\n";
        spec << "name=ydj1mini\n";
        spec << "sequence=AHA\n";
        spec << "assembly_count=1\n";
        spec << "structure_file=mini_dimer.pdb\n";
        spec << "structure_chains=A,B\n";
        spec << "structured_domains=foldA@A:1-3,foldB@B:1-3\n";
        spec << "assembly_interfaces=dimer@A-B\n";
        spec << "enm_cutoff_nm=0.9\n";
        spec << "enm_k_kjmol_nm2=700\n";
        spec << "assembly_cutoff_nm=0.9\n";
        spec << "assembly_k_kjmol_nm2=700\n";
    }
    const auto structured_spec = hpcmd::init::read_init_spec(structured_spec_path);
    const auto structured_build = hpcmd::init::build_model_from_spec(structured_spec, 987654U);
    expect(structured_build.ok, "Native structured CALVADOS3-COM init should succeed");
    expect(structured_build.model.chain_count == 2U, "Structured assembly chain count mismatch");
    expect(structured_build.model.particle_count() == 6U, "Structured assembly particle count mismatch");
    expect(structured_build.model.chain_assembly_ids == std::vector<std::size_t>({0U, 0U}),
           "Structured assembly identity mismatch");
    expect(structured_build.model.forcefield.has_elastic_network,
           "Structured CALVADOS3 model should advertise an elastic network");
    expect(
        structured_build.report.final_max_overlap_nm == 0.0,
        "Packing overlap must exclude chains in the same declared assembly");
    expect(structured_build.model.forcefield.representation == "com",
           "Structured CALVADOS3 model representation mismatch");
    expect(structured_build.model.forcefield.ionic_strength_mM == 25.0 &&
               structured_build.model.forcefield.electrostatic_temperature_K == 298.15 &&
               structured_build.model.forcefield.relative_permittivity > 78.0 &&
               structured_build.model.forcefield.relative_permittivity < 79.0 &&
               structured_build.model.forcefield.debye_screening_length_nm > 1.8 &&
               structured_build.model.forcefield.debye_screening_length_nm < 2.1 &&
               std::abs(
                   structured_build.model.forcefield.electrostatic_scale -
                   1.0 / structured_build.model.forcefield.relative_permittivity) < 1.0e-14,
           "CALVADOS3 solution-condition electrostatics mismatch");
    expect(structured_build.model.forcefield.solution_pH == 7.4 &&
               structured_build.model.forcefield.charge_termini == "both" &&
               structured_build.model.forcefield.charge_policy.find(
                   "henderson_hasselbalch") != std::string::npos,
           "CALVADOS3 charge policy metadata mismatch");
    const double expected_histidine_charge = 1.0 / (1.0 + std::pow(10.0, 1.4));
    expect(structured_build.model.particles.charge[0] == 1.0 &&
               std::abs(structured_build.model.particles.charge[1] - expected_histidine_charge) < 1.0e-14 &&
               structured_build.model.particles.charge[2] == -1.0 &&
               structured_build.model.particles.charge[3] == 1.0 &&
               std::abs(structured_build.model.particles.charge[4] - expected_histidine_charge) < 1.0e-14 &&
               structured_build.model.particles.charge[5] == -1.0,
           "CALVADOS3 histidine and terminal charges mismatch");
    {
        const double ala_mass = calvados3_builtin.particle_params.at(calvados3_builtin.residue_to_type.at('A')).mass;
        const double his_mass = calvados3_builtin.particle_params.at(calvados3_builtin.residue_to_type.at('H')).mass;
        const auto& mass = structured_build.model.particles.mass;
        expect(std::abs(mass[0] - (ala_mass + 2.0)) < 1.0e-12 &&
                   std::abs(mass[1] - his_mass) < 1.0e-12 &&
                   std::abs(mass[2] - (ala_mass + 16.0)) < 1.0e-12 &&
                   std::abs(mass[3] - (ala_mass + 2.0)) < 1.0e-12 &&
                   std::abs(mass[5] - (ala_mass + 16.0)) < 1.0e-12,
               "CALVADOS3 terminal masses must add +2 Da (N) and +16 Da (C)");
        double chain_mass = 0.0;
        for (std::size_t particle = 0; particle < 3U; ++particle) {
            chain_mass += mass[particle];
        }
        expect(structured_build.report.species.size() == 1U &&
                   std::abs(structured_build.report.species.front().mass_per_chain_gmol - chain_mass) < 1.0e-9,
               "Init report mass per chain must match the CALVADOS3 model masses");
    }
    {
        // The folded-domain/IDR boundary bond takes r0 from a COM-COM distance
        // (CALVADOS use_com) while the IDR bead itself starts at C-alpha.
        const auto idr_pdb_path = init_smoke_root / "mini_domain_idr.pdb";
        {
            std::ofstream pdb(idr_pdb_path);
            int serial = 1;
            for (int residue = 1; residue <= 4; ++residue) {
                const double x = static_cast<double>(residue - 1) * 3.8;
                const std::string residue_name = residue == 2 ? "HIS" : "ALA";
                const std::array<std::pair<const char*, double>, 3> atoms{{
                    {"N", x - 1.0}, {"CA", x}, {"C", x + 1.0}}};
                for (const auto& [atom_name, atom_x] : atoms) {
                    pdb << std::left << std::setw(6) << "ATOM"
                        << std::right << std::setw(5) << serial++ << ' '
                        << std::left << std::setw(4) << atom_name << ' '
                        << std::setw(3) << residue_name << ' ' << 'A'
                        << std::right << std::setw(4) << residue << "    "
                        << std::fixed << std::setprecision(3)
                        << std::setw(8) << atom_x << std::setw(8) << 0.0 << std::setw(8) << 0.0
                        << std::setw(6) << 1.0 << std::setw(6) << 20.0
                        << "          " << std::setw(2) << std::string(1, atom_name[0]) << '\n';
                }
            }
            pdb << "END\n";
        }
        const auto idr_spec_path = init_smoke_root / "structured_idr.prom";
        {
            std::ofstream spec(idr_spec_path);
            spec << "[system]\nname=structured_idr_smoke\nbox_size_nm=20.0\n\n"
                 << "[packing]\nplacement_mode=cubic_grid\nrandom_rotate=false\nminimization_steps=0\n\n"
                 << "[forcefield]\nname=calvados3\nparam_file=calvados3\nionic_strength_mM=25\n"
                 << "electrostatic_temperature_K=298.15\nsolution_pH=7.4\ncharge_termini=both\n\n"
                 << "[species]\nname=domain_idr\nsequence=AHAA\nassembly_count=1\n"
                 << "structure_file=mini_domain_idr.pdb\nstructure_chains=A\n"
                 << "structured_domains=foldA@A:1-3\nenm_cutoff_nm=0.9\nenm_k_kjmol_nm2=700\n"
                 << "assembly_cutoff_nm=0.9\nassembly_k_kjmol_nm2=700\n";
        }
        const auto idr_build = hpcmd::init::build_model_from_spec(
            hpcmd::init::read_init_spec(idr_spec_path), 24681U);
        expect(idr_build.ok, "Structured CALVADOS3-COM init with an IDR tail should succeed");
        bool found_boundary_bond = false;
        for (std::size_t bond = 0; bond < idr_build.model.bonds.size(); ++bond) {
            const auto& b = idr_build.model.bonds[bond];
            if (idr_build.model.bond_kinds[bond] == hpcmd::core::BondKind::kBackbone &&
                std::min(b.i, b.j) == 2U && std::max(b.i, b.j) == 3U) {
                found_boundary_bond = true;
                // Identical ALA residues: COM-COM spacing is exactly 3.8 A; COM-CA would be ~3.85 A.
                expect(std::abs(b.equilibrium_distance - 0.38) < 1.0e-9,
                       "Folded/IDR boundary bond r0 must come from residue centers of mass");
            }
        }
        expect(found_boundary_bond, "Folded/IDR boundary backbone bond missing");
        const auto& idr_state = idr_build.model.initial_state;
        const double spacing = std::sqrt(
            (idr_state.x[3] - idr_state.x[2]) * (idr_state.x[3] - idr_state.x[2]) +
            (idr_state.y[3] - idr_state.y[2]) * (idr_state.y[3] - idr_state.y[2]) +
            (idr_state.z[3] - idr_state.z[2]) * (idr_state.z[3] - idr_state.z[2]));
        // Folded COM (shifted -0.0525 A from CA along x) to IDR CA: 3.8525 A.
        const double com_offset_nm = 0.1 * (12.011 - 14.007) / (14.007 + 2.0 * 12.011);
        expect(std::abs(spacing - (0.38 - com_offset_nm)) < 1.0e-6,
               "IDR bead must start at its C-alpha position");
    }
    const auto debye_term = std::find_if(
        structured_build.model.forcefield.nonbonded_terms.begin(),
        structured_build.model.forcefield.nonbonded_terms.end(),
        [](const auto& term) { return term.kind == "debye_huckel"; });
    expect(debye_term != structured_build.model.forcefield.nonbonded_terms.end() &&
               debye_term->cutoff_nm == 4.0 && debye_term->shifted,
           "CALVADOS3 Debye term must be shifted at 4 nm");
    expect(structured_build.model.bond_kinds.size() == structured_build.model.bonds.size(),
           "Structured bond annotations must align with bonds");
    expect(
        std::count(
            structured_build.model.bond_kinds.begin(),
            structured_build.model.bond_kinds.end(),
            hpcmd::core::BondKind::kBackbone) == 4,
        "Structured backbone bond count mismatch");
    expect(
        std::count(
            structured_build.model.bond_kinds.begin(),
            structured_build.model.bond_kinds.end(),
            hpcmd::core::BondKind::kElasticNetwork) == 2,
        "Structured ENM bond count mismatch");
    expect(
        std::count(
            structured_build.model.bond_kinds.begin(),
            structured_build.model.bond_kinds.end(),
            hpcmd::core::BondKind::kAssemblyRestraint) > 0,
        "Structured dimer interface restraints missing");
    expect(structured_build.model.particle_residue_indices ==
               std::vector<std::uint32_t>({1U, 2U, 3U, 1U, 2U, 3U}),
           "Structured residue numbering mismatch");
    expect(structured_build.model.structure_source_hashes.size() == 1U &&
               structured_build.model.structure_source_hashes.front().starts_with("sha256:") &&
               structured_build.model.structure_source_hashes.front().size() == 71U,
           "Structured source provenance hash missing");
    hpcmd::md::PairTileEnumerator structured_pairs(
        hpcmd::md::force_plan_pair_cutoff_nm(structured_build.model),
        hpcmd::md::kDefaultNeighborSkinNm,
        hpcmd::md::kPairTileWidth,
        hpcmd::core::PairlistMode::kLegacy,
        false);
    const auto& structured_pair_tiles = structured_pairs.tile_pairs(
        structured_build.model,
        structured_build.model.initial_state);
    const auto pair_is_present = [&](std::size_t particle_i, std::size_t particle_j) {
        if (particle_i > particle_j) {
            std::swap(particle_i, particle_j);
        }
        const auto tile_i = static_cast<std::uint32_t>(particle_i / hpcmd::md::kPairTileWidth);
        const auto tile_j = static_cast<std::uint32_t>(particle_j / hpcmd::md::kPairTileWidth);
        const std::uint64_t mask = 1ULL <<
            ((particle_i % hpcmd::md::kPairTileWidth) * hpcmd::md::kPairTileWidth +
             particle_j % hpcmd::md::kPairTileWidth);
        return std::any_of(
            structured_pair_tiles.begin(),
            structured_pair_tiles.end(),
            [&](const hpcmd::md::TilePair& pair) {
                return pair.tile_i == tile_i && pair.tile_j == tile_j &&
                    (pair.lane_mask & mask) != 0U;
            });
    };
    for (std::size_t bond = 0; bond < structured_build.model.bonds.size(); ++bond) {
        if (structured_build.model.bond_kinds[bond] == hpcmd::core::BondKind::kElasticNetwork ||
            structured_build.model.bond_kinds[bond] == hpcmd::core::BondKind::kAssemblyRestraint) {
            expect(!pair_is_present(
                       structured_build.model.bonds[bond].i,
                       structured_build.model.bonds[bond].j),
                   "ENM/interface restraint pairs must be excluded from nonbonded kernels");
        }
    }
    hpcmd::md::PairTileEnumerator structured_optimized_pairs(
        hpcmd::md::force_plan_pair_cutoff_nm(structured_build.model),
        hpcmd::md::kDefaultNeighborSkinNm,
        hpcmd::md::kPairTileWidth,
        hpcmd::core::PairlistMode::kAuto,
        true);
    const auto& structured_optimized_tiles = structured_optimized_pairs.tile_pairs(
        structured_build.model,
        structured_build.model.initial_state);
    expect(structured_optimized_pairs.metrics().multi_cutoff &&
               structured_optimized_pairs.metrics().search_cutoff_nm == 4.0,
           "CALVADOS3 should use the sparse 2/4 nm multi-cutoff pairlist");
    const auto optimized_pair_is_present = [&](std::size_t particle_i, std::size_t particle_j) {
        if (particle_i > particle_j) {
            std::swap(particle_i, particle_j);
        }
        const auto tile_i = static_cast<std::uint32_t>(particle_i / hpcmd::md::kPairTileWidth);
        const auto tile_j = static_cast<std::uint32_t>(particle_j / hpcmd::md::kPairTileWidth);
        const std::uint64_t mask = 1ULL <<
            ((particle_i % hpcmd::md::kPairTileWidth) * hpcmd::md::kPairTileWidth +
             particle_j % hpcmd::md::kPairTileWidth);
        return std::any_of(
            structured_optimized_tiles.begin(),
            structured_optimized_tiles.end(),
            [&](const hpcmd::md::TilePair& pair) {
                return pair.tile_i == tile_i && pair.tile_j == tile_j &&
                    (pair.lane_mask & mask) != 0U;
            });
    };
    for (std::size_t bond = 0; bond < structured_build.model.bonds.size(); ++bond) {
        if (structured_build.model.bond_kinds[bond] == hpcmd::core::BondKind::kElasticNetwork ||
            structured_build.model.bond_kinds[bond] == hpcmd::core::BondKind::kAssemblyRestraint) {
            expect(!optimized_pair_is_present(
                       structured_build.model.bonds[bond].i,
                       structured_build.model.bonds[bond].j),
                   "Optimized pairlist must preserve structured restraint exclusions");
        }
    }
    const auto structured_legacy_energy = hpcmd::md::compute_scaffold_energy_only(
        structured_build.model,
        structured_build.model.initial_state,
        structured_pairs);
    const auto structured_optimized_energy = hpcmd::md::compute_scaffold_energy_only(
        structured_build.model,
        structured_build.model.initial_state,
        structured_optimized_pairs);
    expect(std::abs(
               structured_legacy_energy.potential_energy_kjmol -
               structured_optimized_energy.potential_energy_kjmol) < 1.0e-10,
           "CALVADOS3 legacy/optimized pairlist energy mismatch");

    auto zero_ionic_strength_spec = structured_spec;
    zero_ionic_strength_spec.forcefield.ionic_strength_mM = 0.0;
    bool rejected_zero_ionic_strength = false;
    try {
        (void)hpcmd::init::build_model_from_spec(zero_ionic_strength_spec, 987654U);
    } catch (const std::runtime_error&) {
        rejected_zero_ionic_strength = true;
    }
    expect(rejected_zero_ionic_strength,
           "Structured init must reject zero total ionic strength as ambiguous");
    auto structured_concentration_spec = structured_spec;
    structured_concentration_spec.box_size_nm = 0.0;
    structured_concentration_spec.target_total_concentration_mM = 10.0;
    const auto structured_concentration_build =
        hpcmd::init::build_model_from_spec(structured_concentration_spec, 987654U);
    expect(structured_concentration_build.ok &&
               std::abs(structured_concentration_build.report.actual_total_protomer_concentration_mM - 10.0) <
                   1.0e-10 &&
               std::abs(structured_concentration_build.report.actual_total_assembly_concentration_mM - 5.0) <
                   1.0e-10,
           "Target concentration must be exact on a protomer basis and report assembly molarity");

    const auto structured_model_path = init_smoke_root / "structured.pmodel";
    hpcmd::io::write_model_bundle(structured_model_path, structured_build.model);
    const auto structured_roundtrip =
        hpcmd::io::load_model_from_path(structured_model_path, run_config.runtime);
    expect(structured_roundtrip.bond_kinds == structured_build.model.bond_kinds,
           "Structured bond kind roundtrip mismatch");
    expect(structured_roundtrip.bond_group_ids == structured_build.model.bond_group_ids,
           "Structured bond group roundtrip mismatch");
    expect(structured_roundtrip.chain_labels == structured_build.model.chain_labels,
           "Structured chain label roundtrip mismatch");
    expect(structured_roundtrip.chain_assembly_ids == structured_build.model.chain_assembly_ids,
           "Structured assembly identity roundtrip mismatch");
    expect(structured_roundtrip.restraint_group_names == structured_build.model.restraint_group_names,
           "Structured restraint group roundtrip mismatch");
    expect(structured_roundtrip.structure_source_hashes == structured_build.model.structure_source_hashes,
           "Structured provenance roundtrip mismatch");
    expect(structured_roundtrip.forcefield.ionic_strength_mM ==
               structured_build.model.forcefield.ionic_strength_mM &&
               structured_roundtrip.forcefield.electrostatic_temperature_K ==
                   structured_build.model.forcefield.electrostatic_temperature_K &&
               structured_roundtrip.forcefield.relative_permittivity ==
                   structured_build.model.forcefield.relative_permittivity &&
               structured_roundtrip.forcefield.solution_pH ==
                   structured_build.model.forcefield.solution_pH &&
               structured_roundtrip.forcefield.charge_termini ==
                   structured_build.model.forcefield.charge_termini,
           "Structured solution-condition metadata roundtrip mismatch");

    const auto structured_traj_path = init_smoke_root / "structured.ptraj";
    {
        const auto header = hpcmd::io::make_ptraj_header(
            structured_build.model,
            hpcmd::io::PtrajRole::kSingle,
            std::nullopt,
            1.0,
            1,
            std::string(hpcmd::core::kProjectBuildNumber));
        hpcmd::io::PtrajWriter writer(structured_traj_path, header);
        writer.write_frame(
            structured_build.model.initial_state,
            hpcmd::io::PtrajFrameMetadata{0, "production", 0, 0, 0.0, 0, 0, 0, 298.0});
        auto shifted = hpcmd::md::clone_soa_state(structured_build.model.initial_state);
        for (std::size_t particle = 0; particle < shifted.particle_count; ++particle) {
            shifted.z[particle] += 0.02F;
        }
        writer.write_frame(
            shifted,
            hpcmd::io::PtrajFrameMetadata{1, "production", 1, 1, 0.01, 0, 0, 0, 298.0});
        writer.write_commit(
            hpcmd::io::PtrajCommitMetadata{
                0, 2, 0, 1, 1, 0.01, 0, 0, 0, 298.0, 0,
                hpcmd::io::PtrajCommitKind::kFinalClose},
            true);
        writer.close();
    }
    hpcmd::analysis::AnalysisOptions structured_analysis_options;
    structured_analysis_options.suite = "tau-ydj1";
    structured_analysis_options.distance_probes = "ydj1mini:1-3";
    structured_analysis_options.density_bins = 16U;
    structured_analysis_options.diffusion_max_lag_frames = 1U;
    structured_analysis_options.pbc_mode = hpcmd::core::PbcMode::kWholeWrap;
    const auto structured_analysis_dir = init_smoke_root / "structured_analysis";
    const auto structured_analysis = hpcmd::analysis::analyze_single_trajectory(
        structured_build.model,
        structured_traj_path,
        structured_analysis_dir,
        structured_analysis_options);
    expect(structured_analysis.frames == 2U, "Structured scientific analysis frame count mismatch");
    for (const auto& name : std::array{
             "scientific_observables.json",
             "species_density_z.csv",
             "coexistence_by_species.csv",
             "residue_contact_probability.csv",
             "distance_probe_summary.csv",
             "species_relative_msd.csv",
             "species_network.csv",
             "restraint_integrity.csv"}) {
        expect(std::filesystem::exists(structured_analysis_dir / name),
               "Structured scientific analysis output missing");
    }
    const std::string restraint_integrity =
        read_text_file(structured_analysis_dir / "restraint_integrity.csv");
    expect(restraint_integrity.find("elastic_network") != std::string::npos &&
               restraint_integrity.find("assembly_restraint") != std::string::npos,
           "Structured integrity output lacks ENM/interface groups");
    const std::string structured_density =
        read_text_file(structured_analysis_dir / "species_density_z.csv");
    expect(structured_density.find("protomer_concentration_mM") != std::string::npos &&
               structured_density.find("assembly_concentration_mM") != std::string::npos,
           "Structured density output should distinguish protomer and assembly concentration");
    const std::string structured_scientific_manifest =
        read_text_file(structured_analysis_dir / "scientific_observables.json");
    expect(
        structured_scientific_manifest.find("\"coexistence_values_valid\": false") !=
            std::string::npos &&
            structured_scientific_manifest.find("\"minimum_phase_profile_frames\": 100") !=
                std::string::npos,
        "Short scientific trajectories must not emit claim-ready coexistence values");
    const std::string structured_coexistence =
        read_text_file(structured_analysis_dir / "coexistence_by_species.csv");
    expect(
        structured_coexistence.find("nan") != std::string::npos,
        "Unresolved coexistence values must be explicit NaN rather than zero or infinity");
    const std::string structured_network =
        read_text_file(structured_analysis_dir / "species_network.csv");
    expect(structured_network.find("ydj1mini,ydj1mini,0,0,0") != std::string::npos,
           "Intra-assembly Ydj1 contacts must not enter the condensate network");
    const auto structured_analysis_repeat_dir = init_smoke_root / "structured_analysis_repeat";
    const auto structured_analysis_repeat = hpcmd::analysis::analyze_single_trajectory(
        structured_build.model,
        structured_traj_path,
        structured_analysis_repeat_dir,
        structured_analysis_options);
    expect(structured_analysis_repeat.frames == structured_analysis.frames,
           "Repeated structured analysis frame count mismatch");
    for (const auto& name : std::array{
             "scientific_observables.json",
             "species_density_z.csv",
             "coexistence_by_species.csv",
             "residue_contact_probability.csv",
             "distance_probe_summary.csv",
             "distance_probe_histogram.csv",
             "species_relative_msd.csv",
             "relative_diffusion_summary.csv",
             "species_network.csv",
             "network_summary.csv",
             "restraint_integrity.csv"}) {
        expect(read_text_file(structured_analysis_dir / name) ==
                   read_text_file(structured_analysis_repeat_dir / name),
               "Scientific observables must be byte-deterministic");
    }

    const auto mpipi_init_spec_path = init_smoke_root / "mpipi_system.prom";
    {
        std::ofstream spec(mpipi_init_spec_path);
        spec << "[system]\n";
        spec << "name=mpipi_init_smoke\n";
        spec << "box_size_nm=12.0\n\n";
        spec << "[packing]\n";
        spec << "chain_builder=zigzag\n";
        spec << "placement_mode=cubic_grid\n";
        spec << "random_rotate=false\n";
        spec << "minimization_steps=0\n\n";
        spec << "[forcefield]\n";
        spec << "name=mpipi2021\n";
        spec << "param_file=mpipi2021\n\n";
        spec << "[species]\n";
        spec << "name=mpipi_chain\n";
        spec << "sequence=MGKA\n";
        spec << "chain_count=1\n";
        spec << "inaccessible_residues=2,4\n";
    }
    const auto mpipi_init_spec = hpcmd::init::read_init_spec(mpipi_init_spec_path);
    const auto mpipi_init = hpcmd::init::build_model_from_spec(mpipi_init_spec, 123456U);
    expect(mpipi_init.ok, "Mpipi init builder should use built-in chain-bond defaults");
    expect(mpipi_init.model.forcefield.id == "mpipi2021", "Mpipi init forcefield mismatch");
    expect(mpipi_init.model.particles.type_id == std::vector<std::uint32_t>({0U, 21U, 2U, 25U}),
           "Mpipi inaccessible residue type mapping mismatch");
    expect(std::abs(mpipi_init.model.bonds.front().force_constant - 8033.28) < 1.0e-12,
           "Mpipi init bond force constant mismatch");
    expect(std::abs(mpipi_init.model.bonds.front().equilibrium_distance - 0.381) < 1.0e-12,
           "Mpipi init bond distance mismatch");
    {
        double mpipi_chain_mass = 0.0;
        for (std::size_t particle = 0; particle < mpipi_init.model.particle_count(); ++particle) {
            mpipi_chain_mass += mpipi_init.model.particles.mass[particle];
        }
        expect(mpipi_init.report.species.size() == 1U &&
                   std::abs(mpipi_init.report.species.front().mass_per_chain_gmol - mpipi_chain_mass) < 1.0e-9,
               "Init report mass per chain must match the Mpipi model masses");
    }
    hpcmd::core::RunConfig mpipi_remd_config = run_config;
    mpipi_remd_config.runtime.worker_threads = 2;
    mpipi_remd_config.runtime.threads_per_replica = 1;
    mpipi_remd_config.remd.ensemble = hpcmd::core::EnsembleKind::kTemperatureRemd;
    mpipi_remd_config.remd.exchange_mode = hpcmd::core::ExchangeMode::kTemperature;
    mpipi_remd_config.remd.replicas = 2;
    mpipi_remd_config.remd.iterations = 1;
    mpipi_remd_config.remd.t_min_k = 300.0;
    mpipi_remd_config.remd.t_max_k = 320.0;
    mpipi_remd_config.md.warmup_steps = 0;
    mpipi_remd_config.md.steps_per_iteration = 1;
    mpipi_remd_config.md.minimize_steps = 0;
    const auto mpipi_remd = hpcmd::remd::run_remd(mpipi_init.model, mpipi_remd_config);
    expect(mpipi_remd.replicas == 2U, "Mpipi temperature REMD smoke replica count mismatch");
    expect(mpipi_remd.iterations_completed == 1U, "Mpipi temperature REMD smoke iteration mismatch");
    auto mpipi_alchemical_runtime_model = build_minimizable_two_chain_model();
    mpipi_alchemical_runtime_model.forcefield = mpipi2021_builtin.metadata;
    mpipi_alchemical_runtime_model.particles.type_id = {0U, 1U, 2U, 3U};
    hpcmd::fe::apply_alchemical_config_to_model(mpipi_alchemical_runtime_model, fe_config, false);
    for (const auto ensemble : std::array{
             hpcmd::core::EnsembleKind::kAlchemicalHrex,
             hpcmd::core::EnsembleKind::kExpandedAlchemy,
             hpcmd::core::EnsembleKind::kTemperatureLambdaAlchemy}) {
        auto mpipi_alchemical_remd_config = mpipi_remd_config;
        mpipi_alchemical_remd_config.alchemical.enabled = true;
        mpipi_alchemical_remd_config.remd.ensemble = ensemble;
        mpipi_alchemical_remd_config.remd.exchange_mode =
            ensemble == hpcmd::core::EnsembleKind::kTemperatureLambdaAlchemy
                ? hpcmd::core::ExchangeMode::kMixed
                : hpcmd::core::ExchangeMode::kHamiltonian;
        mpipi_alchemical_remd_config.remd.replicas =
            ensemble == hpcmd::core::EnsembleKind::kTemperatureLambdaAlchemy ? 4U : 2U;
        mpipi_alchemical_remd_config.runtime.worker_threads =
            mpipi_alchemical_remd_config.remd.replicas;
        mpipi_alchemical_remd_config.remd.t_min_k = 300.0;
        mpipi_alchemical_remd_config.remd.t_max_k =
            ensemble == hpcmd::core::EnsembleKind::kTemperatureLambdaAlchemy ? 320.0 : 300.0;
        const auto mpipi_alchemical_remd =
            hpcmd::remd::run_remd(mpipi_alchemical_runtime_model, mpipi_alchemical_remd_config);
        expect(
            mpipi_alchemical_remd.iterations_completed == 1U,
            "Mpipi alchemical ensemble smoke iteration mismatch");
    }

    auto minimized_init_spec = init_spec;
    minimized_init_spec.packing.minimization_steps = 8;
    const auto minimized_init_build = hpcmd::init::build_model_from_spec(minimized_init_spec, 123456U);
    expect(minimized_init_build.ok, "Minimized init builder should succeed");
    expect(
        minimized_init_build.report.minimization_steps_requested == 8,
        "Init minimization requested step mismatch");
    expect(
        minimized_init_build.report.minimization_steps_completed <= 8,
        "Init minimization completed step mismatch");
    expect(
        minimized_init_build.report.final_potential_kjmol <=
            minimized_init_build.report.initial_potential_kjmol + 1.0e-9,
        "Init minimization potential should not increase");
    const auto init_model_path = init_smoke_root / "system.pmodel";
    hpcmd::io::ModelJsonOptions init_json_options;
    init_json_options.source_spec_path = init_spec_path.string();
    init_json_options.init_report_json = hpcmd::init::init_report_json(init_build.report);
    hpcmd::io::write_model_bundle(init_model_path, init_build.model, init_json_options);
    const auto init_model = hpcmd::io::load_model_from_path(init_model_path, run_config.runtime);
    expect(init_model.name == "init_smoke_model", "Init-loaded model name mismatch");
    expect(init_model.chain_count == 2, "Init-loaded model chain count mismatch");
    expect(init_model.species_count() == 1, "Init-loaded species count mismatch");
    expect(init_model.chain_species.size() == 2, "Init-loaded chain species mapping mismatch");

    auto serial_force_state = hpcmd::md::clone_soa_state(init_model.initial_state);
    auto team_force_state = hpcmd::md::clone_soa_state(init_model.initial_state);
    hpcmd::md::PairTileEnumerator serial_pair_enumerator(hpcmd::md::kDebyeCutoffNm);
    hpcmd::md::PairTileEnumerator team_pair_enumerator(hpcmd::md::kDebyeCutoffNm);
    const auto serial_force_summary =
        hpcmd::md::compute_scaffold_forces(init_model, serial_force_state, serial_pair_enumerator, 1);
    const auto team_force_summary =
        hpcmd::md::compute_scaffold_forces(init_model, team_force_state, team_pair_enumerator, 4);
    expect(
        std::abs(serial_force_summary.potential_energy_kjmol - team_force_summary.potential_energy_kjmol) < 1.0e-6,
        "Team-parallel scaffold force potential mismatch");
    expect(
        serial_force_summary.neighbor_tile_pairs == team_force_summary.neighbor_tile_pairs,
        "Team-parallel scaffold force tile count mismatch");
    for (std::size_t i = 0; i < init_model.particle_count(); ++i) {
        expect(std::abs(serial_force_state.fx[i] - team_force_state.fx[i]) < 1.0e-6, "Team-parallel fx mismatch");
        expect(std::abs(serial_force_state.fy[i] - team_force_state.fy[i]) < 1.0e-6, "Team-parallel fy mismatch");
        expect(std::abs(serial_force_state.fz[i] - team_force_state.fz[i]) < 1.0e-6, "Team-parallel fz mismatch");
    }

    {
        auto serial_langevin_state = hpcmd::md::clone_soa_state(init_model.initial_state);
        auto team_langevin_state = hpcmd::md::clone_soa_state(init_model.initial_state);
        hpcmd::md::PairTileEnumerator serial_langevin_pairs(
            hpcmd::md::force_plan_pair_cutoff_nm(init_model));
        hpcmd::md::PairTileEnumerator team_langevin_pairs(
            hpcmd::md::force_plan_pair_cutoff_nm(init_model),
            hpcmd::md::kDefaultNeighborSkinNm,
            hpcmd::core::kAvx2DoubleLaneCount,
            hpcmd::core::PairlistMode::kAuto,
            hpcmd::md::can_use_fused_hps_debye(init_model));
        hpcmd::md::LangevinTeam team(
            4,
            hpcmd::md::resolve_kernel_dispatch(
                hpcmd::core::ResolvedSimdBackend::kAvx2));
        for (std::size_t repeat = 0; repeat < 2U; ++repeat) {
            const auto serial_summary = hpcmd::md::compute_scaffold_forces(
                init_model,
                serial_langevin_state,
                serial_langevin_pairs,
                hpcmd::md::resolve_kernel_dispatch(
                    hpcmd::core::ResolvedSimdBackend::kAvx2),
                1);
            hpcmd::md::ScaffoldForceSummary team_summary;
            team.compute_forces(
                init_model,
                team_langevin_state,
                team_langevin_pairs,
                team_summary);
            expect(
                std::abs(
                    serial_summary.potential_energy_kjmol -
                    team_summary.potential_energy_kjmol) < 1.0e-6,
                "Persistent LangevinTeam potential mismatch");
            for (std::size_t particle = 0;
                 particle < init_model.particle_count();
                 ++particle) {
                expect(
                    std::abs(
                        serial_langevin_state.fx[particle] -
                        team_langevin_state.fx[particle]) < 1.0e-6 &&
                        std::abs(
                            serial_langevin_state.fy[particle] -
                            team_langevin_state.fy[particle]) < 1.0e-6 &&
                        std::abs(
                            serial_langevin_state.fz[particle] -
                            team_langevin_state.fz[particle]) < 1.0e-6,
                    "Persistent LangevinTeam force mismatch");
            }
        }
    }

    const auto placement_summary = hpcmd::exec::detect_placement_summary();
    const std::size_t preferred_core = hpcmd::exec::preferred_logical_core(
        run_config.runtime,
        placement_summary,
        hpcmd::exec::PlacementHint{0, 0, 3});
    expect(
        placement_summary.allowed_cpus.empty()
            ? preferred_core < std::max<std::size_t>(1, placement_summary.logical_cores)
            : std::ranges::find(placement_summary.allowed_cpus, preferred_core) !=
                  placement_summary.allowed_cpus.end(),
        "Preferred logical core must be one of the allowed CPUs");
    {
        // Workers take the allowed CPUs in order (taskset -c 12-15 gives 12, 13, 14, 15),
        // not CPU ids 0..n-1, in both placement branches.
        hpcmd::exec::PlacementSummary masked;
        masked.logical_cores = 4;
        masked.allowed_cpus = {12, 13, 14, 15};
        hpcmd::core::RuntimeConfig compact_runtime = run_config.runtime;
        compact_runtime.thread_placement = hpcmd::core::ThreadPlacementPolicy::kCompact;
        std::vector<std::size_t> compact_cpus;
        for (std::size_t worker = 0; worker < 5; ++worker) {
            compact_cpus.push_back(hpcmd::exec::preferred_logical_core(compact_runtime, masked, {0, 0, worker}));
        }
        expect(
            compact_cpus == std::vector<std::size_t>{12, 13, 14, 15, 12},
            "Compact placement must follow the affinity mask");

        masked.logical_cores = 6;
        masked.allowed_cpus = {3, 7, 11, 15, 19, 23};
        masked.numa_domains = 2;
        hpcmd::core::RuntimeConfig numa_runtime = run_config.runtime;
        numa_runtime.thread_placement = hpcmd::core::ThreadPlacementPolicy::kNumaLocalReplicaTeams;
        std::vector<std::size_t> numa_cpus;
        for (std::size_t team = 0; team < 2; ++team) {
            for (std::size_t worker = 0; worker < 3; ++worker) {
                numa_cpus.push_back(hpcmd::exec::preferred_logical_core(numa_runtime, masked, {0, team, worker}));
            }
        }
        expect(
            numa_cpus == std::vector<std::size_t>{3, 7, 11, 15, 19, 23},
            "NUMA placement must follow the affinity mask");
    }
#if defined(__linux__)
    {
        // Narrow this process to the upper half of its CPUs, as taskset would, and check
        // that pinned executor workers land on those CPUs in order.
        cpu_set_t original;
        CPU_ZERO(&original);
        expect(sched_getaffinity(0, sizeof(original), &original) == 0, "sched_getaffinity failed");
        std::vector<int> original_cpus;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (CPU_ISSET(cpu, &original)) {
                original_cpus.push_back(cpu);
            }
        }
        if (original_cpus.size() >= 4) {
            cpu_set_t narrowed;
            CPU_ZERO(&narrowed);
            std::vector<std::size_t> narrowed_cpus;
            for (std::size_t index = original_cpus.size() / 2; index < original_cpus.size(); ++index) {
                CPU_SET(original_cpus[index], &narrowed);
                narrowed_cpus.push_back(static_cast<std::size_t>(original_cpus[index]));
            }
            expect(sched_setaffinity(0, sizeof(narrowed), &narrowed) == 0, "sched_setaffinity failed");
            hpcmd::core::RuntimeConfig pinned_runtime = run_config.runtime;
            pinned_runtime.pin_threads = true;
            pinned_runtime.thread_placement = hpcmd::core::ThreadPlacementPolicy::kCompact;
            std::vector<std::size_t> worker_cpus(narrowed_cpus.size(), std::numeric_limits<std::size_t>::max());
            {
                hpcmd::exec::JThreadExecutor pinned_executor(narrowed_cpus.size(), pinned_runtime);
                pinned_executor.parallel_for(0, narrowed_cpus.size(), [&](hpcmd::exec::IndexRange range) {
                    cpu_set_t mine;
                    CPU_ZERO(&mine);
                    if (pthread_getaffinity_np(pthread_self(), sizeof(mine), &mine) != 0 || CPU_COUNT(&mine) != 1) {
                        return;
                    }
                    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
                        if (CPU_ISSET(cpu, &mine)) {
                            worker_cpus[range.begin] = static_cast<std::size_t>(cpu);
                        }
                    }
                });
            }
            expect(sched_setaffinity(0, sizeof(original), &original) == 0, "Restoring the affinity mask failed");
            expect(worker_cpus == narrowed_cpus, "Pinned workers must take the CPUs of the inherited affinity mask");
        }
    }
#endif

    const auto resource_log_path = smoke_output_path("out_resource_smoke") / "resource_log.csv";
    std::filesystem::remove(resource_log_path);
    hpcmd::app::ResourceReportContext resource_context;
    resource_context.command = "smoke";
    resource_context.model_source = "out_init_smoke/system.pmodel";
    resource_context.output_directory = "out_resource_smoke";
    resource_context.worker_threads = run_config.runtime.worker_threads;
    resource_context.threads_per_replica = run_config.runtime.threads_per_replica;
    resource_context.team_threads = large_machine_plan.team_threads;
    resource_context.active_replicas = large_machine_plan.active_replicas;
    resource_context.waves = large_machine_plan.waves;
    resource_context.logical_cores = placement_summary.logical_cores;
    resource_context.numa_domains = placement_summary.numa_domains;
    resource_context.numa_supported = placement_summary.numa_supported;
    resource_context.affinity_supported = placement_summary.affinity_supported;
    resource_context.replicas = run_config.remd.replicas;
    resource_context.iterations = run_config.remd.iterations;
    resource_context.warmup_steps = run_config.md.warmup_steps;
    resource_context.minimize_steps = run_config.md.minimize_steps;
    hpcmd::app::ResourceTracker resource_tracker(resource_log_path, resource_context);
    resource_tracker.set_model_stats(init_model);
    const auto resource_report = resource_tracker.finish_success();
    expect(std::filesystem::exists(resource_log_path), "Resource log file was not created");
    expect(resource_report.wall_seconds >= 0.0, "Resource report wall time should be non-negative");
    std::ifstream resource_file(resource_log_path);
    const std::string resource_text{
        std::istreambuf_iterator<char>(resource_file),
        std::istreambuf_iterator<char>()};
    expect(resource_text.find("status") != std::string::npos, "Resource log header missing");
    expect(resource_text.find("success") != std::string::npos, "Resource log success row missing");
    expect(resource_text.find("ns_per_day") != std::string::npos, "Resource log performance header missing");

    auto bond_model = build_two_particle_bond_model();
    const auto bond_summary = hpcmd::md::compute_bond_forces_avx2(
        bond_model,
        bond_model.initial_state);
    expect(
        std::abs(bond_summary.potential_energy_kjmol - 0.5) < 1.0e-9,
        "Bond potential energy mismatch");
    expect(
        std::abs(bond_model.initial_state.fx[0] - 10.0) < 1.0e-9,
        "Bond force on particle 0 mismatch");
    expect(
        std::abs(bond_model.initial_state.fx[1] + 10.0) < 1.0e-9,
        "Bond force on particle 1 mismatch");
    expect(
        std::abs(hpcmd::md::compute_max_force_norm(bond_model, bond_model.initial_state) - 10.0) < 1.0e-9,
        "Bond max force norm mismatch");
    auto periodic_bond_model = build_two_particle_bond_model();
    periodic_bond_model.initial_state.x[0] = 4.9;
    periodic_bond_model.initial_state.x[1] = 1.0;
    const auto periodic_bond_summary = hpcmd::md::compute_bond_forces_avx2(
        periodic_bond_model,
        periodic_bond_model.initial_state);
    expect(
        std::abs(periodic_bond_summary.potential_energy_kjmol - 0.5) < 1.0e-9 &&
            std::abs(periodic_bond_model.initial_state.fx[0] - 10.0) < 1.0e-9 &&
            std::abs(periodic_bond_model.initial_state.fx[1] + 10.0) < 1.0e-9,
        "Periodic bond minimum-image force mismatch");
    const auto periodic_bond_energy = hpcmd::md::compute_bond_energy_only(
        periodic_bond_model,
        periodic_bond_model.initial_state);
    expect(
        std::abs(periodic_bond_energy.potential_energy_kjmol - 0.5) < 1.0e-9,
        "Periodic bond minimum-image energy-only mismatch");

    check_hps_kr_matches_ashbaugh_hatch(features);
    check_debye_force_matches_energy_gradient(features);

    auto hps_model = build_four_particle_hps_model();
    hpcmd::md::PairTileEnumerator hps_pairs(hpcmd::md::force_plan_pair_cutoff_nm(hps_model));
    const auto& hps_tiles = hps_pairs.tile_pairs(hps_model, hps_model.initial_state);
    hps_model.initial_state.zero_forces();
    const auto hps_summary = hpcmd::md::compute_cg_nonbonded_forces(
        hps_model,
        hps_model.initial_state,
        hps_tiles,
        hpcmd::md::kPairTileWidth);
    constexpr double kEpsBase = 0.2 * 4.184;
    constexpr double kDistance = 1.5;
    const auto expected_hps = ashbaugh_hatch_reference(0.6, 0.5, kEpsBase, kDistance, hpcmd::md::kHpsCutoffNm);
    const double expected_hps_energy = expected_hps.energy;
    const double expected_force_x = expected_hps.force_over_r * kDistance;
    expect(hps_summary.hps_pairs == 1, "HPS exclusion policy mismatch");
    expect(
        std::abs(hps_summary.potential_energy_kjmol - expected_hps_energy) < 1.0e-9,
        "HPS potential mismatch");
    expect(
        std::abs(hps_model.initial_state.fx[0] - expected_force_x) < 1.0e-9,
        "HPS force on particle 0 mismatch");
    expect(
        std::abs(hps_model.initial_state.fx[3] + expected_force_x) < 1.0e-9,
        "HPS force on particle 3 mismatch");
    expect(std::abs(hps_model.initial_state.fx[1]) < 1.0e-12, "Excluded 1-2 HPS pair should not contribute");
    expect(std::abs(hps_model.initial_state.fx[2]) < 1.0e-12, "Excluded 1-3 HPS pair should not contribute");

    auto debye_model = build_four_particle_debye_model();
    debye_model.initial_state.zero_forces();
    const auto debye_summary = hpcmd::md::compute_debye_forces_avx2(
        debye_model,
        debye_model.initial_state);
    constexpr double kDebyeCoeff = 1.7367;
    constexpr double kDebyeDistance = 1.5;
    const double exp_term = std::exp(-kDebyeDistance);
    const double expected_debye_energy = -kDebyeCoeff * exp_term / kDebyeDistance;
    const double expected_debye_force_x =
        kDebyeCoeff * exp_term * ((1.0 / kDebyeDistance) + (1.0 / (kDebyeDistance * kDebyeDistance)));
    expect(debye_summary.evaluated_pairs == 1, "Debye exclusion policy mismatch");
    expect(
        std::abs(debye_summary.potential_energy_kjmol - expected_debye_energy) < 1.0e-9,
        "Debye potential mismatch");
    expect(
        std::abs(debye_model.initial_state.fx[0] - expected_debye_force_x) < 1.0e-9,
        "Debye force on particle 0 mismatch");
    expect(
        std::abs(debye_model.initial_state.fx[3] + expected_debye_force_x) < 1.0e-9,
        "Debye force on particle 3 mismatch");
    expect(std::abs(debye_model.initial_state.fx[1]) < 1.0e-12, "Excluded 1-2 Debye pair should not contribute");
    expect(std::abs(debye_model.initial_state.fx[2]) < 1.0e-12, "Excluded 1-3 Debye pair should not contribute");

    auto tile_model = build_eight_particle_tile_model();
    hpcmd::md::PairTileEnumerator pair_enumerator(hpcmd::md::kDebyeCutoffNm, 0.3);
    const auto& initial_tile_pairs = pair_enumerator.tile_pairs(tile_model, tile_model.initial_state);
    expect(pair_enumerator.metrics().rebuilt, "Pair tile enumerator should rebuild on first use");
    expect(pair_enumerator.metrics().tile_pairs == 1, "Tile model should create exactly one tile pair");
    expect(pair_enumerator.metrics().particle_pairs == 1, "Tile model should create exactly one particle pair");
    expect(initial_tile_pairs.size() == 1, "Tile model tile pair count mismatch");
    expect(initial_tile_pairs.front().tile_i == 0, "Tile model first tile index mismatch");
    expect(initial_tile_pairs.front().tile_j == 1, "Tile model second tile index mismatch");
    expect(initial_tile_pairs.front().lane_mask == 8, "Tile model lane mask mismatch");
    expect(
        pair_enumerator.metrics().build_kind == hpcmd::md::PairlistBuildKind::kOptimized,
        "Default pairlist path should use optimized builder");

    hpcmd::md::PairTileEnumerator legacy_pair_enumerator(
        hpcmd::md::kDebyeCutoffNm,
        0.3,
        hpcmd::md::kPairTileWidth,
        hpcmd::core::PairlistMode::kLegacy);
    const auto& legacy_tile_pairs =
        legacy_pair_enumerator.tile_pairs(tile_model, tile_model.initial_state);
    expect(
        legacy_pair_enumerator.metrics().build_kind == hpcmd::md::PairlistBuildKind::kLegacy,
        "Legacy pairlist mode should use legacy builder");
    expect(legacy_tile_pairs.size() == initial_tile_pairs.size(), "Optimized/legacy tile count mismatch");
    for (std::size_t index = 0; index < initial_tile_pairs.size(); ++index) {
        expect(
            legacy_tile_pairs[index].tile_i == initial_tile_pairs[index].tile_i &&
            legacy_tile_pairs[index].tile_j == initial_tile_pairs[index].tile_j &&
            legacy_tile_pairs[index].lane_mask == initial_tile_pairs[index].lane_mask &&
            legacy_tile_pairs[index].hps_lane_mask == initial_tile_pairs[index].hps_lane_mask,
            "Optimized/legacy tile pair mismatch");
    }

    {
        auto sparse_model = build_eight_particle_tile_model();
        sparse_model.chain_count = sparse_model.particle_count();
        sparse_model.chain_offsets.clear();
        for (std::size_t particle = 0; particle <= sparse_model.particle_count(); ++particle) {
            sparse_model.chain_offsets.push_back(particle);
        }
        for (std::size_t particle = 0; particle < sparse_model.particle_count(); ++particle) {
            sparse_model.initial_state.x[particle] = 10.0 * static_cast<double>(particle);
            sparse_model.particles.charge[particle] = 0.0;
        }
        sparse_model.initial_state.x[0] = 0.0;
        sparse_model.initial_state.x[1] = 2.4;
        sparse_model.initial_state.x[2] = 20.0;
        sparse_model.initial_state.x[3] = 22.4;
        sparse_model.particles.charge[0] = 1.0;
        sparse_model.particles.charge[1] = -1.0;

        hpcmd::md::PairTileEnumerator sparse_pairs(
            hpcmd::md::kDebyeCutoffNm,
            0.3,
            hpcmd::md::kPairTileWidth,
            hpcmd::core::PairlistMode::kAuto,
            true);
        const auto& sparse_tiles =
            sparse_pairs.tile_pairs(sparse_model, sparse_model.initial_state);
        expect(sparse_pairs.metrics().multi_cutoff, "Sparse-charge HPS-Debye pairlist should use multi-cutoff mode");
        expect(sparse_pairs.metrics().particle_pairs == 1U, "Sparse pairlist should omit neutral Debye-only candidates");
        expect(sparse_pairs.metrics().hps_particle_pairs == 0U, "Sparse pairlist HPS candidate count mismatch");
        expect(sparse_pairs.metrics().debye_particle_pairs == 1U, "Sparse pairlist Debye candidate count mismatch");
        expect(sparse_tiles.size() == 1U, "Sparse pairlist tile count mismatch");
        expect(sparse_tiles.front().lane_mask == 2U, "Sparse pairlist union mask mismatch");
        expect(sparse_tiles.front().hps_lane_mask == 0U, "Sparse pairlist HPS mask should exclude the long charged pair");

        hpcmd::md::PairTileEnumerator maximum_pairs(
            hpcmd::md::kDebyeCutoffNm,
            0.3,
            hpcmd::md::kPairTileWidth,
            hpcmd::core::PairlistMode::kAuto,
            false);
        auto sparse_state = hpcmd::md::clone_soa_state(sparse_model.initial_state);
        auto maximum_state = hpcmd::md::clone_soa_state(sparse_model.initial_state);
        const auto& maximum_tiles =
            maximum_pairs.tile_pairs(sparse_model, maximum_state);
        sparse_state.zero_forces();
        maximum_state.zero_forces();
        const auto sparse_summary = hpcmd::md::compute_hps_debye_fused_forces_avx2_range(
            sparse_model,
            sparse_state,
            hpcmd::md::ForceBufferView{
                sparse_state.fx.data(),
                sparse_state.fy.data(),
                sparse_state.fz.data()},
            sparse_tiles,
            0,
            sparse_tiles.size());
        const auto maximum_summary = hpcmd::md::compute_hps_debye_fused_forces_avx2_range(
            sparse_model,
            maximum_state,
            hpcmd::md::ForceBufferView{
                maximum_state.fx.data(),
                maximum_state.fy.data(),
                maximum_state.fz.data()},
            maximum_tiles,
            0,
            maximum_tiles.size());
        expect(
            std::abs(sparse_summary.potential_energy_kjmol -
                     maximum_summary.potential_energy_kjmol) < 1.0e-12,
            "Sparse multi-cutoff pairlist changed fused potential energy");
        for (std::size_t particle = 0; particle < sparse_model.particle_count(); ++particle) {
            expect(
                std::abs(sparse_state.fx[particle] - maximum_state.fx[particle]) < 1.0e-12 &&
                    std::abs(sparse_state.fy[particle] - maximum_state.fy[particle]) < 1.0e-12 &&
                    std::abs(sparse_state.fz[particle] - maximum_state.fz[particle]) < 1.0e-12,
                "Sparse multi-cutoff pairlist changed fused forces");
        }
    }

    {
        // Charge-rich periodic system with more charged pairs than the brute-force scan allows:
        // the long Debye shell comes from the charged cell list and must match the full list.
        // y spans fewer cells than the 5-cell stencil, x and z wrap through it.
        constexpr std::size_t kParticles = 480;
        auto charged_model = build_charge_rich_periodic_model();
        const std::array<double, 3> box_lengths{
            charged_model.box.a.x, charged_model.box.b.y, charged_model.box.c.z};
        std::size_t charged_count = 0;
        for (std::size_t particle = 0; particle < kParticles; ++particle) {
            charged_count += charged_model.particles.charge[particle] != 0.0 ? 1U : 0U;
        }
        expect(charged_count * (charged_count - 1U) / 2U > std::max<std::size_t>(4096U, 16U * kParticles),
               "Charged cell-list fixture must exceed the brute-force charged-pair cap");

        const double search_cutoff = hpcmd::md::force_plan_pair_cutoff_nm(charged_model);
        const double skin = 0.3;
        hpcmd::md::PairTileEnumerator multi_pairs(
            search_cutoff, skin, hpcmd::md::kPairTileWidth, hpcmd::core::PairlistMode::kAuto, true);
        hpcmd::md::PairTileEnumerator full_pairs(
            search_cutoff, skin, hpcmd::md::kPairTileWidth, hpcmd::core::PairlistMode::kAuto, false);
        auto multi_state = hpcmd::md::clone_soa_state(charged_model.initial_state);
        auto full_state = hpcmd::md::clone_soa_state(charged_model.initial_state);
        const auto& multi_tiles = multi_pairs.tile_pairs(charged_model, multi_state);
        const auto& full_tiles = full_pairs.tile_pairs(charged_model, full_state);
        expect(multi_pairs.metrics().multi_cutoff,
               "Charge-rich periodic system should use the multi-cutoff pairlist");
        expect(!full_pairs.metrics().multi_cutoff, "Full pairlist should not use multi-cutoff mode");

        const auto collect_pairs = [](const hpcmd::md::TilePairList& tiles, bool hps_only) {
            std::vector<std::pair<std::size_t, std::size_t>> pairs;
            for (const auto& tile : tiles) {
                std::uint64_t mask = hps_only ? tile.hps_lane_mask : tile.lane_mask;
                while (mask != 0U) {
                    const auto bit = static_cast<std::size_t>(std::countr_zero(mask));
                    pairs.emplace_back(
                        tile.tile_i * hpcmd::md::kPairTileWidth + bit / hpcmd::md::kPairTileWidth,
                        tile.tile_j * hpcmd::md::kPairTileWidth + bit % hpcmd::md::kPairTileWidth);
                    mask &= mask - 1U;
                }
            }
            std::sort(pairs.begin(), pairs.end());
            return pairs;
        };
        const auto multi_list = collect_pairs(multi_tiles, false);
        const auto multi_hps_list = collect_pairs(multi_tiles, true);
        const auto full_list = collect_pairs(full_tiles, false);
        const double primary_radius_sq = (hpcmd::md::kHpsCutoffNm + skin) * (hpcmd::md::kHpsCutoffNm + skin);
        std::vector<std::pair<std::size_t, std::size_t>> expected_list;
        std::vector<std::pair<std::size_t, std::size_t>> expected_hps_list;
        for (const auto& [particle_i, particle_j] : full_list) {
            double dx = charged_model.initial_state.x[particle_j] - charged_model.initial_state.x[particle_i];
            double dy = charged_model.initial_state.y[particle_j] - charged_model.initial_state.y[particle_i];
            double dz = charged_model.initial_state.z[particle_j] - charged_model.initial_state.z[particle_i];
            dx -= box_lengths[0] * std::nearbyint(dx / box_lengths[0]);
            dy -= box_lengths[1] * std::nearbyint(dy / box_lengths[1]);
            dz -= box_lengths[2] * std::nearbyint(dz / box_lengths[2]);
            const bool primary = dx * dx + dy * dy + dz * dz <= primary_radius_sq;
            const bool both_charged =
                charged_model.particles.charge[particle_i] != 0.0 &&
                charged_model.particles.charge[particle_j] != 0.0;
            if (primary || both_charged) {
                expected_list.emplace_back(particle_i, particle_j);
            }
            if (primary) {
                expected_hps_list.emplace_back(particle_i, particle_j);
            }
        }
        expect(multi_list == expected_list,
               "Charged cell list must keep every short pair and every charged pair of the full list");
        expect(multi_hps_list == expected_hps_list, "Charged cell list HPS mask mismatch");
        expect(multi_list.size() < full_list.size(),
               "Multi-cutoff pairlist should drop long neutral pairs");
        expect(multi_pairs.metrics().particle_pairs == multi_list.size(),
               "Multi-cutoff particle pair metric mismatch");

        const auto compare_forces = [&](const char* label) {
            for (std::size_t particle = 0; particle < kParticles; ++particle) {
                const double scale = 1.0 + std::abs(full_state.fx[particle]) +
                    std::abs(full_state.fy[particle]) + std::abs(full_state.fz[particle]);
                expect(std::abs(multi_state.fx[particle] - full_state.fx[particle]) <= 1.0e-10 * scale &&
                           std::abs(multi_state.fy[particle] - full_state.fy[particle]) <= 1.0e-10 * scale &&
                           std::abs(multi_state.fz[particle] - full_state.fz[particle]) <= 1.0e-10 * scale,
                       label);
            }
        };
        multi_state.zero_forces();
        full_state.zero_forces();
        const auto multi_generic = hpcmd::md::compute_cg_nonbonded_forces(
            charged_model, multi_state, multi_tiles, hpcmd::md::kPairTileWidth);
        const auto full_generic = hpcmd::md::compute_cg_nonbonded_forces(
            charged_model, full_state, full_tiles, hpcmd::md::kPairTileWidth);
        expect(full_generic.debye_potential_kjmol != 0.0 && full_generic.hps_potential_kjmol != 0.0,
               "Charged cell-list fixture should have HPS and Debye energy");
        expect(std::abs(multi_generic.potential_energy_kjmol - full_generic.potential_energy_kjmol) <=
                   1.0e-10 * (1.0 + std::abs(full_generic.potential_energy_kjmol)),
               "Multi-cutoff pairlist changed generic potential energy");
        compare_forces("Multi-cutoff pairlist changed generic forces");

        multi_state.zero_forces();
        full_state.zero_forces();
        const auto multi_fused = hpcmd::md::compute_hps_debye_fused_forces_avx2_range(
            charged_model,
            multi_state,
            hpcmd::md::ForceBufferView{multi_state.fx.data(), multi_state.fy.data(), multi_state.fz.data()},
            multi_tiles,
            0,
            multi_tiles.size());
        const auto full_fused = hpcmd::md::compute_hps_debye_fused_forces_avx2_range(
            charged_model,
            full_state,
            hpcmd::md::ForceBufferView{full_state.fx.data(), full_state.fy.data(), full_state.fz.data()},
            full_tiles,
            0,
            full_tiles.size());
        expect(std::abs(multi_fused.potential_energy_kjmol - full_fused.potential_energy_kjmol) <=
                   1.0e-10 * (1.0 + std::abs(full_fused.potential_energy_kjmol)),
               "Multi-cutoff pairlist changed fused potential energy");
        compare_forces("Multi-cutoff pairlist changed fused forces");
    }

    {
        // Team-parallel rebuild: every team size must reproduce the serial list in the serial
        // order with the serial metrics, for dense (weight-balanced order) and dilute (tile
        // order) boxes, multi-cutoff and full lists, AVX2 and AVX-512 tile widths, and across a
        // build, a Verlet reuse and a rebuild.
        class ThreadBarrierSync final : public hpcmd::md::PairlistTeamSync {
        public:
            explicit ThreadBarrierSync(std::ptrdiff_t parties) : barrier_(parties) {}
            void wait() noexcept override { barrier_.arrive_and_wait(); }

        private:
            std::barrier<> barrier_;
        };
        const auto same_lists = [](const hpcmd::md::TilePairList& lhs, const hpcmd::md::TilePairList& rhs) {
            if (lhs.size() != rhs.size()) {
                return false;
            }
            for (std::size_t index = 0; index < lhs.size(); ++index) {
                if (lhs[index].tile_i != rhs[index].tile_i || lhs[index].tile_j != rhs[index].tile_j ||
                    lhs[index].lane_mask != rhs[index].lane_mask ||
                    lhs[index].hps_lane_mask != rhs[index].hps_lane_mask) {
                    return false;
                }
            }
            return true;
        };
        const auto same_metrics = [](const hpcmd::md::PairListMetrics& lhs, const hpcmd::md::PairListMetrics& rhs) {
            return lhs.rebuilt == rhs.rebuilt && lhs.tile_count == rhs.tile_count &&
                lhs.tile_pairs == rhs.tile_pairs && lhs.particle_pairs == rhs.particle_pairs &&
                lhs.hps_particle_pairs == rhs.hps_particle_pairs &&
                lhs.debye_particle_pairs == rhs.debye_particle_pairs &&
                lhs.dense_tile_pairs == rhs.dense_tile_pairs &&
                lhs.max_tile_particle_pairs == rhs.max_tile_particle_pairs &&
                lhs.weight_balanced_order == rhs.weight_balanced_order &&
                lhs.multi_cutoff == rhs.multi_cutoff && lhs.build_kind == rhs.build_kind &&
                lhs.total_rebuilds == rhs.total_rebuilds;
        };
        const auto dilute = [](hpcmd::core::Model& pair_model, double scale) {
            pair_model.box.a.x *= scale;
            pair_model.box.b.y *= scale;
            pair_model.box.c.z *= scale;
            for (std::size_t particle = 0; particle < pair_model.particle_count(); ++particle) {
                pair_model.initial_state.x[particle] *= scale;
                pair_model.initial_state.y[particle] *= scale;
                pair_model.initial_state.z[particle] *= scale;
            }
        };
        const auto run_team = [](hpcmd::md::PairTileEnumerator& enumerator,
                                 const hpcmd::core::Model& pair_model,
                                 const hpcmd::core::SoAState& pair_state,
                                 std::size_t workers) {
            ThreadBarrierSync sync(static_cast<std::ptrdiff_t>(workers));
            std::vector<std::thread> threads;
            threads.reserve(workers - 1U);
            for (std::size_t worker = 1; worker < workers; ++worker) {
                threads.emplace_back([&, worker]() {
                    (void)enumerator.tile_pairs_team(pair_model, pair_state, worker, workers, sync);
                });
            }
            const hpcmd::md::TilePairList& tiles = enumerator.tile_pairs_team(pair_model, pair_state, 0, workers, sync);
            for (auto& thread : threads) {
                thread.join();
            }
            return &tiles;
        };

        // Index-ordered lattice at about 2.4 beads/nm^3: neighbouring indices are neighbours in
        // space, as along a chain, so tiles are dense and the weight-balanced order is used.
        const auto make_lattice = [](hpcmd::core::Model& target) {
            constexpr double kSpacing = 0.75;
            constexpr std::size_t kSide = 8;
            const double box_length = kSpacing * static_cast<double>(kSide);
            target.box.a.x = box_length;
            target.box.b.y = box_length;
            target.box.c.z = box_length;
            for (std::size_t particle = 0; particle < target.particle_count(); ++particle) {
                target.initial_state.x[particle] = kSpacing * static_cast<double>(particle % kSide);
                target.initial_state.y[particle] = kSpacing * static_cast<double>((particle / kSide) % kSide);
                target.initial_state.z[particle] = kSpacing * static_cast<double>(particle / (kSide * kSide));
            }
        };
        bool saw_weight_balanced = false;
        bool saw_tile_order = false;
        for (const bool lattice : {true, false}) {
            const double scale = lattice ? 1.0 : 2.5;
            auto pair_model = build_charge_rich_periodic_model();
            if (lattice) {
                make_lattice(pair_model);
            } else {
                dilute(pair_model, scale);
            }
            const double search_cutoff = hpcmd::md::force_plan_pair_cutoff_nm(pair_model);
            for (const bool sparse : {true, false}) {
                for (const std::size_t width : {hpcmd::core::kAvx2DoubleLaneCount, hpcmd::core::kAvx512DoubleLaneCount}) {
                    for (const std::size_t workers : {std::size_t{2}, std::size_t{3}, std::size_t{8}}) {
                        std::ostringstream label;
                        label << "Team pairlist lattice=" << lattice << " scale=" << scale << " sparse=" << sparse
                              << " width=" << width << " workers=" << workers;
                        hpcmd::md::PairTileEnumerator serial(
                            search_cutoff, 0.3, width, hpcmd::core::PairlistMode::kAuto, sparse);
                        hpcmd::md::PairTileEnumerator team(
                            search_cutoff, 0.3, width, hpcmd::core::PairlistMode::kAuto, sparse);
                        auto pair_state = hpcmd::md::clone_soa_state(pair_model.initial_state);
                        for (int call = 0; call < 3; ++call) {
                            if (call == 1) {
                                // Below skin/2: the cached list is reused.
                                for (std::size_t particle = 0; particle < pair_model.particle_count(); ++particle) {
                                    pair_state.x[particle] += 0.02 * (static_cast<double>(particle % 3U) - 1.0);
                                }
                            } else if (call == 2) {
                                for (std::size_t particle = 0; particle < pair_model.particle_count(); ++particle) {
                                    pair_state.z[particle] += particle % 4U == 0U ? 0.35 : -0.05;
                                }
                            }
                            const hpcmd::md::TilePairList& serial_tiles = serial.tile_pairs(pair_model, pair_state);
                            const hpcmd::md::TilePairList* team_tiles = run_team(team, pair_model, pair_state, workers);
                            const std::string call_label = label.str() + " call=" + std::to_string(call);
                            expect(serial.metrics().rebuilt == (call != 1), call_label + ": unexpected rebuild pair_state");
                            expect(same_lists(*team_tiles, serial_tiles), call_label + ": tile list mismatch");
                            expect(same_metrics(team.metrics(), serial.metrics()), call_label + ": metrics mismatch");
                            expect(sparse == serial.metrics().multi_cutoff, call_label + ": multi-cutoff mode mismatch");
                            saw_weight_balanced = saw_weight_balanced || serial.metrics().weight_balanced_order;
                            saw_tile_order = saw_tile_order || !serial.metrics().weight_balanced_order;
                        }
                    }
                }
            }
        }
        expect(saw_weight_balanced && saw_tile_order, "Team pairlist test must cover both tile orders");

        // LangevinTeam with 8 workers builds its list through the team path; forces and energies
        // must match the single-worker team to rounding.
        auto force_model = build_charge_rich_periodic_model();
        force_model.forcefield.debye_screening_length_nm = 1.0;
        force_model.forcefield.debye_electrostatic_coeff = 1.7367;
        force_model.forcefield.hps_epsilon_kjmol = 0.8368;
        force_model.forcefield.nonbonded_terms = {
            hpcmd::core::ForcefieldTermDescriptor{
                "ah", "hps_kr", "lorentz_berthelot", 2.0, 0.0, 1.0, true, false},
            hpcmd::core::ForcefieldTermDescriptor{
                "dh", "debye_huckel", "pair_table", 3.5, 0.0, 1.0, true, false}};
        expect(hpcmd::md::can_use_fused_hps_debye(force_model), "Team force fixture should be fused-eligible");
        const auto dispatch = hpcmd::md::resolve_kernel_dispatch(hpcmd::core::ResolvedSimdBackend::kAvx2);
        auto one_state = hpcmd::md::clone_soa_state(force_model.initial_state);
        auto eight_state = hpcmd::md::clone_soa_state(force_model.initial_state);
        hpcmd::md::PairTileEnumerator one_pairs(
            hpcmd::md::force_plan_pair_cutoff_nm(force_model), 0.5, hpcmd::core::kAvx2DoubleLaneCount,
            hpcmd::core::PairlistMode::kAuto, true);
        hpcmd::md::PairTileEnumerator eight_pairs(
            hpcmd::md::force_plan_pair_cutoff_nm(force_model), 0.5, hpcmd::core::kAvx2DoubleLaneCount,
            hpcmd::core::PairlistMode::kAuto, true);
        hpcmd::md::LangevinTeam one_team(1, dispatch);
        hpcmd::md::LangevinTeam eight_team(8, dispatch);
        hpcmd::md::ScaffoldForceSummary one_summary;
        hpcmd::md::ScaffoldForceSummary eight_summary;
        one_team.compute_forces(force_model, one_state, one_pairs, one_summary);
        eight_team.compute_forces(force_model, eight_state, eight_pairs, eight_summary);
        expect(eight_pairs.metrics().multi_cutoff && same_lists(eight_pairs.cached_tile_pairs(), one_pairs.cached_tile_pairs()),
               "LangevinTeam team-built pairlist should equal the single-worker list");
        expect(std::abs(eight_summary.potential_energy_kjmol - one_summary.potential_energy_kjmol) <=
                   1.0e-10 * (1.0 + std::abs(one_summary.potential_energy_kjmol)) &&
                   one_summary.debye_potential_kjmol != 0.0,
               "LangevinTeam 8-worker potential energy should match 1 worker");
        for (std::size_t particle = 0; particle < force_model.particle_count(); ++particle) {
            const double scale = 1.0 + std::abs(one_state.fx[particle]) + std::abs(one_state.fy[particle]) +
                std::abs(one_state.fz[particle]);
            expect(std::abs(eight_state.fx[particle] - one_state.fx[particle]) <= 1.0e-10 * scale &&
                       std::abs(eight_state.fy[particle] - one_state.fy[particle]) <= 1.0e-10 * scale &&
                       std::abs(eight_state.fz[particle] - one_state.fz[particle]) <= 1.0e-10 * scale,
                   "LangevinTeam 8-worker forces should match 1 worker");
        }

        // The REMD energy refresh sums the nonbonded energy on the replica's team.
        const hpcmd::md::TilePairList& cached_tiles = eight_pairs.cached_tile_pairs();
        const auto serial_energy = hpcmd::md::compute_cg_nonbonded_energy_only(
            force_model, eight_state, cached_tiles, hpcmd::core::kAvx2DoubleLaneCount);
        const auto team_energy = eight_team.compute_nonbonded_energy_only(
            force_model, eight_state, cached_tiles, hpcmd::core::kAvx2DoubleLaneCount);
        const auto close = [](double lhs, double rhs) {
            return std::abs(lhs - rhs) <= 1.0e-12 * (1.0 + std::abs(rhs));
        };
        expect(close(team_energy.hps_potential_kjmol, serial_energy.hps_potential_kjmol) &&
                   close(team_energy.debye_potential_kjmol, serial_energy.debye_potential_kjmol) &&
                   close(team_energy.potential_energy_kjmol, serial_energy.potential_energy_kjmol) &&
                   team_energy.hps_pairs == serial_energy.hps_pairs &&
                   team_energy.debye_pairs == serial_energy.debye_pairs &&
                   serial_energy.debye_potential_kjmol != 0.0,
               "Team energy-only sum should match the serial sum");
        const auto serial_scaffold = hpcmd::md::compute_scaffold_energy_only(force_model, eight_state, eight_pairs);
        const auto team_scaffold = hpcmd::md::compute_scaffold_energy_only_with_nonbonded(
            force_model, eight_state, eight_pairs, team_energy);
        expect(close(team_scaffold.potential_energy_kjmol, serial_scaffold.potential_energy_kjmol) &&
                   team_scaffold.bond_potential_kjmol == serial_scaffold.bond_potential_kjmol &&
                   team_scaffold.neighbor_tile_pairs == serial_scaffold.neighbor_tile_pairs &&
                   team_scaffold.neighbor_particle_pairs == serial_scaffold.neighbor_particle_pairs &&
                   team_scaffold.hps_pairs == serial_scaffold.hps_pairs,
               "Scaffold energy with a team nonbonded sum should match compute_scaffold_energy_only");
    }

    tile_model.initial_state.x[7] += 0.05;
    (void)pair_enumerator.tile_pairs(tile_model, tile_model.initial_state);
    expect(!pair_enumerator.metrics().rebuilt, "Small motion should reuse Verlet tile list");

    tile_model.initial_state.x[7] += 0.25;
    (void)pair_enumerator.tile_pairs(tile_model, tile_model.initial_state);
    expect(pair_enumerator.metrics().rebuilt, "Large motion should rebuild Verlet tile list");

    const auto dcd_path = smoke_output_path("out_dcd_smoke") / "traj.dcd";
    std::filesystem::remove(dcd_path);
    {
        hpcmd::io::DcdWriter dcd_writer(dcd_path, 2, 1.0, 8, 0, "smoke_dcd");
        dcd_writer.write_frame(build_two_particle_bond_model().initial_state);
        dcd_writer.close();
        expect(dcd_writer.frame_count() == 1, "DCD writer should report one frame");
    }
    expect(std::filesystem::exists(dcd_path), "DCD file was not created");
    std::ifstream dcd_file(dcd_path, std::ios::binary);
    std::array<char, 12> dcd_header{};
    dcd_file.read(dcd_header.data(), static_cast<std::streamsize>(dcd_header.size()));
    expect(static_cast<unsigned char>(dcd_header[0]) == 84, "DCD record marker mismatch");
    expect(
        std::string_view(dcd_header.data() + 4, 4) == std::string_view("CORD"),
        "DCD magic mismatch");
    expect(static_cast<unsigned char>(dcd_header[8]) == 1, "DCD frame count patch mismatch");

    {
        const auto ptraj_root = unique_smoke_path("out_ptraj_smoke");
        std::filesystem::create_directories(ptraj_root);
        const auto ptraj_path = ptraj_root / "traj.ptraj";
        const auto ptraj_model = build_two_particle_bond_model();
        auto state0 = hpcmd::md::clone_soa_state(ptraj_model.initial_state);
        auto state1 = hpcmd::md::clone_soa_state(ptraj_model.initial_state);
        state1.x[1] += 0.125;
        state1.vx[0] = 1.25;

        const auto header = hpcmd::io::make_ptraj_header(
            ptraj_model,
            hpcmd::io::PtrajRole::kSingle,
            std::nullopt,
            1.0,
            4,
            std::string(hpcmd::core::kProjectBuildNumber));
        expect((8ULL + header.header_region_bytes) % 4096ULL == 0ULL, "PTRAJ header region should align to 4096B");
        expect(header.plane_stride_bytes % 64U == 0U, "PTRAJ plane stride should align to 64B");

        hpcmd::io::PtrajWriter writer(ptraj_path, header);
        writer.write_frame(
            state0,
            hpcmd::io::PtrajFrameMetadata{0, "warmup", 0, 0, 0.0, 0, 0, 0, 300.0});
        writer.write_commit(
            hpcmd::io::PtrajCommitMetadata{0, 0, 0, 0, 0, 0.0, 0, 0, 0, 300.0, 0, hpcmd::io::PtrajCommitKind::kPeriodic},
            true);
        writer.write_frame(
            state1,
            hpcmd::io::PtrajFrameMetadata{0, "production", 1, 4, 0.004, 0, 0, 0, 300.0});
        writer.write_commit(
            hpcmd::io::PtrajCommitMetadata{0, 0, 0, 4, 1, 0.004, 0, 0, 0, 300.0, 0, hpcmd::io::PtrajCommitKind::kFinalClose},
            true);
        writer.close();

        const auto clean_inspection = hpcmd::io::inspect_ptraj(ptraj_path);
        expect(clean_inspection.exists, "PTRAJ inspect should see the file");
        expect(clean_inspection.clean_close, "PTRAJ clean file should report clean close");
        expect(clean_inspection.last_commit.has_value(), "PTRAJ should have a last commit");
        expect(clean_inspection.last_commit->committed_frame_count == 2, "PTRAJ committed frame count mismatch");

        std::size_t ptraj_frames = 0;
        hpcmd::io::read_ptraj_frames(
            ptraj_path,
            [&](const hpcmd::io::PtrajFrameMetadata& metadata,
                const std::vector<float>& x,
                const std::vector<float>&,
                const std::vector<float>&,
                const std::vector<float>& vx,
                const std::vector<float>&,
                const std::vector<float>&) {
                ++ptraj_frames;
                if (metadata.frame_index == 1) {
                    expect(std::abs(x[1] - static_cast<float>(state1.x[1])) < 1.0e-6F, "PTRAJ frame x mismatch");
                    expect(std::abs(vx[0] - static_cast<float>(state1.vx[0])) < 1.0e-6F, "PTRAJ frame vx mismatch");
                }
            });
        expect(ptraj_frames == 2, "PTRAJ reader frame count mismatch");

        {
            std::ofstream tail(ptraj_path, std::ios::out | std::ios::app | std::ios::binary);
            const std::array<char, 7> garbage{{'g', 'a', 'r', 'b', 'a', 'g', 'e'}};
            tail.write(garbage.data(), static_cast<std::streamsize>(garbage.size()));
        }
        const auto dirty_inspection = hpcmd::io::inspect_ptraj(ptraj_path);
        expect(dirty_inspection.recoverable, "PTRAJ dirty tail should still be recoverable");
        expect(dirty_inspection.dirty_tail_bytes == 7U, "PTRAJ dirty tail byte count mismatch");
        expect(!dirty_inspection.clean_close, "PTRAJ dirty tail should clear clean-close flag");

        const auto recovery = hpcmd::io::prepare_ptraj_for_resume(
            ptraj_path,
            hpcmd::io::PtrajResumeExpectation{0, 4, 1, 0.004, 0, 0, 0, 300.0});
        expect(recovery.truncated, "PTRAJ recovery should truncate dirty tail");
        expect(recovery.next_frame_index == 2, "PTRAJ recovery next frame index mismatch");
        expect(
            std::filesystem::file_size(ptraj_path) == recovery.truncate_to_offset,
            "PTRAJ recovery should truncate file to matched commit");
        expect(hpcmd::io::inspect_ptraj(ptraj_path).header.has_velocities &&
                   hpcmd::io::inspect_ptraj(ptraj_path).header.version == hpcmd::io::kPtrajVersion,
               "A PTRAJ written with velocities should stay version 1");
    }

    {
        // Positions-only frames (version 2): half the size, read back with empty velocity
        // vectors, and an uncommitted tail of several frames is found and cut on resume.
        const auto ptraj_root = unique_smoke_path("out_ptraj_positions_only_smoke");
        std::filesystem::create_directories(ptraj_root);
        const auto ptraj_path = ptraj_root / "traj.ptraj";
        const auto ptraj_model = build_two_particle_bond_model();
        auto frame_state = hpcmd::md::clone_soa_state(ptraj_model.initial_state);
        const auto header = hpcmd::io::make_ptraj_header(
            ptraj_model,
            hpcmd::io::PtrajRole::kSingle,
            std::nullopt,
            1.0,
            1,
            std::string(hpcmd::core::kProjectBuildNumber),
            false);
        const auto with_velocities = hpcmd::io::make_ptraj_header(
            ptraj_model,
            hpcmd::io::PtrajRole::kSingle,
            std::nullopt,
            1.0,
            1,
            std::string(hpcmd::core::kProjectBuildNumber),
            true);
        expect(!header.has_velocities && header.version == hpcmd::io::kPtrajVersionPositionsOnly,
               "Positions-only PTRAJ header should be version 2");
        expect(header.frame_payload_bytes - 128U == (with_velocities.frame_payload_bytes - 128U) / 2U,
               "Positions-only frames should hold half the planes");
        const auto frame_at = [&](std::size_t step) {
            frame_state.x[1] = 1.0 + 0.01 * static_cast<double>(step);
            return hpcmd::io::PtrajFrameMetadata{0, "production", step, step, static_cast<double>(step) * 1.0e-3,
                                                 0, 0, 0, 300.0};
        };
        {
            hpcmd::io::PtrajWriter writer(ptraj_path, header);
            for (std::size_t step = 1; step <= 2; ++step) {
                writer.write_frame(frame_state, frame_at(step));
            }
            writer.write_commit(
                hpcmd::io::PtrajCommitMetadata{0, 0, 0, 2, 2, 0.002, 0, 0, 0, 300.0, 0,
                                               hpcmd::io::PtrajCommitKind::kPeriodic},
                true);
            for (std::size_t step = 3; step <= 5; ++step) {
                writer.write_frame(frame_state, frame_at(step));
            }
        }
        const auto dirty = hpcmd::io::inspect_ptraj(ptraj_path);
        expect(dirty.last_commit.has_value() && dirty.last_commit->committed_frame_count == 2,
               "The newest COMMIT should be found behind uncommitted frames");
        expect(dirty.dirty_tail_bytes == 3U * header.frame_record_total_bytes,
               "The uncommitted tail should be exactly three frames");
        const auto recovery = hpcmd::io::prepare_ptraj_for_resume(
            ptraj_path,
            hpcmd::io::PtrajResumeExpectation{0, 2, 2, 0.002, 0, 0, 0, 300.0});
        expect(recovery.truncated && recovery.next_frame_index == 2 && recovery.last_frame_step == 2U,
               "Positions-only PTRAJ recovery mismatch");
        {
            hpcmd::io::PtrajWriter writer(
                ptraj_path,
                recovery.inspection.header,
                true,
                recovery.next_frame_index,
                recovery.next_commit_index,
                recovery.previous_commit_offset);
            writer.write_frame(frame_state, frame_at(3));
            writer.write_commit(
                hpcmd::io::PtrajCommitMetadata{0, 0, 0, 3, 3, 0.003, 0, 0, 0, 300.0, 0,
                                               hpcmd::io::PtrajCommitKind::kFinalClose},
                true);
        }
        std::vector<std::size_t> steps;
        hpcmd::io::read_ptraj_frames(
            ptraj_path,
            [&](const hpcmd::io::PtrajFrameMetadata& metadata,
                const std::vector<float>& x,
                const std::vector<float>&,
                const std::vector<float>&,
                const std::vector<float>& vx,
                const std::vector<float>& vy,
                const std::vector<float>& vz) {
                steps.push_back(metadata.step);
                expect(vx.empty() && vy.empty() && vz.empty(), "Positions-only frames should have no velocities");
                expect(std::abs(x[1] - static_cast<float>(1.0 + 0.01 * static_cast<double>(metadata.step))) < 1.0e-6F,
                       "Positions-only frame x mismatch");
            });
        expect(steps == std::vector<std::size_t>{1, 2, 3}, "Positions-only PTRAJ frame steps mismatch");
    }

    {
        // A run killed while writing a frame leaves a partial record whose prefix sits 64 bytes past the end of
        // the previous record. A prefix carries the same magic, type and size fields as a trailer, so the
        // backward scan must not take it for one: the newest COMMIT has to be found behind the uncommitted
        // frames and the partial one, whatever the cut.
        const auto ptraj_model = build_two_particle_bond_model();
        auto frame_state = hpcmd::md::clone_soa_state(ptraj_model.initial_state);
        const auto header = hpcmd::io::make_ptraj_header(
            ptraj_model,
            hpcmd::io::PtrajRole::kSingle,
            std::nullopt,
            1.0,
            1,
            std::string(hpcmd::core::kProjectBuildNumber),
            false);
        const std::uint64_t frame_bytes = header.frame_record_total_bytes;
        const auto frame_at = [&](std::size_t step) {
            frame_state.x[1] = 1.0 + 0.01 * static_cast<double>(step);
            return hpcmd::io::PtrajFrameMetadata{0, "production", step, step, static_cast<double>(step) * 1.0e-3,
                                                 0, 0, 0, 300.0};
        };
        for (const std::uint64_t cut : {std::uint64_t{64U}, std::uint64_t{192U}, frame_bytes / 2U,
                                        frame_bytes - 64U}) {
            const auto ptraj_root = unique_smoke_path("out_ptraj_partial_frame_smoke");
            std::filesystem::create_directories(ptraj_root);
            const auto ptraj_path = ptraj_root / "traj.ptraj";
            {
                hpcmd::io::PtrajWriter writer(ptraj_path, header);
                for (std::size_t step = 1; step <= 2; ++step) {
                    writer.write_frame(frame_state, frame_at(step));
                }
                writer.write_commit(
                    hpcmd::io::PtrajCommitMetadata{0, 0, 0, 2, 2, 0.002, 0, 0, 0, 300.0, 0,
                                                   hpcmd::io::PtrajCommitKind::kPeriodic},
                    true);
                for (std::size_t step = 3; step <= 4; ++step) {
                    writer.write_frame(frame_state, frame_at(step));
                }
            }
            const std::uint64_t complete_bytes = std::filesystem::file_size(ptraj_path);
            std::vector<char> partial(static_cast<std::size_t>(cut));
            {
                std::ifstream last(ptraj_path, std::ios::binary);
                last.seekg(static_cast<std::streamoff>(complete_bytes - frame_bytes));
                last.read(partial.data(), static_cast<std::streamsize>(partial.size()));
                expect(static_cast<bool>(last), "Partial-frame test could not read the last frame");
            }
            {
                std::ofstream tail(ptraj_path, std::ios::out | std::ios::app | std::ios::binary);
                tail.write(partial.data(), static_cast<std::streamsize>(partial.size()));
            }
            const auto dirty = hpcmd::io::inspect_ptraj(ptraj_path);
            expect(dirty.last_commit.has_value() && dirty.last_commit->committed_frame_count == 2,
                   "The newest COMMIT should be found behind a partially written frame");
            expect(dirty.dirty_tail_bytes == 2U * frame_bytes + cut,
                   "The uncommitted tail should be two frames and the partial one");
            const auto recovery = hpcmd::io::prepare_ptraj_for_resume(
                ptraj_path,
                hpcmd::io::PtrajResumeExpectation{0, 2, 2, 0.002, 0, 0, 0, 300.0});
            expect(recovery.truncated && recovery.next_frame_index == 2 && recovery.last_frame_step == 2U,
                   "Resume after a partially written frame should restart from the newest COMMIT");
            expect(std::filesystem::file_size(ptraj_path) == recovery.truncate_to_offset,
                   "Resume after a partially written frame should cut the file at the COMMIT");
        }
    }

    {
        // Resume and reader edge cases: an uncommitted file resumed at step 0, missing files, files
        // without a COMMIT, a frame that fails its CRC behind its COMMIT, unknown COMMIT kinds, the
        // times of millisecond runs, and one writer per output directory.
        const auto ptraj_model = build_two_particle_bond_model();
        auto frame_state = hpcmd::md::clone_soa_state(ptraj_model.initial_state);
        const auto header = hpcmd::io::make_ptraj_header(
            ptraj_model,
            hpcmd::io::PtrajRole::kSingle,
            std::nullopt,
            1.0,
            1,
            std::string(hpcmd::core::kProjectBuildNumber),
            false);
        const std::uint64_t frame_bytes = header.frame_record_total_bytes;
        const auto frame_at = [&](std::size_t step) {
            frame_state.x[1] = 1.0 + 0.01 * static_cast<double>(step);
            return hpcmd::io::PtrajFrameMetadata{0, "production", step, step, static_cast<double>(step) * 1.0e-3,
                                                 0, 0, 0, 300.0};
        };
        const auto commit_at = [](std::size_t step, double time_ps, hpcmd::io::PtrajCommitKind kind) {
            return hpcmd::io::PtrajCommitMetadata{0, 0, 0, step, step, time_ps, 0, 0, 0, 300.0, 0, kind};
        };
        const auto fresh_path = [](const char* name) {
            const auto root = unique_smoke_path(name);
            std::filesystem::create_directories(root);
            return root / "traj.ptraj";
        };
        const auto append_copy = [](const std::filesystem::path& path, std::uint64_t from, std::uint64_t count) {
            std::vector<char> bytes(static_cast<std::size_t>(count));
            {
                std::ifstream in(path, std::ios::binary);
                in.seekg(static_cast<std::streamoff>(from));
                in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
                expect(static_cast<bool>(in), "Edge-case test could not copy PTRAJ bytes");
            }
            std::ofstream out(path, std::ios::binary | std::ios::app);
            out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        };
        const auto frame_steps_of = [](const std::filesystem::path& path) {
            std::vector<std::size_t> steps;
            hpcmd::io::read_ptraj_frames(
                path, [&](const hpcmd::io::PtrajFrameMetadata& metadata, const auto&...) { steps.push_back(metadata.step); });
            return steps;
        };
        const hpcmd::io::PtrajResumeExpectation at_step_zero{0, 0, 0, 0.0, 0, 0, 0, 300.0};

        {
            // Frames without a COMMIT and a cut tail, resumed at step 0: the writer appends at the
            // end of the file, so everything after the header has to go first.
            const auto path = fresh_path("out_ptraj_no_commit_resume_smoke");
            {
                hpcmd::io::PtrajWriter writer(path, header);
                writer.write_frame(frame_state, frame_at(1));
                writer.write_frame(frame_state, frame_at(2));
            }
            append_copy(path, hpcmd::io::inspect_ptraj(path).payload_begin_offset, 37U);
            const auto recovery = hpcmd::io::prepare_ptraj_for_resume(path, at_step_zero);
            expect(recovery.truncated &&
                       std::filesystem::file_size(path) == recovery.inspection.payload_begin_offset,
                   "A resume at step 0 should cut an uncommitted PTRAJ back to its header");
            {
                hpcmd::io::PtrajWriter writer(path, recovery.inspection.header, true, 0, 0, 0);
                writer.write_frame(frame_state, frame_at(1));
                writer.write_commit(commit_at(1, 0.001, hpcmd::io::PtrajCommitKind::kFinalClose), true);
            }
            expect(frame_steps_of(path) == std::vector<std::size_t>{1},
                   "A PTRAJ resumed at step 0 should hold only the frames written after the resume");
        }
        {
            // A missing file cannot be resumed after step 0: a new one would start at frame 0.
            const auto path = fresh_path("out_ptraj_missing_smoke");
            bool ptraj_refused = false;
            try {
                (void)hpcmd::io::prepare_ptraj_for_resume(path, {0, 2, 2, 0.002, 0, 0, 0, 300.0});
            } catch (const std::runtime_error&) {
                ptraj_refused = true;
            }
            expect(ptraj_refused, "Resuming a missing PTRAJ after step 0 should be refused");
            expect(!hpcmd::io::prepare_ptraj_for_resume(path, at_step_zero).inspection.exists,
                   "A missing PTRAJ at step 0 is a new run");
            bool pstat_refused = false;
            try {
                (void)hpcmd::io::prepare_pstat_for_resume(
                    path.parent_path() / "stat.pstat", {0, 2, 2, 0.002, 0, 0, 0, 300.0});
            } catch (const std::runtime_error&) {
                pstat_refused = true;
            }
            expect(pstat_refused, "Resuming a missing PSTAT after step 0 should be refused");
        }
        for (const std::uint64_t cut : {std::uint64_t{37U}, std::uint64_t{64U}, std::uint64_t{200U}, frame_bytes - 64U}) {
            // Without a COMMIT the reader returns the complete frames and skips a cut tail of any length.
            const auto path = fresh_path("out_ptraj_uncommitted_reader_smoke");
            {
                hpcmd::io::PtrajWriter writer(path, header);
                writer.write_frame(frame_state, frame_at(1));
                writer.write_frame(frame_state, frame_at(2));
            }
            append_copy(path, hpcmd::io::inspect_ptraj(path).payload_begin_offset, cut);
            expect(frame_steps_of(path) == std::vector<std::size_t>{1, 2},
                   "Reading an uncommitted PTRAJ should return its complete frames and skip the cut tail");
        }
        {
            // A COMMIT that reached the disk before its frame must not be resumed from.
            const auto path = fresh_path("out_ptraj_torn_frame_smoke");
            {
                hpcmd::io::PtrajWriter writer(path, header);
                writer.write_frame(frame_state, frame_at(1));
                writer.write_frame(frame_state, frame_at(2));
                writer.write_commit(commit_at(2, 0.002, hpcmd::io::PtrajCommitKind::kPeriodic), true);
            }
            const std::uint64_t frame_offset = hpcmd::io::inspect_ptraj(path).last_commit->record_offset - frame_bytes;
            {
                std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
                file.seekp(static_cast<std::streamoff>(frame_offset + 64U + 128U + 4U));
                const char flipped = 0x5A;
                file.write(&flipped, 1);
            }
            bool refused = false;
            try {
                (void)hpcmd::io::prepare_ptraj_for_resume(path, {0, 2, 2, 0.002, 0, 0, 0, 300.0});
            } catch (const std::runtime_error&) {
                refused = true;
            }
            expect(refused, "A resume behind a frame that fails its CRC should be refused");
        }
        {
            // A COMMIT of a kind this build does not know is skipped, not fatal.
            const auto path = fresh_path("out_ptraj_unknown_commit_kind_smoke");
            {
                hpcmd::io::PtrajWriter writer(path, header);
                writer.write_frame(frame_state, frame_at(1));
                writer.write_commit(commit_at(1, 0.001, hpcmd::io::PtrajCommitKind::kPeriodic), true);
                writer.write_frame(frame_state, frame_at(2));
                writer.write_commit(commit_at(2, 0.002, static_cast<hpcmd::io::PtrajCommitKind>(7U)), true);
            }
            const auto inspection = hpcmd::io::inspect_ptraj(path);
            expect(inspection.last_commit.has_value() && inspection.last_commit->production_steps_completed == 1U,
                   "An unknown COMMIT kind should leave the previous COMMIT as the newest valid one");
        }
        {
            // A 1 ms run: 1e9 ps carries ~1e-7 ps of double rounding, beyond an absolute 1e-9 tolerance.
            const auto path = fresh_path("out_ptraj_long_time_smoke");
            {
                hpcmd::io::PtrajWriter writer(path, header);
                writer.write_frame(frame_state, frame_at(1));
                writer.write_commit(commit_at(1, 1.0e9, hpcmd::io::PtrajCommitKind::kPeriodic), true);
            }
            const auto recovery =
                hpcmd::io::prepare_ptraj_for_resume(path, {0, 1, 1, 1.0e9 + 2.0e-7, 0, 0, 0, 300.0});
            expect(recovery.next_frame_index == 1U, "A millisecond restart time should match its COMMIT");
        }
        {
            // One writer per output directory. A filesystem without lock support (some Lustre and NFS
            // mounts) leaves the lock untaken, and a run there only warns: nothing to check then.
            const auto directory = unique_smoke_path("out_output_lock_smoke");
            bool lock_supported = false;
            {
                const hpcmd::io::OutputDirectoryLock first(directory);
                lock_supported = first.locked();
                if (lock_supported) {
                    bool refused = false;
                    try {
                        const hpcmd::io::OutputDirectoryLock second(directory);
                    } catch (const std::runtime_error&) {
                        refused = true;
                    }
                    expect(refused, "A second writer of the same output directory should be refused");
                } else {
                    expect(!first.unsupported_reason().empty(), "An untaken output lock should say why");
                }
            }
            if (lock_supported) {
                const hpcmd::io::OutputDirectoryLock again(directory);
                expect(again.locked(), "The output directory lock should be released with its holder");
            }
        }
    }

    {
        expect(std::abs(hpcmd::core::wrap_coordinate(10.5, 10.0) - 0.5) < 1.0e-12, "PBC wrap coordinate mismatch");
        expect(
            std::abs(hpcmd::core::min_image_delta_component(9.8, 0.2, 10.0) - 0.4) < 1.0e-12,
            "PBC min-image component mismatch");

        auto pbc_model = build_minimizable_two_chain_model();
        pbc_model.box.a = {10.0, 0.0, 0.0};
        pbc_model.box.b = {0.0, 10.0, 0.0};
        pbc_model.box.c = {0.0, 0.0, 10.0};
        pbc_model.chain_count = 1;
        pbc_model.chain_offsets = {0, 2};
        pbc_model.particles.resize(2);
        pbc_model.initial_state.resize(2);
        pbc_model.initial_state.x[0] = 9.8;
        pbc_model.initial_state.x[1] = 0.2;
        pbc_model.initial_state.y[0] = 0.0;
        pbc_model.initial_state.y[1] = 0.0;
        pbc_model.initial_state.z[0] = 0.0;
        pbc_model.initial_state.z[1] = 0.0;
        std::vector<float> px{9.8F, 0.2F};
        std::vector<float> py{0.0F, 0.0F};
        std::vector<float> pz{0.0F, 0.0F};
        hpcmd::core::make_chain_whole(pbc_model.box, px, py, pz, 0, 2);
        expect(std::abs(px[1] - 10.2F) < 1.0e-4F, "PBC make_chain_whole mismatch");
        hpcmd::core::apply_postprocess_pbc(
            pbc_model,
            hpcmd::core::PbcMode::kWholeWrap,
            px,
            py,
            pz);
        expect(std::abs(px[0] + 0.2F) < 1.0e-4F, "PBC whole-wrap first atom mismatch");
        expect(std::abs(px[1] - 0.2F) < 1.0e-4F, "PBC whole-wrap second atom mismatch");

        auto center_model = build_minimizable_two_chain_model();
        center_model.box.a = {10.0, 0.0, 0.0};
        center_model.box.b = {0.0, 10.0, 0.0};
        center_model.box.c = {0.0, 0.0, 10.0};
        std::vector<float> cx{
            9.8F,
            0.2F,
            9.6F,
            0.0F,
        };
        std::vector<float> cy(4, 0.0F);
        std::vector<float> cz(4, 0.0F);
        hpcmd::core::apply_postprocess_pbc(
            center_model,
            hpcmd::core::PbcMode::kWholeCenterCluster,
            cx,
            cy,
            cz);
        const double centered_mean =
            (static_cast<double>(cx[0]) + static_cast<double>(cx[1]) +
             static_cast<double>(cx[2]) + static_cast<double>(cx[3])) /
            4.0;
        expect(std::abs(centered_mean - 5.0) < 0.6, "PBC whole-center-cluster should center the cluster in box");
    }

    const auto analyze_smoke_root = unique_smoke_path("out_analyze_smoke");
    std::filesystem::create_directories(analyze_smoke_root);
    const auto analyze_traj_path = analyze_smoke_root / "traj.ptraj";
    const auto analyze_output_dir = analyze_smoke_root / "analysis";
    auto analyze_model = build_minimizable_two_chain_model();
    analyze_model.name = "analyze_smoke_model";
    {
        const auto header = hpcmd::io::make_ptraj_header(
            analyze_model,
            hpcmd::io::PtrajRole::kSingle,
            std::nullopt,
            1.0,
            4,
            std::string(hpcmd::core::kProjectBuildNumber));
        hpcmd::io::PtrajWriter writer(analyze_traj_path, header);
        writer.write_frame(
            analyze_model.initial_state,
            hpcmd::io::PtrajFrameMetadata{0, "production", 0, 0, 0.0, 0, 0, 0, 300.0});
        auto shifted_state = hpcmd::md::clone_soa_state(analyze_model.initial_state);
        shifted_state.x[2] += 0.2F;
        shifted_state.x[3] += 0.2F;
        writer.write_frame(
            shifted_state,
            hpcmd::io::PtrajFrameMetadata{1, "production", 1, 4, 0.004, 0, 0, 0, 300.0});
        writer.write_commit(
            hpcmd::io::PtrajCommitMetadata{
                0,
                2,
                0,
                8,
                1,
                0.004,
                0,
                0,
                0,
                300.0,
                0,
                hpcmd::io::PtrajCommitKind::kFinalClose,
            },
            true);
        writer.close();
    }
    const auto analyze_result = hpcmd::analysis::analyze_single_trajectory(
        analyze_model,
        analyze_traj_path,
        analyze_output_dir);
    expect(analyze_result.frames == 2, "Analyze single-trajectory frame count mismatch");
    expect(!analyze_result.remd, "Analyze single-trajectory REMD flag mismatch");
    expect(
        std::filesystem::exists(analyze_output_dir / "analysis_summary.json"),
        "Analyze summary output missing");
    expect(
        std::filesystem::exists(analyze_output_dir / "cluster_timeseries.csv"),
        "Analyze cluster timeseries missing");
    expect(
        std::filesystem::exists(analyze_output_dir / "density_x.csv"),
        "Analyze density profile missing");
    expect(
        std::filesystem::exists(analyze_output_dir / "chain_rg_summary.csv"),
        "Analyze chain Rg summary missing");
    expect(
        std::filesystem::exists(analyze_output_dir / "chain_contact_probability.csv"),
        "Analyze contact probability missing");
    expect(
        std::filesystem::exists(analyze_output_dir / "analysis_manifest.json"),
        "Analyze manifest output missing");
    expect(
        std::filesystem::exists(analyze_output_dir / "methods_report.json"),
        "Analyze methods JSON output missing");
    expect(
        std::filesystem::exists(analyze_output_dir / "methods_report.md"),
        "Analyze methods Markdown output missing");
    expect(
        std::filesystem::exists(analyze_output_dir / "convergence_summary.csv"),
        "Analyze convergence summary missing");
    expect(
        std::filesystem::exists(analyze_output_dir / "uncertainty_summary.csv"),
        "Analyze uncertainty summary missing");
    {
        std::ifstream cluster_input(analyze_output_dir / "cluster_timeseries.csv");
        std::string cluster_header;
        std::getline(cluster_input, cluster_header);
        expect(cluster_header.find("system_rg_nm") != std::string::npos, "Analyze cluster header missing system_rg_nm");
        expect(cluster_header.find("contacting_chain_pairs") != std::string::npos, "Analyze cluster header missing contact columns");
        expect(cluster_header.find("dense_chain_number_density_nm3") != std::string::npos, "Analyze cluster header missing concentration columns");
    }
    {
        std::ifstream summary_input(analyze_output_dir / "analysis_summary.json");
        std::string summary_text{
            std::istreambuf_iterator<char>(summary_input),
            std::istreambuf_iterator<char>()};
        expect(summary_text.find("\"mean_system_rg_nm\"") != std::string::npos, "Analyze summary missing mean_system_rg_nm");
        expect(summary_text.find("\"mean_contact_pair_fraction\"") != std::string::npos, "Analyze summary missing mean_contact_pair_fraction");
    }

    {
        const auto analyze_stat_smoke_root = unique_smoke_path("out_analyze_stat_smoke");
        std::filesystem::create_directories(analyze_stat_smoke_root);
        const auto analyze_stat_traj_path = analyze_stat_smoke_root / "traj.ptraj";
        const auto analyze_stat_path = analyze_stat_smoke_root / "stat.pstat";
        const auto analyze_stat_output_dir = analyze_stat_smoke_root / "analysis";
        auto analyze_stat_model = build_minimizable_two_chain_model();
        analyze_stat_model.name = "analyze_stat_smoke_model";

        {
            const auto header = hpcmd::io::make_ptraj_header(
                analyze_stat_model,
                hpcmd::io::PtrajRole::kSingle,
                std::nullopt,
                1.0,
                2,
                std::string(hpcmd::core::kProjectBuildNumber));
            hpcmd::io::PtrajWriter writer(analyze_stat_traj_path, header);
            auto state0 = hpcmd::md::clone_soa_state(analyze_stat_model.initial_state);
            auto state1 = hpcmd::md::clone_soa_state(analyze_stat_model.initial_state);
            auto state2 = hpcmd::md::clone_soa_state(analyze_stat_model.initial_state);
            state1.x[2] += 0.1F;
            state1.x[3] += 0.1F;
            state2.x[2] += 0.3F;
            state2.x[3] += 0.3F;
            writer.write_frame(
                state0,
                hpcmd::io::PtrajFrameMetadata{0, "production", 0, 0, 0.0, 0, 0, 0, 300.0});
            writer.write_frame(
                state1,
                hpcmd::io::PtrajFrameMetadata{1, "production", 1, 2, 0.002, 0, 0, 0, 300.0});
            writer.write_frame(
                state2,
                hpcmd::io::PtrajFrameMetadata{2, "production", 2, 4, 0.004, 0, 0, 0, 300.0});
            writer.write_commit(
                hpcmd::io::PtrajCommitMetadata{
                    0,
                    3,
                    0,
                    4,
                    2,
                    0.004,
                    0,
                    0,
                    0,
                    300.0,
                    0,
                    hpcmd::io::PtrajCommitKind::kFinalClose,
                },
                true);
            writer.close();
        }

        {
            hpcmd::io::PstatWriter writer(
                analyze_stat_path,
                hpcmd::io::make_pstat_header(
                    analyze_stat_model,
                    hpcmd::io::PstatRole::kSingle,
                    std::nullopt,
                    "smoke",
                    1.0,
                    2,
                    2,
                    std::string(hpcmd::core::kProjectBuildNumber)));
            auto make_sample = [](std::size_t iteration, std::size_t step, double time_ps, double total_kjmol) {
                hpcmd::md::ThermoSample sample;
                sample.phase = hpcmd::md::ThermoPhase::kProduction;
                sample.iteration = iteration;
                sample.step = step;
                sample.time_ps = time_ps;
                sample.bond_potential_kjmol = total_kjmol;
                sample.potential_energy_kjmol = total_kjmol;
                sample.kinetic_energy_kjmol = 5.0;
                sample.total_energy_kjmol = total_kjmol + 5.0;
                sample.temperature_k = 300.0 + static_cast<double>(iteration);
                sample.max_force_norm = 10.0 + static_cast<double>(iteration);
                sample.neighbor_tile_pairs = 1;
                sample.neighbor_particle_pairs = 1;
                sample.neighbor_list_rebuilt = (iteration % 2U) == 0U;
                return sample;
            };
            writer.write_thermo_sample(hpcmd::io::PstatThermoSample{0, 0, 0, 300.0, make_sample(0, 0, 0.0, 10.0)});
            writer.write_thermo_sample(hpcmd::io::PstatThermoSample{0, 0, 0, 300.0, make_sample(1, 2, 0.002, 12.0)});
            writer.write_thermo_sample(
                hpcmd::io::PstatThermoSample{0, 0, 0, 300.0, make_sample(2, 4, 0.004, 14.0), 2, 42, 0.25});
            hpcmd::remd::ExchangeAttempt native_attempt;
            native_attempt.iteration = 2;
            native_attempt.sweep = 1;
            native_attempt.axis = hpcmd::remd::ExchangeAxis::kHamiltonian;
            native_attempt.lower_temperature_index = 0;
            native_attempt.upper_temperature_index = 1;
            native_attempt.lower_slot_temperature_index = 0;
            native_attempt.upper_slot_temperature_index = 0;
            native_attempt.lower_walker_id_before = 0;
            native_attempt.upper_walker_id_before = 1;
            native_attempt.lower_lambda_index = 0;
            native_attempt.upper_lambda_index = 1;
            native_attempt.lower_hamiltonian_state_id = 0;
            native_attempt.upper_hamiltonian_state_id = 1;
            native_attempt.lower_temperature_k = 300.0;
            native_attempt.upper_temperature_k = 300.0;
            native_attempt.lower_lambda = 1.0;
            native_attempt.upper_lambda = 0.5;
            native_attempt.cross_energies = hpcmd::remd::ExchangeCrossEnergies{10.0, 12.0, 11.0, 13.0};
            writer.write_reduced_potential_samples(native_attempt);
            writer.write_force_term_sample(
                hpcmd::io::PstatForceTermSample{
                    0,
                    0,
                    0,
                    4,
                    2,
                    0,
                    0.004,
                    300.0,
                    1.0,
                    14.0,
                    0.25,
                    0.5,
                    1.5,
                    -0.25,
                    15.5,
                    10.0,
                    1.0,
                    0.5,
                    3,
                    2,
                    4,
                    5,
                    1,
                    0.001,
                    0.002,
                    0.003,
                    0.004,
                    0.005,
                    0.006,
                    0.016,
                    312.5,
                    256,
                    hpcmd::md::ThermoPhase::kProduction,
                    false,
                });
            writer.write_alchemical_sample(
                hpcmd::io::PstatAlchemicalSample{
                    0,
                    0,
                    0,
                    4,
                    2,
                    3,
                    3,
                    0.004,
                    300.0,
                    0.5,
                    0.25,
                    15.5,
                    1.5,
                    -0.25,
                    0.75,
                    -2.0,
                    4.0,
                    2,
                    hpcmd::md::ThermoPhase::kProduction,
                });
            writer.write_reduced_potential_matrix_block(
                hpcmd::io::PstatReducedPotentialMatrixBlock{
                    4,
                    2,
                    1,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0.004,
                    300.0,
                    1.0,
                    {0, 0},
                    {0, 1},
                    {0, 1},
                    {300.0, 300.0},
                    {1.0, 0.5},
                    {
                        1.0 / (hpcmd::remd::kGasConstantKjMolK * 300.0),
                        1.0 / (hpcmd::remd::kGasConstantKjMolK * 300.0),
                    },
                    {10.0, 11.0},
                    {
                        10.0 / (hpcmd::remd::kGasConstantKjMolK * 300.0),
                        11.0 / (hpcmd::remd::kGasConstantKjMolK * 300.0),
                    },
                });
            writer.write_cv_sample(
                hpcmd::io::PstatCvSample{
                    0,
                    0,
                    0,
                    2,
                    1,
                    0,
                    0,
                    0.002,
                    300.0,
                    1.0,
                    hpcmd::core::RuntimeCvKind::kChainComAxis,
                    hpcmd::core::BiasKind::kHarmonic,
                    0,
                    'x',
                    0.0,
                    0.25,
                    0.0,
                    0.0,
                    40.0,
                    1.25,
                    -10.0,
                    hpcmd::md::ThermoPhase::kProduction,
                });
            writer.write_cv_sample(
                hpcmd::io::PstatCvSample{
                    0,
                    0,
                    0,
                    4,
                    2,
                    3,
                    3,
                    0.004,
                    300.0,
                    0.25,
                    hpcmd::core::RuntimeCvKind::kChainRg,
                    hpcmd::core::BiasKind::kOff,
                    0,
                    'x',
                    0.0,
                    0.25,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    hpcmd::md::ThermoPhase::kProduction,
                });
            writer.write_bias_state(
                hpcmd::io::PstatBiasState{
                    0,
                    0,
                    0,
                    2,
                    1,
                    0,
                    0,
                    0.002,
                    300.0,
                    1.0,
                    hpcmd::core::RuntimeCvKind::kChainComAxis,
                    hpcmd::core::BiasKind::kHarmonic,
                    0,
                    'x',
                    0.0,
                    0.0,
                    0.0,
                    40.0,
                    1.25,
                    -10.0,
                    0,
                    0,
                    0.0,
                    0.0,
                    hpcmd::md::ThermoPhase::kProduction,
                });
            writer.write_abf_bin_state(
                hpcmd::io::PstatAbfBinState{
                    0,
                    0,
                    0,
                    4,
                    2,
                    0,
                    0,
                    0.004,
                    300.0,
                    1.0,
                    hpcmd::core::RuntimeCvKind::kChainComAxis,
                    hpcmd::core::BiasKind::kAbf,
                    0,
                    'x',
                    1,
                    4,
                    8,
                    1,
                    4,
                    0,
                    1,
                    0.0,
                    -1.0,
                    1.0,
                    0.5,
                    -0.25,
                    -0.5,
                    0.0,
                    3.5,
                    2.0,
                    3.0,
                    hpcmd::md::ThermoPhase::kProduction,
                });
            hpcmd::app::ResourceReport report;
            report.command = "run";
            report.status = "success";
            report.note = "smoke";
            report.wall_seconds = 1.25;
            report.cpu_seconds = 2.5;
            report.average_cpu_cores = 2.0;
            report.rss_peak_mb = 128.0;
            report.worker_threads = 2;
            report.threads_per_replica = 1;
            report.active_replicas = 1;
            report.waves = 1;
            report.simulated_ns = 0.004e-3;
            report.ns_per_day = 0.27648;
            report.force_total_seconds = 0.016;
            report.pairs_per_second = 312.5;
            report.force_samples = 1;
            report.evaluated_pairs = 5;
            writer.write_resource_report(report);
            writer.write_commit(
                hpcmd::io::PstatCommitMetadata{
                    0,
                    3,
                    0,
                    1,
                    0,
                    4,
                    2,
                    0.004,
                    0,
                    0,
                    0,
                    300.0,
                    0,
                    hpcmd::io::PstatCommitKind::kFinalClose,
                },
                true);
            writer.close();
        }
        const auto pstat_v2_inspection = hpcmd::io::inspect_pstat(analyze_stat_path);
        expect(pstat_v2_inspection.header.version == hpcmd::io::kPstatVersion, "PSTAT v2 header version mismatch");
        expect(
            pstat_v2_inspection.header.storage.format == hpcmd::core::PstatFormatPreference::kV2,
            "PSTAT v2 storage mode mismatch");
        expect(pstat_v2_inspection.chunk_count >= 4U, "PSTAT v2 should chunk FE-oriented record families");
        expect(
            pstat_v2_inspection.chunk_uncompressed_bytes >= pstat_v2_inspection.chunk_stored_bytes,
            "PSTAT v2 chunk byte counters should be sane");
        expect(pstat_v2_inspection.last_commit.has_value(), "PSTAT v2 final commit missing");
        expect(
            pstat_v2_inspection.last_commit->reduced_potential_matrix_blocks_committed == 1U &&
                pstat_v2_inspection.last_commit->alchemical_samples_committed == 1U &&
                pstat_v2_inspection.last_commit->cv_samples_committed == 2U &&
                pstat_v2_inspection.last_commit->bias_states_committed == 1U &&
                pstat_v2_inspection.last_commit->abf_bin_states_committed == 1U &&
                pstat_v2_inspection.last_commit->chunks_committed == pstat_v2_inspection.chunk_count,
            "PSTAT v2 commit counters should include matrix, alchemical, CV/bias, ABF, and chunks");
        {
            std::ofstream dirty_tail(analyze_stat_path, std::ios::binary | std::ios::app);
            dirty_tail << "tail";
        }
        const auto pstat_v2_dirty = hpcmd::io::inspect_pstat(analyze_stat_path);
        expect(pstat_v2_dirty.dirty_tail_bytes == 4U, "PSTAT v2 dirty tail byte count mismatch");
        expect(pstat_v2_dirty.recoverable, "PSTAT v2 dirty tail should be recoverable");
        {
            // A kill while writing a record leaves its prefix, which carries the same magic, type and size
            // fields as a trailer, 64 bytes past the previous record. The backward scan must step over it:
            // a copy of the file gets one more complete record and then the first 64 bytes of another.
            const auto partial_path = analyze_stat_path.parent_path() / "partial_record.pstat";
            std::filesystem::copy_file(
                analyze_stat_path, partial_path, std::filesystem::copy_options::overwrite_existing);
            std::filesystem::resize_file(partial_path, std::filesystem::file_size(partial_path) - 4U);
            const std::uint64_t first_record = pstat_v2_inspection.payload_begin_offset;
            std::vector<char> record;
            {
                std::ifstream in(partial_path, std::ios::binary);
                std::uint32_t type = 0;
                std::uint64_t total = 0;
                in.seekg(static_cast<std::streamoff>(first_record + 8U));
                in.read(reinterpret_cast<char*>(&type), sizeof(type));
                in.seekg(static_cast<std::streamoff>(first_record + 16U));
                in.read(reinterpret_cast<char*>(&total), sizeof(total));
                expect(static_cast<bool>(in) && type != 4U && total >= 128U,
                       "Partial-record test needs a complete non-COMMIT PSTAT record to copy");
                record.resize(static_cast<std::size_t>(total));
                in.seekg(static_cast<std::streamoff>(first_record));
                in.read(record.data(), static_cast<std::streamsize>(record.size()));
                expect(static_cast<bool>(in), "Partial-record test could not copy a PSTAT record");
            }
            {
                std::ofstream tail(partial_path, std::ios::binary | std::ios::app);
                tail.write(record.data(), static_cast<std::streamsize>(record.size()));
                tail.write(record.data(), 64);
            }
            const auto partial = hpcmd::io::inspect_pstat(partial_path);
            expect(partial.last_commit.has_value() &&
                       partial.last_commit->commit_kind == hpcmd::io::PstatCommitKind::kFinalClose,
                   "The newest PSTAT COMMIT should be found behind a partially written record");
            expect(partial.dirty_tail_bytes == record.size() + 64U,
                   "The PSTAT tail should be one record and the partial one");
        }
        const auto thermo_native = hpcmd::io::read_pstat_thermo_samples(analyze_stat_path);
        expect(thermo_native.size() == 3, "PSTAT thermo record count mismatch");
        expect(
            thermo_native.back().lambda_index == 2 && thermo_native.back().hamiltonian_state_id == 42 &&
                std::abs(thermo_native.back().lambda - 0.25) < 1.0e-12,
            "PSTAT thermo lambda metadata mismatch");
        const auto reduced_native = hpcmd::io::read_pstat_reduced_potentials(analyze_stat_path);
        expect(reduced_native.size() == 4, "PSTAT reduced-potential record count mismatch");
        expect(
            reduced_native[2].swapped_configuration &&
                std::abs(reduced_native[2].potential_kjmol - 11.0) < 1.0e-12,
            "PSTAT reduced-potential swapped record mismatch");
        const auto matrix_native = hpcmd::io::read_pstat_reduced_potential_matrix_blocks(analyze_stat_path);
        expect(matrix_native.size() == 1, "PSTAT reduced-potential matrix block count mismatch");
        expect(
            matrix_native.front().target_lambda_index.size() == 2U &&
                matrix_native.front().target_lambda_index[1] == 1U &&
                std::abs(matrix_native.front().potential_kjmol[1] - 11.0) < 1.0e-12,
            "PSTAT reduced-potential matrix payload mismatch");
        hpcmd::analysis::MbarMatrixInput matrix_mbar_input;
        matrix_mbar_input.states = {
            hpcmd::analysis::MbarMatrixState{0, 0, 0, 300.0, 1.0, 1.0},
            hpcmd::analysis::MbarMatrixState{0, 1, 1, 300.0, 0.5, 1.0},
        };
        matrix_mbar_input.samples = {
            hpcmd::analysis::MbarMatrixSample{0, {0.0, 1.0}},
            hpcmd::analysis::MbarMatrixSample{0, {0.0, 1.0}},
            hpcmd::analysis::MbarMatrixSample{1, {1.0, 0.0}},
            hpcmd::analysis::MbarMatrixSample{1, {1.0, 0.0}},
        };
        const auto matrix_mbar = hpcmd::analysis::run_mbar_matrix(matrix_mbar_input);
        expect(matrix_mbar.converged, "Matrix MBAR should converge on symmetric two-state data");
        expect(
            matrix_mbar.finite && matrix_mbar.used_bar &&
                matrix_mbar.residual <= matrix_mbar.tolerance,
            "Matrix MBAR should use residual-validated BAR for two states");
        expect(matrix_mbar.sample_counts.size() == 2U && matrix_mbar.sample_counts[0] == 2U &&
                   matrix_mbar.sample_counts[1] == 2U,
               "Matrix MBAR sample counts mismatch");
        expect(
            std::abs(matrix_mbar.delta_f_from_state0[1]) < 1.0e-8 &&
                matrix_mbar.overlap_matrix.size() == 2U &&
                matrix_mbar.overlap_matrix[0][1] > 0.0,
            "Matrix MBAR symmetric free energy/overlap mismatch");
        hpcmd::analysis::MbarOptions direct_mbar_options;
        direct_mbar_options.target_points = 8;
        direct_mbar_options.max_iterations = 300;
        direct_mbar_options.tolerance = 1.0e-10;
        direct_mbar_options.acceleration_depth = 3;
        std::vector<hpcmd::analysis::MbarStateData> symmetric_temperature_states{
            hpcmd::analysis::MbarStateData{300.0, {1.0, 2.0, 3.0, 4.0}},
            hpcmd::analysis::MbarStateData{300.0, {1.0, 2.0, 3.0, 4.0}},
        };
        const auto symmetric_temperature_mbar =
            hpcmd::analysis::run_mbar(symmetric_temperature_states, direct_mbar_options);
        expect(symmetric_temperature_mbar.converged, "Temperature MBAR symmetric case should converge");
        expect(
            symmetric_temperature_mbar.finite &&
                symmetric_temperature_mbar.used_bar &&
                symmetric_temperature_mbar.residual <= direct_mbar_options.tolerance,
            "Temperature MBAR should use residual-validated BAR for two states");
        expect(
            symmetric_temperature_mbar.reduced_free_energies.size() == 2U &&
                std::abs(symmetric_temperature_mbar.reduced_free_energies[1]) < 1.0e-8,
            "Temperature MBAR symmetric free energy mismatch");
        expect(
            !symmetric_temperature_mbar.convergence_trace.empty(),
            "Temperature MBAR convergence trace missing");
        auto shifted_temperature_states = symmetric_temperature_states;
        for (auto& mbar_state : shifted_temperature_states) {
            for (double& energy : mbar_state.energies_kjmol) {
                energy += 1234.5;
            }
        }
        const auto shifted_temperature_mbar =
            hpcmd::analysis::run_mbar(shifted_temperature_states, direct_mbar_options);
        expect(
            shifted_temperature_mbar.heat_capacity_kjmol_per_k.size() ==
                symmetric_temperature_mbar.heat_capacity_kjmol_per_k.size(),
            "Temperature MBAR shifted curve size mismatch");
        for (std::size_t i = 0; i < symmetric_temperature_mbar.heat_capacity_kjmol_per_k.size(); ++i) {
            expect(
                std::abs(
                    shifted_temperature_mbar.heat_capacity_kjmol_per_k[i] -
                    symmetric_temperature_mbar.heat_capacity_kjmol_per_k[i]) < 1.0e-10,
                "Temperature MBAR heat capacity should be invariant to energy shifts");
        }
        auto reordered_temperature_states = symmetric_temperature_states;
        for (auto& mbar_state : reordered_temperature_states) {
            std::reverse(mbar_state.energies_kjmol.begin(), mbar_state.energies_kjmol.end());
        }
        const auto reordered_temperature_mbar =
            hpcmd::analysis::run_mbar(reordered_temperature_states, direct_mbar_options);
        for (std::size_t i = 0; i < symmetric_temperature_mbar.heat_capacity_kjmol_per_k.size(); ++i) {
            expect(
                std::abs(
                    reordered_temperature_mbar.heat_capacity_kjmol_per_k[i] -
                    symmetric_temperature_mbar.heat_capacity_kjmol_per_k[i]) < 1.0e-10,
                "Temperature MBAR heat capacity should be invariant to sample order");
        }
        const double huge_finite_energy = std::numeric_limits<double>::max() / 2.0;
        const std::vector<hpcmd::analysis::MbarStateData> huge_temperature_states{
            hpcmd::analysis::MbarStateData{
                300.0,
                {huge_finite_energy, huge_finite_energy}},
            hpcmd::analysis::MbarStateData{
                400.0,
                {huge_finite_energy, huge_finite_energy}},
        };
        const auto huge_temperature_mbar =
            hpcmd::analysis::run_mbar(huge_temperature_states, direct_mbar_options);
        expect(
            huge_temperature_mbar.finite && huge_temperature_mbar.converged,
            "Temperature MBAR finite extreme-energy input should not overflow its energy shift");
        expect(
            std::all_of(
                huge_temperature_mbar.heat_capacity_kjmol_per_k.begin(),
                huge_temperature_mbar.heat_capacity_kjmol_per_k.end(),
                [](double value) { return std::isfinite(value); }),
            "Temperature MBAR finite extreme-energy input should not emit NaN");
        const std::vector<hpcmd::analysis::MbarStateData> three_temperature_states{
            hpcmd::analysis::MbarStateData{300.0, {-2.0, -1.0, 0.0, 1.0}},
            hpcmd::analysis::MbarStateData{330.0, {-1.5, -0.5, 0.5, 1.5}},
            hpcmd::analysis::MbarStateData{360.0, {-1.0, 0.0, 1.0, 2.0}},
        };
        const auto three_temperature_mbar =
            hpcmd::analysis::run_mbar(three_temperature_states, direct_mbar_options);
        expect(
            three_temperature_mbar.finite &&
                three_temperature_mbar.converged &&
                !three_temperature_mbar.used_bar &&
                three_temperature_mbar.residual <= direct_mbar_options.tolerance,
            "Temperature MBAR K>2 should converge by the normalization residual");

        hpcmd::analysis::MbarMatrixInput missing_state_matrix_input;
        missing_state_matrix_input.states = {
            hpcmd::analysis::MbarMatrixState{0, 0, 0, 300.0, 1.0, 1.0},
            hpcmd::analysis::MbarMatrixState{0, 1, 1, 300.0, 0.5, 1.0},
            hpcmd::analysis::MbarMatrixState{0, 2, 2, 300.0, 0.0, 1.0},
        };
        missing_state_matrix_input.samples = {
            hpcmd::analysis::MbarMatrixSample{0, {0.0, 1.0, 2.0}},
            hpcmd::analysis::MbarMatrixSample{1, {1.0, 0.0, 1.0}},
        };
        const auto missing_state_matrix =
            hpcmd::analysis::run_mbar_matrix(missing_state_matrix_input);
        expect(
            missing_state_matrix.finite &&
                !missing_state_matrix.converged &&
                missing_state_matrix.insufficient_overlap &&
                missing_state_matrix.reduced_free_energies.empty(),
            "Matrix MBAR should fail closed when a thermodynamic state has no samples");

        hpcmd::analysis::MbarMatrixInput three_state_matrix_input;
        three_state_matrix_input.states = missing_state_matrix_input.states;
        three_state_matrix_input.samples = {
            hpcmd::analysis::MbarMatrixSample{0, {0.0, 4.0, 8.0}},
            hpcmd::analysis::MbarMatrixSample{0, {0.2, 3.8, 7.5}},
            hpcmd::analysis::MbarMatrixSample{1, {1.0, 0.0, 4.0}},
            hpcmd::analysis::MbarMatrixSample{1, {1.5, 0.1, 3.5}},
            hpcmd::analysis::MbarMatrixSample{2, {3.0, 1.0, 0.0}},
            hpcmd::analysis::MbarMatrixSample{2, {2.5, 1.2, 0.1}},
        };
        auto one_iteration_options = direct_mbar_options;
        one_iteration_options.max_iterations = 1U;
        one_iteration_options.acceleration_depth = 0U;
        one_iteration_options.tolerance = 1.0e-14;
        const auto one_iteration_matrix =
            hpcmd::analysis::run_mbar_matrix(
                three_state_matrix_input,
                one_iteration_options);
        expect(
            one_iteration_matrix.max_iterations == 1U &&
                one_iteration_matrix.iterations <= 1U &&
                std::abs(one_iteration_matrix.tolerance - one_iteration_options.tolerance) < 1.0e-20,
            "Matrix MBAR should honor max-iteration and tolerance options");
        auto three_state_options = direct_mbar_options;
        three_state_options.max_iterations = 500U;
        const auto three_state_matrix =
            hpcmd::analysis::run_mbar_matrix(
                three_state_matrix_input,
                three_state_options);
        expect(
            three_state_matrix.finite &&
                three_state_matrix.converged &&
                !three_state_matrix.used_bar &&
                three_state_matrix.residual <= three_state_options.tolerance,
            "Matrix MBAR K>2 should converge by the normalization residual");
        std::vector<hpcmd::analysis::MbarStateData> no_overlap_states{
            hpcmd::analysis::MbarStateData{250.0, {-10000.0, -9999.0, -9998.0}},
            hpcmd::analysis::MbarStateData{500.0, {10000.0, 10001.0, 10002.0}},
        };
        direct_mbar_options.max_iterations = 50;
        const auto no_overlap_mbar = hpcmd::analysis::run_mbar(no_overlap_states, direct_mbar_options);
        expect(
            no_overlap_mbar.insufficient_overlap || no_overlap_mbar.min_adjacent_overlap < 1.0e-3,
            "Temperature MBAR no-overlap diagnostic missing");
        const auto force_terms_native = hpcmd::io::read_pstat_force_term_samples(analyze_stat_path);
        expect(force_terms_native.size() == 1, "PSTAT force-term record count mismatch");
        expect(
            std::abs(force_terms_native.front().angle_potential_kjmol - 0.25) < 1.0e-12 &&
                force_terms_native.front().pair_dynamic_chunks == 1 &&
                std::abs(force_terms_native.front().pairs_per_second - 312.5) < 1.0e-12 &&
                force_terms_native.front().local_force_buffer_bytes == 256,
            "PSTAT force-term payload mismatch");
        const auto alchemical_native = hpcmd::io::read_pstat_alchemical_samples(analyze_stat_path);
        expect(alchemical_native.size() == 1, "PSTAT alchemical record count mismatch");
        expect(
            alchemical_native.front().lambda_index == 3U &&
                std::abs(alchemical_native.front().lambda_nb - 0.25) < 1.0e-12 &&
                std::abs(alchemical_native.front().dhdl_nb_kjmol - 4.0) < 1.0e-12,
            "PSTAT alchemical payload mismatch");
        const auto cv_native = hpcmd::io::read_pstat_cv_samples(analyze_stat_path);
        expect(cv_native.size() == 2U, "PSTAT CV sample record count mismatch");
        expect(
            cv_native.front().cv_kind == hpcmd::core::RuntimeCvKind::kChainComAxis &&
                cv_native.front().bias_kind == hpcmd::core::BiasKind::kHarmonic &&
                std::abs(cv_native.front().value_nm - 0.25) < 1.0e-12 &&
                std::abs(cv_native.front().bias_force_kjmol_per_nm + 10.0) < 1.0e-12,
            "PSTAT CV sample payload mismatch");
        const auto bias_native = hpcmd::io::read_pstat_bias_states(analyze_stat_path);
        expect(bias_native.size() == 1U, "PSTAT bias-state record count mismatch");
        expect(
            bias_native.front().bias_kind == hpcmd::core::BiasKind::kHarmonic &&
                std::abs(bias_native.front().bias_energy_kjmol - 1.25) < 1.0e-12,
            "PSTAT bias-state payload mismatch");
        const auto abf_native = hpcmd::io::read_pstat_abf_bin_states(analyze_stat_path);
        expect(abf_native.size() == 1U, "PSTAT ABF bin-state record count mismatch");
        expect(
            abf_native.front().bias_kind == hpcmd::core::BiasKind::kAbf &&
                abf_native.front().bin_index == 1U &&
                abf_native.front().bin_samples == 4U &&
                std::abs(abf_native.front().mean_force_kjmol_per_nm - 3.5) < 1.0e-12,
            "PSTAT ABF bin-state payload mismatch");
        {
            hpcmd::analysis::AnalysisOptions abf_options;
            abf_options.suite = "abf-pmf";
            abf_options.statistics_path = analyze_stat_path;
            const auto abf_output_dir = analyze_stat_smoke_root / "abf_analysis";
            const auto abf_result = hpcmd::analysis::analyze_single_trajectory(
                analyze_stat_model,
                analyze_stat_traj_path,
                abf_output_dir,
                abf_options);
            expect(!abf_result.remd, "ABF PMF single analysis REMD flag mismatch");
            expect(std::filesystem::exists(abf_output_dir / "abf_mean_force.csv"), "ABF mean-force output missing");
            expect(std::filesystem::exists(abf_output_dir / "abf_histogram.csv"), "ABF histogram output missing");
            expect(std::filesystem::exists(abf_output_dir / "abf_pmf.csv"), "ABF PMF output missing");
            expect(std::filesystem::exists(abf_output_dir / "abf_report.md"), "ABF report output missing");
            expect(std::filesystem::exists(abf_output_dir / "abf_summary.json"), "ABF summary output missing");
            expect(std::filesystem::exists(abf_output_dir / "cv_timeseries.csv"), "ABF CV timeseries output missing");
            {
                std::ifstream summary_input(abf_output_dir / "abf_summary.json");
                std::string summary_text{
                    std::istreambuf_iterator<char>(summary_input),
                    std::istreambuf_iterator<char>()};
                expect(summary_text.find("\"occupied_fraction\"") != std::string::npos,
                       "ABF summary missing occupied fraction");
                expect(summary_text.find("\"out_of_range_fraction\"") != std::string::npos,
                       "ABF summary missing out-of-range fraction");
                expect(summary_text.find("\"force_cap_clipped_bins\"") != std::string::npos,
                       "ABF summary missing clipping diagnostics");
                expect(summary_text.find("\"warnings\"") != std::string::npos,
                       "ABF summary missing warnings");
            }
            {
                std::ifstream mean_force_input(abf_output_dir / "abf_mean_force.csv");
                std::string mean_force_header;
                std::getline(mean_force_input, mean_force_header);
                expect(mean_force_header.find("force_variance_kjmol2_per_nm2") != std::string::npos,
                       "ABF mean-force CSV missing variance column");
                expect(mean_force_header.find("converged_enough") != std::string::npos,
                       "ABF mean-force CSV missing convergence flag");
            }
            {
                std::ifstream report_input(abf_output_dir / "abf_report.md");
                std::string report_text{
                    std::istreambuf_iterator<char>(report_input),
                    std::istreambuf_iterator<char>()};
                expect(report_text.find("Boundary coverage warning") != std::string::npos,
                       "ABF report missing boundary coverage warning");
                expect(report_text.find("High out-of-range warning") != std::string::npos,
                       "ABF report missing out-of-range warning");
            }
        }
        {
            const auto write_window_pstat =
                [&](const std::filesystem::path& path,
                    std::size_t window_id,
                    double range_min,
                    double range_max,
                    const std::vector<double>& mean_forces) {
                    hpcmd::io::PstatStorageOptions storage;
                    storage.abf_window_id = window_id;
                    storage.abf_window_count = 2U;
                    storage.abf_window_label = "window_" + std::to_string(window_id);
                    hpcmd::io::PstatWriter writer(
                        path,
                        hpcmd::io::make_pstat_header(
                            analyze_stat_model,
                            hpcmd::io::PstatRole::kSingle,
                            std::nullopt,
                            "smoke",
                            1.0,
                            2,
                            2,
                            std::string(hpcmd::core::kProjectBuildNumber),
                            1,
                            {300.0},
                            "temperature",
                            storage));
                    for (std::size_t bin = 0; bin < mean_forces.size(); ++bin) {
                        const double bin_min = range_min + static_cast<double>(bin) * 0.5;
                        const double bin_max = std::min(range_max, bin_min + 0.5);
                        writer.write_abf_bin_state(
                            hpcmd::io::PstatAbfBinState{
                                0,
                                0,
                                0,
                                4,
                                2,
                                0,
                                0,
                                0.004,
                                300.0,
                                1.0,
                                hpcmd::core::RuntimeCvKind::kChainComAxis,
                                hpcmd::core::BiasKind::kAbf,
                                0,
                                'x',
                                bin,
                                4,
                                mean_forces.size() * 4U,
                                0,
                                mean_forces.size(),
                                window_id,
                                2,
                                0.0,
                                range_min,
                                range_max,
                                0.5,
                                0.5 * (bin_min + bin_max),
                                bin_min,
                                bin_max,
                                mean_forces[bin],
                                0.0,
                                mean_forces[bin],
                                hpcmd::md::ThermoPhase::kProduction,
                            });
                    }
                    writer.write_commit(
                        hpcmd::io::PstatCommitMetadata{
                            0,
                            0,
                            0,
                            0,
                            0,
                            4,
                            2,
                            0.004,
                            0,
                            0,
                            0,
                            300.0,
                            0,
                            hpcmd::io::PstatCommitKind::kFinalClose,
                        },
                        true);
                    writer.close();
                };
            const auto window0_path = analyze_stat_smoke_root / "abf_window0.pstat";
            const auto window1_path = analyze_stat_smoke_root / "abf_window1.pstat";
            write_window_pstat(window0_path, 0U, 0.0, 1.5, {1.0, 2.0, 3.0});
            write_window_pstat(window1_path, 1U, 1.0, 2.5, {3.0, 4.0, 5.0});
            const auto abf_window_manifest = analyze_stat_smoke_root / "abf_windows.csv";
            {
                std::ofstream manifest(abf_window_manifest, std::ios::out | std::ios::trunc);
                manifest << "window_id,label,statistics_path,remd_manifest_path\n";
                manifest << "0,left,abf_window0.pstat,\n";
                manifest << "1,right,abf_window1.pstat,\n";
            }
            hpcmd::analysis::AnalysisOptions window_options;
            window_options.suite = "abf-pmf";
            window_options.abf_window_manifest_path = abf_window_manifest;
            const auto window_output_dir = analyze_stat_smoke_root / "abf_windowed_analysis";
            const auto window_result = hpcmd::analysis::analyze_single_trajectory(
                analyze_stat_model,
                {},
                window_output_dir,
                window_options);
            expect(window_result.replicas == 2U, "Windowed ABF should report two windows");
            expect(std::filesystem::exists(window_output_dir / "abf_window_summary.json"),
                   "Windowed ABF summary output missing");
            expect(std::filesystem::exists(window_output_dir / "abf_window_coverage.csv"),
                   "Windowed ABF coverage output missing");
            expect(std::filesystem::exists(window_output_dir / "abf_window_overlap.csv"),
                   "Windowed ABF overlap output missing");
            {
                std::ifstream summary_input(window_output_dir / "abf_summary.json");
                std::string summary_text{
                    std::istreambuf_iterator<char>(summary_input),
                    std::istreambuf_iterator<char>()};
                expect(summary_text.find("\"stitched\": true") != std::string::npos,
                       "Windowed ABF summary should mark stitched output");
                expect(summary_text.find("\"overlap_bin_count\": 1") != std::string::npos,
                       "Windowed ABF summary overlap count mismatch");
            }
            {
                std::ifstream overlap_input(window_output_dir / "abf_window_overlap.csv");
                std::string overlap_text{
                    std::istreambuf_iterator<char>(overlap_input),
                    std::istreambuf_iterator<char>()};
                expect(overlap_text.find("0,1,1,0,0") != std::string::npos,
                       "Windowed ABF overlap diagnostics mismatch");
            }
            const auto window_states = hpcmd::io::read_pstat_abf_bin_states(window1_path);
            expect(!window_states.empty() && window_states.front().window_id == 1U &&
                       window_states.front().window_count == 2U,
                   "PSTAT ABF window metadata roundtrip mismatch");
        }
        const auto pstat_v1_path = analyze_stat_smoke_root / "stat_v1.pstat";
        {
            hpcmd::io::PstatStorageOptions v1_storage;
            v1_storage.format = hpcmd::core::PstatFormatPreference::kV1;
            v1_storage.compression = hpcmd::core::PstatCompressionCodec::kOff;
            hpcmd::io::PstatWriter writer(
                pstat_v1_path,
                hpcmd::io::make_pstat_header(
                    analyze_stat_model,
                    hpcmd::io::PstatRole::kSingle,
                    std::nullopt,
                    "smoke-v1",
                    1.0,
                    2,
                    2,
                    std::string(hpcmd::core::kProjectBuildNumber),
                    0,
                    {},
                    {},
                    v1_storage));
            writer.write_thermo_sample(thermo_native.front());
            writer.write_reduced_potential_sample(reduced_native.front());
            writer.write_reduced_potential_matrix_block(matrix_native.front());
            writer.write_force_term_sample(force_terms_native.front());
            writer.write_alchemical_sample(alchemical_native.front());
            writer.write_commit(
                hpcmd::io::PstatCommitMetadata{
                    0,
                    1,
                    0,
                    0,
                    0,
                    4,
                    2,
                    0.004,
                    0,
                    0,
                    0,
                    300.0,
                    0,
                    hpcmd::io::PstatCommitKind::kFinalClose,
                },
                true);
            writer.close();
        }
        const auto pstat_v1_inspection = hpcmd::io::inspect_pstat(pstat_v1_path);
        expect(pstat_v1_inspection.header.version == hpcmd::io::kPstatLegacyVersion, "PSTAT v1 version mismatch");
        expect(pstat_v1_inspection.chunk_count == 0U, "PSTAT v1 should not write chunks");
        expect(hpcmd::io::read_pstat_reduced_potentials(pstat_v1_path).size() == 1U, "PSTAT v1 reduced read mismatch");
        expect(
            hpcmd::io::read_pstat_reduced_potential_matrix_blocks(pstat_v1_path).size() == 1U,
            "PSTAT v1 matrix read mismatch");
        expect(hpcmd::io::read_pstat_alchemical_samples(pstat_v1_path).size() == 1U, "PSTAT v1 alchemical read mismatch");
        bool saw_native_resource_performance = false;
        hpcmd::io::for_each_pstat_resource_report(
            analyze_stat_path,
            [&](const hpcmd::io::PstatResourceReportRecord& record) {
                saw_native_resource_performance =
                    saw_native_resource_performance ||
                    record.json.find("\"ns_per_day\"") != std::string::npos;
            });
        expect(saw_native_resource_performance, "PSTAT resource report performance metrics missing");

        const auto fe_smoke_root = unique_smoke_path("out_alchemical_fe_smoke");
        const auto fe_spec_path = fe_smoke_root / "transfer.pfespec";
        const auto fe_output_dir = fe_smoke_root / "analysis";
        auto fe_model = build_minimizable_two_chain_model();
        fe_model.name = "alchemical_fe_smoke";
        fe_model.box.a = {5.0, 0.0, 0.0};
        fe_model.box.b = {0.0, 5.0, 0.0};
        fe_model.box.c = {0.0, 0.0, 5.0};
        std::filesystem::create_directories(fe_smoke_root);
        {
            std::ofstream spec(fe_spec_path);
            spec << "[alchemical]\n";
            spec << "tagged_chain=0\n";
            spec << "mode=separate_box\n";
            spec << "standard_state_molar=1.0\n\n";
            spec << "[restraint]\n";
            spec << "type=com-flat-bottom\n";
            spec << "axis=z\n";
            spec << "k_kjmol_nm2=10.0\n";
            spec << "dense_center_nm=1.0\n";
            spec << "dilute_center_nm=4.0\n";
            spec << "half_width_nm=0.5\n\n";
            spec << "[separate_box]\n";
            spec << "dense_manifest=dense/remd_manifest.json\n";
            spec << "dilute_manifest=dilute/remd_manifest.json\n";
        }
        const auto fe_smoke_config = hpcmd::fe::read_alchemical_spec(fe_spec_path);
        const auto fe_corrections =
            hpcmd::fe::make_alchemical_correction_config(fe_smoke_config, true);
        expect(!fe_corrections.dilute_manifest_path.empty(), "FE correction manifest metadata missing");

        hpcmd::core::RunConfig fe_run_config;
        fe_run_config.md.timestep_fs = 1.0;
        fe_run_config.md.warmup_steps = 0;
        fe_run_config.md.steps_per_iteration = 1;
        fe_run_config.md.checkpoint_interval_steps = 1;
        fe_run_config.remd.replicas = 2;
        fe_run_config.remd.iterations = 4;
        fe_run_config.remd.t_min_k = 300.0;
        fe_run_config.remd.t_max_k = 300.0;
        fe_run_config.remd.ensemble = hpcmd::core::EnsembleKind::kAlchemicalHrex;
        fe_run_config.remd.exchange_mode = hpcmd::core::ExchangeMode::kHamiltonian;
        fe_run_config.alchemical = fe_smoke_config;

        auto write_fe_phase = [&](const std::filesystem::path& phase_dir,
                                  double restraint_kjmol,
                                  double matrix_offset_kjmol) {
            std::filesystem::create_directories(phase_dir);
            const std::vector<double> lambdas{1.0, 0.0};
            const double beta = 1.0 / (hpcmd::remd::kGasConstantKjMolK * 300.0);
            std::vector<std::filesystem::path> stat_paths;
            std::vector<std::filesystem::path> traj_paths;
            std::vector<std::filesystem::path> restart_paths;
            for (std::size_t replica = 0; replica < 2U; ++replica) {
                std::ostringstream replica_name;
                replica_name << "replica_" << std::setw(3) << std::setfill('0') << replica;
                const auto replica_dir = std::filesystem::path(replica_name.str());
                std::filesystem::create_directories(phase_dir / replica_dir);
                stat_paths.push_back(replica_dir / "stat.pstat");
                traj_paths.push_back(replica_dir / "traj.ptraj");
                restart_paths.push_back(replica_dir / "restart.bin");
                hpcmd::io::PstatWriter writer(
                    phase_dir / stat_paths.back(),
                    hpcmd::io::make_pstat_header(
                        fe_model,
                        hpcmd::io::PstatRole::kRemdSlot,
                        replica,
                        "alchemical-fe-smoke",
                        1.0,
                        1,
                        1,
                        std::string(hpcmd::core::kProjectBuildNumber),
                        2,
                        std::vector<double>{300.0, 300.0},
                        hpcmd::remd::kRemdExchangeModeStateSwapVelocityRescale));
                std::size_t sample_index = 0;
                for (std::size_t lambda_index = 0; lambda_index < lambdas.size(); ++lambda_index) {
                    for (std::size_t repeat = 0; repeat < 4U; ++repeat) {
                        const double time_ps =
                            static_cast<double>(replica * 16U + lambda_index * 4U + repeat) * 0.001;
                        writer.write_alchemical_sample(
                            hpcmd::io::PstatAlchemicalSample{
                                replica,
                                replica,
                                replica,
                                sample_index,
                                sample_index,
                                lambda_index,
                                lambda_index,
                                time_ps,
                                300.0,
                                lambdas[lambda_index],
                                lambdas[lambda_index],
                                10.0 + matrix_offset_kjmol + static_cast<double>(lambda_index),
                                1.0,
                                1.0,
                                restraint_kjmol,
                                0.0,
                                -2.0 + static_cast<double>(lambda_index),
                                2,
                                hpcmd::md::ThermoPhase::kProduction,
                            });
                        const double sampled_self = matrix_offset_kjmol + static_cast<double>(repeat) * 0.01;
                        const double cross = sampled_self + 1.0 + static_cast<double>(lambda_index);
                        writer.write_reduced_potential_matrix_block(
                            hpcmd::io::PstatReducedPotentialMatrixBlock{
                                sample_index,
                                sample_index,
                                0,
                                replica,
                                replica,
                                replica,
                                lambda_index,
                                lambda_index,
                                time_ps,
                                300.0,
                                lambdas[lambda_index],
                                {0, 0},
                                {0, 1},
                                {0, 1},
                                {300.0, 300.0},
                                {1.0, 0.0},
                                {beta, beta},
                                {
                                    lambda_index == 0U ? sampled_self : cross,
                                    lambda_index == 0U ? cross : sampled_self,
                                },
                                {
                                    beta * (lambda_index == 0U ? sampled_self : cross),
                                    beta * (lambda_index == 0U ? cross : sampled_self),
                                },
                            });
                        ++sample_index;
                    }
                }
                writer.write_commit(
                    hpcmd::io::PstatCommitMetadata{
                        0,
                        0,
                        0,
                        0,
                        0,
                        sample_index,
                        sample_index,
                        static_cast<double>(sample_index) * 0.001,
                        replica,
                        replica,
                        replica,
                        300.0,
                        writer.previous_commit_offset(),
                        hpcmd::io::PstatCommitKind::kFinalClose,
                    },
                    true);
                writer.close();
            }

            hpcmd::remd::RemdRunResult result;
            result.replicas = 2;
            result.production_steps_completed = 8;
            result.iterations_completed = 8;
            result.final_time_ps = 0.008;
            result.ladder.temperatures_k = {300.0, 300.0};
            result.ladder.beta_mol_per_kj = {beta, beta};
            result.walker_assignment.reset(2);
            for (std::size_t replica = 0; replica < 2U; ++replica) {
                hpcmd::remd::RemdReplicaResult replica_result;
                replica_result.replica_index = replica;
                replica_result.temperature_index = replica;
                replica_result.walker_id = replica;
                replica_result.target_temperature_k = 300.0;
                result.replica_results.push_back(std::move(replica_result));
            }
            hpcmd::remd::RemdOutputFiles files;
            files.trajectory_format = "ptraj";
            files.statistics_format = "pstat";
            files.global_statistics = "remd_global.pstat";
            files.replica_trajectories = traj_paths;
            files.replica_restarts = restart_paths;
            files.replica_statistics = stat_paths;
            hpcmd::remd::write_remd_manifest(
                phase_dir / "remd_manifest.json",
                fe_model,
                fe_run_config,
                result,
                files);
        };
        write_fe_phase(fe_smoke_root / "dense", 0.5, 0.0);
        write_fe_phase(fe_smoke_root / "dilute", 1.5, 0.25);

        hpcmd::analysis::AnalysisOptions fe_options;
        fe_options.suite = "alchemical-fe";
        fe_options.fe_spec_path = fe_spec_path;
        fe_options.cv_blocks = 2;
        fe_options.mbar.bootstraps = 6;
        fe_options.mbar.stride = 1;
        const auto fe_result = hpcmd::analysis::analyze_remd_manifest(
            fe_model,
            fe_smoke_root / "dense" / "remd_manifest.json",
            fe_output_dir,
            fe_options);
        expect(fe_result.remd, "Alchemical FE analysis should report REMD input");
        expect(fe_result.wrote_mbar, "Alchemical FE analysis should use matrix MBAR");
        const std::array<std::filesystem::path, 10U> fe_expected_outputs{{
            "free_energy_summary.json",
            "free_energy_summary.csv",
            "lambda_free_energy.csv",
            "mbar_free_energy.csv",
            "ti_diagnostics.csv",
            "bar_diagnostics.csv",
            "overlap_matrix.csv",
            "phase_correction_summary.json",
            "free_energy_uncertainty.csv",
            "free_energy_methods_report.md",
        }};
        for (const auto& output_name : fe_expected_outputs) {
            expect(std::filesystem::exists(fe_output_dir / output_name), "Alchemical FE output missing");
        }
        {
            std::ifstream ti_input(fe_output_dir / "ti_diagnostics.csv");
            std::string ti_header;
            std::getline(ti_input, ti_header);
            expect(
                ti_header.find("delta_lambda_elec") != std::string::npos &&
                    ti_header.find("delta_lambda_nb") != std::string::npos &&
                    ti_header.find("interval_elec_coupling_delta_g_kjmol") != std::string::npos &&
                    ti_header.find("interval_nb_coupling_delta_g_kjmol") != std::string::npos,
                "Alchemical TI diagnostics should report split-path component contributions");
        }
        std::ifstream fe_summary_input(fe_output_dir / "free_energy_summary.json");
        const std::string fe_summary_text(
            (std::istreambuf_iterator<char>(fe_summary_input)),
            std::istreambuf_iterator<char>());
        auto parse_summary_scalar = [&](std::string_view key) {
            const std::string needle = "\"" + std::string(key) + "\"";
            const auto key_pos = fe_summary_text.find(needle);
            expect(key_pos != std::string::npos, "Alchemical FE summary key missing");
            const auto colon = fe_summary_text.find(':', key_pos);
            expect(colon != std::string::npos, "Alchemical FE summary key malformed");
            return std::stod(fe_summary_text.substr(colon + 1U));
        };
        const double dense_decouple = parse_summary_scalar("dense_decouple_delta_g_kjmol");
        const double dilute_decouple = parse_summary_scalar("dilute_decouple_delta_g_kjmol");
        const double restraint_correction = parse_summary_scalar("restraint_correction_kjmol");
        const double standard_correction = parse_summary_scalar("standard_state_correction_kjmol");
        const double transfer_delta = parse_summary_scalar("dense_to_dilute_delta_g_kjmol");
        const double binding_delta = parse_summary_scalar("dense_binding_delta_g_kjmol");
        expect(
            fe_summary_text.find("\"estimator_primary\": \"mbar_reduced_potential_matrix\"") != std::string::npos,
            "Alchemical FE should select matrix MBAR when matrix coverage is complete");
        expect(std::abs(restraint_correction - 1.0) < 1.0e-12, "Alchemical restraint correction mismatch");
        expect(std::abs(standard_correction) > 1.0e-6, "Alchemical standard-state correction should be nonzero");
        expect(
            std::abs(transfer_delta - (dense_decouple - dilute_decouple + restraint_correction + standard_correction)) <
                1.0e-8,
            "Alchemical dense-to-dilute sign convention mismatch");
        expect(std::abs(binding_delta + transfer_delta) < 1.0e-12, "Alchemical binding dG sign mismatch");
        {
            std::ifstream methods_input(fe_output_dir / "free_energy_methods_report.md");
            const std::string methods_text(
                (std::istreambuf_iterator<char>(methods_input)),
                std::istreambuf_iterator<char>());
            expect(methods_text.find("placeholder") == std::string::npos, "Alchemical methods report should not describe placeholders");
            expect(methods_text.find("Correction terms are active calculations") != std::string::npos, "Alchemical methods report correction wording missing");
        }
        auto run_named_forcefield_fe_smoke = [&](const hpcmd::core::ForcefieldMetadata& metadata,
                                                 std::string_view tag) {
            const auto named_root = fe_smoke_root / ("named_" + std::string(tag));
            const auto named_spec_path = named_root / "transfer.pfespec";
            const auto named_output_dir = named_root / "analysis";
            std::filesystem::create_directories(named_root);
            {
                std::ofstream spec(named_spec_path);
                spec << "[alchemical]\n";
                spec << "tagged_chain=0\n";
                spec << "mode=separate_box\n";
                spec << "standard_state_molar=1.0\n\n";
                spec << "[restraint]\n";
                spec << "type=com-flat-bottom\n";
                spec << "axis=z\n";
                spec << "k_kjmol_nm2=10.0\n";
                spec << "dense_center_nm=1.0\n";
                spec << "dilute_center_nm=4.0\n";
                spec << "half_width_nm=0.5\n\n";
                spec << "[separate_box]\n";
                spec << "dense_manifest=dense/remd_manifest.json\n";
                spec << "dilute_manifest=dilute/remd_manifest.json\n";
            }
            const auto previous_forcefield = fe_model.forcefield;
            const auto previous_name = fe_model.name;
            fe_model.forcefield = metadata;
            fe_model.name = std::string(tag) + "_dense_dilute_fe_smoke";
            write_fe_phase(named_root / "dense", 0.5, 0.0);
            write_fe_phase(named_root / "dilute", 1.5, 0.25);
            std::ifstream manifest_input(named_root / "dense" / "remd_manifest.json");
            const std::string manifest_text(
                (std::istreambuf_iterator<char>(manifest_input)),
                std::istreambuf_iterator<char>());
            expect(manifest_text.find("\"forcefield_id\": \"" + metadata.id + "\"") != std::string::npos,
                   "Named FE manifest forcefield id missing");
            if (!metadata.hash.empty()) {
                expect(manifest_text.find("\"forcefield_hash\": \"" + metadata.hash + "\"") != std::string::npos,
                       "Named FE manifest forcefield hash missing");
            }

            hpcmd::analysis::AnalysisOptions named_options;
            named_options.suite = "alchemical-fe";
            named_options.fe_spec_path = named_spec_path;
            named_options.cv_blocks = 2;
            named_options.mbar.bootstraps = 6;
            named_options.mbar.stride = 1;
            const auto named_result = hpcmd::analysis::analyze_remd_manifest(
                fe_model,
                named_root / "dense" / "remd_manifest.json",
                named_output_dir,
                named_options);
            expect(named_result.remd, "Named forcefield FE analysis should report REMD input");
            expect(named_result.wrote_mbar, "Named forcefield FE analysis should select matrix MBAR");
            std::ifstream summary_input(named_output_dir / "free_energy_summary.json");
            const std::string summary_text(
                (std::istreambuf_iterator<char>(summary_input)),
                std::istreambuf_iterator<char>());
            expect(summary_text.find("\"estimator_primary\": \"mbar_reduced_potential_matrix\"") != std::string::npos,
                   "Named forcefield FE should select matrix MBAR");
            expect(summary_text.find("placeholder") == std::string::npos,
                   "Named forcefield FE summary should not contain placeholder wording");
            {
                std::ifstream ti_input(named_output_dir / "ti_diagnostics.csv");
                std::string ti_header;
                std::getline(ti_input, ti_header);
                expect(ti_header.find("delta_lambda_elec") != std::string::npos &&
                           ti_header.find("delta_lambda_nb") != std::string::npos,
                       "Named forcefield FE TI diagnostics should preserve split-path columns");
            }
            {
                std::ifstream methods_input(named_output_dir / "free_energy_methods_report.md");
                const std::string methods_text(
                    (std::istreambuf_iterator<char>(methods_input)),
                    std::istreambuf_iterator<char>());
                expect(methods_text.find("placeholder") == std::string::npos,
                       "Named forcefield FE methods report should not describe placeholders");
            }
            fe_model.forcefield = previous_forcefield;
            fe_model.name = previous_name;
        };
        run_named_forcefield_fe_smoke(calvados3_builtin.metadata, "calvados3");
        run_named_forcefield_fe_smoke(mpipi2021_builtin.metadata, "mpipi2021");
        {
            const auto bad_spec_path = fe_smoke_root / "bad_missing_transfer.pfespec";
            std::ofstream bad_spec(bad_spec_path);
            bad_spec << "[alchemical]\n";
            bad_spec << "tagged_chain=0\n";
            bad_spec << "standard_state_molar=1.0\n";
            bad_spec.close();
            bool rejected_bad_spec = false;
            try {
                const auto bad_config = hpcmd::fe::read_alchemical_spec(bad_spec_path);
                (void)hpcmd::fe::make_alchemical_correction_config(bad_config, true);
            } catch (const std::exception&) {
                rejected_bad_spec = true;
            }
            expect(rejected_bad_spec, "Missing transfer correction fields should be rejected");
        }
        {
            const auto bad_spec_path = fe_smoke_root / "bad_negative_restraint.pfespec";
            std::ofstream bad_spec(bad_spec_path);
            bad_spec << "[alchemical]\n";
            bad_spec << "tagged_chain=0\n";
            bad_spec << "standard_state_molar=1.0\n\n";
            bad_spec << "[restraint]\n";
            bad_spec << "type=com-flat-bottom\n";
            bad_spec << "axis=z\n";
            bad_spec << "k_kjmol_nm2=-1.0\n";
            bad_spec << "dense_center_nm=1.0\n";
            bad_spec << "dilute_center_nm=4.0\n";
            bad_spec << "half_width_nm=0.5\n\n";
            bad_spec << "[separate_box]\n";
            bad_spec << "dense_manifest=dense/remd_manifest.json\n";
            bad_spec << "dilute_manifest=dilute/remd_manifest.json\n";
            bad_spec.close();
            bool rejected_bad_spec = false;
            try {
                (void)hpcmd::fe::read_alchemical_spec(bad_spec_path);
            } catch (const std::exception&) {
                rejected_bad_spec = true;
            }
            expect(rejected_bad_spec, "Negative restraint force constant should be rejected");
        }

        hpcmd::analysis::AnalysisOptions analyze_stat_options;
        analyze_stat_options.end_time_ps = 0.004;
        analyze_stat_options.dt_ps = 0.003;
        analyze_stat_options.worker_threads = 2;
        const auto analyze_stat_result = hpcmd::analysis::analyze_single_trajectory(
            analyze_stat_model,
            analyze_stat_traj_path,
            analyze_stat_output_dir,
            analyze_stat_options);
        expect(analyze_stat_result.frames == 2, "Analyze single-trajectory time window should select two frames");
        expect(
            std::filesystem::exists(analyze_stat_output_dir / "analysis_diagnostics.json"),
            "Analyze diagnostics output missing");
        expect(
            std::filesystem::exists(analyze_stat_output_dir / "thermo_timeseries.csv"),
            "Analyze thermo timeseries missing");
        expect(
            std::filesystem::exists(analyze_stat_output_dir / "energy_histogram.csv"),
            "Analyze energy histogram missing");
        expect(
            std::filesystem::exists(analyze_stat_output_dir / "temperature_histogram.csv"),
            "Analyze temperature histogram missing");
        expect(
            std::filesystem::exists(analyze_stat_output_dir / "cv_timeseries.csv"),
            "Analyze CV timeseries missing");
        expect(
            std::filesystem::exists(analyze_stat_output_dir / "resource_summary.json"),
            "Analyze resource summary missing");
        expect(
            std::filesystem::exists(analyze_stat_output_dir / "cluster_size_histogram.csv"),
            "Analyze cluster size histogram missing");
        expect(
            std::filesystem::exists(analyze_stat_output_dir / "contact_lifetime_summary.csv"),
            "Analyze contact lifetime summary missing");
        {
            std::ifstream diagnostics_input(analyze_stat_output_dir / "analysis_diagnostics.json");
            std::string diagnostics_text(
                (std::istreambuf_iterator<char>(diagnostics_input)),
                std::istreambuf_iterator<char>());
            expect(
                diagnostics_text.find("\"statistics_available\": true") != std::string::npos,
                "Analyze diagnostics should report statistics availability");
            expect(
                diagnostics_text.find("\"selected_frames\": 2") != std::string::npos,
                "Analyze diagnostics selected frame count mismatch");
            expect(
                diagnostics_text.find("\"filtered_frames\": 1") != std::string::npos,
                "Analyze diagnostics filtered frame count mismatch");
        }
        {
            auto fingerprint_alias_model = build_minimizable_two_chain_model();
            fingerprint_alias_model.name = "analyze_stat_smoke_model";
            fingerprint_alias_model.forcefield.hash += "-metadata-alias";
            const auto fingerprint_alias_output_dir =
                analyze_stat_smoke_root / "analysis_fingerprint_alias";
            auto fingerprint_alias_options = analyze_stat_options;
            fingerprint_alias_options.statistics_path = analyze_stat_path;
            const auto fingerprint_alias_result = hpcmd::analysis::analyze_single_trajectory(
                fingerprint_alias_model,
                analyze_stat_traj_path,
                fingerprint_alias_output_dir,
                fingerprint_alias_options);
            expect(
                fingerprint_alias_result.frames == 2,
                "Analyze should continue when only the native IO model fingerprint differs");
            expect(
                fingerprint_alias_result.warnings >= 2,
                "Analyze should warn for trajectory/statistics fingerprint aliases");
            std::ifstream diagnostics_input(fingerprint_alias_output_dir / "analysis_diagnostics.json");
            std::string diagnostics_text(
                (std::istreambuf_iterator<char>(diagnostics_input)),
                std::istreambuf_iterator<char>());
            expect(
                diagnostics_text.find("model fingerprint mismatch") != std::string::npos,
                "Analyze diagnostics should record fingerprint mismatch warnings");
        }
        {
            std::ifstream thermo_input(analyze_stat_output_dir / "thermo_timeseries.csv");
            std::string line;
            std::size_t lines = 0;
            while (std::getline(thermo_input, line)) {
                ++lines;
            }
            expect(lines == 3, "Analyze thermo timeseries should contain header plus two selected samples");
        }
        {
            std::ifstream cv_input(analyze_stat_output_dir / "cv_timeseries.csv");
            std::string cv_text(
                (std::istreambuf_iterator<char>(cv_input)),
                std::istreambuf_iterator<char>());
            expect(
                cv_text.find("chain-com-axis") != std::string::npos &&
                    cv_text.find("harmonic") != std::string::npos,
                "Analyze CV timeseries should include CV/bias labels");
        }
    }

    {
        const auto pdb_smoke_root = unique_smoke_path("out_ptraj_pdb_smoke");
        std::filesystem::create_directories(pdb_smoke_root);
        auto pdb_model = build_minimizable_two_chain_model();
        pdb_model.name = "pdb_export_smoke";
        pdb_model.box.a = {10.0, 0.0, 0.0};
        pdb_model.box.b = {0.0, 10.0, 0.0};
        pdb_model.box.c = {0.0, 0.0, 10.0};
        pdb_model.chain_count = 1;
        pdb_model.chain_offsets = {0, 2};
        pdb_model.species = {hpcmd::core::ModelSpecies{"pdb_species", "AG"}};
        pdb_model.chain_species = {0};
        pdb_model.particles.resize(2);
        pdb_model.initial_state.resize(2);
        for (std::size_t i = 0; i < pdb_model.initial_state.padded_count; ++i) {
            pdb_model.particles.mass[i] = i < 2 ? 100.0 : 0.0;
            pdb_model.particles.sigma[i] = i < 2 ? 0.6 : 0.0;
            pdb_model.particles.hydropathy[i] = i < 2 ? 0.5 : 0.0;
            pdb_model.particles.charge[i] = 0.0;
            pdb_model.initial_state.x[i] = 0.0;
            pdb_model.initial_state.y[i] = 0.0;
            pdb_model.initial_state.z[i] = 0.0;
            pdb_model.initial_state.vx[i] = 0.0;
            pdb_model.initial_state.vy[i] = 0.0;
            pdb_model.initial_state.vz[i] = 0.0;
        }
        pdb_model.initial_state.x[0] = 9.8;
        pdb_model.initial_state.x[1] = 0.2;

        const auto pdb_traj_path = pdb_smoke_root / "traj.ptraj";
        const auto pdb_output_path = pdb_smoke_root / "traj.pdb";
        const auto pdb_raw_output_path = pdb_smoke_root / "traj_raw.pdb";
        hpcmd::io::PtrajWriter pdb_writer(
            pdb_traj_path,
            hpcmd::io::make_ptraj_header(
                pdb_model,
                hpcmd::io::PtrajRole::kSingle,
                std::nullopt,
                1.0,
                2,
                std::string(hpcmd::core::kProjectBuildNumber)));
        auto pdb_state1 = hpcmd::md::clone_soa_state(pdb_model.initial_state);
        pdb_state1.x[0] = 9.9;
        pdb_state1.x[1] = 0.3;
        auto pdb_state2 = hpcmd::md::clone_soa_state(pdb_model.initial_state);
        pdb_state2.x[0] = 9.7;
        pdb_state2.x[1] = 0.1;
        pdb_writer.write_frame(
            pdb_model.initial_state,
            hpcmd::io::PtrajFrameMetadata{0, "production", 0, 0, 0.0, 0, 0, 0, 300.0});
        pdb_writer.write_frame(
            pdb_state1,
            hpcmd::io::PtrajFrameMetadata{1, "production", 0, 2, 0.002, 0, 0, 0, 300.0});
        pdb_writer.write_frame(
            pdb_state2,
            hpcmd::io::PtrajFrameMetadata{2, "production", 0, 4, 0.004, 0, 0, 0, 300.0});
        pdb_writer.write_commit(
            hpcmd::io::PtrajCommitMetadata{
                0,
                3,
                0,
                4,
                1,
                0.004,
                0,
                0,
                0,
                300.0,
                0,
                hpcmd::io::PtrajCommitKind::kFinalClose,
            },
            true);
        pdb_writer.close();

        const auto pdb_convert = hpcmd::interop::convert_ptraj_to_pdb(
            pdb_model,
            pdb_traj_path,
            pdb_output_path,
            hpcmd::interop::PtrajToPdbOptions{0.0, 0.004, 0.003, hpcmd::core::PbcMode::kWholeWrap});
        expect(pdb_convert.written_frames == 2, "PDB export frame window mismatch");
        expect(pdb_convert.atoms_per_model == 2, "PDB export atom count mismatch");
        std::ifstream pdb_input(pdb_output_path);
        std::string pdb_text{
            std::istreambuf_iterator<char>(pdb_input),
            std::istreambuf_iterator<char>()};
        expect(pdb_text.find("CRYST1") != std::string::npos, "PDB export missing CRYST1");
        expect(pdb_text.find("MODEL     1") != std::string::npos, "PDB export missing MODEL 1");
        expect(pdb_text.find("MODEL     2") != std::string::npos, "PDB export missing MODEL 2");
        expect(pdb_text.find("ALA") != std::string::npos, "PDB export should map residue names");
        expect(pdb_text.find("GLY") != std::string::npos, "PDB export should map second residue name");

        const auto pdb_raw_convert = hpcmd::interop::convert_ptraj_to_pdb(
            pdb_model,
            pdb_traj_path,
            pdb_raw_output_path,
            hpcmd::interop::PtrajToPdbOptions{0.0, 0.0, 0.0, hpcmd::core::PbcMode::kRaw});
        expect(pdb_raw_convert.written_frames == 1, "Raw PDB export frame count mismatch");
        std::ifstream pdb_raw_input(pdb_raw_output_path);
        std::string pdb_raw_text{
            std::istreambuf_iterator<char>(pdb_raw_input),
            std::istreambuf_iterator<char>()};
        expect(pdb_raw_text.find("  98.000") != std::string::npos, "Raw PDB export should keep wrapped coordinate");
        expect(pdb_text.find("  -2.000") != std::string::npos, "Whole-wrap PDB export should reimage chain");
    }

    const auto memory_estimate =
        hpcmd::app::estimate_md_memory_requirements(build_minimizable_two_chain_model(), remd_smoke_config, 3);
    expect(memory_estimate.replicas == 3, "Memory estimate replica count mismatch");
    expect(memory_estimate.per_replica_bytes > 0, "Memory estimate per-replica bytes should be positive");
    expect(memory_estimate.estimated_peak_bytes >= memory_estimate.shared_bytes, "Memory estimate peak mismatch");
    const std::uint64_t two_gib = 2ULL * 1024ULL * 1024ULL * 1024ULL;
    const std::uint64_t sixteen_gib = 16ULL * 1024ULL * 1024ULL * 1024ULL;
    const auto roomy_preflight = hpcmd::app::evaluate_memory_preflight(
        memory_estimate,
        hpcmd::app::SystemMemoryInfo{
            true,
            sixteen_gib,
            two_gib + memory_estimate.estimated_peak_bytes * 2ULL});
    expect(roomy_preflight.can_run, "Memory preflight should pass with roomy system memory");
    const auto tight_preflight = hpcmd::app::evaluate_memory_preflight(
        memory_estimate,
        hpcmd::app::SystemMemoryInfo{
            true,
            sixteen_gib,
            two_gib + memory_estimate.estimated_peak_bytes / 2ULL});
    expect(!tight_preflight.can_run, "Memory preflight should reject tight system memory");
    const auto unknown_preflight = hpcmd::app::evaluate_memory_preflight(
        memory_estimate,
        hpcmd::app::SystemMemoryInfo{});
    expect(unknown_preflight.can_run, "Memory preflight should allow unknown system memory");

    const auto remd_analyze_smoke_root = unique_smoke_path("out_analyze_remd_smoke");
    std::filesystem::create_directories(remd_analyze_smoke_root);
    const auto remd_analyze_manifest_path = remd_analyze_smoke_root / "remd_manifest.json";
    const auto remd_analyze_output_dir = remd_analyze_smoke_root / "analysis";
    const auto remd_analyze_model = build_two_particle_bond_model();
    const auto remd_analyze_ladder = hpcmd::remd::make_geometric_temperature_ladder(remd_accept_config.remd);
    hpcmd::io::PstatWriter remd_analyze_global_stat(
        remd_analyze_smoke_root / "remd_global.pstat",
        hpcmd::io::make_pstat_header(
            remd_analyze_model,
            hpcmd::io::PstatRole::kRemdGlobal,
            std::nullopt,
            "smoke",
            remd_accept_config.md.timestep_fs,
            remd_accept_config.md.checkpoint_interval_steps,
            std::max<std::size_t>(1, remd_accept_config.md.steps_per_iteration),
            std::string(hpcmd::core::kProjectBuildNumber),
            remd_accept_config.remd.replicas,
            remd_analyze_ladder.temperatures_k,
            hpcmd::remd::kRemdExchangeModeStateSwapVelocityRescale));
    std::vector<std::filesystem::path> remd_analyze_traj_rel;
    std::vector<std::filesystem::path> remd_analyze_restart_rel;
    std::vector<std::filesystem::path> remd_analyze_stat_rel;
    std::vector<std::unique_ptr<hpcmd::io::PtrajWriter>> remd_analyze_traj_writers;
    std::vector<std::unique_ptr<hpcmd::io::PstatWriter>> remd_analyze_stat_writers;
    std::vector<hpcmd::io::PtrajFrameMetadata> remd_analyze_latest_metadata(
        remd_accept_config.remd.replicas);
    for (std::size_t replica_index = 0; replica_index < remd_accept_config.remd.replicas; ++replica_index) {
        std::ostringstream replica_dir_name;
        replica_dir_name << "replica_" << std::setw(3) << std::setfill('0') << replica_index;
        const auto replica_dir = std::filesystem::path(replica_dir_name.str());
        std::filesystem::create_directories(remd_analyze_smoke_root / replica_dir);
        const auto traj_rel = replica_dir / "traj.ptraj";
        const auto restart_rel = replica_dir / "restart.bin";
        const auto stat_rel = replica_dir / "stat.pstat";
        remd_analyze_traj_rel.push_back(traj_rel);
        remd_analyze_restart_rel.push_back(restart_rel);
        remd_analyze_stat_rel.push_back(stat_rel);
        const auto header = hpcmd::io::make_ptraj_header(
            remd_analyze_model,
            hpcmd::io::PtrajRole::kRemdSlot,
            replica_index,
            remd_accept_config.md.timestep_fs,
            std::max<std::size_t>(1, remd_accept_config.md.steps_per_iteration),
            std::string(hpcmd::core::kProjectBuildNumber));
        remd_analyze_traj_writers.push_back(
            std::make_unique<hpcmd::io::PtrajWriter>(remd_analyze_smoke_root / traj_rel, header));
        remd_analyze_stat_writers.push_back(
            std::make_unique<hpcmd::io::PstatWriter>(
                remd_analyze_smoke_root / stat_rel,
                hpcmd::io::make_pstat_header(
                    remd_analyze_model,
                    hpcmd::io::PstatRole::kRemdSlot,
                    replica_index,
                    "smoke",
                    remd_accept_config.md.timestep_fs,
                    remd_accept_config.md.checkpoint_interval_steps,
                    std::max<std::size_t>(1, remd_accept_config.md.steps_per_iteration),
                    std::string(hpcmd::core::kProjectBuildNumber),
                    remd_accept_config.remd.replicas,
                    remd_analyze_ladder.temperatures_k,
                    hpcmd::remd::kRemdExchangeModeStateSwapVelocityRescale)));
        remd_analyze_latest_metadata[replica_index] = hpcmd::io::PtrajFrameMetadata{
            0,
            "warmup",
            0,
            0,
            0.0,
            replica_index,
            replica_index,
            replica_index,
            300.0,
        };
    }
    auto write_remd_smoke_sample = [&](const hpcmd::remd::ReplicaThermoSample& sample) {
        remd_analyze_stat_writers.at(sample.replica_index)->write_thermo_sample(
            hpcmd::io::PstatThermoSample{
                sample.replica_index,
                sample.temperature_index,
                sample.walker_id,
                sample.target_temperature_k,
                sample.sample,
            });
        remd_analyze_latest_metadata[sample.replica_index] = hpcmd::io::PtrajFrameMetadata{
            0,
            sample.sample.phase == hpcmd::md::ThermoPhase::kWarmup
                ? "warmup"
                : (sample.sample.phase == hpcmd::md::ThermoPhase::kProduction ? "production" : "initial"),
            sample.sample.iteration,
            sample.sample.step,
            sample.sample.time_ps,
            sample.replica_index,
            sample.temperature_index,
            sample.walker_id,
            sample.target_temperature_k,
        };
    };
    const auto remd_analyze_result = hpcmd::remd::run_remd(
        remd_analyze_model,
        remd_accept_config,
        write_remd_smoke_sample,
        [&](const hpcmd::remd::ExchangeAttempt& attempt) {
            remd_analyze_global_stat.write_exchange_attempt(attempt);
        },
        [&](const hpcmd::core::SoAState& frame_state, std::size_t replica_index, std::size_t step, std::size_t iteration) {
            auto metadata = remd_analyze_latest_metadata.at(replica_index);
            metadata.phase = step < remd_accept_config.md.warmup_steps ? "warmup" : "production";
            metadata.iteration = iteration;
            metadata.step = step;
            metadata.time_ps = static_cast<double>(step) * remd_accept_config.md.timestep_fs * 1.0e-3;
            remd_analyze_traj_writers.at(replica_index)->write_frame(frame_state, metadata);
        });
    for (const auto& replica : remd_analyze_result.replica_results) {
        remd_analyze_traj_writers.at(replica.replica_index)->write_commit(
            hpcmd::io::PtrajCommitMetadata{
                0,
                0,
                remd_analyze_result.warmup_steps_completed,
                remd_analyze_result.production_steps_completed,
                remd_analyze_result.iterations_completed,
                remd_analyze_result.final_time_ps,
                replica.replica_index,
                replica.temperature_index,
                replica.walker_id,
                replica.target_temperature_k,
                remd_analyze_traj_writers.at(replica.replica_index)->previous_commit_offset(),
                hpcmd::io::PtrajCommitKind::kFinalClose,
            },
            true);
        remd_analyze_stat_writers.at(replica.replica_index)->write_commit(
            hpcmd::io::PstatCommitMetadata{
                0,
                0,
                0,
                0,
                remd_analyze_result.warmup_steps_completed,
                remd_analyze_result.production_steps_completed,
                remd_analyze_result.iterations_completed,
                remd_analyze_result.final_time_ps,
                replica.replica_index,
                replica.temperature_index,
                replica.walker_id,
                replica.target_temperature_k,
                remd_analyze_stat_writers.at(replica.replica_index)->previous_commit_offset(),
                hpcmd::io::PstatCommitKind::kFinalClose,
            },
            true);
    }
    for (auto& writer : remd_analyze_traj_writers) {
        writer->close();
    }
    for (auto& writer : remd_analyze_stat_writers) {
        writer->close();
    }
    remd_analyze_global_stat.write_commit(
        hpcmd::io::PstatCommitMetadata{
            0,
            0,
            0,
            0,
            remd_analyze_result.warmup_steps_completed,
            remd_analyze_result.production_steps_completed,
            remd_analyze_result.iterations_completed,
            remd_analyze_result.final_time_ps,
            0,
            0,
            remd_analyze_result.walker_assignment.slot_to_walker().empty()
                ? 0U
                : remd_analyze_result.walker_assignment.slot_to_walker().front(),
            remd_analyze_ladder.temperatures_k.front(),
            remd_analyze_global_stat.previous_commit_offset(),
            hpcmd::io::PstatCommitKind::kFinalClose,
        },
        true);
    remd_analyze_global_stat.close();
    hpcmd::remd::RemdOutputFiles remd_analyze_files;
    remd_analyze_files.trajectory_format = "ptraj";
    remd_analyze_files.statistics_format = "pstat";
    remd_analyze_files.global_statistics = "remd_global.pstat";
    remd_analyze_files.replica_trajectories = remd_analyze_traj_rel;
    remd_analyze_files.replica_restarts = remd_analyze_restart_rel;
    remd_analyze_files.replica_statistics = remd_analyze_stat_rel;
    hpcmd::remd::write_remd_manifest(
        remd_analyze_manifest_path,
        remd_analyze_model,
        remd_accept_config,
        remd_analyze_result,
        remd_analyze_files);
    hpcmd::analysis::AnalysisOptions remd_analyze_options;
    remd_analyze_options.mbar.stride = 2;
    const auto remd_analysis_result = hpcmd::analysis::analyze_remd_manifest(
        remd_analyze_model,
        remd_analyze_manifest_path,
        remd_analyze_output_dir,
        remd_analyze_options);
    expect(remd_analysis_result.remd, "REMD analyze smoke should report REMD");
    expect(
        std::filesystem::exists(remd_analyze_output_dir / "walker_trace.csv"),
        "REMD analyze walker trace missing");
    expect(
        std::filesystem::exists(remd_analyze_output_dir / "walker_cluster_timeseries.csv"),
        "REMD analyze walker cluster timeseries missing");
    expect(
        std::filesystem::exists(remd_analyze_output_dir / "walker_summary.csv"),
        "REMD analyze walker summary missing");
    expect(
        std::filesystem::exists(remd_analyze_output_dir / "exchange_pair_summary.csv"),
        "REMD analyze exchange pair summary missing");
    expect(
        std::filesystem::exists(remd_analyze_output_dir / "chain_rg_summary.csv"),
        "REMD analyze chain Rg summary missing");
    expect(
        std::filesystem::exists(remd_analyze_output_dir / "chain_contact_probability.csv"),
        "REMD analyze chain contact probability missing");
    expect(
        std::filesystem::exists(remd_analyze_output_dir / "analysis_diagnostics.json"),
        "REMD analyze diagnostics missing");
    expect(
        std::filesystem::exists(remd_analyze_output_dir / "cluster_size_histogram.csv"),
        "REMD analyze cluster histogram missing");
    expect(
        std::filesystem::exists(remd_analyze_output_dir / "contact_lifetime_summary.csv"),
        "REMD analyze contact lifetime summary missing");
    expect(
        std::filesystem::exists(remd_analyze_output_dir / "cold_thermo_timeseries.csv"),
        "REMD analyze cold thermo timeseries missing");
    expect(
        std::filesystem::exists(remd_analyze_output_dir / "exchange_acceptance_window.csv"),
        "REMD analyze exchange acceptance window missing");
    expect(
        std::filesystem::exists(remd_analyze_output_dir / "slot_visit_matrix.csv"),
        "REMD analyze slot visit matrix missing");
    expect(
        std::filesystem::exists(remd_analyze_output_dir / "walker_roundtrip_summary.csv"),
        "REMD analyze walker roundtrip summary missing");
    expect(
        std::filesystem::exists(remd_analyze_output_dir / "analysis_manifest.json"),
        "REMD analyze manifest output missing");
    expect(
        std::filesystem::exists(remd_analyze_output_dir / "methods_report.json"),
        "REMD analyze methods JSON output missing");
    expect(
        std::filesystem::exists(remd_analyze_output_dir / "methods_report.md"),
        "REMD analyze methods Markdown output missing");
    expect(
        std::filesystem::exists(remd_analyze_output_dir / "convergence_summary.csv"),
        "REMD analyze convergence summary missing");
    expect(
        std::filesystem::exists(remd_analyze_output_dir / "uncertainty_summary.csv"),
        "REMD analyze uncertainty summary missing");
    {
        std::ifstream walker_trace_input(remd_analyze_output_dir / "walker_trace.csv");
        std::string walker_trace_text(
            (std::istreambuf_iterator<char>(walker_trace_input)),
            std::istreambuf_iterator<char>());
        expect(
            walker_trace_text.find("walker_id,phase,iteration") != std::string::npos,
            "REMD analyze walker trace header missing");
    }
    {
        std::ifstream exchange_pair_input(remd_analyze_output_dir / "exchange_pair_summary.csv");
        std::string exchange_pair_text(
            (std::istreambuf_iterator<char>(exchange_pair_input)),
            std::istreambuf_iterator<char>());
        expect(
            exchange_pair_text.find("acceptance_fraction") != std::string::npos,
            "REMD analyze exchange summary header missing");
        expect(
            exchange_pair_text.find(",2,2,1") != std::string::npos,
            "REMD analyze exchange summary should contain accepted swaps");
    }
    {
        std::ifstream cluster_input(remd_analyze_output_dir / "cluster_timeseries.csv");
        std::string cluster_header;
        std::getline(cluster_input, cluster_header);
        expect(cluster_header.find("system_rg_nm") != std::string::npos, "REMD analyze cluster header missing system_rg_nm");
        expect(cluster_header.find("contacting_chain_pairs") != std::string::npos, "REMD analyze cluster header missing contact columns");
        expect(cluster_header.find("largest_cluster_beads") != std::string::npos, "REMD analyze cluster header missing largest_cluster_beads");
        expect(cluster_header.find("second_largest_cluster_fraction") != std::string::npos, "REMD analyze cluster header missing second_largest_cluster_fraction");
    }
    {
        std::ifstream cold_input(remd_analyze_output_dir / "cold_trace_cluster_timeseries.csv");
        std::string cold_header;
        std::getline(cold_input, cold_header);
        expect(cold_header.find("dense_chain_number_density_nm3") != std::string::npos, "REMD cold trace header missing concentration columns");
    }
    {
        std::ifstream exchange_window_input(remd_analyze_output_dir / "exchange_acceptance_window.csv");
        std::string exchange_window_text(
            (std::istreambuf_iterator<char>(exchange_window_input)),
            std::istreambuf_iterator<char>());
        expect(
            exchange_window_text.find("window_start_iteration") != std::string::npos,
            "REMD analyze exchange window header missing");
    }
    {
        std::ifstream mbar_input(remd_analyze_output_dir / "mbar_diagnostics.json");
        std::string mbar_text(
            (std::istreambuf_iterator<char>(mbar_input)),
            std::istreambuf_iterator<char>());
        expect(
            mbar_text.find("\"sample_counts\": [2, 2]") != std::string::npos,
            "REMD analyze MBAR stride selection mismatch");
    }
    const auto remd_thermo_only_output_dir = smoke_output_path("out_remd_thermo_only_analysis");
    std::filesystem::remove(remd_analyze_smoke_root / "remd_global.pstat");
    for (const auto& trajectory : remd_analyze_traj_rel) {
        std::filesystem::remove(remd_analyze_smoke_root / trajectory);
    }
    hpcmd::analysis::AnalysisOptions remd_thermo_only_options;
    remd_thermo_only_options.thermo_only = true;
    remd_thermo_only_options.cv_blocks = 2;
    remd_thermo_only_options.mbar.target_points = 4;
    remd_thermo_only_options.mbar.stride = 1;
    remd_thermo_only_options.mbar.max_iterations = 300;
    remd_thermo_only_options.mbar.tolerance = 1.0e-9;
    remd_thermo_only_options.mbar.acceleration_depth = 3;
    const auto remd_thermo_only_result = hpcmd::analysis::analyze_remd_manifest(
        remd_analyze_model,
        remd_analyze_manifest_path,
        remd_thermo_only_output_dir,
        remd_thermo_only_options);
    expect(remd_thermo_only_result.remd, "Thermo-only REMD analyze should report REMD");
    expect(remd_thermo_only_result.wrote_mbar, "Thermo-only REMD analyze should write MBAR");
    expect(
        std::filesystem::exists(remd_thermo_only_output_dir / "direct_cv_by_temperature.csv"),
        "Thermo-only direct Cv output missing");
    expect(
        std::filesystem::exists(remd_thermo_only_output_dir / "block_cv_by_temperature.csv"),
        "Thermo-only block Cv output missing");
    expect(
        std::filesystem::exists(remd_thermo_only_output_dir / "mbar_block_cv.dat"),
        "Thermo-only MBAR block Cv output missing");
    expect(
        std::filesystem::exists(remd_thermo_only_output_dir / "cv_analysis_summary.json"),
        "Thermo-only Cv summary output missing");

    const auto restart_path = smoke_output_path("out_restart_smoke") / "restart.bin";
    std::filesystem::remove(restart_path);
    const auto restart_model = build_two_particle_bond_model();
    hpcmd::core::RunConfig restart_config;
    restart_config.md.timestep_fs = 1.0;
    restart_config.md.collision_rate_ps = 2.0;
    hpcmd::io::RestartMetadata restart_metadata;
    restart_metadata.warmup_steps_completed = 4;
    restart_metadata.production_steps_completed = 8;
    restart_metadata.iterations_completed = 1;
    restart_metadata.target_warmup_steps = 16;
    restart_metadata.steps_per_iteration = 8;
    restart_metadata.time_ps = 0.012;
    restart_metadata.temperature_k = 300.0;
    restart_metadata.target_temperature_k = 305.0;
    restart_metadata.rng_state = 1234U;
    restart_metadata.rng_stream = 5678U;
    hpcmd::io::write_restart_file(
        restart_path,
        restart_model,
        restart_config,
        restart_model.initial_state,
        restart_metadata);
    expect(std::filesystem::exists(restart_path), "Restart file was not created");
    std::ifstream restart_file(restart_path, std::ios::binary);
    std::array<char, 8> restart_magic{};
    restart_file.read(restart_magic.data(), static_cast<std::streamsize>(restart_magic.size()));
    expect(
        std::string_view(restart_magic.data(), restart_magic.size()) == std::string_view("PRSTv001"),
        "Restart magic mismatch");
    const auto loaded_restart = hpcmd::io::read_restart_file(restart_path, restart_model);
    expect(loaded_restart.metadata.warmup_steps_completed == 4, "Restart warmup load mismatch");
    expect(loaded_restart.metadata.production_steps_completed == 8, "Restart production load mismatch");
    expect(loaded_restart.metadata.iterations_completed == 1, "Restart iteration load mismatch");
    expect(loaded_restart.metadata.target_warmup_steps == 16, "Restart target warmup load mismatch");
    expect(loaded_restart.metadata.steps_per_iteration == 8, "Restart stride load mismatch");
    expect(std::abs(loaded_restart.metadata.target_temperature_k - 305.0) < 1.0e-12, "Restart target temperature load mismatch");
    expect(std::abs(loaded_restart.state.x[1] - restart_model.initial_state.x[1]) < 1.0e-12, "Restart state load mismatch");

    const auto openmm_smoke_root =
        smoke_output_path("out_openmm_bridge_smoke") /
        ("case_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const auto openmm_export_dir = openmm_smoke_root / "export";
    const auto openmm_model_path = openmm_smoke_root / "model" / "openmm_smoke.pmodel";
    std::filesystem::create_directories(openmm_export_dir);
    {
        std::ofstream meta(openmm_export_dir / "openmm_export.meta");
        meta << "format=PROMETHEUS_OPENMM_EXPORT\n";
        meta << "name=openmm_bond_smoke\n";
        meta << "chain_count=1\n";
        meta << "particle_count=2\n";
        meta << "bond_count=1\n";
        meta << "box_a=5,0,0\n";
        meta << "box_b=0,5,0\n";
        meta << "box_c=0,0,5\n";
    }
    {
        std::ofstream particles(openmm_export_dir / "particles.csv");
        particles << "index,chain,mass,sigma,hydropathy,charge,x,y,z\n";
        particles << "0,0,100,0.6,0.5,0,0,0,0\n";
        particles << "1,0,100,0.6,0.5,0,1.1,0,0\n";
    }
    {
        std::ofstream bonds(openmm_export_dir / "bonds.csv");
        bonds << "i,j,k,r0\n";
        bonds << "0,1,100,1\n";
    }
    {
        std::ofstream reference(openmm_export_dir / hpcmd::interop::kOpenMmReferenceFileName);
        reference << "term,value_kjmol\n";
        reference << "bond,0.5\n";
        reference << "hps,0\n";
        reference << "debye,0\n";
        reference << "potential,0.5\n";
    }
    const auto openmm_convert = hpcmd::interop::convert_openmm_export(
        openmm_export_dir,
        openmm_model_path);
    expect(openmm_convert.particles == 2, "OpenMM convert particle count mismatch");
    expect(openmm_convert.reference_written, "OpenMM convert should write reference energy");
    expect(std::filesystem::exists(openmm_model_path), "OpenMM convert model file missing");
    expect(
        std::filesystem::exists(hpcmd::io::default_model_json_path(openmm_model_path)),
        "OpenMM convert JSON sidecar missing");
    const auto openmm_model =
        hpcmd::io::load_model_from_path(openmm_model_path, run_config.runtime);
    expect(openmm_model.name == "openmm_bond_smoke", "OpenMM converted model name mismatch");
    expect(
        std::abs(openmm_model.initial_state.x[1] - 1.1) < 1.0e-12,
        "OpenMM convert should preserve double-precision particle positions");
    const auto openmm_validation = hpcmd::interop::validate_openmm_reference(
        openmm_model,
        openmm_convert.reference_path);
    expect(openmm_validation.ok, "OpenMM energy validation should pass");
    expect(openmm_validation.max_abs_diff_kjmol < 1.0e-6, "OpenMM validation diff mismatch");
    {
        std::ofstream particles(openmm_export_dir / "particles.csv");
        particles << "index,chain,mass,sigma,hydropathy,charge,x,y,z,type_id,type_name\n";
        particles << "0,0,131.2,0,0,0,0,0,0,0,M\n";
        particles << "1,0,131.2,0,0,0,1.1,0,0,20,M:inaccessible\n";
    }
    hpcmd::interop::OpenMmConvertOptions mpipi_convert_options;
    mpipi_convert_options.source_forcefield_path = "mpipi2021";
    const auto openmm_mpipi_model_path = openmm_smoke_root / "model" / "openmm_mpipi2021.pmodel";
    (void)hpcmd::interop::convert_openmm_export(
        openmm_export_dir,
        openmm_mpipi_model_path,
        mpipi_convert_options);
    const auto openmm_mpipi_model =
        hpcmd::io::load_model_from_path(openmm_mpipi_model_path, run_config.runtime);
    expect(openmm_mpipi_model.forcefield.pair_parameters.size() == 820U,
           "OpenMM Mpipi convert should preserve built-in pair table");
    expect(openmm_mpipi_model.particles.type_id == std::vector<std::uint32_t>({0U, 20U}),
           "OpenMM Mpipi convert should preserve explicit type IDs");

    auto minimizable_model = build_minimizable_two_chain_model();
    const auto before_minimize =
        hpcmd::md::compute_scaffold_forces(minimizable_model, minimizable_model.initial_state);
    hpcmd::core::MdConfig minimizer_config;
    minimizer_config.minimize_steps = 32;
    minimizer_config.minimize_max_displacement_nm = 0.01;
    minimizer_config.minimize_force_tolerance = 100.0;
    const auto minimizer_result = hpcmd::md::run_steepest_descent_minimizer(
        minimizable_model,
        minimizable_model.initial_state,
        minimizer_config);
    const auto after_minimize =
        hpcmd::md::compute_scaffold_forces(minimizable_model, minimizable_model.initial_state);
    expect(minimizer_result.steps_completed > 0, "Minimizer should take at least one accepted step");
    expect(
        after_minimize.potential_energy_kjmol < before_minimize.potential_energy_kjmol,
        "Minimizer should lower potential energy");
    expect(
        after_minimize.max_force_norm <= before_minimize.max_force_norm,
        "Minimizer should not increase max force norm");
    auto fire_model = build_minimizable_two_chain_model();
    const auto before_fire =
        hpcmd::md::compute_scaffold_forces(fire_model, fire_model.initial_state);
    hpcmd::core::MdConfig fire_config = minimizer_config;
    fire_config.minimizer = hpcmd::core::MinimizerKind::kFire;
    fire_config.timestep_fs = 1.0;
    fire_config.minimize_steps = 64;
    const auto fire_result = hpcmd::md::run_energy_minimizer(
        fire_model,
        fire_model.initial_state,
        fire_config,
        hpcmd::md::host_preferred_kernel_dispatch(),
        2);
    const auto after_fire =
        hpcmd::md::compute_scaffold_forces(fire_model, fire_model.initial_state);
    expect(fire_result.steps_completed > 0, "FIRE minimizer should take at least one accepted step");
    expect(
        after_fire.potential_energy_kjmol <= before_fire.potential_energy_kjmol,
        "FIRE minimizer should not increase potential energy");

    hpcmd::core::RunConfig preview_config;
    preview_config.runtime.worker_threads = 1;
    preview_config.runtime.threads_per_replica = 1;
    preview_config.runtime.seed = 1234ULL;
    preview_config.md.timestep_fs = 1.0;
    preview_config.md.collision_rate_ps = 1.0;
    preview_config.md.minimize_steps = 8;
    preview_config.md.minimize_force_tolerance = 0.1;
    preview_config.md.warmup_steps = 16;
    preview_config.md.steps_per_iteration = 16;
    preview_config.remd.replicas = 1;
    preview_config.remd.t_min_k = 300.0;
    preview_config.remd.t_max_k = 300.0;
    preview_config.remd.iterations = 2;

    std::size_t preview_samples = 0;
    const auto preview_result = hpcmd::md::run_single_replica_bond_preview(
        build_two_particle_bond_model(),
        preview_config,
        [&](const hpcmd::md::ThermoSample& sample) {
            expect(std::isfinite(sample.total_energy_kjmol), "Preview total energy is not finite");
            expect(std::isfinite(sample.hps_potential_kjmol), "Preview HPS energy is not finite");
            expect(std::isfinite(sample.debye_potential_kjmol), "Preview Debye energy is not finite");
            ++preview_samples;
        });
    expect(preview_result.minimization.steps_completed > 0, "Preview minimizer should execute");
    expect(preview_result.steps_completed == 16, "Preview step count mismatch");
    expect(preview_samples >= 2, "Preview should emit at least initial and final samples");
    expect(std::isfinite(preview_result.final.temperature_k), "Preview temperature is not finite");

    std::size_t production_samples = 0;
    std::size_t trajectory_frames = 0;
    const auto production_result = hpcmd::md::run_single_replica_md(
        build_two_particle_bond_model(),
        preview_config,
        [&](const hpcmd::md::ThermoSample& sample) {
            expect(std::isfinite(sample.total_energy_kjmol), "Production total energy is not finite");
            ++production_samples;
        },
        [&](const hpcmd::core::SoAState&, std::size_t, std::size_t) {
            ++trajectory_frames;
        });
    expect(production_result.warmup_steps_completed == 16, "Production warmup step count mismatch");
    expect(production_result.iterations_completed == 2, "Production iteration count mismatch");
    expect(production_result.production_steps_completed == 32, "Production step count mismatch");
    expect(production_result.trajectory_frames_written == trajectory_frames, "Trajectory frame accounting mismatch");
    expect(trajectory_frames == 3, "Production runner should emit warmup-start + 2 iteration frames");
    expect(production_samples >= 4, "Production runner should emit thermo samples");
    expect(std::filesystem::exists(dcd_path), "DCD smoke file should still exist");

    hpcmd::core::RunConfig parallel_single_config = preview_config;
    parallel_single_config.runtime.worker_threads = 2;
    parallel_single_config.runtime.threads_per_replica = 2;
    parallel_single_config.md.minimize_steps = 0;
    parallel_single_config.md.warmup_steps = 4;
    parallel_single_config.md.steps_per_iteration = 4;
    parallel_single_config.remd.iterations = 1;
    const auto parallel_single_result = hpcmd::md::run_single_replica_md(
        build_two_particle_bond_model(),
        parallel_single_config);
    expect(
        parallel_single_result.warmup_steps_completed == 4,
        "Team-parallel single-replica warmup step count mismatch");
    expect(
        parallel_single_result.production_steps_completed == 4,
        "Team-parallel single-replica production step count mismatch");
    expect(
        std::isfinite(parallel_single_result.final.total_energy_kjmol),
        "Team-parallel single-replica total energy is not finite");

    hpcmd::core::RunConfig nve_config = preview_config;
    nve_config.md.integrator = hpcmd::core::IntegratorKind::kVelocityVerletNve;
    nve_config.md.timestep_fs = 0.1;
    nve_config.md.minimize_steps = 0;
    nve_config.md.warmup_steps = 0;
    nve_config.md.steps_per_iteration = 20;
    nve_config.remd.iterations = 5;
    const auto nve_result = hpcmd::md::run_single_replica_md(
        build_two_particle_bond_model(),
        nve_config);
    expect(
        std::abs(nve_result.final.total_energy_kjmol - nve_result.initial.total_energy_kjmol) < 1.0e-3,
        "NVE velocity-Verlet energy drift regression failed");

    hpcmd::core::RunConfig deterministic_a = preview_config;
    deterministic_a.md.integrator = hpcmd::core::IntegratorKind::kDeterministicNvt;
    deterministic_a.md.minimize_steps = 0;
    deterministic_a.md.warmup_steps = 0;
    deterministic_a.md.steps_per_iteration = 4;
    deterministic_a.remd.iterations = 2;
    deterministic_a.runtime.seed = 11ULL;
    // The integrator itself must not use the RNG; the Maxwell-Boltzmann start would.
    deterministic_a.md.initial_velocities = hpcmd::core::InitialVelocityKind::kZero;
    hpcmd::core::RunConfig deterministic_b = deterministic_a;
    deterministic_b.runtime.seed = 999ULL;
    const auto deterministic_result_a = hpcmd::md::run_single_replica_md(
        build_two_particle_bond_model(),
        deterministic_a);
    const auto deterministic_result_b = hpcmd::md::run_single_replica_md(
        build_two_particle_bond_model(),
        deterministic_b);
    expect(
        std::abs(deterministic_result_a.final_state.x[0] - deterministic_result_b.final_state.x[0]) < 1.0e-12,
        "Deterministic NVT should not depend on RNG seed for positions");
    expect(
        std::abs(deterministic_result_a.final_state.vx[1] - deterministic_result_b.final_state.vx[1]) < 1.0e-12,
        "Deterministic NVT should not depend on RNG seed for velocities");
    expect(
        std::isfinite(deterministic_result_a.final.temperature_k),
        "Deterministic NVT final temperature should be finite");

    {
        // Maxwell-Boltzmann start: exact kinetic temperature, no COM momentum, equipartition
        // across masses, Gaussian components, and a deterministic stream per (seed, slot).
        constexpr std::size_t kParticles = 20000;
        constexpr double kTemperature = 310.0;
        constexpr double kR = 0.00831446261815324;
        hpcmd::core::Model mb_model;
        mb_model.particles.resize(kParticles + 1U);
        mb_model.initial_state.resize(kParticles + 1U);
        for (std::size_t particle = 0; particle < mb_model.particles.padded_count; ++particle) {
            mb_model.particles.mass[particle] = 0.0;
        }
        for (std::size_t particle = 0; particle < kParticles; ++particle) {
            mb_model.particles.mass[particle] = particle % 2U == 0U ? 57.05 : 186.2;
        }
        // The last particle is massless and must stay at rest.
        const auto draw = [&](double temperature, std::uint64_t seed, std::size_t slot) {
            auto drawn = hpcmd::md::clone_soa_state(mb_model.initial_state);
            hpcmd::md::assign_maxwell_boltzmann_velocities(mb_model, drawn, temperature, seed, slot);
            return drawn;
        };
        const auto mb_state = draw(kTemperature, 20260629ULL, 3U);
        const auto& dispatch = hpcmd::md::host_preferred_kernel_dispatch();
        const double reported_t = dispatch.compute_temperature(mb_model, mb_state);
        expect(std::abs(reported_t - kTemperature) < 1.0e-9 * kTemperature,
               "Maxwell-Boltzmann draw must hit the target kinetic temperature");
        double px = 0.0;
        double py = 0.0;
        double pz = 0.0;
        std::array<double, 2> class_ke{};
        std::array<double, 3> m2{};
        std::array<double, 3> m4{};
        for (std::size_t particle = 0; particle < kParticles; ++particle) {
            const double mass = mb_model.particles.mass[particle];
            const std::array<double, 3> v{mb_state.vx[particle], mb_state.vy[particle], mb_state.vz[particle]};
            px += mass * v[0];
            py += mass * v[1];
            pz += mass * v[2];
            class_ke[particle % 2U] += mass * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            for (std::size_t axis = 0; axis < 3U; ++axis) {
                const double reduced = mass * v[axis] * v[axis] / (kR * kTemperature);
                m2[axis] += reduced;
                m4[axis] += reduced * reduced;
            }
        }
        const double momentum_scale = std::sqrt(kR * kTemperature * 186.2) * static_cast<double>(kParticles);
        expect(std::abs(px) + std::abs(py) + std::abs(pz) < 1.0e-12 * momentum_scale,
               "Maxwell-Boltzmann draw must remove the COM momentum");
        expect(mb_state.vx[kParticles] == 0.0 && mb_state.vy[kParticles] == 0.0 && mb_state.vz[kParticles] == 0.0,
               "Maxwell-Boltzmann draw must leave massless particles at rest");
        const double per_class = 0.5 * static_cast<double>(kParticles);
        for (std::size_t mass_class = 0; mass_class < 2U; ++mass_class) {
            // <m v^2> = 3 kT per bead for light and heavy beads alike (sd ~0.8% here).
            const double ratio = class_ke[mass_class] / (3.0 * kR * kTemperature * per_class);
            expect(std::abs(ratio - 1.0) < 0.05, "Maxwell-Boltzmann draw violates equipartition across masses");
        }
        // Rescaling to 3N degrees of freedom puts the massless bead's share on the others.
        const double expected_second =
            static_cast<double>(mb_model.particle_count()) / static_cast<double>(kParticles);
        for (std::size_t axis = 0; axis < 3U; ++axis) {
            const double second = m2[axis] / static_cast<double>(kParticles);
            const double kurtosis = (m4[axis] / static_cast<double>(kParticles)) / (second * second);
            expect(std::abs(second - expected_second) < 0.05, "Maxwell-Boltzmann component variance mismatch");
            // Gaussian components have kurtosis 3 (sd ~0.07 here); a uniform draw gives 1.8.
            expect(std::abs(kurtosis - 3.0) < 0.35, "Maxwell-Boltzmann components are not Gaussian");
        }
        const auto same = draw(kTemperature, 20260629ULL, 3U);
        const auto other_slot = draw(kTemperature, 20260629ULL, 4U);
        const auto other_seed = draw(kTemperature, 20260630ULL, 3U);
        bool identical = true;
        for (std::size_t particle = 0; particle < kParticles; ++particle) {
            identical = identical && same.vx[particle] == mb_state.vx[particle] &&
                same.vy[particle] == mb_state.vy[particle] && same.vz[particle] == mb_state.vz[particle];
        }
        expect(identical, "Maxwell-Boltzmann draw must be deterministic for a seed and slot");
        expect(other_slot.vx[0] != mb_state.vx[0] && other_seed.vx[0] != mb_state.vx[0],
               "Maxwell-Boltzmann draw must differ across slots and seeds");
        const auto cold = draw(0.0, 20260629ULL, 3U);
        expect(dispatch.compute_temperature(mb_model, cold) == 0.0,
               "Maxwell-Boltzmann draw at 0 K must give zero velocities");

        // Runners draw at the target temperature on a new run and keep the 0 K start on request.
        hpcmd::core::RunConfig mb_single = preview_config;
        mb_single.md.minimize_steps = 0;
        mb_single.md.warmup_steps = 0;
        mb_single.md.steps_per_iteration = 1;
        mb_single.remd.iterations = 1;
        const auto mb_single_result = hpcmd::md::run_single_replica_md(build_two_particle_bond_model(), mb_single);
        expect(std::abs(mb_single_result.initial.temperature_k - mb_single.remd.t_min_k) < 1.0e-9,
               "Single run must start at the target temperature");
        mb_single.md.initial_velocities = hpcmd::core::InitialVelocityKind::kZero;
        const auto zero_single_result = hpcmd::md::run_single_replica_md(build_two_particle_bond_model(), mb_single);
        expect(zero_single_result.initial.temperature_k == 0.0,
               "-initial-velocities=zero must start the single run at 0 K");

        hpcmd::core::RunConfig mb_remd = mb_single;
        mb_remd.md.initial_velocities = hpcmd::core::InitialVelocityKind::kMaxwellBoltzmann;
        mb_remd.runtime.worker_threads = 3;
        mb_remd.remd.replicas = 3;
        mb_remd.remd.t_min_k = 290.0;
        mb_remd.remd.t_max_k = 370.0;
        std::size_t initial_slot_samples = 0;
        (void)hpcmd::remd::run_remd(
            build_two_particle_bond_model(),
            mb_remd,
            [&](const hpcmd::remd::ReplicaThermoSample& sample) {
                if (sample.sample.phase != hpcmd::md::ThermoPhase::kInitial) {
                    return;
                }
                ++initial_slot_samples;
                expect(std::abs(sample.sample.temperature_k - sample.target_temperature_k) < 1.0e-9,
                       "Each REMD slot must start at its own target temperature");
            });
        expect(initial_slot_samples == 3U, "REMD initial slot sample count mismatch");
    }

    {
        // -warmup-collision-rate-ps: an ideal gas started at 0 K with near-zero production
        // friction only reaches its target temperature when warmup uses a strong thermostat.
        constexpr std::size_t kGasSide = 10;
        constexpr double kSpacingNm = 3.0;
        const auto build_gas = []() {
            hpcmd::core::Model gas;
            gas.name = "ideal_gas";
            const double box_nm = kSpacingNm * static_cast<double>(kGasSide);
            gas.box.a = {box_nm, 0.0, 0.0};
            gas.box.b = {0.0, box_nm, 0.0};
            gas.box.c = {0.0, 0.0, box_nm};
            const std::size_t count = kGasSide * kGasSide * kGasSide;
            gas.chain_count = count;
            for (std::size_t chain = 0; chain <= count; ++chain) {
                gas.chain_offsets.push_back(chain);
            }
            gas.particles.resize(count);
            gas.initial_state.resize(count);
            for (std::size_t particle = 0; particle < gas.particles.padded_count; ++particle) {
                const bool real = particle < count;
                gas.particles.mass[particle] = real ? 100.0 : 0.0;
                gas.particles.sigma[particle] = 0.0;
                gas.particles.hydropathy[particle] = 0.0;
                gas.particles.charge[particle] = 0.0;
                gas.initial_state.x[particle] = real ? kSpacingNm * static_cast<double>(particle % kGasSide) : 0.0;
                gas.initial_state.y[particle] =
                    real ? kSpacingNm * static_cast<double>((particle / kGasSide) % kGasSide) : 0.0;
                gas.initial_state.z[particle] =
                    real ? kSpacingNm * static_cast<double>(particle / (kGasSide * kGasSide)) : 0.0;
                gas.initial_state.vx[particle] = 0.0;
                gas.initial_state.vy[particle] = 0.0;
                gas.initial_state.vz[particle] = 0.0;
            }
            return gas;
        };
        hpcmd::core::RunConfig gas_config = preview_config;
        gas_config.md.initial_velocities = hpcmd::core::InitialVelocityKind::kZero;
        gas_config.md.minimize_steps = 0;
        gas_config.md.timestep_fs = 10.0;
        gas_config.md.collision_rate_ps = 0.001;
        gas_config.md.warmup_steps = 200;
        gas_config.md.steps_per_iteration = 10;
        gas_config.remd.iterations = 1;
        const auto slow = hpcmd::md::run_single_replica_md(build_gas(), gas_config);
        expect(slow.post_warmup.temperature_k < 10.0,
               "Weak friction alone should leave the 0 K gas cold after 2 ps");
        gas_config.md.warmup_collision_rate_ps = 50.0;
        const auto strong = hpcmd::md::run_single_replica_md(build_gas(), gas_config);
        // 1000 particles: kinetic temperature fluctuates by ~2.6%.
        expect(std::abs(strong.post_warmup.temperature_k - gas_config.remd.t_min_k) <
                   0.15 * gas_config.remd.t_min_k,
               "Warmup friction must thermalize the single run before production");
        expect(std::abs(strong.final.temperature_k - strong.post_warmup.temperature_k) <
                   0.1 * gas_config.remd.t_min_k,
               "Production must switch back to the weak friction");

        hpcmd::core::RunConfig gas_remd = gas_config;
        gas_remd.runtime.worker_threads = 2;
        gas_remd.remd.replicas = 2;
        gas_remd.remd.t_min_k = 290.0;
        gas_remd.remd.t_max_k = 370.0;
        std::size_t warm_slot_samples = 0;
        (void)hpcmd::remd::run_remd(
            build_gas(),
            gas_remd,
            [&](const hpcmd::remd::ReplicaThermoSample& sample) {
                if (sample.sample.phase != hpcmd::md::ThermoPhase::kWarmup) {
                    return;
                }
                ++warm_slot_samples;
                expect(std::abs(sample.sample.temperature_k - sample.target_temperature_k) <
                           0.15 * sample.target_temperature_k,
                       "Warmup friction must thermalize every REMD slot");
            });
        expect(warm_slot_samples == 2U, "REMD warmup slot sample count mismatch");
        char gas_arg0[] = "prometheus";
        char gas_arg1[] = "-warmup-collision-rate-ps";
        char gas_arg2[] = "2.5";
        char* gas_argv[] = {gas_arg0, gas_arg1, gas_arg2};
        hpcmd::app::Arguments gas_arguments;
        expect(gas_arguments.parse_arguments(3, gas_argv) == 0, "Argument parser failed for warmup friction");
        const auto gas_run_config = gas_arguments.make_run_config();
        expect(gas_run_config.md.warmup_collision_rate_ps == 2.5 &&
                   hpcmd::core::warmup_collision_rate_ps(gas_run_config.md) == 2.5,
               "-warmup-collision-rate-ps parser mismatch");
    }

    hpcmd::core::RunConfig full_resume_config = preview_config;
    full_resume_config.md.warmup_steps = 8;
    full_resume_config.md.steps_per_iteration = 4;
    full_resume_config.remd.iterations = 4;
    full_resume_config.md.minimize_steps = 4;

    hpcmd::core::RunConfig partial_resume_config = full_resume_config;
    partial_resume_config.remd.iterations = 2;

    const auto uninterrupted = hpcmd::md::run_single_replica_md(
        build_two_particle_bond_model(),
        full_resume_config);

    const auto partial = hpcmd::md::run_single_replica_md(
        build_two_particle_bond_model(),
        partial_resume_config);

    const auto resume_restart_path = smoke_output_path("out_resume_smoke") / "restart.bin";
    std::filesystem::remove(resume_restart_path);
    hpcmd::io::RestartMetadata resume_restart_metadata;
    resume_restart_metadata.warmup_steps_completed = partial.warmup_steps_completed;
    resume_restart_metadata.production_steps_completed = partial.production_steps_completed;
    resume_restart_metadata.iterations_completed = partial.iterations_completed;
    resume_restart_metadata.time_ps = partial.final_time_ps;
    resume_restart_metadata.temperature_k = partial.final.temperature_k;
    resume_restart_metadata.rng_state = partial.final_rng_state;
    resume_restart_metadata.rng_stream = partial.final_rng_stream;
    hpcmd::io::write_restart_file(
        resume_restart_path,
        build_two_particle_bond_model(),
        partial_resume_config,
        partial.final_state,
        resume_restart_metadata);

    auto resumed_payload =
        hpcmd::io::read_restart_file(resume_restart_path, build_two_particle_bond_model());
    hpcmd::md::SingleReplicaContinuationState continuation;
    continuation.state = std::move(resumed_payload.state);
    continuation.warmup_steps_completed = resumed_payload.metadata.warmup_steps_completed;
    continuation.production_steps_completed = resumed_payload.metadata.production_steps_completed;
    continuation.iterations_completed = resumed_payload.metadata.iterations_completed;
    continuation.time_ps = resumed_payload.metadata.time_ps;
    continuation.rng_state = resumed_payload.metadata.rng_state;
    continuation.rng_stream = resumed_payload.metadata.rng_stream;

    const auto resumed = hpcmd::md::resume_single_replica_md(
        build_two_particle_bond_model(),
        full_resume_config,
        continuation);
    expect(resumed.iterations_completed == uninterrupted.iterations_completed, "Resume iteration count mismatch");
    expect(resumed.production_steps_completed == uninterrupted.production_steps_completed, "Resume production steps mismatch");
    expect(std::abs(resumed.final_time_ps - uninterrupted.final_time_ps) < 1.0e-12, "Resume time mismatch");
    expect(resumed.final_rng_state == uninterrupted.final_rng_state, "Resume RNG state mismatch");
    expect(resumed.final_rng_stream == uninterrupted.final_rng_stream, "Resume RNG stream mismatch");
    expect(std::abs(resumed.final_state.x[0] - uninterrupted.final_state.x[0]) < 1.0e-12, "Resume final x[0] mismatch");
    expect(std::abs(resumed.final_state.x[1] - uninterrupted.final_state.x[1]) < 1.0e-12, "Resume final x[1] mismatch");
    expect(std::abs(resumed.final_state.vx[0] - uninterrupted.final_state.vx[0]) < 1.0e-12, "Resume final vx[0] mismatch");
    expect(std::abs(resumed.final_state.vx[1] - uninterrupted.final_state.vx[1]) < 1.0e-12, "Resume final vx[1] mismatch");

    hpcmd::core::RunConfig checkpoint_resume_config = full_resume_config;
    checkpoint_resume_config.md.checkpoint_interval_steps = 10;
    hpcmd::md::SingleReplicaContinuationState checkpoint_continuation;
    bool captured_single_checkpoint = false;
    (void)hpcmd::md::run_single_replica_md(
        build_two_particle_bond_model(),
        checkpoint_resume_config,
        {},
        {},
        [&](const hpcmd::md::SingleReplicaCheckpointView& checkpoint) {
            if (captured_single_checkpoint || checkpoint.production_steps_completed == 0) {
                return;
            }
            captured_single_checkpoint = true;
            checkpoint_continuation.state = hpcmd::md::clone_soa_state(*checkpoint.state);
            checkpoint_continuation.warmup_steps_completed = checkpoint.warmup_steps_completed;
            checkpoint_continuation.production_steps_completed = checkpoint.production_steps_completed;
            checkpoint_continuation.iterations_completed = checkpoint.iterations_completed;
            checkpoint_continuation.time_ps = checkpoint.time_ps;
            checkpoint_continuation.rng_state = checkpoint.rng_state;
            checkpoint_continuation.rng_stream = checkpoint.rng_stream;
        });
    expect(captured_single_checkpoint, "Single-replica checkpoint callback did not fire");
    expect(checkpoint_continuation.production_steps_completed == 2, "Single-replica checkpoint step mismatch");
    expect(checkpoint_continuation.iterations_completed == 0, "Single-replica mid-iteration checkpoint iteration mismatch");
    const auto resumed_from_checkpoint = hpcmd::md::resume_single_replica_md(
        build_two_particle_bond_model(),
        checkpoint_resume_config,
        checkpoint_continuation);
    const auto uninterrupted_from_checkpoint = hpcmd::md::run_single_replica_md(
        build_two_particle_bond_model(),
        checkpoint_resume_config);
    expect(
        resumed_from_checkpoint.production_steps_completed == uninterrupted_from_checkpoint.production_steps_completed,
        "Single-replica checkpoint resume production mismatch");
    expect(
        resumed_from_checkpoint.iterations_completed == uninterrupted_from_checkpoint.iterations_completed,
        "Single-replica checkpoint resume iteration mismatch");
    expect(
        resumed_from_checkpoint.final_rng_state == uninterrupted_from_checkpoint.final_rng_state,
        "Single-replica checkpoint resume RNG state mismatch");
    expect(
        resumed_from_checkpoint.final_rng_stream == uninterrupted_from_checkpoint.final_rng_stream,
        "Single-replica checkpoint resume RNG stream mismatch");
    expect(
        std::abs(resumed_from_checkpoint.final_state.x[0] - uninterrupted_from_checkpoint.final_state.x[0]) < 1.0e-12,
        "Single-replica checkpoint resume final x[0] mismatch");
    expect(
        std::abs(resumed_from_checkpoint.final_state.vx[1] - uninterrupted_from_checkpoint.final_state.vx[1]) < 1.0e-12,
        "Single-replica checkpoint resume final vx[1] mismatch");

    hpcmd::core::RunConfig remd_checkpoint_config = remd_smoke_config;
    remd_checkpoint_config.remd.iterations = 2;
    remd_checkpoint_config.md.steps_per_iteration = 4;
    remd_checkpoint_config.md.warmup_steps = 2;
    remd_checkpoint_config.md.checkpoint_interval_steps = 5;
    const auto uninterrupted_remd_checkpoint = hpcmd::remd::run_remd(
        build_two_particle_bond_model(),
        remd_checkpoint_config);
    hpcmd::remd::RemdContinuationState remd_checkpoint_continuation;
    bool captured_remd_checkpoint = false;
    (void)hpcmd::remd::run_remd(
        build_two_particle_bond_model(),
        remd_checkpoint_config,
        {},
        {},
        {},
        [&](const hpcmd::remd::RemdCheckpointView& checkpoint) {
            if (captured_remd_checkpoint || checkpoint.production_steps_completed == 0) {
                return;
            }
            captured_remd_checkpoint = true;
            remd_checkpoint_continuation.warmup_steps_completed = checkpoint.warmup_steps_completed;
            remd_checkpoint_continuation.production_steps_completed = checkpoint.production_steps_completed;
            remd_checkpoint_continuation.iterations_completed = checkpoint.iterations_completed;
            remd_checkpoint_continuation.time_ps = checkpoint.time_ps;
            remd_checkpoint_continuation.exchange_rng_state = checkpoint.exchange_rng_state;
            remd_checkpoint_continuation.exchange_rng_stream = checkpoint.exchange_rng_stream;
            remd_checkpoint_continuation.slot_to_walker = checkpoint.slot_to_walker;
            remd_checkpoint_continuation.walker_to_slot = checkpoint.walker_to_slot;
            remd_checkpoint_continuation.replicas.clear();
            remd_checkpoint_continuation.replicas.reserve(checkpoint.replicas.size());
            for (const auto& replica : checkpoint.replicas) {
                hpcmd::remd::RemdReplicaContinuationState continuation_state;
                continuation_state.replica_index = replica.replica_index;
                continuation_state.temperature_index = replica.temperature_index;
                continuation_state.walker_id = replica.walker_id;
                continuation_state.target_temperature_k = replica.target_temperature_k;
                continuation_state.state = hpcmd::md::clone_soa_state(*replica.state);
                continuation_state.rng_state = replica.rng_state;
                continuation_state.rng_stream = replica.rng_stream;
                remd_checkpoint_continuation.replicas.push_back(std::move(continuation_state));
            }
        });
    expect(captured_remd_checkpoint, "REMD checkpoint callback did not fire");
    expect(remd_checkpoint_continuation.production_steps_completed == 3, "REMD checkpoint step mismatch");
    expect(remd_checkpoint_continuation.iterations_completed == 0, "REMD mid-iteration checkpoint iteration mismatch");
    const auto resumed_remd_from_checkpoint = hpcmd::remd::resume_remd(
        build_two_particle_bond_model(),
        remd_checkpoint_config,
        remd_checkpoint_continuation);
    expect(
        resumed_remd_from_checkpoint.production_steps_completed ==
            uninterrupted_remd_checkpoint.production_steps_completed,
        "REMD checkpoint resume production mismatch");
    expect(
        resumed_remd_from_checkpoint.iterations_completed ==
            uninterrupted_remd_checkpoint.iterations_completed,
        "REMD checkpoint resume iteration mismatch");
    expect(
        resumed_remd_from_checkpoint.exchange_rng_state ==
            uninterrupted_remd_checkpoint.exchange_rng_state,
        "REMD checkpoint resume exchange RNG state mismatch");
    expect(
        resumed_remd_from_checkpoint.exchange_rng_stream ==
            uninterrupted_remd_checkpoint.exchange_rng_stream,
        "REMD checkpoint resume exchange RNG stream mismatch");
    for (std::size_t replica_index = 0; replica_index < remd_checkpoint_config.remd.replicas; ++replica_index) {
        expect(
            resumed_remd_from_checkpoint.walker_assignment.walker_for_slot(replica_index) ==
                uninterrupted_remd_checkpoint.walker_assignment.walker_for_slot(replica_index),
            "REMD checkpoint resume walker assignment mismatch");
        expect(
            std::abs(
                resumed_remd_from_checkpoint.replica_results[replica_index].final_state.x[0] -
                uninterrupted_remd_checkpoint.replica_results[replica_index].final_state.x[0]) < 1.0e-12,
            "REMD checkpoint resume final x[0] mismatch");
        expect(
            std::abs(
                resumed_remd_from_checkpoint.replica_results[replica_index].final_state.vx[1] -
                uninterrupted_remd_checkpoint.replica_results[replica_index].final_state.vx[1]) < 1.0e-12,
            "REMD checkpoint resume final vx[1] mismatch");
    }
    {
        // With no warmup steps in the call (warmup 0, or a resume from the warmup-end
        // checkpoint), the initial sample is the only sample of that step.
        hpcmd::core::RunConfig warmup_edge_config = remd_checkpoint_config;
        warmup_edge_config.md.checkpoint_interval_steps = 2;
        std::vector<std::vector<std::size_t>> steps_by_slot(warmup_edge_config.remd.replicas);
        const auto record_step = [&](const hpcmd::remd::ReplicaThermoSample& sample) {
            steps_by_slot.at(sample.replica_index).push_back(sample.sample.step);
        };

        hpcmd::remd::RemdContinuationState warmup_end;
        bool captured_warmup_end = false;
        (void)hpcmd::remd::run_remd(
            build_two_particle_bond_model(),
            warmup_edge_config,
            {},
            {},
            {},
            [&](const hpcmd::remd::RemdCheckpointView& checkpoint) {
                if (captured_warmup_end) {
                    return;
                }
                captured_warmup_end = true;
                warmup_end.warmup_steps_completed = checkpoint.warmup_steps_completed;
                warmup_end.production_steps_completed = checkpoint.production_steps_completed;
                warmup_end.iterations_completed = checkpoint.iterations_completed;
                warmup_end.time_ps = checkpoint.time_ps;
                warmup_end.exchange_rng_state = checkpoint.exchange_rng_state;
                warmup_end.exchange_rng_stream = checkpoint.exchange_rng_stream;
                warmup_end.slot_to_walker = checkpoint.slot_to_walker;
                warmup_end.walker_to_slot = checkpoint.walker_to_slot;
                for (const auto& replica : checkpoint.replicas) {
                    hpcmd::remd::RemdReplicaContinuationState continuation_state;
                    continuation_state.replica_index = replica.replica_index;
                    continuation_state.temperature_index = replica.temperature_index;
                    continuation_state.walker_id = replica.walker_id;
                    continuation_state.target_temperature_k = replica.target_temperature_k;
                    continuation_state.state = hpcmd::md::clone_soa_state(*replica.state);
                    continuation_state.rng_state = replica.rng_state;
                    continuation_state.rng_stream = replica.rng_stream;
                    warmup_end.replicas.push_back(std::move(continuation_state));
                }
            });
        expect(
            captured_warmup_end && warmup_end.warmup_steps_completed == 2 &&
                warmup_end.production_steps_completed == 0,
            "REMD warmup-end checkpoint was not captured");
        (void)hpcmd::remd::resume_remd(build_two_particle_bond_model(), warmup_edge_config, warmup_end, record_step);
        for (const auto& steps : steps_by_slot) {
            expect(steps == std::vector<std::size_t>{2, 6, 10}, "REMD warmup-end resume sample steps mismatch");
        }

        warmup_edge_config.md.warmup_steps = 0;
        steps_by_slot.assign(warmup_edge_config.remd.replicas, {});
        (void)hpcmd::remd::run_remd(build_two_particle_bond_model(), warmup_edge_config, record_step);
        for (const auto& steps : steps_by_slot) {
            expect(steps == std::vector<std::size_t>{0, 4, 8}, "REMD run without warmup sample steps mismatch");
        }
    }
    return 0;
}
