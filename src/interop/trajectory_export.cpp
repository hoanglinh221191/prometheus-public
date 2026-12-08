#include "hpcmd/interop/trajectory_export.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>

#include "hpcmd/io/ptraj.hpp"

namespace hpcmd::interop {
namespace {

[[nodiscard]] bool is_orthorhombic_for_pdb(const hpcmd::core::Box& box) noexcept {
    return hpcmd::core::is_orthorhombic_box(box);
}

[[nodiscard]] std::string residue_name_for_code(char residue_code) {
    switch (static_cast<unsigned char>(std::toupper(static_cast<unsigned char>(residue_code)))) {
        case 'A': return "ALA";
        case 'C': return "CYS";
        case 'D': return "ASP";
        case 'E': return "GLU";
        case 'F': return "PHE";
        case 'G': return "GLY";
        case 'H': return "HIS";
        case 'I': return "ILE";
        case 'K': return "LYS";
        case 'L': return "LEU";
        case 'M': return "MET";
        case 'N': return "ASN";
        case 'P': return "PRO";
        case 'Q': return "GLN";
        case 'R': return "ARG";
        case 'S': return "SER";
        case 'T': return "THR";
        case 'V': return "VAL";
        case 'W': return "TRP";
        case 'Y': return "TYR";
        default:
            return "UNK";
    }
}

[[nodiscard]] char chain_id_for_index(std::size_t chain_index) {
    static constexpr std::string_view kBase62 =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    if (chain_index >= kBase62.size()) {
        throw std::runtime_error("PDB export supports at most 62 chains in v1.");
    }
    return kBase62[chain_index];
}

[[nodiscard]] std::string residue_name_for_particle(
    const hpcmd::core::Model& model,
    std::size_t chain_index,
    std::size_t local_residue_index) {
    if (chain_index < model.chain_species.size()) {
        const std::size_t species_index = model.chain_species[chain_index];
        if (species_index < model.species.size()) {
            const std::string& sequence = model.species[species_index].sequence;
            if (local_residue_index < sequence.size()) {
                return residue_name_for_code(sequence[local_residue_index]);
            }
        }
    }
    return "UNK";
}

void write_cryst1(std::ofstream& output, const hpcmd::core::Box& box) {
    const auto lengths = hpcmd::core::orthorhombic_box_lengths(box);
    char buffer[128];
    std::snprintf(
        buffer,
        sizeof(buffer),
        "CRYST1%9.3f%9.3f%9.3f%7.2f%7.2f%7.2f P 1           1\n",
        lengths.x * 10.0,
        lengths.y * 10.0,
        lengths.z * 10.0,
        90.0,
        90.0,
        90.0);
    output << buffer;
}

void write_atom_line(
    std::ofstream& output,
    int serial,
    const std::string& residue_name,
    char chain_id,
    int residue_index,
    double x_angstrom,
    double y_angstrom,
    double z_angstrom) {
    char buffer[128];
    std::snprintf(
        buffer,
        sizeof(buffer),
        "ATOM  %5d  %-3s %-3s %c%4d    %8.3f%8.3f%8.3f  1.00  0.00           C\n",
        serial,
        "CA",
        residue_name.c_str(),
        chain_id,
        residue_index,
        x_angstrom,
        y_angstrom,
        z_angstrom);
    output << buffer;
}

void write_ter_line(
    std::ofstream& output,
    int serial,
    const std::string& residue_name,
    char chain_id,
    int residue_index) {
    char buffer[128];
    std::snprintf(
        buffer,
        sizeof(buffer),
        "TER   %5d      %-3s %c%4d\n",
        serial,
        residue_name.c_str(),
        chain_id,
        residue_index);
    output << buffer;
}

}  // namespace

PtrajToPdbResult convert_ptraj_to_pdb(
    const hpcmd::core::Model& model,
    const std::filesystem::path& trajectory_path,
    const std::filesystem::path& output_path,
    const PtrajToPdbOptions& options) {
    if (!hpcmd::io::is_ptraj_path(trajectory_path)) {
        throw std::runtime_error("Trajectory export to PDB requires a .ptraj input.");
    }
    if (options.dt_ps < 0.0) {
        throw std::runtime_error("-dt must be >= 0.");
    }
    if (options.end_ps >= 0.0 && options.end_ps < options.begin_ps) {
        throw std::runtime_error("-e must be >= -b for PDB export.");
    }
    if (!is_orthorhombic_for_pdb(model.box)) {
        throw std::runtime_error("PDB export requires an orthorhombic/cubic box for CRYST1.");
    }

    std::filesystem::create_directories(output_path.parent_path().empty() ? std::filesystem::path(".") : output_path.parent_path());
    std::ofstream output(output_path, std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        throw std::runtime_error("Unable to open PDB output: " + output_path.string());
    }

    output << "REMARK   1 PROMETHEUS PTRAJ TO PDB EXPORT\n";
    output << "REMARK   1 PBC_MODE " << hpcmd::core::pbc_mode_name(options.pbc_mode) << '\n';
    write_cryst1(output, model.box);

    PtrajToPdbResult result;
    result.output_path = output_path;
    result.atoms_per_model = model.particle_count();

    bool have_last_written_time = false;
    double last_written_time_ps = 0.0;
    std::size_t model_serial = 0;
    hpcmd::io::read_ptraj_frames(
        trajectory_path,
        [&](const hpcmd::io::PtrajFrameMetadata& metadata,
            const std::vector<float>& x,
            const std::vector<float>& y,
            const std::vector<float>& z,
            const std::vector<float>&,
            const std::vector<float>&,
            const std::vector<float>&) {
            ++result.scanned_frames;
            if (metadata.time_ps < options.begin_ps) {
                return;
            }
            if (options.end_ps >= 0.0 && metadata.time_ps > options.end_ps) {
                return;
            }
            if (options.dt_ps > 0.0 && have_last_written_time &&
                metadata.time_ps + 1.0e-12 < last_written_time_ps + options.dt_ps) {
                return;
            }

            std::vector<float> px = x;
            std::vector<float> py = y;
            std::vector<float> pz = z;
            hpcmd::core::apply_postprocess_pbc(model, options.pbc_mode, px, py, pz);

            ++model_serial;
            output << "MODEL     " << model_serial << '\n';
            int atom_serial = 1;
            for (std::size_t chain_index = 0; chain_index < model.chain_count; ++chain_index) {
                const char chain_id = chain_id_for_index(chain_index);
                const std::size_t chain_begin = model.chain_offsets[chain_index];
                const std::size_t chain_end = model.chain_offsets[chain_index + 1];
                for (std::size_t particle = chain_begin; particle < chain_end; ++particle) {
                    const std::size_t local_index = particle - chain_begin;
                    write_atom_line(
                        output,
                        atom_serial++,
                        residue_name_for_particle(model, chain_index, local_index),
                        chain_id,
                        static_cast<int>(local_index + 1),
                        static_cast<double>(px[particle]) * 10.0,
                        static_cast<double>(py[particle]) * 10.0,
                        static_cast<double>(pz[particle]) * 10.0);
                }
                write_ter_line(
                    output,
                    atom_serial++,
                    residue_name_for_particle(model, chain_index, chain_end - chain_begin == 0 ? 0 : chain_end - chain_begin - 1),
                    chain_id,
                    static_cast<int>(chain_end - chain_begin));
            }
            output << "ENDMDL\n";

            ++result.written_frames;
            last_written_time_ps = metadata.time_ps;
            have_last_written_time = true;
        });

    if (result.written_frames == 0) {
        throw std::runtime_error("No trajectory frames matched the requested PDB export window.");
    }

    output << "END\n";
    if (!output) {
        throw std::runtime_error("Failed while writing PDB output: " + output_path.string());
    }
    return result;
}

}  // namespace hpcmd::interop
