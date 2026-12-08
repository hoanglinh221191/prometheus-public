#include "hpcmd/init/structure_builder.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "hpcmd/core/sha256.hpp"

namespace hpcmd::init {
namespace {

using hpcmd::core::BondKind;
using hpcmd::core::Vec3d;

struct PdbAtom {
    std::string name{};
    std::string element{};
    Vec3d position_nm{};
};

struct PdbResidue {
    std::string name{};
    std::string identifier{};
    char code = 'X';
    std::vector<PdbAtom> atoms{};
};

struct PdbChain {
    std::string label{};
    std::vector<PdbResidue> residues{};
};

[[nodiscard]] std::string trim(std::string value) {
    auto not_space = [](unsigned char ch) { return std::isspace(ch) == 0; };
    value.erase(value.begin(), std::find_if(value.begin(), value.end(), not_space));
    value.erase(std::find_if(value.rbegin(), value.rend(), not_space).base(), value.end());
    return value;
}

[[nodiscard]] std::string uppercase(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
        return static_cast<char>(std::toupper(ch));
    });
    return value;
}

[[nodiscard]] double norm_sq(const Vec3d& value) {
    return value.x * value.x + value.y * value.y + value.z * value.z;
}

[[nodiscard]] Vec3d subtract(const Vec3d& lhs, const Vec3d& rhs) {
    return Vec3d{lhs.x - rhs.x, lhs.y - rhs.y, lhs.z - rhs.z};
}

[[nodiscard]] double distance(const Vec3d& lhs, const Vec3d& rhs) {
    return std::sqrt(norm_sq(subtract(lhs, rhs)));
}

[[nodiscard]] char residue_code(std::string name) {
    name = uppercase(trim(std::move(name)));
    static const std::unordered_map<std::string, char> codes{
        {"ALA", 'A'}, {"ARG", 'R'}, {"ASN", 'N'}, {"ASP", 'D'},
        {"CYS", 'C'}, {"GLN", 'Q'}, {"GLU", 'E'}, {"GLY", 'G'},
        {"HIS", 'H'}, {"HSD", 'H'}, {"HSE", 'H'}, {"HSP", 'H'},
        {"ILE", 'I'}, {"LEU", 'L'}, {"LYS", 'K'}, {"MET", 'M'},
        {"MSE", 'M'}, {"PHE", 'F'}, {"PRO", 'P'}, {"SER", 'S'},
        {"THR", 'T'}, {"TRP", 'W'}, {"TYR", 'Y'}, {"VAL", 'V'},
        {"ASH", 'D'}, {"GLH", 'E'}, {"CYX", 'C'},
    };
    const auto found = codes.find(name);
    return found == codes.end() ? 'X' : found->second;
}

[[nodiscard]] double atomic_mass(std::string element, std::string_view atom_name) {
    element = uppercase(trim(std::move(element)));
    if (element.empty()) {
        for (const char ch : atom_name) {
            if (std::isalpha(static_cast<unsigned char>(ch)) != 0) {
                element.assign(1, static_cast<char>(std::toupper(static_cast<unsigned char>(ch))));
                break;
            }
        }
    }
    static const std::unordered_map<std::string, double> masses{
        {"H", 1.008}, {"C", 12.011}, {"N", 14.007}, {"O", 15.999},
        {"P", 30.973761998}, {"S", 32.06}, {"SE", 78.971},
        {"MG", 24.305}, {"ZN", 65.38}, {"FE", 55.845},
    };
    const auto found = masses.find(element);
    if (found == masses.end()) {
        throw std::runtime_error("Unsupported PDB element in structured init: " + element);
    }
    return found->second;
}

[[nodiscard]] std::string read_text_file(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input.is_open()) {
        throw std::runtime_error("Unable to open structured init PDB: " + path.string());
    }
    return std::string(
        std::istreambuf_iterator<char>(input),
        std::istreambuf_iterator<char>());
}

[[nodiscard]] std::vector<PdbChain> parse_pdb(const std::string& text) {
    std::vector<PdbChain> chains;
    std::map<std::string, std::size_t> chain_index;
    std::vector<std::map<std::string, std::size_t>> residue_indices;
    std::istringstream input(text);
    std::string line;
    std::size_t line_number = 0;
    bool saw_model_record = false;
    bool inside_first_model = true;
    while (std::getline(input, line)) {
        ++line_number;
        if (line.size() < 6U) {
            continue;
        }
        const std::string record = uppercase(trim(line.substr(0, 6)));
        if (record == "MODEL") {
            if (saw_model_record) {
                break;
            }
            saw_model_record = true;
            inside_first_model = true;
            continue;
        }
        if (record == "ENDMDL" && saw_model_record) {
            break;
        }
        if (!inside_first_model) {
            continue;
        }
        if (record != "ATOM" && record != "HETATM") {
            continue;
        }
        if (line.size() < 54U) {
            throw std::runtime_error(
                "Structured init PDB ATOM record is truncated at line " +
                std::to_string(line_number) + ".");
        }
        const char altloc = line.size() > 16U ? line[16] : ' ';
        if (altloc != ' ' && altloc != 'A') {
            continue;
        }
        const std::string residue_name = uppercase(trim(line.substr(17, 3)));
        const char code = residue_code(residue_name);
        if (code == 'X') {
            continue;
        }
        std::string chain_label = line.size() > 21U ? trim(line.substr(21, 1)) : std::string{};
        if (chain_label.empty()) {
            chain_label = "_";
        }
        const std::string residue_identifier =
            trim(line.substr(22, 4)) + (line.size() > 26U ? trim(line.substr(26, 1)) : std::string{});
        if (residue_identifier.empty()) {
            throw std::runtime_error(
                "Structured init PDB residue identifier is empty at line " +
                std::to_string(line_number) + ".");
        }

        std::size_t selected_chain = 0;
        const auto chain_found = chain_index.find(chain_label);
        if (chain_found == chain_index.end()) {
            selected_chain = chains.size();
            chain_index.emplace(chain_label, selected_chain);
            chains.push_back(PdbChain{chain_label, {}});
            residue_indices.emplace_back();
        } else {
            selected_chain = chain_found->second;
        }

        auto& residue_map = residue_indices[selected_chain];
        std::size_t selected_residue = 0;
        const auto residue_found = residue_map.find(residue_identifier);
        if (residue_found == residue_map.end()) {
            selected_residue = chains[selected_chain].residues.size();
            residue_map.emplace(residue_identifier, selected_residue);
            chains[selected_chain].residues.push_back(
                PdbResidue{residue_name, residue_identifier, code, {}});
        } else {
            selected_residue = residue_found->second;
            if (chains[selected_chain].residues[selected_residue].name != residue_name) {
                throw std::runtime_error(
                    "Structured init PDB reuses a residue identifier with a different name.");
            }
        }

        PdbAtom atom;
        atom.name = uppercase(trim(line.substr(12, 4)));
        if (atom.name.empty()) {
            throw std::runtime_error(
                "Structured init PDB atom name is empty at line " +
                std::to_string(line_number) + ".");
        }
        atom.position_nm = Vec3d{
            0.1 * std::stod(line.substr(30, 8)),
            0.1 * std::stod(line.substr(38, 8)),
            0.1 * std::stod(line.substr(46, 8)),
        };
        if (!std::isfinite(atom.position_nm.x) || !std::isfinite(atom.position_nm.y) ||
            !std::isfinite(atom.position_nm.z)) {
            throw std::runtime_error(
                "Structured init PDB coordinate is non-finite at line " +
                std::to_string(line_number) + ".");
        }
        if (line.size() >= 78U) {
            atom.element = uppercase(trim(line.substr(76, 2)));
        }
        (void)atomic_mass(atom.element, atom.name);
        auto& residue_atoms = chains[selected_chain].residues[selected_residue].atoms;
        const auto duplicate = std::find_if(
            residue_atoms.begin(), residue_atoms.end(), [&](const PdbAtom& existing) {
                return existing.name == atom.name;
            });
        if (duplicate != residue_atoms.end()) {
            throw std::runtime_error(
                "Structured init PDB contains duplicate atom name " + atom.name +
                " for chain " + chain_label + " residue " + residue_identifier + ".");
        }
        residue_atoms.push_back(std::move(atom));
    }
    if (chains.empty()) {
        throw std::runtime_error("Structured init PDB contains no supported protein ATOM records.");
    }
    return chains;
}

[[nodiscard]] Vec3d residue_center_of_mass(const PdbResidue& residue) {
    Vec3d center{};
    double total_mass = 0.0;
    for (const auto& atom : residue.atoms) {
        const double mass = atomic_mass(atom.element, atom.name);
        center.x += mass * atom.position_nm.x;
        center.y += mass * atom.position_nm.y;
        center.z += mass * atom.position_nm.z;
        total_mass += mass;
    }
    if (total_mass <= 0.0) {
        throw std::runtime_error("Structured init cannot compute a residue center of mass.");
    }
    center.x /= total_mass;
    center.y /= total_mass;
    center.z /= total_mass;
    return center;
}

[[nodiscard]] Vec3d residue_ca(const PdbResidue& residue) {
    const auto found = std::find_if(residue.atoms.begin(), residue.atoms.end(), [](const PdbAtom& atom) {
        return atom.name == "CA";
    });
    if (found == residue.atoms.end()) {
        throw std::runtime_error(
            "Structured init requires a CA atom for IDR residue " + residue.identifier + ".");
    }
    return found->position_nm;
}

[[nodiscard]] std::filesystem::path resolve_structure_path(
    const InitSpeciesSpec& species,
    const std::filesystem::path& source_directory) {
    if (species.structure_file.empty()) {
        throw std::runtime_error("Structured species is missing structure_file.");
    }
    if (species.structure_file.is_absolute() || source_directory.empty()) {
        return species.structure_file;
    }
    return source_directory / species.structure_file;
}

[[nodiscard]] std::uint32_t find_or_add_group(
    std::vector<std::string>& names,
    const std::string& name) {
    const auto found = std::find(names.begin(), names.end(), name);
    if (found != names.end()) {
        return static_cast<std::uint32_t>(std::distance(names.begin(), found));
    }
    if (names.size() >= static_cast<std::size_t>(hpcmd::core::kNoRestraintGroup)) {
        throw std::runtime_error("Structured init has too many restraint groups.");
    }
    names.push_back(name);
    return static_cast<std::uint32_t>(names.size() - 1U);
}

}  // namespace

InitPlacementTemplate build_structure_template(
    const InitSpeciesSpec& species,
    const std::filesystem::path& source_directory,
    double backbone_k_kjmol_nm2,
    double idr_backbone_r0_nm) {
    if (backbone_k_kjmol_nm2 <= 0.0 || idr_backbone_r0_nm <= 0.0) {
        throw std::runtime_error("Structured init requires positive backbone parameters.");
    }
    const std::filesystem::path source_path = resolve_structure_path(species, source_directory);
    const std::string source_text = read_text_file(source_path);
    const auto pdb_chains = parse_pdb(source_text);

    std::vector<const PdbChain*> selected_chains;
    if (species.structure_chains.empty()) {
        for (const auto& chain : pdb_chains) {
            selected_chains.push_back(&chain);
        }
    } else {
        for (const auto& requested : species.structure_chains) {
            const auto found = std::find_if(pdb_chains.begin(), pdb_chains.end(), [&](const PdbChain& chain) {
                return chain.label == requested;
            });
            if (found == pdb_chains.end()) {
                throw std::runtime_error(
                    "Structured species '" + species.name + "' requests missing PDB chain " + requested + ".");
            }
            selected_chains.push_back(&*found);
        }
    }
    if (selected_chains.empty()) {
        throw std::runtime_error("Structured init selected zero PDB chains.");
    }

    InitPlacementTemplate result;
    result.name = species.name;
    result.source_path = source_path.lexically_normal().string();
    result.source_hash = "sha256:" + hpcmd::core::sha256_hex(source_text);
    result.chain_offsets.push_back(0U);

    std::map<std::string, std::size_t> selected_chain_index;
    for (std::size_t chain_index = 0; chain_index < selected_chains.size(); ++chain_index) {
        const PdbChain& pdb_chain = *selected_chains[chain_index];
        if (!selected_chain_index.emplace(pdb_chain.label, chain_index).second) {
            throw std::runtime_error(
                "Structured species '" + species.name +
                "' selects PDB chain " + pdb_chain.label + " more than once.");
        }
        std::string observed_sequence;
        observed_sequence.reserve(pdb_chain.residues.size());
        for (const auto& residue : pdb_chain.residues) {
            observed_sequence.push_back(residue.code);
        }
        if (observed_sequence != species.sequence) {
            throw std::runtime_error(
                "Structured species '" + species.name + "' PDB chain " + pdb_chain.label +
                " sequence does not exactly match the declared sequence.");
        }
        InitTemplateChain chain;
        chain.label = pdb_chain.label;
        chain.sequence = observed_sequence;
        chain.residue_indices.resize(pdb_chain.residues.size(), 0U);
        chain.domain_ids.assign(pdb_chain.residues.size(), hpcmd::core::kNoRestraintGroup);
        for (std::size_t residue = 0; residue < pdb_chain.residues.size(); ++residue) {
            chain.residue_indices[residue] = static_cast<std::uint32_t>(residue + 1U);
        }
        result.chains.push_back(std::move(chain));
    }

    for (const auto& domain : species.structured_domains) {
        const auto chain_found = selected_chain_index.find(domain.chain_label);
        if (chain_found == selected_chain_index.end()) {
            throw std::runtime_error(
                "Structured domain '" + domain.name + "' references an unselected PDB chain.");
        }
        auto& chain = result.chains[chain_found->second];
        if (domain.first_residue == 0U || domain.last_residue < domain.first_residue ||
            domain.last_residue > chain.sequence.size()) {
            throw std::runtime_error(
                "Structured domain '" + domain.name + "' has a residue range outside its chain.");
        }
        const std::uint32_t group_id = find_or_add_group(
            result.restraint_group_names,
            "domain:" + domain.chain_label + ":" + domain.name);
        for (std::size_t residue = domain.first_residue - 1U;
             residue < domain.last_residue;
             ++residue) {
            auto& assigned = chain.domain_ids[residue];
            if (assigned != hpcmd::core::kNoRestraintGroup && assigned != group_id) {
                throw std::runtime_error("Structured domain ranges overlap with different group names.");
            }
            assigned = group_id;
        }
    }

    // Folded beads sit at residue centers of mass; IDR beads start on the C-alpha
    // trace, which keeps 0.38 nm IDR bonds and i,i+2 spacing physical. Bonds that
    // touch a folded domain take r0 from COM-COM distances, as CALVADOS use_com does.
    std::vector<Vec3d> com_positions;
    for (std::size_t chain_index = 0; chain_index < selected_chains.size(); ++chain_index) {
        const auto& pdb_chain = *selected_chains[chain_index];
        auto& chain = result.chains[chain_index];
        chain.positions.reserve(pdb_chain.residues.size());
        for (std::size_t residue = 0; residue < pdb_chain.residues.size(); ++residue) {
            const Vec3d com = residue_center_of_mass(pdb_chain.residues[residue]);
            com_positions.push_back(com);
            const bool structured = chain.domain_ids[residue] != hpcmd::core::kNoRestraintGroup;
            chain.positions.push_back(structured ? com : residue_ca(pdb_chain.residues[residue]));
        }
        result.positions.insert(result.positions.end(), chain.positions.begin(), chain.positions.end());
        result.chain_offsets.push_back(result.positions.size());
    }

    Vec3d center{};
    for (const auto& position : result.positions) {
        center.x += position.x;
        center.y += position.y;
        center.z += position.z;
    }
    const double inverse_count = 1.0 / static_cast<double>(result.positions.size());
    center.x *= inverse_count;
    center.y *= inverse_count;
    center.z *= inverse_count;
    for (auto& position : result.positions) {
        position = subtract(position, center);
        result.enclosing_radius_nm =
            std::max(result.enclosing_radius_nm, std::sqrt(norm_sq(position)));
    }
    for (std::size_t chain = 0; chain < result.chains.size(); ++chain) {
        const std::size_t begin = result.chain_offsets[chain];
        for (std::size_t residue = 0; residue < result.chains[chain].positions.size(); ++residue) {
            result.chains[chain].positions[residue] = result.positions[begin + residue];
        }
    }

    std::vector<std::size_t> domain_enm_counts(result.restraint_group_names.size(), 0U);

    for (std::size_t chain = 0; chain < result.chains.size(); ++chain) {
        const std::size_t begin = result.chain_offsets[chain];
        const auto& domains = result.chains[chain].domain_ids;
        for (std::size_t residue = 1; residue < domains.size(); ++residue) {
            const std::size_t i = begin + residue - 1U;
            const std::size_t j = begin + residue;
            const bool touches_folded_domain =
                domains[residue - 1U] != hpcmd::core::kNoRestraintGroup ||
                domains[residue] != hpcmd::core::kNoRestraintGroup;
            result.bonds.push_back(InitTemplateBond{
                i,
                j,
                backbone_k_kjmol_nm2,
                touches_folded_domain
                    ? distance(com_positions[i], com_positions[j])
                    : idr_backbone_r0_nm,
                BondKind::kBackbone,
                hpcmd::core::kNoRestraintGroup,
            });
        }

        for (std::size_t i_residue = 0; i_residue < domains.size(); ++i_residue) {
            const std::uint32_t group_id = domains[i_residue];
            if (group_id == hpcmd::core::kNoRestraintGroup) {
                continue;
            }
            for (std::size_t j_residue = i_residue + 2U; j_residue < domains.size(); ++j_residue) {
                if (domains[j_residue] != group_id) {
                    continue;
                }
                const std::size_t i = begin + i_residue;
                const std::size_t j = begin + j_residue;
                const double r0 = distance(result.positions[i], result.positions[j]);
                if (r0 <= species.enm_cutoff_nm) {
                    result.bonds.push_back(InitTemplateBond{
                        i,
                        j,
                        species.enm_k_kjmol_nm2,
                        r0,
                        BondKind::kElasticNetwork,
                        group_id,
                    });
                    ++domain_enm_counts[group_id];
                }
            }
        }
    }
    for (std::size_t group = 0; group < domain_enm_counts.size(); ++group) {
        if (domain_enm_counts[group] == 0U) {
            throw std::runtime_error(
                "Structured domain '" + result.restraint_group_names[group] +
                "' generated zero non-neighbor ENM restraints; verify its range and cutoff.");
        }
    }

    std::set<std::tuple<std::size_t, std::size_t, std::uint32_t>> interface_pairs;
    for (const auto& interface : species.assembly_interfaces) {
        const auto chain_a_found = selected_chain_index.find(interface.chain_a);
        const auto chain_b_found = selected_chain_index.find(interface.chain_b);
        if (chain_a_found == selected_chain_index.end() || chain_b_found == selected_chain_index.end() ||
            chain_a_found->second == chain_b_found->second) {
            throw std::runtime_error(
                "Assembly interface '" + interface.name + "' requires two distinct selected PDB chains.");
        }
        const std::uint32_t group_id = find_or_add_group(
            result.restraint_group_names,
            "assembly:" + interface.name);
        const std::size_t a_begin = result.chain_offsets[chain_a_found->second];
        const std::size_t a_end = result.chain_offsets[chain_a_found->second + 1U];
        const std::size_t b_begin = result.chain_offsets[chain_b_found->second];
        const std::size_t b_end = result.chain_offsets[chain_b_found->second + 1U];
        std::size_t generated_restraints = 0U;
        for (std::size_t i = a_begin; i < a_end; ++i) {
            for (std::size_t j = b_begin; j < b_end; ++j) {
                const double r0 = distance(result.positions[i], result.positions[j]);
                if (r0 > species.assembly_cutoff_nm) {
                    continue;
                }
                const auto ordered = std::minmax(i, j);
                if (!interface_pairs.emplace(ordered.first, ordered.second, group_id).second) {
                    continue;
                }
                result.bonds.push_back(InitTemplateBond{
                    ordered.first,
                    ordered.second,
                    species.assembly_k_kjmol_nm2,
                    r0,
                    BondKind::kAssemblyRestraint,
                    group_id,
                });
                ++generated_restraints;
            }
        }
        if (generated_restraints == 0U) {
            throw std::runtime_error(
                "Assembly interface '" + interface.name +
                "' generated zero restraints; verify selected chains and assembly_cutoff_nm.");
        }
    }

    return result;
}

}  // namespace hpcmd::init
