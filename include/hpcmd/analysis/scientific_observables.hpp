#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "hpcmd/core/model.hpp"

namespace hpcmd::analysis {

[[nodiscard]] bool scientific_observables_requested(
    const std::string& suite,
    const std::string& observables);

class ScientificObservables {
public:
    ScientificObservables(
        const hpcmd::core::Model& model,
        std::size_t density_bins,
        std::string distance_probes,
        std::size_t diffusion_max_lag_frames);
    ~ScientificObservables();

    ScientificObservables(const ScientificObservables&) = delete;
    ScientificObservables& operator=(const ScientificObservables&) = delete;
    ScientificObservables(ScientificObservables&&) noexcept;
    ScientificObservables& operator=(ScientificObservables&&) noexcept;

    void begin_frame(double time_ps);
    void observe_interchain_contact(std::size_t particle_i, std::size_t particle_j);
    void end_frame(
        const std::vector<float>& x,
        const std::vector<float>& y,
        const std::vector<float>& z,
        const std::vector<std::uint8_t>& chain_pair_flags,
        double time_ps);
    void write_outputs(const std::filesystem::path& output_dir) const;

    [[nodiscard]] std::size_t frames() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace hpcmd::analysis
