#pragma once

#include <cstddef>
#include <memory>

#include "hpcmd/core/run_config.hpp"
#include "hpcmd/exec/executor.hpp"

namespace hpcmd::exec {

class JThreadExecutor final : public Executor {
public:
    explicit JThreadExecutor(std::size_t requested_workers = 0);
    JThreadExecutor(std::size_t requested_workers, const hpcmd::core::RuntimeConfig& runtime);
    ~JThreadExecutor();

    JThreadExecutor(const JThreadExecutor&) = delete;
    JThreadExecutor& operator=(const JThreadExecutor&) = delete;
    JThreadExecutor(JThreadExecutor&&) noexcept;
    JThreadExecutor& operator=(JThreadExecutor&&) noexcept;

    [[nodiscard]] std::size_t worker_count() const noexcept override;
    void parallel_for(
        std::size_t begin,
        std::size_t end,
        const std::function<void(IndexRange)>& task) override;

private:
    struct Impl;
    std::size_t requested_workers_ = 1;
    hpcmd::core::RuntimeConfig runtime_{};
    std::unique_ptr<Impl> impl_;
};

}  // namespace hpcmd::exec
