#pragma once

#include <cstddef>
#include <functional>

namespace hpcmd::exec {

struct IndexRange {
    std::size_t begin = 0;
    std::size_t end = 0;
};

class Executor {
public:
    virtual ~Executor() = default;

    [[nodiscard]] virtual std::size_t worker_count() const noexcept = 0;
    virtual void parallel_for(
        std::size_t begin,
        std::size_t end,
        const std::function<void(IndexRange)>& task) = 0;
};

}  // namespace hpcmd::exec
