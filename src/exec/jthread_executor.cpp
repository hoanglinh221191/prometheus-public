#include "hpcmd/exec/jthread_executor.hpp"

#include <algorithm>
#include <condition_variable>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "hpcmd/exec/placement.hpp"

namespace hpcmd::exec {
namespace {

[[nodiscard]] std::size_t default_worker_count() noexcept {
    const std::size_t hw = std::thread::hardware_concurrency();
    return hw == 0 ? 1 : hw;
}

[[nodiscard]] std::vector<IndexRange> split_evenly(
    std::size_t begin,
    std::size_t end,
    std::size_t workers) {
    std::vector<IndexRange> ranges;
    if (begin >= end) {
        return ranges;
    }

    const std::size_t total = end - begin;
    const std::size_t count = std::max<std::size_t>(1, std::min(workers, total));
    ranges.reserve(count);

    const std::size_t base = total / count;
    const std::size_t extra = total % count;

    std::size_t cursor = begin;
    for (std::size_t index = 0; index < count; ++index) {
        const std::size_t width = base + (index < extra ? 1 : 0);
        ranges.push_back(IndexRange{cursor, cursor + width});
        cursor += width;
    }
    return ranges;
}

}  // namespace

struct JThreadExecutor::Impl {
    explicit Impl(std::size_t requested_workers, const hpcmd::core::RuntimeConfig& runtime_config)
        : runtime(runtime_config),
          workers(std::max<std::size_t>(1, requested_workers)),
          remaining(workers) {
        if (workers <= 1) {
            return;
        }

        threads.reserve(workers);
        for (std::size_t worker = 0; worker < workers; ++worker) {
            threads.emplace_back([this, worker]() { worker_loop(worker); });
        }
    }

    ~Impl() {
        stop();
    }

    Impl(Impl&&) = delete;
    Impl& operator=(Impl&&) = delete;

    void stop() noexcept {
        if (stopped || workers <= 1) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
            ++generation;
        }
        start_cv.notify_all();
        threads.clear();
        stopped = true;
    }

    void parallel_for(
        std::size_t begin,
        std::size_t end,
        const std::function<void(IndexRange)>& task) {
        const auto ranges = split_evenly(begin, end, workers);
        if (ranges.empty()) {
            return;
        }
        if (workers <= 1) {
            task(ranges.front());
            return;
        }

        std::unique_lock<std::mutex> lock(mutex);
        if (startup_error != nullptr) {
            std::rethrow_exception(startup_error);
        }
        done_cv.wait(lock, [this]() { return !active; });
        current_ranges = ranges;
        current_task = &task;
        first_error = nullptr;
        active = true;
        remaining = workers;
        ++generation;
        lock.unlock();
        start_cv.notify_all();

        lock.lock();
        done_cv.wait(lock, [this]() { return !active; });
        if (first_error != nullptr) {
            std::rethrow_exception(first_error);
        }
    }

    void worker_loop(std::size_t worker_index) noexcept {
        if (runtime.pin_threads) {
            std::string affinity_error;
            const bool affinity_ok = bind_current_thread(
                runtime,
                PlacementHint{0, 0, worker_index},
                &affinity_error);
            if (!affinity_ok && !affinity_error.empty()) {
                std::lock_guard<std::mutex> lock(mutex);
                if (startup_error == nullptr) {
                    startup_error = std::make_exception_ptr(
                        std::runtime_error("Executor affinity setup failed: " + affinity_error));
                }
            }
        }

        std::size_t seen_generation = 0;
        while (true) {
            std::function<void(IndexRange)> const* task = nullptr;
            IndexRange range{};
            {
                std::unique_lock<std::mutex> lock(mutex);
                start_cv.wait(lock, [this, &seen_generation]() {
                    return generation != seen_generation || stopping;
                });
                if (stopping) {
                    return;
                }
                seen_generation = generation;
                task = current_task;
                if (worker_index < current_ranges.size()) {
                    range = current_ranges[worker_index];
                }
            }

            try {
                if (task != nullptr && range.begin < range.end) {
                    (*task)(range);
                }
            } catch (...) {
                std::lock_guard<std::mutex> lock(mutex);
                if (first_error == nullptr) {
                    first_error = std::current_exception();
                }
            }

            {
                std::lock_guard<std::mutex> lock(mutex);
                if (remaining > 0) {
                    --remaining;
                }
                if (remaining == 0) {
                    active = false;
                    current_task = nullptr;
                    current_ranges.clear();
                    done_cv.notify_all();
                }
            }
        }
    }

    hpcmd::core::RuntimeConfig runtime{};
    std::size_t workers = 1;
    std::vector<std::jthread> threads{};
    std::mutex mutex{};
    std::condition_variable start_cv{};
    std::condition_variable done_cv{};
    std::vector<IndexRange> current_ranges{};
    const std::function<void(IndexRange)>* current_task = nullptr;
    std::exception_ptr first_error{};
    std::exception_ptr startup_error{};
    std::size_t generation = 0;
    std::size_t remaining = 0;
    bool active = false;
    bool stopping = false;
    bool stopped = false;
};

JThreadExecutor::JThreadExecutor(std::size_t requested_workers)
    : requested_workers_(requested_workers == 0 ? default_worker_count() : requested_workers),
      impl_(std::make_unique<Impl>(requested_workers_, runtime_)) {}

JThreadExecutor::JThreadExecutor(
    std::size_t requested_workers,
    const hpcmd::core::RuntimeConfig& runtime)
    : requested_workers_(requested_workers == 0 ? default_worker_count() : requested_workers),
      runtime_(runtime),
      impl_(std::make_unique<Impl>(requested_workers_, runtime_)) {}

JThreadExecutor::~JThreadExecutor() = default;

JThreadExecutor::JThreadExecutor(JThreadExecutor&&) noexcept = default;

JThreadExecutor& JThreadExecutor::operator=(JThreadExecutor&&) noexcept = default;

std::size_t JThreadExecutor::worker_count() const noexcept {
    return requested_workers_;
}

void JThreadExecutor::parallel_for(
    std::size_t begin,
    std::size_t end,
    const std::function<void(IndexRange)>& task) {
    if (impl_ == nullptr) {
        throw std::runtime_error("Executor has no implementation.");
    }
    impl_->parallel_for(begin, end, task);
}

}  // namespace hpcmd::exec
