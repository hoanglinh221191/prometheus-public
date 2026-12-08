#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>

namespace hpcmd::memory {

template <typename T, std::size_t Alignment>
class AlignedBuffer {
    static_assert(Alignment >= alignof(T));
    static_assert(std::has_single_bit(Alignment));

public:
    AlignedBuffer() = default;

    explicit AlignedBuffer(std::size_t size) {
        resize(size);
    }

    ~AlignedBuffer() {
        reset();
    }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept
        : data_(other.data_), size_(other.size_) {
        other.data_ = nullptr;
        other.size_ = 0;
    }

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            data_ = other.data_;
            size_ = other.size_;
            other.data_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    void resize(std::size_t size) {
        reset();
        if (size == 0) {
            return;
        }

        data_ = static_cast<T*>(::operator new[](size * sizeof(T), std::align_val_t{Alignment}));
        size_ = size;
        std::uninitialized_value_construct_n(data_, size_);
    }

    void reset() noexcept {
        if (data_ == nullptr) {
            return;
        }

        std::destroy_n(data_, size_);
        ::operator delete[](data_, std::align_val_t{Alignment});
        data_ = nullptr;
        size_ = 0;
    }

    [[nodiscard]] T* data() noexcept {
        return data_;
    }

    [[nodiscard]] const T* data() const noexcept {
        return data_;
    }

    [[nodiscard]] std::size_t size() const noexcept {
        return size_;
    }

    [[nodiscard]] bool empty() const noexcept {
        return size_ == 0;
    }

    [[nodiscard]] constexpr std::size_t alignment() const noexcept {
        return Alignment;
    }

    T& operator[](std::size_t index) noexcept {
        return data_[index];
    }

    const T& operator[](std::size_t index) const noexcept {
        return data_[index];
    }

private:
    T* data_ = nullptr;
    std::size_t size_ = 0;
};

template <std::size_t Alignment>
[[nodiscard]] inline bool is_aligned(const void* pointer) noexcept {
    return (reinterpret_cast<std::uintptr_t>(pointer) % Alignment) == 0U;
}

}  // namespace hpcmd::memory
