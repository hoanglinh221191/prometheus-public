#include "hpcmd/io/atomic_file.hpp"

#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>

#if defined(_WIN32)
#include <Windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace hpcmd::io {

std::filesystem::path make_atomic_temp_path(const std::filesystem::path& final_path) {
    std::filesystem::path temp_path = final_path;
    temp_path += ".tmp";
    return temp_path;
}

void finish_atomic_output(std::ofstream& output, const std::filesystem::path& path) {
    if (!output) {
        throw std::runtime_error("Failed while writing file: " + path.string());
    }
    output.flush();
    if (!output) {
        throw std::runtime_error("Failed while flushing file: " + path.string());
    }
    output.close();
    if (output.fail()) {
        throw std::runtime_error("Failed while closing file: " + path.string());
    }
}

void sync_file_contents(const std::filesystem::path& path) {
#if defined(_WIN32)
    HANDLE handle = ::CreateFileW(
        path.c_str(),
        GENERIC_WRITE,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        nullptr);
    if (handle == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("Unable to open file for sync: " + path.string());
    }
    const BOOL flushed = ::FlushFileBuffers(handle);
    ::CloseHandle(handle);
    if (!flushed) {
        throw std::runtime_error("Failed to sync file: " + path.string());
    }
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("Unable to open file for sync: " + path.string() + " (" + std::strerror(errno) + ")");
    }
    const int result = ::fsync(fd);
    const int saved_errno = errno;
    ::close(fd);
    if (result != 0) {
        throw std::runtime_error("Failed to sync file: " + path.string() + " (" + std::strerror(saved_errno) + ")");
    }
#endif
}

void sync_directory(const std::filesystem::path& directory) {
#if defined(_WIN32)
    (void)directory;
#else
    const std::filesystem::path target = directory.empty() ? std::filesystem::path(".") : directory;
    const int fd = ::open(target.c_str(), O_RDONLY | O_DIRECTORY);
    if (fd < 0) {
        throw std::runtime_error(
            "Unable to open directory for sync: " + target.string() + " (" + std::strerror(errno) + ")");
    }
    const int result = ::fsync(fd);
    const int saved_errno = errno;
    ::close(fd);
    // Some filesystems do not support syncing a directory; the rename itself is still atomic.
    if (result != 0 && saved_errno != EINVAL && saved_errno != ENOTSUP) {
        throw std::runtime_error(
            "Failed to sync directory: " + target.string() + " (" + std::strerror(saved_errno) + ")");
    }
#endif
}

void replace_file_atomically(
    const std::filesystem::path& temp_path,
    const std::filesystem::path& final_path,
    AtomicReplaceDurability durability) {
    const bool durable = durability == AtomicReplaceDurability::kDurable;
    if (durable) {
        sync_file_contents(temp_path);
    }
#if defined(_WIN32)
    if (std::filesystem::exists(final_path) &&
        ::ReplaceFileW(
            final_path.c_str(),
            temp_path.c_str(),
            nullptr,
            REPLACEFILE_IGNORE_MERGE_ERRORS | REPLACEFILE_IGNORE_ACL_ERRORS,
            nullptr,
            nullptr)) {
        return;
    }
    if (!::MoveFileExW(
            temp_path.c_str(),
            final_path.c_str(),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        std::error_code remove_error;
        std::filesystem::remove(final_path, remove_error);
        std::error_code rename_error;
        std::filesystem::rename(temp_path, final_path, rename_error);
        if (!rename_error) {
            return;
        }
        throw std::runtime_error(
            "Failed to atomically replace file: " + final_path.string() +
            " (windows_error=" + std::to_string(static_cast<unsigned long>(::GetLastError())) + ")");
    }
#else
    std::error_code error;
    std::filesystem::rename(temp_path, final_path, error);
    if (error) {
        throw std::runtime_error(
            "Failed to atomically replace file: " + final_path.string());
    }
    if (durable) {
        sync_directory(final_path.parent_path());
    }
#endif
}

namespace {

[[nodiscard]] std::string lock_holder_line() {
    std::string host = "unknown-host";
    unsigned long pid = 0;
#if defined(_WIN32)
    if (const char* name = std::getenv("COMPUTERNAME")) {
        host = name;
    }
    pid = static_cast<unsigned long>(::GetCurrentProcessId());
#else
    char buffer[256] = {};
    if (::gethostname(buffer, sizeof(buffer) - 1U) == 0) {
        host = buffer;
    }
    pid = static_cast<unsigned long>(::getpid());
#endif
    const std::time_t now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    char stamp[32] = {};
    std::strftime(stamp, sizeof(stamp), "%Y-%m-%d %H:%M:%S", std::localtime(&now));
    return "pid " + std::to_string(pid) + " on " + host + " since " + stamp + "\n";
}

[[nodiscard]] std::string lock_held_message(const std::filesystem::path& lock_path) {
    std::string holder;
    std::ifstream input(lock_path);
    std::getline(input, holder);
    return "Another PROMETHEUS process is writing the output directory " + lock_path.parent_path().string() +
           (holder.empty() ? std::string() : " (" + holder + ")") +
           ". Stop that run or let it finish before running or resuming in this directory.";
}

}  // namespace

OutputDirectoryLock::OutputDirectoryLock(const std::filesystem::path& directory)
    : path_(directory / ".prometheus.lock") {
    std::filesystem::create_directories(directory);
    const std::string holder = lock_holder_line();
#if defined(_WIN32)
    HANDLE handle = ::CreateFileW(
        path_.c_str(),
        GENERIC_READ | GENERIC_WRITE,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr,
        OPEN_ALWAYS,
        FILE_ATTRIBUTE_NORMAL,
        nullptr);
    if (handle == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("Unable to open the output lock file: " + path_.string());
    }
    // Lock one byte at 4 GiB, past the holder line, so that other processes can still read it.
    OVERLAPPED region{};
    region.OffsetHigh = 1U;
    if (!::LockFileEx(handle, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &region)) {
        const DWORD error = ::GetLastError();
        ::CloseHandle(handle);
        if (error == ERROR_LOCK_VIOLATION || error == ERROR_IO_PENDING) {
            throw std::runtime_error(lock_held_message(path_));
        }
        unsupported_reason_ = "LockFileEx error " + std::to_string(static_cast<unsigned long>(error));
        return;
    }
    handle_ = handle;
    locked_ = true;
    DWORD written = 0;
    ::SetFilePointer(handle, 0, nullptr, FILE_BEGIN);
    ::SetEndOfFile(handle);
    ::WriteFile(handle, holder.data(), static_cast<DWORD>(holder.size()), &written, nullptr);
#else
    fd_ = ::open(path_.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (fd_ < 0) {
        throw std::runtime_error(
            "Unable to open the output lock file: " + path_.string() + " (" + std::strerror(errno) + ")");
    }
    if (::flock(fd_, LOCK_EX | LOCK_NB) != 0) {
        const int error = errno;
        ::close(fd_);
        fd_ = -1;
        if (error == EWOULDBLOCK) {
            throw std::runtime_error(lock_held_message(path_));
        }
        unsupported_reason_ = std::string("flock: ") + std::strerror(error);
        return;
    }
    locked_ = true;
    if (::ftruncate(fd_, 0) == 0) {
        [[maybe_unused]] const ssize_t written = ::pwrite(fd_, holder.data(), holder.size(), 0);
    }
#endif
}

OutputDirectoryLock::~OutputDirectoryLock() {
#if defined(_WIN32)
    if (handle_ != nullptr) {
        OVERLAPPED region{};
        region.OffsetHigh = 1U;
        ::UnlockFileEx(static_cast<HANDLE>(handle_), 0, 1, 0, &region);
        ::CloseHandle(static_cast<HANDLE>(handle_));
    }
#else
    if (fd_ >= 0) {
        ::flock(fd_, LOCK_UN);
        ::close(fd_);
    }
#endif
}

bool OutputDirectoryLock::locked() const noexcept {
    return locked_;
}

const std::string& OutputDirectoryLock::unsupported_reason() const noexcept {
    return unsupported_reason_;
}

const std::filesystem::path& OutputDirectoryLock::path() const noexcept {
    return path_;
}

}  // namespace hpcmd::io
