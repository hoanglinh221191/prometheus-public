#pragma once

#include <filesystem>
#include <fstream>
#include <string>

namespace hpcmd::io {

// kDurable syncs the new contents before the rename and the directory after it, so a crash
// leaves either the old or the new file, never a short one. kFast skips both syncs and suits
// files that are rewritten often and are never read back for a restart (status, reports).
enum class AtomicReplaceDurability {
    kDurable,
    kFast,
};

[[nodiscard]] std::filesystem::path make_atomic_temp_path(const std::filesystem::path& final_path);

// Flushes and closes a stream written to path, and throws if any write, the flush or the
// close failed. Quota and I/O errors on network filesystems often surface only at close.
void finish_atomic_output(std::ofstream& output, const std::filesystem::path& path);

// Forces the contents of an existing file to stable storage.
void sync_file_contents(const std::filesystem::path& path);

// Forces a directory's entries (renames, deletions) to stable storage; a no-op on Windows.
void sync_directory(const std::filesystem::path& directory);

void replace_file_atomically(
    const std::filesystem::path& temp_path,
    const std::filesystem::path& final_path,
    AtomicReplaceDurability durability = AtomicReplaceDurability::kDurable);

// Exclusive hold on an output directory for the lifetime of the object. A second process that
// writes the same directory (a duplicate submission, or a requeued job whose predecessor is still
// alive) would cut the trajectory and statistics files on resume and then append under the first
// writer. The hold is a lock on <directory>/.prometheus.lock (flock on POSIX, LockFileEx on
// Windows); the file names the holder. The constructor throws when another process holds it. On a
// filesystem without lock support (some network mounts) the object stays unlocked and
// unsupported_reason() says why, so that the caller can warn instead of refusing to run.
class OutputDirectoryLock {
public:
    explicit OutputDirectoryLock(const std::filesystem::path& directory);
    ~OutputDirectoryLock();
    OutputDirectoryLock(const OutputDirectoryLock&) = delete;
    OutputDirectoryLock& operator=(const OutputDirectoryLock&) = delete;

    [[nodiscard]] bool locked() const noexcept;
    [[nodiscard]] const std::string& unsupported_reason() const noexcept;
    [[nodiscard]] const std::filesystem::path& path() const noexcept;

private:
    std::filesystem::path path_;
    bool locked_ = false;
    std::string unsupported_reason_;
#if defined(_WIN32)
    void* handle_ = nullptr;
#else
    int fd_ = -1;
#endif
};

}  // namespace hpcmd::io
