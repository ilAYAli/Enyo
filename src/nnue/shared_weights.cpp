#include "shared_weights.hpp"

#if defined(__linux__) || defined(__APPLE__)
#include <dirent.h>
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <string>
#endif

namespace nnue {

#if defined(__linux__) || defined(__APPLE__)
namespace {

constexpr size_t huge_page = size_t{2} << 20;
#if defined(__linux__)
constexpr char directory[] = "/dev/shm";
#else
// macOS has no /dev/shm. A file mapped MAP_SHARED is one set of page-cache
// pages for every process, which is all the sharing needs; the last user
// removes it, so it is seldom written back.
constexpr char directory[] = "/tmp";
#endif
constexpr char prefix[] = "enyo-weights-";

std::string path_for(uint64_t key) {
    char name[64];
    std::snprintf(name, sizeof name, "%s/%s%016llx", directory, prefix,
                  static_cast<unsigned long long>(key));
    return name;
}

// At a 2 MB boundary and a whole number of 2 MB pages long, so that the
// region can be mapped with huge pages.
void * map_aligned(int fd, size_t length, int protection) {
    const size_t reserved = length + huge_page;
    void * reserve = ::mmap(nullptr, reserved, PROT_NONE,
                            MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (reserve == MAP_FAILED)
        return nullptr;
    const auto start = reinterpret_cast<uintptr_t>(reserve);
    const auto aligned = (start + huge_page - 1) & ~uintptr_t{huge_page - 1};
    void * map = ::mmap(reinterpret_cast<void *>(aligned), length, protection,
                        MAP_SHARED | MAP_FIXED, fd, 0);
    if (map == MAP_FAILED) {
        ::munmap(reserve, reserved);
        return nullptr;
    }
    if (aligned > start)
        ::munmap(reserve, aligned - start);
    const uintptr_t end = aligned + length;
    if (start + reserved > end)
        ::munmap(reinterpret_cast<void *>(end), start + reserved - end);
    return map;
}

// Shared memory gets huge pages only when asked; MADV_COLLAPSE also works
// where the system setting for shared memory is "never".
void request_huge_pages([[maybe_unused]] void * map, [[maybe_unused]] size_t length) {
#if defined(MADV_HUGEPAGE)
    ::madvise(map, length, MADV_HUGEPAGE);
#endif
}

void collapse([[maybe_unused]] void * map, [[maybe_unused]] size_t length) {
#if defined(__linux__)
#if !defined(MADV_COLLAPSE)
    constexpr int MADV_COLLAPSE = 25;
#endif
    ::madvise(map, length, MADV_COLLAPSE);
#endif
}

// Every process that maps a region holds a shared lock on it, so a region
// that takes an exclusive lock is one no process uses any more (its last
// user was killed before it could remove it).
void remove_unused(const std::string & keep) {
    DIR * dir = ::opendir(directory);
    if (!dir)
        return;
    while (const dirent * entry = ::readdir(dir)) {
        if (std::strncmp(entry->d_name, prefix, sizeof prefix - 1) != 0)
            continue;
        const std::string path = std::string(directory) + "/" + entry->d_name;
        if (path == keep || path == keep + ".lock")
            continue;
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0)
            continue;
        if (::flock(fd, LOCK_EX | LOCK_NB) == 0)
            ::unlink(path.c_str());
        ::close(fd);
    }
    ::closedir(dir);
}

// posix_fallocate reports a full /dev/shm here; writing a sparse file would
// instead raise SIGBUS. macOS has no posix_fallocate, and /tmp is on disk.
bool allocate(int fd, size_t length) {
#if defined(__linux__)
    return ::posix_fallocate(fd, 0, static_cast<off_t>(length)) == 0;
#else
    return ::ftruncate(fd, static_cast<off_t>(length)) == 0;
#endif
}

} // namespace

const std::byte * SharedWeights::attach(
    uint64_t key,
    size_t bytes,
    const std::function<void(std::byte *)> & fill,
    const std::function<bool(const std::byte *)> & expected)
{
    release();
    const size_t length = (bytes + huge_page - 1) & ~(huge_page - 1);
    const std::string path = path_for(key);

    // Engines that start together would otherwise all find no region and
    // each publish its own; one creates it while the others wait to map it.
    const std::string lock_path = path + ".lock";
    const int lock = ::open(lock_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (lock < 0)
        return nullptr;
    while (::flock(lock, LOCK_EX) != 0) {
        if (errno != EINTR) {
            ::close(lock);
            return nullptr;
        }
    }
    const std::byte * result = attach_locked(path, length, fill, expected);
    ::flock(lock, LOCK_UN);
    ::close(lock);
    return result;
}

const std::byte * SharedWeights::attach_locked(
    const std::string & path,
    size_t length,
    const std::function<void(std::byte *)> & fill,
    const std::function<bool(const std::byte *)> & expected)
{
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
        struct stat status;
        if (::flock(fd, LOCK_SH) == 0 && ::fstat(fd, &status) == 0
            && static_cast<size_t>(status.st_size) == length) {
            if (void * map = map_aligned(fd, length, PROT_READ)) {
                collapse(map, length);
                if (expected(static_cast<const std::byte *>(map))) {
                    map_ = map;
                    map_bytes_ = length;
                    fd_ = fd;
                    path_ = path;
                    return static_cast<const std::byte *>(map);
                }
                ::munmap(map, length);
            }
        }
        ::close(fd);
    }

    // Written under a temporary name and published by rename, so no process
    // maps a region that is still being written.
    std::string temporary = path + ".XXXXXX";
    fd = ::mkostemp(temporary.data(), O_CLOEXEC);
    if (fd < 0)
        return nullptr;
    void * map = nullptr;
    if (::flock(fd, LOCK_SH) != 0 || !allocate(fd, length)
        || !(map = map_aligned(fd, length, PROT_READ | PROT_WRITE))) {
        ::unlink(temporary.c_str());
        ::close(fd);
        return nullptr;
    }
    request_huge_pages(map, length);
    fill(static_cast<std::byte *>(map));
    collapse(map, length);
    ::mprotect(map, length, PROT_READ);
    if (::rename(temporary.c_str(), path.c_str()) != 0) {
        ::munmap(map, length);
        ::unlink(temporary.c_str());
        ::close(fd);
        return nullptr;
    }
    remove_unused(path);
    map_ = map;
    map_bytes_ = length;
    fd_ = fd;
    path_ = path;
    return static_cast<const std::byte *>(map);
}

void SharedWeights::release() {
    if (map_)
        ::munmap(map_, map_bytes_);
    if (fd_ >= 0) {
        // The last user removes the region, so it does not outlive the engines.
        if (::flock(fd_, LOCK_EX | LOCK_NB) == 0) {
            ::unlink(path_.c_str());
            ::unlink((path_ + ".lock").c_str());
        }
        ::close(fd_);
    }
    map_ = nullptr;
    map_bytes_ = 0;
    fd_ = -1;
    path_.clear();
}

#else

const std::byte * SharedWeights::attach(
    uint64_t,
    size_t,
    const std::function<void(std::byte *)> &,
    const std::function<bool(const std::byte *)> &)
{
    return nullptr;
}

void SharedWeights::release() {}

#endif

SharedWeights::~SharedWeights() {
    release();
}

} // namespace nnue
