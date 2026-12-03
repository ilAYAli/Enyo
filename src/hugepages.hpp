#pragma once

#include <cstddef>
#include <cstdint>
#include <new>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace enyo {

// Accumulator updates read weight rows at unrelated indices across ~166 MB,
// and TT probes are as random: on 4 KB pages most of them also pay a page
// walk. Linux defaults transparent huge pages to madvise, so ask. Only whole
// aligned 2 MB spans are promoted, and the hint is advisory.
inline void request_huge_pages([[maybe_unused]] void * addr,
                               [[maybe_unused]] size_t bytes)
{
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    constexpr uintptr_t huge_page = uintptr_t{2} << 20;
    const auto start = reinterpret_cast<uintptr_t>(addr);
    const auto aligned_start = (start + huge_page - 1) & ~(huge_page - 1);
    const auto aligned_end = (start + bytes) & ~(huge_page - 1);
    if (aligned_end <= aligned_start)
        return;

    ::madvise(reinterpret_cast<void *>(aligned_start),
              static_cast<size_t>(aligned_end - aligned_start),
              MADV_HUGEPAGE);
#endif
}

template <typename T, size_t N>
inline void request_huge_pages(T (&array)[N])
{
    request_huge_pages(static_cast<void *>(array), sizeof(array));
}

// For per-thread search buffers that are read at every node (the NNUE ply
// stack, ~5.6 MB): malloc returns them 4 KB-aligned, so the hint above would
// skip the start, where the shallow plies live. Rounding the block to whole
// aligned 2 MB pages lets all of it be promoted.
template <typename T>
struct HugePageAllocator {
    using value_type = T;
    static constexpr size_t huge_page = size_t{2} << 20;

    HugePageAllocator() = default;
    template <typename U>
    HugePageAllocator(const HugePageAllocator<U> &) {}

    T * allocate(size_t n)
    {
        const size_t bytes = (n * sizeof(T) + huge_page - 1) & ~(huge_page - 1);
        void * p = ::operator new(bytes, std::align_val_t{huge_page});
        request_huge_pages(p, bytes);
        return static_cast<T *>(p);
    }
    void deallocate(T * p, size_t) noexcept
    {
        ::operator delete(p, std::align_val_t{huge_page});
    }
    template <typename U>
    bool operator==(const HugePageAllocator<U> &) const { return true; }
};

}  // namespace enyo
