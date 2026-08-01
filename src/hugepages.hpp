#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace enyo {

// Ask the kernel to back a large, randomly-addressed region with 2 MB pages.
//
// The feature transformer is ~166 MB and every accumulator update reads two
// 2 KB weight rows at unrelated feature indices, so under 4 KB pages the live
// working set needs more TLB entries than the core has and most updates pay a
// page walk on top of the cache miss. The transposition table has the same
// shape. Linux defaults transparent huge pages to `madvise`, which means the
// mapping stays on 4 KB pages unless something asks.
//
// Only whole 2 MB-aligned spans can be promoted, so the head and tail that fall
// outside one are left as they are rather than rounded outward into memory this
// process does not own. The hint is advisory: where it is unavailable or the
// kernel declines, the region keeps working and only the speedup is lost.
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

}  // namespace enyo
