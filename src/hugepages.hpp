#pragma once

#include <cstddef>
#include <cstdint>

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

}  // namespace enyo
