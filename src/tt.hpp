#pragma once

#include "hugepages.hpp"
#include <format>
#include <print>
#include "config.hpp"
#include "types.hpp"

#include <cstdlib>
#include <new>

#if defined(_WIN32)
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
    #include <malloc.h>
#elif defined(__APPLE__)
    #include <sys/sysctl.h>
#else
    #include <unistd.h>
#endif
#include <algorithm>
#include <limits>
#include <optional>
#include <utility>

namespace {
static constexpr inline auto flag_size = 3;
static constexpr inline auto value_size = 16;
static constexpr inline auto depth_size = 8;
static constexpr inline auto move_size = 30;
static constexpr inline auto age_size = 7;

static constexpr inline auto flag_shift = 0;
static constexpr inline auto value_shift = flag_shift + flag_size;
static constexpr inline auto depth_shift = value_shift + value_size;
static constexpr inline auto move_shift  = depth_shift + depth_size;
static constexpr inline auto age_shift = move_shift + move_size;

static constexpr inline uint64_t flag_mask = (1ULL << flag_size) - 1;
static constexpr inline uint64_t value_mask = (1ULL << value_size) - 1;
static constexpr inline uint64_t depth_mask = (1ULL << depth_size) - 1;
static constexpr inline uint64_t move_mask = (1ULL << move_size) - 1;
static constexpr inline uint64_t age_mask = (1ULL << age_size) - 1;

static_assert(age_shift + age_size == 64);
} // anon ns


namespace enyo {

class Board;

namespace tt {

enum type {
    NoneBound,
    LowerBound,
    UpperBound,
    ExactBound,
};

// HashEntry::flag packs the bound (bits 0-1) and an optional wasPv hint
// (bit 2). bound() / set_was_pv() / was_pv() preserve callers that compare
// flag to the bound enum directly. The wasPv bit never gates cutoffs or
// replacement — it flows store -> probe -> ss->ttPv -> LMR only.
inline constexpr int was_pv_bit = 4;
inline constexpr int bound_mask = 0x3;
inline constexpr int bound_of(int flag) { return flag & bound_mask; }
inline constexpr bool was_pv_of(int flag) { return (flag & was_pv_bit) != 0; }

struct HashEntry {
    Move move {};
    Value value {};
    int flag {};
    int depth {};
};

struct alignas(16) SMPentry {
    uint64_t key {};
    uint64_t data {};
};

static_assert(sizeof(SMPentry) == 16);

constexpr inline uint32_t pack_move(Move move)
{
    constexpr uint32_t low_fields_mask = (1U << 25) - 1;
    constexpr uint32_t flags_mask = 0x7;
    constexpr uint32_t promotion_mask = 0x3;

    assert((move.data & ((1U << 25) | (1U << 29))) == 0);
    return (move.data & low_fields_mask)
         | (((move.data >> 26) & flags_mask) << 25)
         | (((move.data >> 30) & promotion_mask) << 28);
}

constexpr inline Move unpack_move(uint32_t packed)
{
    constexpr uint32_t low_fields_mask = (1U << 25) - 1;
    constexpr uint32_t flags_mask = 0x7;
    constexpr uint32_t promotion_mask = 0x3;

    return Move {
        (packed & low_fields_mask)
      | (((packed >> 25) & flags_mask) << 26)
      | (((packed >> 28) & promotion_mask) << 30)
    };
}

constexpr inline uint64_t pack_entry(
    Move move,
    Value value,
    int flag,
    int depth,
    uint8_t age)
{
    assert(depth >= -128 && depth <= 127);
    return (static_cast<uint64_t>(flag) & flag_mask) << flag_shift
         | (static_cast<uint64_t>(static_cast<uint16_t>(value)) & value_mask) << value_shift
         | (static_cast<uint64_t>(static_cast<uint8_t>(depth)) & depth_mask) << depth_shift
         | (static_cast<uint64_t>(pack_move(move)) & move_mask) << move_shift
         | (static_cast<uint64_t>(age) & age_mask) << age_shift;
}

constexpr inline HashEntry unpack_entry(uint64_t data)
{
    return HashEntry {
        unpack_move(static_cast<uint32_t>((data >> move_shift) & move_mask)),
        static_cast<Value>(static_cast<int16_t>((data >> value_shift) & value_mask)),
        static_cast<int>((data >> flag_shift) & flag_mask),
        static_cast<int>(static_cast<int8_t>((data >> depth_shift) & depth_mask)),
    };
}

constexpr inline uint8_t unpack_age(uint64_t data)
{
    return static_cast<uint8_t>((data >> age_shift) & age_mask);
}


constexpr inline Value value_from(Value v, int plies) {
    if (v == Value::none)
        return Value::none;
    else if (v >= Value::tb_win_in_max_ply)
        return static_cast<Value>(static_cast<int>(v) - plies);
    else if (v <= Value::tb_loss_in_max_ply)
        return static_cast<Value>(static_cast<int>(v) + plies);
    return v;
}

constexpr inline Value value_to(Value v, int plies) {
    if (v >= Value::tb_win_in_max_ply)
        return static_cast<Value>(static_cast<int>(v) + plies);
    else if (v <= Value::tb_loss_in_max_ply)
        return static_cast<Value>(static_cast<int>(v) - plies);
    return v;
}

// Four 16-byte entries share one 64-byte cache line. Each entry keeps its
// key XOR'd with its data, so a torn lockless write fails verification.
inline constexpr int cluster_size = 4;

struct alignas(64) Cluster {
    SMPentry entry[cluster_size] {};
};

static_assert(sizeof(Cluster) == 64);

class Transposition {
public:
     static Transposition& instance() {
        static Transposition This;
        return This;
    }

    ~Transposition() {
        free_table();
    }

    void free_table() {
        if (!hash_table) return;
        release_table(hash_table);
        hash_table = nullptr;
        size_megabytes = 0;
        clusters = 0;
    }

    Transposition(const Transposition&) = delete;
    Transposition& operator=(const Transposition&) = delete;

    void store(uint64_t poskey, enyo::Move move, enyo::Value value, type flag,
               int depth, bool was_pv = false)
    {
        if (flag == NoneBound)
            return;

        auto & cluster = cluster_for(poskey);
        SMPentry * replace = nullptr;
        uint64_t previous_data = 0;

        for (auto & entry : cluster.entry) {
            const auto data = entry.data;
            if (data != 0 && (entry.key ^ data) == poskey) {
                replace = &entry;
                previous_data = data;
                break;
            }
        }

        if (replace) {
            // Same position: keep a deeper entry of this search unless the
            // new bound is exact.
            if (relative_age(previous_data) == 0
                && unpack_entry(previous_data).depth > depth
                && flag != ExactBound) {
                return;
            }

            // A move-less bound (fail-low, stand-pat, TB probe) must not
            // erase the position's move-ordering hint.
            if (move == enyo::Move::no_move)
                move = unpack_entry(previous_data).move;
        } else {
            // Different position: replace the least valuable entry, an
            // empty one first, then the lowest depth minus 8 per generation
            // of age.
            int worst = std::numeric_limits<int>::max();
            for (auto & entry : cluster.entry) {
                const auto data = entry.data;
                const int worth = data == 0
                    ? std::numeric_limits<int>::min()
                    : unpack_entry(data).depth - 8 * relative_age(data);
                if (worth < worst) {
                    worst = worth;
                    replace = &entry;
                }
            }
        }

        // Pack wasPv into flag bit 2; the bound stays in bits 0-1.
        const int packed_flag = static_cast<int>(flag) | (was_pv ? was_pv_bit : 0);
        const auto data = pack_entry(move, value, packed_flag, depth, current_age);
        replace->data = data;
        replace->key = poskey ^ data;
    }

    void prefetch(uint64_t poskey) const {
#if defined(__INTEL_COMPILER) || defined(_MSC_VER)
        _mm_prefetch(reinterpret_cast<const char*>(&cluster_for(poskey)), _MM_HINT_T0);
#else
        __builtin_prefetch(&cluster_for(poskey));
#endif
    }

    std::optional<HashEntry> probe(uint64_t poskey) const {
        const auto & cluster = cluster_for(poskey);
        for (const auto & entry : cluster.entry) {
            const auto data = entry.data;
            if (data == 0 || (entry.key ^ data) != poskey)
                continue;

            auto he = unpack_entry(data);
            if (bound_of(he.flag) == NoneBound)
                return std::nullopt;
            return he;
        }
        return std::nullopt;
    }

    // Per mille of sampled entries written during the current search.
    int get_hashfull() const {
        const size_t sample = std::min<size_t>(clusters, 1000);
        if (sample == 0)
            return 0;
        size_t used = 0;
        for (size_t i = 0; i < sample; ++i)
            for (const auto & entry : hash_table[i].entry) {
                const auto data = entry.data;
                used += data != 0 && relative_age(data) == 0;
            }
        return static_cast<int>(used * 1000 / (sample * cluster_size));
    }

    void prepare() {
        current_age = (current_age + 1) & age_mask;
        cut = 0;
        hit = 0;
    }

    void clear() {
        std::fill(hash_table, hash_table + clusters, Cluster{});
        cut = 0;
    }

    bool set_size(int megabytes) {
        const auto requested_clusters = cluster_count_for(megabytes);
        if (requested_clusters == 0)
            return false;
        if (requested_clusters == clusters)
            return true;
        return replace_table(megabytes);
    }

    int size_mb() const {
        return size_megabytes;
    }

    Cluster * hash_table { nullptr };

    uint8_t current_age {};
    int cut {};
    int hit {};
    int size_megabytes {};
    size_t clusters {};

private:
    Transposition() {
        constexpr int requested = 16;
        if (replace_table(requested))
            return;

        for (const int fallback : fallback_sizes) {
            if (requested > 0 && fallback >= requested)
                continue;
            if (!replace_table(fallback))
                continue;

            enyo::cfgmgr.hash_size = fallback;
            std::print("info string WARNING: failed to allocate {} MB hash; using {} MB\n",
                requested,
                fallback);
            return;
        }

        std::print("ERROR: failed to allocate hash table\n");
        std::exit(EXIT_FAILURE);
    }

    // Generations since the entry was written, modulo the 7-bit age field.
    int relative_age(uint64_t data) const {
        return (current_age - unpack_age(data)) & static_cast<int>(age_mask);
    }

    // Maps the key onto [0, clusters) by its high bits, so any cluster
    // count is usable and the full hash size is honoured.
    Cluster & cluster_for(uint64_t poskey) const {
#if defined(__SIZEOF_INT128__)
        const auto index = static_cast<size_t>(
            (static_cast<unsigned __int128>(poskey) * clusters) >> 64);
#else
        const uint64_t a = poskey >> 32, b = poskey & 0xFFFFFFFFULL;
        const uint64_t c = clusters >> 32, d = clusters & 0xFFFFFFFFULL;
        const uint64_t bd = b * d, ad = a * d, bc = b * c;
        const uint64_t mid = (bd >> 32) + (ad & 0xFFFFFFFFULL) + (bc & 0xFFFFFFFFULL);
        const auto index = static_cast<size_t>(a * c + (ad >> 32) + (bc >> 32) + (mid >> 32));
#endif
        return hash_table[index];
    }

    [[maybe_unused]] static size_t get_page_size() {
        #if defined(_WIN32)
            SYSTEM_INFO system_info;
            GetSystemInfo(&system_info);
            return static_cast<size_t>(system_info.dwPageSize);
        #elif defined(__APPLE__)
            int mib[2];
            int page_size;
            size_t len = sizeof(page_size);
            mib[0] = CTL_HW;
            mib[1] = HW_PAGESIZE;
            if (sysctl(mib, 2, &page_size, &len, NULL, 0) == -1) {
                return 4096;
            }
            return static_cast<size_t>(page_size);
        #else
            return static_cast<size_t>(getpagesize());
        #endif
    }

    static constexpr size_t bytes_in_megabyte = 1024ULL * 1024ULL;
    static constexpr int fallback_sizes[] = { 4, 1 };

    struct TableAllocation {
        Cluster * table {};
        size_t clusters {};
    };

    static size_t byte_count_for(int megabytes) {
        if (megabytes <= 0)
            return 0;
        return static_cast<size_t>(megabytes) * bytes_in_megabyte;
    }

    static size_t cluster_count_for(int megabytes) {
        return byte_count_for(megabytes) / sizeof(Cluster);
    }

    static void release_table(Cluster * table) {
        #if defined(_WIN32)
            _aligned_free(table);
        #else
            std::free(table);
        #endif
    }

    static TableAllocation allocate_table(int megabytes) {
        const auto requested_clusters = cluster_count_for(megabytes);
        if (requested_clusters == 0)
            return {};

        size_t alloc_size = requested_clusters * sizeof(Cluster);
        size_t alignment = std::max(get_page_size(), sizeof(Cluster));
        #if defined(__linux__)
            // Align to a 2 MiB huge page so madvise can cover the whole table.
            constexpr size_t huge_page = size_t{2} << 20;
            if (alloc_size >= huge_page)
                alignment = huge_page;
        #endif
        alloc_size = ((alloc_size + alignment - 1) / alignment) * alignment;

        #if defined(_WIN32)
            auto * table = static_cast<Cluster*>(_aligned_malloc(alloc_size, alignment));
        #else
            auto * table = static_cast<Cluster*>(std::aligned_alloc(alignment, alloc_size));
        #endif

        if (!table)
            return {};
        enyo::request_huge_pages(table, alloc_size);
        std::fill(table, table + requested_clusters, Cluster{});
        return { table, requested_clusters };
    }

    bool replace_table(int megabytes) {
        const auto allocation = allocate_table(megabytes);
        if (!allocation.table)
            return false;

        free_table();
        hash_table = allocation.table;
        clusters = allocation.clusters;
        size_megabytes = megabytes;
        reset_stats();
        return true;
    }

    void reset_stats() {
        cut = 0;
        hit = 0;
        current_age = 0;
    }

};

inline Transposition& ttable = Transposition::instance();

} // tt


}

template<>
struct std::formatter<enyo::tt::type> {
    constexpr auto parse(std::format_parse_context& ctx) {
        return ctx.begin();
    }

    template<typename FormatContext>
    auto format(const enyo::tt::type& entry, FormatContext& ctx) const {
        switch (entry) {
            case enyo::tt::LowerBound:
                return std::format_to(ctx.out(), "LowerBound");
            case enyo::tt::UpperBound:
                return std::format_to(ctx.out(), "UpperBound");
            case enyo::tt::ExactBound:
                return std::format_to(ctx.out(), "ExactBound");
            default:
                return std::format_to(ctx.out(), "Unknown Bound");
        }
    }
};
