#pragma once

#include "hugepages.hpp"
#include <format>
#include <print>
#include "config.hpp"
#include "types.hpp"
#include "zobrist.hpp"

#include <algorithm>
#include <array>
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

inline constexpr int rule50_key_start = 14;
inline constexpr int rule50_key_step = 8;
inline constexpr auto rule50_keys = [] {
    std::array<uint64_t, (100 - rule50_key_start) / rule50_key_step + 1> keys{};
    zobrist::PRNG rng(26788213);
    for (auto & key : keys)
        key = rng.rand<uint64_t>();
    return keys;
}();

inline constexpr uint64_t position_key(uint64_t board_hash, int halfmoves)
{
    if (halfmoves < rule50_key_start)
        return board_hash;
    const auto index = static_cast<size_t>((halfmoves - rule50_key_start) / rule50_key_step);
    return board_hash ^ rule50_keys[std::min(index, rule50_keys.size() - 1)];
}

enum type {
    NoneBound,
    LowerBound,
    UpperBound,
    ExactBound,
};

// flag: the bound in bits 0-1, wasPv in bit 2. wasPv only feeds ttPv and LMR,
// never cutoffs or replacement.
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
        buckets = 0;
    }

    Transposition(const Transposition&) = delete;
    Transposition& operator=(const Transposition&) = delete;

    // Four entries share a 64-byte line: a probe still costs one cache miss,
    // and a new position no longer evicts the only entry its index owns.
    static constexpr size_t cluster_size = 4;

    SMPentry * cluster(uint64_t poskey) const {
        return hash_table + (poskey & bucket_mask & ~uint64_t{cluster_size - 1});
    }
    // The key word's low 16 bits carry the static eval; the other 48, with
    // the index bits, still tell positions apart.
    static constexpr uint64_t eval_bits = 0xFFFF;
    static bool holds(const SMPentry & entry, uint64_t poskey) {
        return entry.data != 0 && ((entry.key ^ entry.data ^ poskey) & ~eval_bits) == 0;
    }
    static uint64_t key_word(uint64_t poskey, uint64_t data, int eval) {
        return ((poskey ^ data) & ~eval_bits) | static_cast<uint16_t>(static_cast<int16_t>(eval));
    }
    static int eval_of(const SMPentry & entry) {
        return static_cast<int16_t>(entry.key & eval_bits);
    }
    const SMPentry * find(uint64_t poskey) const {
        const SMPentry * line = cluster(poskey);
        for (size_t i = 0; i < cluster_size; ++i)
            if (holds(line[i], poskey))
                return &line[i];
        return nullptr;
    }
    // The entry a store of `poskey` lands in: its own, else an empty one,
    // else the one worth least, shallow results of older searches first.
    SMPentry & slot(uint64_t poskey) {
        SMPentry * line = cluster(poskey);
        for (size_t i = 0; i < cluster_size; ++i)
            if (holds(line[i], poskey))
                return line[i];
        SMPentry * worst = line;
        int worst_worth = std::numeric_limits<int>::max();
        for (size_t i = 0; i < cluster_size; ++i) {
            if (line[i].data == 0)
                return line[i];
            const int age_gap = (current_age - unpack_age(line[i].data)) & age_mask;
            const int worth = unpack_entry(line[i].data).depth - 8 * age_gap;
            if (worth < worst_worth) {
                worst_worth = worth;
                worst = &line[i];
            }
        }
        return *worst;
    }

    void store(uint64_t poskey, enyo::Move move, enyo::Value value, type flag,
               int depth, bool was_pv = false)
    {
        if (flag == NoneBound || disabled)
            return;

        auto & entry = slot(poskey);
        const auto previous_data = entry.data;

        // age is stored in 7 bits; mask the counter so the comparison
        // stays consistent when current_age wraps past 127.
        if (previous_data != 0
            && unpack_age(previous_data) == (current_age & age_mask)
            && unpack_entry(previous_data).depth > depth
            && flag != ExactBound
            && (!replace_same_key_only || holds(entry, poskey))) {
            return;
        }

        // A move-less bound (fail-low, stand-pat, TB probe) replacing an
        // entry for the same position would erase its move-ordering hint;
        // keep the previous move alongside the new bound.
        if (move == enyo::Move::no_move && holds(entry, poskey)) {
            move = unpack_entry(previous_data).move;
        }

        const int packed_flag = static_cast<int>(flag) | (was_pv ? was_pv_bit : 0);
        const auto data = pack_entry(move, value, packed_flag, depth, current_age);
        const int eval = holds(entry, poskey) ? eval_of(entry) : static_cast<int>(enyo::Value::none);
        entry.data = data;
        entry.key = key_word(poskey, data, eval);
    }

    // ---- Search interface ----
    // Depth -3 marks an unused slot.
    struct Probe {
        enyo::Move move {};
        int value = enyo::Value::none;
        int depth = -3;
        int bound = 0;
        bool is_pv = false;
        int eval = enyo::Value::none;
    };
    static constexpr int bound_from_flag(int enyo_bound) {
        return enyo_bound == LowerBound ? 2 : enyo_bound == UpperBound ? 1 : enyo_bound;
    }
    static constexpr int flag_from_bound(int bound_code) {
        return bound_code == 2 ? LowerBound : bound_code == 1 ? UpperBound : bound_code;
    }

    bool read(uint64_t poskey, Probe & out) const {
        if (disabled) {
            out = Probe{};
            return false;
        }
        const SMPentry * found = find(poskey);
        if (!found) {
            out = Probe{};
            return false;
        }
        const auto data = found->data;
        const auto he = unpack_entry(data);
        if (he.depth <= -3) {
            out = Probe{};
            return false;
        }
        out.move = he.move;
        out.value = static_cast<int>(he.value);
        out.depth = he.depth;
        out.bound = bound_from_flag(bound_of(he.flag));
        out.is_pv = was_pv_of(he.flag);
        out.eval = eval_of(*found);
        return true;
    }

    void write(uint64_t poskey, int value, bool pv, int bound_code, int depth, enyo::Move move,
               int eval = enyo::Value::none) {
        if (disabled)
            return;
        auto & entry = slot(poskey);
        const auto previous_data = entry.data;
        const bool same_key = holds(entry, poskey);
        if (same_key && eval == enyo::Value::none)
            eval = eval_of(entry);
        const HashEntry old = previous_data ? unpack_entry(previous_data) : HashEntry{Move{}, Value::none, 0, -3};
        const int old_depth = same_key ? old.depth : -3;
        Move new_move = (move || !same_key) ? move : old.move;
        const bool old_age = previous_data == 0 || unpack_age(previous_data) != (current_age & age_mask);
        uint64_t data;
        if (bound_code == 3 || !same_key || depth + 3 + 2 * pv > old_depth + 3 - 4 || old_age) {
            const int packed_flag = flag_from_bound(bound_code) | (pv ? was_pv_bit : 0);
            data = pack_entry(new_move, static_cast<Value>(value), packed_flag, depth, current_age);
        } else {
            int d = old.depth;
            const int ov = static_cast<int>(old.value);
            if (d >= 5 && bound_of(old.flag) != ExactBound
                && std::abs(ov) < Value::infinite && std::abs(ov) >= Value::mate_in_max_ply - 1 - MAX_PLY)
                d = std::max(d - 1, -3);
            data = pack_entry(new_move, old.value, old.flag, d, unpack_age(previous_data));
        }
        entry.data = data;
        entry.key = key_word(poskey, data, eval);
    }

    void penalize(uint64_t poskey) {
        if (disabled)
            return;
        const SMPentry * found = find(poskey);
        if (!found)
            return;
        auto & entry = const_cast<SMPentry &>(*found);
        const auto data = entry.data;
        const auto he = unpack_entry(data);
        const auto nd = pack_entry(he.move, he.value, he.flag, std::max(he.depth - 1, -3), unpack_age(data));
        const int eval = eval_of(entry);
        entry.data = nd;
        entry.key = key_word(poskey, nd, eval);
    }

    void prefetch(uint64_t poskey) const {
#if defined(__INTEL_COMPILER) || defined(_MSC_VER)
        _mm_prefetch(reinterpret_cast<const char*>(cluster(poskey)), _MM_HINT_T0);
#else
        __builtin_prefetch(cluster(poskey));
#endif
    }

    std::optional<HashEntry> probe(uint64_t poskey) {
        if (disabled)
            return std::nullopt;
        const SMPentry * found = find(poskey);
        if (!found)
            return std::nullopt;

        auto he = unpack_entry(found->data);
        if (bound_of(he.flag) == NoneBound)
            return std::nullopt;
        return he;
    }

    int get_hashfull() const {
        if (buckets == 0)
            return 0;
        // Sampled: a counter bumped by every store is one cache line that all
        // search threads write.
        const size_t sample = std::min<size_t>(buckets, 1000);
        size_t used = 0;
        for (size_t i = 0; i < sample; ++i)
            used += hash_table[i].data != 0 && unpack_age(hash_table[i].data) == (current_age & age_mask);
        return static_cast<int>(used * 1000 / sample);
    }

    void prepare() {
        current_age++;
        cut = 0;
        hit = 0;
        probes = ttmove_nodes = ttmove_best = qprobes = qhits = qcuts = 0;
        nodes = qnodes = fh = fh1 = fhidx = qfh = qfh1 = 0;
        for (auto & row : depth_stats) for (auto & v : row) v = 0;
    }

    void clear() {
        std::fill(hash_table, hash_table + buckets, SMPentry{});
        cut = 0;
    }

    bool set_size(int megabytes) {
        const auto requested_buckets = bucket_count_for(megabytes);
        if (requested_buckets == 0)
            return false;
        if (requested_buckets == buckets)
            return true;
        return replace_table(megabytes);
    }

    int size_mb() const {
        return size_megabytes;
    }

    SMPentry * hash_table { nullptr };

    uint8_t current_age {};
    int cut {};
    int hit {};
    // Diagnostics (UCI tt_off, tt_stats): with `disabled` probes always miss
    // and nothing is stored. The counters below are per `go`.
    bool disabled = false;
    // UCI tt_replace_fix: a deeper entry is protected only against a store
    // for the same position (otherwise any position's store was refused).
    bool replace_same_key_only = false;
    uint64_t probes {}, ttmove_nodes {}, ttmove_best {};
    uint64_t qprobes {}, qhits {}, qcuts {};
    // Search-shape counters (tt_stats): node calls and move-loop beta cutoffs.
    uint64_t nodes {}, qnodes {}, fh {}, fh1 {}, fhidx {}, qfh {}, qfh1 {};
    // Per-depth counters (tt_stats), the same set and buckets (1,2,3,4,5,6-8,9+) as the
    // Switch build: n q rfp razor nmp probcut fut cfut lmp see hist lmr, plus
    // rfpe (reached the RFP test), imp (improving), ev (nodes with a static eval).
    enum { DS_N, DS_Q, DS_RFP, DS_RAZOR, DS_NMP, DS_PROBCUT, DS_FUT, DS_CFUT, DS_LMP, DS_SEE,
           DS_HIST, DS_LMR, DS_RFPE, DS_IMP, DS_EV, DS_FH, DS_FH1, DS_FHIDX, DS_QFH, DS_QFHIDX, DS_TTM, DS_TTMCUT,
           DS_F_TT, DS_F_CAP, DS_F_Q, DS_FC_TT, DS_FC_CAP, DS_FC_Q, DS_LC_TT, DS_LC_CAP, DS_LC_Q,
           DS_LOOP, DS_LOOP_HIT, DS_LOOP_TTM,
           DS_RSUM, DS_EXT, DS_SEARCHED,
           DS_LATE, DS_LATE_KC, DS_LATE_CHECK, DS_LATE_HPOS, DS_LATE_HNEG, DS_LATE_PRECAP, DS_LATE_PREQ, DS_NB };
    static constexpr int DS_BUCKETS = 7;
    bool ds_on = false;
    uint64_t depth_stats[DS_NB][DS_BUCKETS] {};
    void ds(int c, int depth, uint64_t k = 1) {
        if (ds_on)
            depth_stats[c][depth >= 9 ? 6 : depth >= 6 ? 5 : (depth < 1 ? 1 : depth) - 1] += k;
    }
    int size_megabytes {};
    size_t buckets {};
    size_t bucket_mask {};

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
        SMPentry * table {};
        size_t buckets {};
    };

    static size_t byte_count_for(int megabytes) {
        if (megabytes <= 0)
            return 0;
        return static_cast<size_t>(megabytes) * bytes_in_megabyte;
    }

    static size_t bucket_count_for(int megabytes) {
        const size_t n = byte_count_for(megabytes) / sizeof(SMPentry);
        if (n == 0) return 0;
        // Round down to a power of 2 so indexing uses a bitwise AND.
        size_t p = 1;
        while (p * 2 <= n) p *= 2;
        return p;
    }

    static void release_table(SMPentry * table) {
        #if defined(_WIN32)
            _aligned_free(table);
        #else
            std::free(table);
        #endif
    }

    static TableAllocation allocate_table(int megabytes) {
        const auto requested_buckets = bucket_count_for(megabytes);
        if (requested_buckets == 0)
            return {};

        size_t alloc_size = requested_buckets * sizeof(SMPentry);
        size_t alignment = get_page_size();
        alloc_size = ((alloc_size + alignment - 1) / alignment) * alignment;

        #if defined(_WIN32)
            auto * table = static_cast<SMPentry*>(_aligned_malloc(alloc_size, alignment));
        #else
            auto * table = static_cast<SMPentry*>(std::aligned_alloc(alignment, alloc_size));
        #endif

        if (!table)
            return {};
        enyo::request_huge_pages(table, alloc_size);
        std::fill(table, table + requested_buckets, SMPentry{});
        return { table, requested_buckets };
    }

    bool replace_table(int megabytes) {
        const auto allocation = allocate_table(megabytes);
        if (!allocation.table)
            return false;

        free_table();
        hash_table = allocation.table;
        buckets = allocation.buckets;
        bucket_mask = buckets - 1;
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
