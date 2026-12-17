// Enyo's search. Pruning, extension and reduction rules are based on
// Stockfish 19 (GPLv3, like Enyo).
//
// Every margin and eval threshold is in centipawns, Enyo's eval unit.

#include "negamax.hpp"

#include <atomic>
#include <algorithm>
#include <cmath>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

#include "config.hpp"
#include "movegen.hpp"
#include "nnue.hpp"
#include "probe.hpp"
#include "search.hpp"
#include "thread.hpp"
#include "tt.hpp"
#include "types.hpp"
#include "uci.hpp"
#include "util.hpp"

using namespace enyo;
using namespace eventlog;

namespace enyo {

namespace {

// Castling and en passant are too rare to be worth their own bitboard case.
template <Color Us>
bool move_gives_check(Board & b, nnue::Net * nnue, Move move)
{
    if (move.flags() & (Move::Flags::castle | Move::Flags::enpassant)) {
        apply_move<Us, true, true>(b, move, nnue);
        const bool gives_check = is_check<~Us>(b);
        revert_move<Us, true, true>(b, nnue);
        return gives_check;
    }

    const square_t ksq = lsb(b.pt_bb[~Us][king]);
    const bitboard_t from = 1ULL << move.src_sq();
    const bitboard_t to = 1ULL << move.dst_sq();
    const PieceType moved = (move.flags() & Move::Flags::promote) ? move.promo_piece() : move.src_piece();
    const auto ours = [&](PieceType pt) {
        return (b.pt_bb[Us][pt] & ~from) | (pt == moved ? to : 0);
    };
    const bitboard_t occupied = ((b.color_bb[white] | b.color_bb[black]) & ~from) | to;

    return (ours(pawn) & pawn_attack_table[Us][ksq])
        || (ours(knight) & knight_attack_table[ksq])
        || (get_bishop_attacks(ksq, occupied) & (ours(bishop) | ours(queen)))
        || (get_rook_attacks(ksq, occupied) & (ours(rook) | ours(queen)));
}

} // namespace

// Mate on the hundredth halfmove is still mate.
template <Color Us>
bool fifty_move_draw_at_node(Board & b, bool in_check)
{
    if (!is_fifty_move_draw(b))
        return false;
    return !in_check || !generate_legal_moves<Us>(b).empty();
}

// Holding a win must be worth less than converting it, or nothing makes the
// search reset the clock. Kept out of the net's cache, whose key lacks the
// clock; the TT eval keeps the scale of the clock it was stored at.
Value scale_by_halfmove_clock(const Board & b, Value score)
{
    const auto clock = b.half_moves + static_cast<int>(b.gamestate.half_moves);
    const auto scale = cfgmgr.rule50_eval_scale;
    const auto remaining = std::clamp(scale - clock, 0, scale);
    return static_cast<Value>(static_cast<int>(score) * remaining / scale);
}

// Bare king against mating material without pawns: the nets score these alike
// whatever the kings do, so the search makes no progress (KQvK took 38 moves,
// KBNvK was never converted). The textbook terms instead.
template <Color Us>
bool mop_up_score(Board const & b, Value & score)
{
    Color loser;
    if (b.color_bb[black] == b.pt_bb[black][king])
        loser = black;
    else if (b.color_bb[white] == b.pt_bb[white][king])
        loser = white;
    else
        return false;
    const Color winner = ~loser;
    if (b.pt_bb[winner][pawn])
        return false;

    const auto bishops = b.pt_bb[winner][bishop];
    const int knights = count_bits(b.pt_bb[winner][knight]);
    constexpr bitboard_t light_squares = 0xaa55aa55aa55aa55ULL; // h1 (bit 0) is light
    const bool light_bishop = bishops & light_squares;
    const bool dark_bishop = bishops & ~light_squares;
    const bool heavy = b.pt_bb[winner][queen] | b.pt_bb[winner][rook];
    const bool bishop_knight = !heavy && (light_bishop != dark_bishop) && knights > 0;
    if (!heavy && !(light_bishop && dark_bishop) && !bishop_knight)
        return false;

    const int lk = lsb(b.pt_bb[loser][king]);
    const int wk = lsb(b.pt_bb[winner][king]);
    const int lf = lk % 8, lr = lk / 8;
    const auto from_centre = [](int c) { return c < 4 ? 3 - c : c - 4; };
    const int edge = from_centre(lf) + from_centre(lr);                     // 0..6
    const int kings = std::abs(lf - wk % 8) + std::abs(lr - wk / 8);        // 1..14
    int bonus = 20 * (14 - kings);
    if (bishop_knight) {
        // Mate is only forced in a corner of the bishop's colour. Distance
        // from the long diagonal of the other colour is 7 in exactly those
        // two corners and falls off steeply.
        // Light corners: h1, a8; dark: a1, h8.
        const int corner = light_bishop ? std::abs(lf + lr - 7) : std::abs(lf - lr);
        bonus += 150 * corner;
    } else
        bonus += 40 * edge;
    constexpr int known_win = 2500;
    score = static_cast<Value>(Us == winner ? known_win + bonus : -(known_win + bonus));
    return true;
}

template <Color Us>
Value evaluate(Board & b, Worker & worker)
{
    if (Value known; mop_up_score<Us>(b, known)) [[unlikely]]
        return scale_by_halfmove_clock(b, known);
    return scale_by_halfmove_clock(
        b, static_cast<Value>(worker.si.nnue.evaluate(b, worker.optimism[Us])));
}

namespace search {


// ---------------------------------------------------------------- values --
constexpr int tb_score = Value::mate_in_max_ply - 1;
constexpr int tb_win_bound = tb_score - MAX_PLY;
constexpr int tb_loss_bound = -tb_win_bound;
constexpr int qs_depth = 0;
constexpr int unsearched_depth = -2;

constexpr int bound_none = 0, bound_upper = 1, bound_lower = 2, bound_exact = 3;

constexpr bool is_valid(int v) { return v != Value::none; }
constexpr bool is_win(int v) { return v >= tb_win_bound; }
constexpr bool is_loss(int v) { return v <= tb_loss_bound; }
constexpr bool is_decisive(int v) { return is_win(v) || is_loss(v); }
constexpr bool is_mate(int v) { return v >= Value::mate_in_max_ply; }
constexpr bool is_mated(int v) { return v <= -Value::mate_in_max_ply; }
// Enyo's mate convention (mate - 1 - ply), so UCI "mate N" output stays right.
constexpr int mate_in_ply(int ply) { return static_cast<int>(enyo::mate_in(ply)); }
constexpr int mated_in_ply(int ply) { return static_cast<int>(enyo::mated_in(ply)); }

constexpr int PieceValueE[piece_type_nb] = {0, 100, 375, 397, 613, 1220, 0};

constexpr std::array<int, 16> lmr_divisor = {3637, 2787, 2761, 2939, 3171, 3347, 3147, 2762,
                                            2772, 3106, 3107, 3060, 3112, 2991, 3090, 3542};

// apply_bonus<limit> keeps an entry within +-limit, so a history saturates
// instead of overflowing int16.
constexpr int correction_history_limit = 1024;
constexpr int main_history_limit = 7183;
constexpr int capture_history_limit = 10692;
constexpr int continuation_history_limit = 30000;
constexpr int pawn_history_limit = 8192;
constexpr int tt_move_history_limit = 8192;
constexpr int low_ply_history_size = 5;
constexpr int pawn_history_size = 8192;
constexpr int correction_history_size = 65536;
constexpr int searched_list_capacity = 32;

// --------------------------------------------------------------- helpers --
inline int piece_index(Color c, PieceType pt) { return static_cast<int>(c) * 8 + static_cast<int>(pt); }
inline bool is_promotion(Move m) { return (m.flags() & Move::Flags::promote) != 0; }
inline bool is_normal(Move m) { return m.flags() == Move::Flags::generic; }
inline bool is_capture(Move m) { return m.dst_piece() != no_piece_type; }
// Queen promotions are ordered and pruned with the captures.
inline bool is_tactical(Move m)
{
    return m.dst_piece() != no_piece_type || (is_promotion(m) && m.promo_piece() == queen);
}
// The piece on the destination before the move: none for en passant.
inline PieceType victim(Move m)
{
    return (m.flags() & Move::Flags::enpassant) ? no_piece_type : m.dst_piece();
}
// History index: the move without its piece fields, so histories stay small.
inline int history_index(Move m)
{
    int r = m.src_sq() | (m.dst_sq() << 6);
    if (is_promotion(m))
        r |= (1 << 14) | ((static_cast<int>(m.promo_piece()) - static_cast<int>(knight)) << 12);
    else if (m.flags() & Move::Flags::enpassant)
        r |= 2 << 14;
    else if (m.flags() & Move::Flags::castle)
        r |= 3 << 14;
    return r;
}

class SharedEntry {
public:
    operator int() const { return value.load(std::memory_order_relaxed); }
    void operator=(int16_t v) { value.store(v, std::memory_order_relaxed); }

private:
    std::atomic<int16_t> value;
};

template <int D, typename Entry>
inline void apply_bonus(Entry & e, int bonus)
{
    const int cb = std::clamp(bonus, -D, D);
    const int val = e;
    e = static_cast<int16_t>(val + cb - val * std::abs(cb) / D);
}

using PieceToHistory = std::array<std::array<int16_t, square_nb>, 16>;  // [piece][to]
using CorrPieceTo = std::array<std::array<int16_t, square_nb>, 16>;

struct PvLine {
    Move moves[MAX_PLY + 1];
    int length = 0;
    void clear() { length = 0; }
    void update(Move move, const PvLine * child)
    {
        length = child ? std::min(child->length, MAX_PLY) : 0;
        if (child)
            std::copy_n(child->moves, length, moves + 1);
        moves[0] = move;
        ++length;
    }
};

// Pawn, minor-piece and non-pawn keys, kept incrementally along the search
// line. The pawn and minor keys are a hash of the position plus a hash of its
// colour mirror; non_pawn[c] hashes c's pieces on colour-relative squares. So
// a position and its colour mirror share table entries.
struct StructureKeys {
    uint64_t pawns = 0, pawns_mirror = 0, minors = 0, minors_mirror = 0;
    uint64_t non_pawn[color_nb] = {0, 0};

    void toggle(const zobrist::zbrs & z, Color c, PieceType pt, square_t s)
    {
        if (pt == pawn) {
            pawns ^= z.psq_[c][pawn][s];
            pawns_mirror ^= z.psq_[~c][pawn][s ^ 56];
            return;
        }
        non_pawn[c] ^= z.psq_[white][pt][c == white ? s : s ^ 56];
        if (pt <= bishop) {
            minors ^= z.psq_[c][pt][s];
            minors_mirror ^= z.psq_[~c][pt][s ^ 56];
        }
    }
};

struct Stack {
    PvLine * pv;
    PieceToHistory * continuation_history;
    CorrPieceTo * continuation_correction_history;
    int ply;
    Move current_move;
    Move excluded_move;
    int static_eval;
    int stat_score;
    int move_count;
    bool in_check;
    bool tt_pv;
    bool tt_hit;
    bool follow_pv;
    int cutoff_count;
    int reduction;
    StructureKeys keys;
};

struct RootMove {
    explicit RootMove(Move m) { pv.push_back(m); }
    bool operator==(const Move & m) const { return pv[0] == m; }
    bool operator<(const RootMove & m) const
    {
        return m.score != score ? m.score < score : m.previous_score < previous_score;
    }
    uint64_t effort = 0;
    int score = -Value::infinite;
    int previous_score = -Value::infinite;
    int average_score = -Value::infinite;
    int64_t mean_squared_score = -int64_t(Value::infinite) * Value::infinite;
    int uci_score = -Value::infinite;
    bool inexact_lower = false;
    bool inexact_upper = false;
    int sel_depth = 0;
    std::vector<Move> pv, previous_pv;
};

struct CorrBundle {
    SharedEntry pawn[2];
    SharedEntry minor, non_pawn_white, non_pawn_black;

    void clear()
    {
        for (SharedEntry * e : {&pawn[0], &pawn[1], &minor, &non_pawn_white, &non_pawn_black})
            *e = -5;
    }
};

using CorrectionTable = std::array<std::array<CorrBundle, color_nb>, correction_history_size>;

inline void clear_corrections(CorrectionTable & table)
{
    for (auto & sides : table)
        for (auto & bundle : sides)
            bundle.clear();
}

inline CorrectionTable & shared_corrections()
{
    static CorrectionTable & table = []() -> CorrectionTable & {
        auto * t = new (enyo::HugePageAllocator<CorrectionTable>{}.allocate(1)) CorrectionTable;
        clear_corrections(*t);
        return *t;
    }();
    return table;
}

struct SearchState {
    std::array<std::array<int16_t, 65536>, color_nb> main_history;
    std::array<std::array<int16_t, 65536>, low_ply_history_size> low_ply_history;
    std::array<std::array<std::array<int16_t, piece_type_nb>, square_nb>, 16> capture_history;
    PieceToHistory continuation_history[2][2][16][square_nb];
    std::array<PieceToHistory, pawn_history_size> pawn_history;
    CorrectionTable & correction_history = shared_corrections();
    CorrPieceTo continuation_correction_history[16][square_nb];
    int16_t tt_move_history;
    int reductions[MAX_MOVES];

    std::vector<RootMove> root_moves;
    size_t pv_idx = 0, pv_last = 0;
    int sel_depth = 0, nmp_min_ply = 0, root_depth = 0, root_delta = 1;
    uint64_t best_move_changes = 0;
    int search_again_counter = 0;
    std::vector<Move> last_iteration_pv;
    Stack stack[MAX_PLY + 10];
    PvLine root_pv;
    std::vector<ScoredMove, enyo::HugePageAllocator<ScoredMove>> arena =
        std::vector<ScoredMove, enyo::HugePageAllocator<ScoredMove>>(size_t{4096} * MAX_MOVES);
    size_t arena_top = 0;

    // The histories are ~37 MB read at random every node: on 4 KB pages
    // nearly every lookup also misses the L1 TLB.
    static void * operator new(size_t bytes)
    {
        return enyo::HugePageAllocator<std::byte>{}.allocate(bytes);
    }
    static void operator delete(void * p, size_t bytes)
    {
        enyo::HugePageAllocator<std::byte>{}.deallocate(static_cast<std::byte *>(p), bytes);
    }

    void clear()
    {
        for (auto & c : main_history) c.fill(-5);
        for (auto & a : capture_history) for (auto & b : a) b.fill(-742);
        for (auto & a : pawn_history) for (auto & b : a) b.fill(-1338);
        for (auto & a : continuation_history)
            for (auto & b : a)
                for (auto & c : b)
                    for (auto & h : c)
                        for (auto & r : h)
                            r.fill(-586);
        tt_move_history = 0;
        for (auto & a : continuation_correction_history)
            for (auto & h : a)
                for (auto & r : h)
                    r.fill(5);
        reductions[0] = 0;
        for (int i = 1; i < MAX_MOVES; ++i)
            reductions[i] = int(2872 / 128.0 * std::log(i));
    }
};

inline std::vector<std::unique_ptr<SearchState>> & states()
{
    static std::vector<std::unique_ptr<SearchState>> s;
    return s;
}

// Threads look up their state concurrently; the lock keeps resize and
// creation from racing.
inline SearchState & state_for(int id)
{
    static std::mutex m;
    const std::lock_guard lock(m);
    auto & s = states();
    if (s.size() <= static_cast<size_t>(id))
        s.resize(static_cast<size_t>(id) + 1);
    if (!s[static_cast<size_t>(id)]) {
        s[static_cast<size_t>(id)] = std::make_unique<SearchState>();
        s[static_cast<size_t>(id)]->clear();
    }
    return *s[static_cast<size_t>(id)];
}

// ---------------------------------------------------------- cuckoo tables --
struct Cuckoo {
    std::array<uint64_t, 8192> key {};
    std::array<Move, 8192> move {};
    uint64_t side = 0;
    static int H1(uint64_t h) { return static_cast<int>(h & 0x1fff); }
    static int H2(uint64_t h) { return static_cast<int>((h >> 16) & 0x1fff); }

    void init(const zobrist::zbrs & z)
    {
        side = z.side_;
        int count = 0;
        for (const Color c : {white, black})
            for (const PieceType pt : {knight, bishop, rook, queen, king})
                for (square_t s1 = 0; s1 < 64; ++s1)
                    for (square_t s2 = static_cast<square_t>(s1 + 1); s2 < 64; ++s2) {
                        bitboard_t att = 0;
                        switch (pt) {
                            case knight: att = knight_attack_table[s1]; break;
                            case bishop: att = get_bishop_attacks(s1, 0); break;
                            case rook:   att = get_rook_attacks(s1, 0); break;
                            case queen:  att = get_bishop_attacks(s1, 0) | get_rook_attacks(s1, 0); break;
                            default:     att = king_attack_table[s1]; break;
                        }
                        if (!(att & (1ULL << s2)))
                            continue;
                        Move m {s1, c, pt, s2};
                        uint64_t k = z.psq_[c][pt][s1] ^ z.psq_[c][pt][s2] ^ side;
                        int i = H1(k);
                        while (true) {
                            std::swap(key[static_cast<size_t>(i)], k);
                            std::swap(move[static_cast<size_t>(i)], m);
                            if (!m)
                                break;
                            i = (i == H1(k)) ? H2(k) : H1(k);
                        }
                        count++;
                    }
        if (count != 3668)
            std::print("info string sfsearch: cuckoo count {} (expected 3668)\n", count);
    }
};

// A function-local static, so exactly one thread builds it: concurrent builds
// could leave a displacement chain cycling forever. The zobrist keys are fixed,
// so one table serves every board.
inline const Cuckoo & cuckoo()
{
    static const std::unique_ptr<const Cuckoo> c = [] {
        auto t = std::make_unique<Cuckoo>();
        t->init(zobrist::zbrs{});
        return std::unique_ptr<const Cuckoo>(std::move(t));
    }();
    return *c;
}

// ------------------------------------------------- position bookkeeping ----
inline int rule50_count(const Board & b)
{
    return b.half_moves + static_cast<int>(b.gamestate.half_moves);
}

inline uint64_t tt_key(const Board & b)
{
    return tt::position_key(b.hash, rule50_count(b));
}

// The TT key `move` leads to, before the move is made: prefetching it there
// leaves the whole make-move for the cache line to arrive, where a prefetch
// after the move left it waiting at the probe. Castling, en passant and
// castling-right changes are not modelled; for them the line is unused.
template <Color Us>
inline uint64_t prefetch_key(const Board & b, Move move)
{
    const auto from = move.src_sq();
    const auto to = move.dst_sq();
    const PieceType piece = move.src_piece();
    const PieceType captured = move.dst_piece();
    uint64_t key = b.hash ^ b.zbrs.side_ ^ b.zbrs.psq_[Us][piece][from] ^ b.zbrs.psq_[Us][piece][to];
    if (captured != no_piece_type)
        key ^= b.zbrs.psq_[~Us][captured][to];
    const int rule50 = captured != no_piece_type || piece == pawn ? 0 : rule50_count(b) + 1;
    return tt::position_key(key, rule50);
}

// Plies since the last null move (or since the first stored position),
// capped at `limit`, without walking the whole game.
inline int plies_from_null(const Board & b, int limit)
{
    const int n = std::min(limit, b.histply);
    for (int k = 0; k < n; ++k)
        if (!b.history[b.histply - 1 - k].move)
            return k;
    return n;
}

// Position hash k plies back (0 = now); valid for k <= histply - 1.
inline uint64_t key_at(const Board & b, int k)
{
    return k == 0 ? b.hash : b.history[b.histply - 1 - k].hash;
}

// min(halfmove clock, plies since the last null move), limited to the positions Enyo's
// history holds (the game's first position and positions before the last
// zeroing move are not there).
inline int window_end(const Board & b)
{
    return plies_from_null(b, std::min(b.half_moves, b.histply - 1));
}

inline int repetition_at(const Board & b, int o, int end)
{
    const uint64_t k = key_at(b, o);
    for (int i = 4; o + i <= end; i += 2)
        if (key_at(b, o + i) == k)
            return repetition_at(b, o + i, end) ? -i : i;
    return 0;
}

template <Color Us>
inline bool is_draw(Board & b, int ply, bool in_check)
{
    if (fifty_move_draw_at_node<Us>(b, in_check))
        return true;
    const int rep = repetition_at(b, 0, window_end(b));
    return rep && rep < ply;
}

inline bool upcoming_repetition(const Board & b, int ply)
{
    const int end = window_end(b);
    if (end < 3)
        return false;
    auto & ck = cuckoo();
    const uint64_t original_key = b.hash;
    uint64_t other = original_key ^ key_at(b, 1) ^ ck.side;
    const bitboard_t occupied = b.color_bb[white] | b.color_bb[black];
    for (int i = 3; i <= end; i += 2) {
        other ^= key_at(b, i - 1) ^ key_at(b, i) ^ ck.side;
        if (other != 0)
            continue;
        const uint64_t move_key = original_key ^ key_at(b, i);
        int j = Cuckoo::H1(move_key);
        bool found = ck.key[static_cast<size_t>(j)] == move_key;
        if (!found) {
            j = Cuckoo::H2(move_key);
            found = ck.key[static_cast<size_t>(j)] == move_key;
        }
        if (found) {
            const Move m = ck.move[static_cast<size_t>(j)];
            if (!(b.between_bb[m.src_sq()][m.dst_sq()] & occupied)) {
                if (ply > i)
                    return true;
                if (repetition_at(b, i, end))
                    return true;
            }
        }
    }
    return false;
}

inline int non_pawn_material(const Board & b, Color c)
{
    return PieceValueE[knight] * count_bits(b.pt_bb[c][knight])
         + PieceValueE[bishop] * count_bits(b.pt_bb[c][bishop])
         + PieceValueE[rook] * count_bits(b.pt_bb[c][rook])
         + PieceValueE[queen] * count_bits(b.pt_bb[c][queen]);
}

// Null or no move: empty move.
inline Move last_move(const Board & b)
{
    return b.histply > 0 ? b.history[b.histply - 1].move : Move{};
}

inline bitboard_t slider_blockers(const Board & b, Color attacker, Color king_color, bitboard_t & pinners)
{
    const square_t s = lsb(b.pt_bb[king_color][king]);
    bitboard_t blockers = 0;
    pinners = 0;
    const bitboard_t rq = b.pt_bb[attacker][queen] | b.pt_bb[attacker][rook];
    const bitboard_t bq = b.pt_bb[attacker][queen] | b.pt_bb[attacker][bishop];
    bitboard_t snipers = (get_rook_attacks(s, 0) & rq) | (get_bishop_attacks(s, 0) & bq);
    const bitboard_t occupancy = (b.color_bb[white] | b.color_bb[black]) ^ snipers;
    while (snipers) {
        const square_t sq = pop_lsb(snipers);
        const bitboard_t bb = b.between_bb[s][sq] & occupancy;
        if (bb && !(bb & (bb - 1))) {
            blockers |= bb;
            if (bb & b.color_bb[king_color])
                pinners |= 1ULL << sq;
        }
    }
    return blockers;
}

inline StructureKeys compute_keys(const Board & b)
{
    StructureKeys k;
    for (const Color c : {white, black})
        for (const PieceType pt : {pawn, knight, bishop, rook, queen, king})
            for (auto bb = b.pt_bb[c][pt]; bb;)
                k.toggle(b.zbrs, c, pt, pop_lsb(bb));
    return k;
}

// The keys after `move` by Us (board before the move).
template <Color Us>
inline StructureKeys keys_after(StructureKeys k, const Board & b, Move move)
{
    constexpr Color Them = ~Us;
    const auto & z = b.zbrs;
    const square_t from = move.src_sq(), to = move.dst_sq();
    const PieceType pt = move.src_piece();
    switch (move.flags()) {
        case Move::Flags::castle: {
            const bool kingside = to < from;
            const square_t rfrom = Us == white ? (kingside ? h1 : a1) : (kingside ? h8 : a8);
            const square_t rto = Us == white ? (kingside ? f1 : d1) : (kingside ? f8 : d8);
            k.toggle(z, Us, king, from);
            k.toggle(z, Us, king, to);
            k.toggle(z, Us, rook, rfrom);
            k.toggle(z, Us, rook, rto);
            break;
        }
        case Move::Flags::enpassant: {
            constexpr int down = Us == white ? -8 : 8;
            k.toggle(z, Us, pawn, from);
            k.toggle(z, Us, pawn, to);
            k.toggle(z, Them, pawn, static_cast<square_t>(to + down));
            break;
        }
        case Move::Flags::promote:
            k.toggle(z, Us, pawn, from);
            k.toggle(z, Us, move.promo_piece(), to);
            if (move.dst_piece() != no_piece_type)
                k.toggle(z, Them, move.dst_piece(), to);
            break;
        default:
            k.toggle(z, Us, pt, from);
            k.toggle(z, Us, pt, to);
            if (move.dst_piece() != no_piece_type)
                k.toggle(z, Them, move.dst_piece(), to);
    }
    return k;
}

// Pins are computed on first use: only SEE needs them.
struct NodeInfo {
    NodeInfo(const Board & board, const StructureKeys & k)
        : pawn_key(k.pawns + k.pawns_mirror + 0x5d1f3a7c9b2e4f61ULL), minor_key(k.minors + k.minors_mirror),
          non_pawn_key {k.non_pawn[white], k.non_pawn[black]}, b(board)
    {}

    uint64_t pawn_key, minor_key, non_pawn_key[color_nb];

    // blockers[c]: pieces shielding c's king from a slider; pinners[c]: c's
    // sliders pinning a piece to the enemy king.
    void need_pins() const
    {
        if (pins_ready)
            return;
        blockers[white] = slider_blockers(b, black, white, pinners[black]);
        blockers[black] = slider_blockers(b, white, black, pinners[white]);
        pins_ready = true;
    }
    mutable bitboard_t blockers[color_nb];
    mutable bitboard_t pinners[color_nb];

    // check_squares[pt]: where a piece of type pt of the side to move would
    // attack the enemy king.
    void need_checks() const
    {
        if (checks_ready)
            return;
        const square_t ksq = lsb(b.pt_bb[~b.side][king]);
        const bitboard_t occupied = b.color_bb[white] | b.color_bb[black];
        check_squares[pawn] = pawn_attack_table[b.side][ksq];
        check_squares[knight] = knight_attack_table[ksq];
        check_squares[bishop] = get_bishop_attacks(ksq, occupied);
        check_squares[rook] = get_rook_attacks(ksq, occupied);
        check_squares[queen] = check_squares[bishop] | check_squares[rook];
        check_squares[king] = 0;
        checks_ready = true;
    }
    mutable bitboard_t check_squares[piece_type_nb];

private:
    const Board & b;
    mutable bool pins_ready = false;
    mutable bool checks_ready = false;
};

// move_gives_check with the node's check squares and blockers. A slider's
// check squares use the occupancy before the move, which only matters when
// `from` lies between `to` and the king; then the piece already attacked the
// king, unless it promotes, so promotions take the exact path.
template <Color Us>
bool node_gives_check(Board & b, const NodeInfo & ni, nnue::Net * nnue, Move move)
{
    if (move.flags() & (Move::Flags::castle | Move::Flags::enpassant | Move::Flags::promote))
        return move_gives_check<Us>(b, nnue, move);
    const square_t from = move.src_sq();
    const square_t to = move.dst_sq();
    ni.need_checks();
    if (ni.check_squares[move.src_piece()] & (1ULL << to))
        return true;
    ni.need_pins();
    if (!(ni.blockers[~Us] & (1ULL << from)))
        return false;
    // A discovered check unless the piece stays on its line to the king.
    const square_t ksq = lsb(b.pt_bb[~Us][king]);
    return !((b.between_bb[from][ksq] >> to) & 1)
        && !((b.between_bb[to][ksq] >> from) & 1)
        && !((b.between_bb[from][to] >> ksq) & 1);
}

template <Color Us>
bool see_ge(const Board & b, const NodeInfo & ni, Move m, int threshold)
{
    if (!is_normal(m))
        return Value::draw >= threshold;
    const square_t from = m.src_sq(), to = m.dst_sq();
    int swap = PieceValueE[b.pt_mb[to]] - threshold;
    if (swap < 0)
        return false;
    swap = PieceValueE[b.pt_mb[from]] - swap;
    if (swap <= 0)
        return true;

    ni.need_pins();
    bitboard_t occupied = (b.color_bb[white] | b.color_bb[black]) ^ (1ULL << from) ^ (1ULL << to);
    Color stm = Us;
    bitboard_t attackers = attackers_to(b, to, occupied);
    const bitboard_t bishops_queens = b.pt_bb[white][bishop] | b.pt_bb[black][bishop]
                                    | b.pt_bb[white][queen] | b.pt_bb[black][queen];
    const bitboard_t rooks_queens = b.pt_bb[white][rook] | b.pt_bb[black][rook]
                                  | b.pt_bb[white][queen] | b.pt_bb[black][queen];
    bitboard_t stm_attackers, bb;
    int res = 1;
    const auto lsb_bb = [](bitboard_t x) { return x & (0 - x); };

    while (true) {
        stm = ~stm;
        attackers &= occupied;
        if (!(stm_attackers = attackers & b.color_bb[stm]))
            break;
        if (ni.pinners[~stm] & occupied) {
            stm_attackers &= ~ni.blockers[stm];
            if (!stm_attackers)
                break;
        }
        res ^= 1;
        if ((bb = stm_attackers & (b.pt_bb[white][pawn] | b.pt_bb[black][pawn]))) {
            if ((swap = PieceValueE[pawn] - swap) < res)
                break;
            occupied ^= lsb_bb(bb);
            attackers |= get_bishop_attacks(to, occupied) & bishops_queens;
        } else if ((bb = stm_attackers & (b.pt_bb[white][knight] | b.pt_bb[black][knight]))) {
            if ((swap = PieceValueE[knight] - swap) < res)
                break;
            occupied ^= lsb_bb(bb);
        } else if ((bb = stm_attackers & (b.pt_bb[white][bishop] | b.pt_bb[black][bishop]))) {
            if ((swap = PieceValueE[bishop] - swap) < res)
                break;
            occupied ^= lsb_bb(bb);
            attackers |= get_bishop_attacks(to, occupied) & bishops_queens;
        } else if ((bb = stm_attackers & (b.pt_bb[white][rook] | b.pt_bb[black][rook]))) {
            if ((swap = PieceValueE[rook] - swap) < res)
                break;
            occupied ^= lsb_bb(bb);
            attackers |= get_rook_attacks(to, occupied) & rooks_queens;
        } else if ((bb = stm_attackers & (b.pt_bb[white][queen] | b.pt_bb[black][queen]))) {
            swap = PieceValueE[queen] - swap;
            occupied ^= lsb_bb(bb);
            attackers |= (get_bishop_attacks(to, occupied) & bishops_queens)
                       | (get_rook_attacks(to, occupied) & rooks_queens);
        } else
            return (attackers & ~b.color_bb[stm]) ? res ^ 1 : res;
    }
    return static_cast<bool>(res);
}

// Generation order in colour-relative terms (from, to, promotion), so that
// score ties are broken the same way in a position and its colour mirror.
template <Color Us>
constexpr uint32_t canonical_key(Move m)
{
    constexpr int rel = Us == white ? 0 : 56;
    return static_cast<uint32_t>(((m.src_sq() ^ rel) << 12) | ((m.dst_sq() ^ rel) << 6)
                                 | (is_promotion(m) ? static_cast<int>(m.promo_piece()) : 0));
}

template <Color Us>
inline void canonical_order(Movelist & list)
{
    std::sort(list.begin(), list.end(), [](Move a, Move b) { return canonical_key<Us>(a) < canonical_key<Us>(b); });
}

struct Context {
    Worker & w;
    Board & b;
    SearchState & st;
};

struct HistoryView {
    const SearchState & st;
    Color us;
    const PieceToHistory * ch[6];
    size_t pawn_idx;
    int ply;

    int main(Move m) const { return st.main_history[us][static_cast<size_t>(history_index(m))]; }
    int cont(int k, Move m) const { return (*ch[k])[static_cast<size_t>(piece_index(us, m.src_piece()))][m.dst_sq()]; }
    int pawn(Move m) const
    {
        return st.pawn_history[pawn_idx][static_cast<size_t>(piece_index(us, m.src_piece()))][m.dst_sq()];
    }
    int lowply(Move m) const
    {
        return ply >= low_ply_history_size ? 0 : st.low_ply_history[static_cast<size_t>(ply)][static_cast<size_t>(history_index(m))];
    }
    int capt(Move m, PieceType captured) const
    {
        return st.capture_history[static_cast<size_t>(piece_index(us, m.src_piece()))][m.dst_sq()][captured];
    }
};

inline HistoryView history_view(const Context & c, const Stack * ss, Color us, const NodeInfo & ni)
{
    HistoryView hv {c.st, us, {}, ni.pawn_key & (pawn_history_size - 1), ss->ply};
    for (int k = 0; k < 6; ++k)
        hv.ch[k] = (ss - k - 1)->continuation_history;
    return hv;
}

// Most nodes are decided by the TT move or a capture, so a quiet TT move is
// checked on its own instead of generating every quiet to look it up. It
// accepts exactly the moves the generator produces: same encoding, reachable,
// and not leaving the king attacked. Only for positions not in check.
template <Color Us>
bool quiet_move_legal(const Board & b, Move m)
{
    constexpr Color Them = ~Us;
    const square_t from = m.src_sq(), to = m.dst_sq();
    const PieceType pt = m.src_piece();
    if (pt < pawn || pt > king || !((b.pt_bb[Us][pt] >> from) & 1) || m != Move{from, Us, pt, to})
        return false;
    const bitboard_t occ = b.color_bb[white] | b.color_bb[black];
    const bitboard_t to_bb = bitboard_t{1} << to;
    if (occ & to_bb)
        return false;
    bitboard_t reach = 0;
    switch (pt) {
        case pawn: {
            constexpr int up = Us == white ? 8 : -8;
            constexpr int last_rank = Us == white ? 7 : 0;
            constexpr int start_rank = Us == white ? 1 : 6;
            if (to / 8 == last_rank)
                return false;
            const int one = from + up;
            if (one >= 0 && one < 64 && !((occ >> one) & 1)) {
                reach |= bitboard_t{1} << one;
                if (from / 8 == start_rank && !((occ >> (one + up)) & 1))
                    reach |= bitboard_t{1} << (one + up);
            }
            break;
        }
        case knight: reach = knight_attack_table[from]; break;
        case bishop: reach = get_bishop_attacks(from, occ); break;
        case rook:   reach = get_rook_attacks(from, occ); break;
        case queen:  reach = get_bishop_attacks(from, occ) | get_rook_attacks(from, occ); break;
        default:     reach = king_attack_table[from]; break;
    }
    if (!(reach & to_bb))
        return false;
    const bitboard_t after = (occ & ~(bitboard_t{1} << from)) | to_bb;
    const square_t ksq = pt == king ? to : static_cast<square_t>(lsb(b.pt_bb[Us][king]));
    const bitboard_t attackers =
          (pawn_attack_table[Them][ksq] & b.pt_bb[Them][pawn])
        | (knight_attack_table[ksq] & b.pt_bb[Them][knight])
        | (king_attack_table[ksq] & b.pt_bb[Them][king])
        | (get_bishop_attacks(ksq, after) & (b.pt_bb[Them][bishop] | b.pt_bb[Them][queen]))
        | (get_rook_attacks(ksq, after) & (b.pt_bb[Them][rook] | b.pt_bb[Them][queen]));
    return !attackers;
}

template <Color Us>
bool in_legal_list(Board & b, Move m)
{
    Movelist all;
    generate_legal_moves<Us>(b, all);
    return std::ranges::find(all, m) != all.end();
}

// ------------------------------------------------------------ MovePicker --
// Late quiets stay unsorted: move-count pruning drops most of them.
// Move buffers come from a LIFO arena in SearchState (search frames stay small:
// Enyo's search threads run on the default 512 KB stack).
template <Color Us>
class MovePicker {
    struct MoveSink {
        ScoredMove *moves;
        int &count;
        Move tt_move;
        bool captures_only;
        bool found = false;

        void clear()
        {
            count = 0;
            found = false;
        }
        void emplace(Move move)
        {
            if (move == tt_move)
                found = true;
            if (!captures_only || is_tactical(move))
                moves[count++] = {0, move};
        }
    };

    enum class Band : uint8_t {
        tt, winning_captures, good_quiets, losing_captures, late_quiets,
        evasions, qsearch_captures, probcut, done
    };

    // Below it quiets are tried in generation order. At -14000, 3.4% of quiet
    // cutoffs came from that tail (diag/quiet-features).
    static constexpr int late_quiet_score = -30000;

public:
    MovePicker(Context & c, const NodeInfo & ni, const HistoryView & hv, bool in_check, Move ttm, int d, int pl)
        : c(c), ni(ni), hv(hv), tt_move(ttm), depth(d), ply(pl)
    {
        acquire();
        defer_captures = !in_check && ttm && is_normal(ttm) && !is_tactical(ttm);
        bool tt_ok = false;
        if (in_check) {
            tt_ok = generate(false, MoveGeneration::all);
            score_evasions();
            band = Band::evasions;
        } else {
            if (!defer_captures) {
                const bool found = generate(true, MoveGeneration::tactical);
                if (is_tactical(ttm) || is_promotion(ttm))
                    tt_ok = found;
                score_captures();
            }
            if (ttm && !tt_ok) {
                if (ttm.flags() == Move::Flags::castle)
                    tt_ok = in_legal_list<Us>(c.b, ttm);
                else if (!is_tactical(ttm) && !is_promotion(ttm))
                    tt_ok = quiet_move_legal<Us>(c.b, ttm);
            }
            band = depth > 0 ? Band::winning_captures : Band::qsearch_captures;
        }
        after_tt = band;
        if (tt_ok)
            band = Band::tt;
    }

    MovePicker(Context & c, const NodeInfo & ni, const HistoryView & hv, Move ttm, int th)
        : c(c), ni(ni), hv(hv), tt_move(ttm), threshold(th), depth(0), ply(0)
    {
        acquire();
        const bool found = generate(true, MoveGeneration::tactical);
        score_captures();
        band = after_tt = Band::probcut;
        if (ttm && is_tactical(ttm) && found)
            band = Band::tt;
    }

    ~MovePicker() { c.st.arena_top -= MAX_MOVES; }
    MovePicker(const MovePicker &) = delete;
    MovePicker & operator=(const MovePicker &) = delete;

    void skip_quiet_moves() { skip_quiets = true; }

    Move next_move()
    {
        for (;;) {
            switch (band) {
                case Band::tt:
                    band = after_tt;
                    return tt_move;

                case Band::winning_captures:
                    if (defer_captures) {
                        defer_captures = false;
                        generate(true, MoveGeneration::tactical);
                        score_captures();
                    }
                    while (ScoredMove * m = take_best(end)) {
                        if (see_ge<Us>(c.b, ni, m->move, -m->score / 37))
                            return m->move;
                        std::swap(*end_losing++, *m);
                    }
                    band = Band::good_quiets;
                    if (!skip_quiets) {
                        prefetch_quiet_histories();
                        generate(false, MoveGeneration::quiet);
                        score_quiets();
                    }
                    continue;

                case Band::good_quiets:
                    if (!skip_quiets) {
                        ScoredMove * m = take_best(end);
                        if (m && m->score > late_quiet_score)
                            return m->move;
                        if (m)
                            --next;
                    }
                    band = Band::losing_captures;
                    late_next = next;
                    next = moves;
                    continue;

                case Band::losing_captures:
                    if (next < end_losing)
                        return (next++)->move;
                    band = Band::late_quiets;
                    next = late_next;
                    continue;

                case Band::late_quiets:
                    if (!skip_quiets && next < end)
                        return (next++)->move;
                    band = Band::done;
                    continue;

                case Band::qsearch_captures:
                    if (defer_captures) {
                        defer_captures = false;
                        generate(true, MoveGeneration::tactical);
                        score_captures();
                    }
                    [[fallthrough]];

                case Band::evasions:
                    if (ScoredMove * m = take_best(end))
                        return m->move;
                    band = Band::done;
                    continue;

                case Band::probcut:
                    while (ScoredMove * m = take_best(end))
                        if (see_ge<Us>(c.b, ni, m->move, threshold))
                            return m->move;
                    band = Band::done;
                    continue;

                case Band::done:
                    return Move{};
            }
        }
    }

private:
    void acquire()
    {
        auto & st = c.st;
        if (st.arena_top + MAX_MOVES > st.arena.size()) {
            std::print("info string sfsearch: move arena exhausted\n");
            std::abort();
        }
        moves = next = end_losing = end = st.arena.data() + st.arena_top;
        st.arena_top += MAX_MOVES;
    }

    // Drops the TT move (tried first or illegal); true if generated.
    bool generate(bool captures_only, MoveGeneration kind)
    {
        int count = 0;
        MoveSink sink{end, count, tt_move, captures_only};
        switch (kind) {
            case MoveGeneration::tactical:
                generate_legal_moves<Us, true, true, MoveGeneration::tactical>(c.b, sink);
                break;
            case MoveGeneration::quiet:
                generate_legal_moves<Us, true, true, MoveGeneration::quiet>(c.b, sink);
                break;
            default:
                generate_legal_moves<Us>(c.b, sink);
                break;
        }
        ScoredMove * last = end + count;
        if (sink.found)
            for (ScoredMove * p = end; p < last; ++p)
                if (p->move == tt_move) {
                    *p = *--last;
                    break;
                }
        scored_begin = end;
        end = last;
        return sink.found;
    }

    ScoredMove * take_best(ScoredMove * limit)
    {
        if (next >= limit)
            return nullptr;
        ScoredMove * best = next;
        for (ScoredMove * p = next + 1; p < limit; ++p)
            if (p->score > best->score)
                best = p;
        std::swap(*best, *next);
        return next++;
    }

    // Under load these rows are mostly in L3: fetched before generation, they
    // arrive while the quiets are generated. The far continuation tables did
    // not pay (measured).
    void prefetch_quiet_histories() const
    {
        for (const PieceType pt : {pawn, knight, bishop, rook, queen, king}) {
            const auto pc = static_cast<size_t>(piece_index(Us, pt));
            const auto both = [&](const PieceToHistory & h) {
                prefetch(&h[pc][0]);
                prefetch(&h[pc][32]);
            };
            both(hv.st.pawn_history[hv.pawn_idx]);
            both(*hv.ch[0]);
            both(*hv.ch[1]);
        }
    }

    struct QuietTerms {
        bitboard_t threat_by_lesser[piece_type_nb] = {};
        bitboard_t check_squares[piece_type_nb] = {};
        bitboard_t their_king_zone = 0;
    };

    QuietTerms quiet_terms() const
    {
        constexpr Color Them = ~Us;
        const Board & b = c.b;
        QuietTerms q;
        const bitboard_t occ = b.color_bb[white] | b.color_bb[black];
        bitboard_t by_pawn = 0, by_minor = 0, by_rook = 0;
        for (auto bb = b.pt_bb[Them][pawn]; bb;)
            by_pawn |= pawn_attack_table[Us][pop_lsb(bb)];
        for (auto bb = b.pt_bb[Them][knight]; bb;)
            by_minor |= knight_attack_table[pop_lsb(bb)];
        for (auto bb = b.pt_bb[Them][bishop]; bb;)
            by_minor |= get_bishop_attacks(pop_lsb(bb), occ);
        for (auto bb = b.pt_bb[Them][rook]; bb;)
            by_rook |= get_rook_attacks(pop_lsb(bb), occ);
        q.threat_by_lesser[knight] = q.threat_by_lesser[bishop] = by_pawn;
        q.threat_by_lesser[rook] = by_minor | by_pawn;
        q.threat_by_lesser[queen] = by_rook | q.threat_by_lesser[rook];

        const square_t ksq = lsb(b.pt_bb[Them][king]);
        q.their_king_zone = king_attack_table[ksq];
        q.check_squares[pawn] = pawn_attack_table[Us][ksq];
        q.check_squares[knight] = knight_attack_table[ksq];
        q.check_squares[bishop] = get_bishop_attacks(ksq, occ);
        q.check_squares[rook] = get_rook_attacks(ksq, occ);
        q.check_squares[queen] = q.check_squares[bishop] | q.check_squares[rook];
        return q;
    }

    void score_captures()
    {
        for (ScoredMove * p = scored_begin; p < end; ++p) {
            const PieceType captured = victim(p->move);
            p->score = hv.capt(p->move, captured) + 15 * PieceValueE[captured];
        }
    }

    void score_quiets()
    {
        const QuietTerms q = quiet_terms();
        const Board & b = c.b;
        for (ScoredMove * p = scored_begin; p < end; ++p) {
            const Move m = p->move;
            const square_t from = m.src_sq(), to = m.dst_sq();
            const PieceType pt = m.src_piece();
            int v = 2 * hv.main(m);
            v += 2 * hv.pawn(m);
            v += hv.cont(0, m);
            v += hv.cont(1, m);
            v += hv.cont(2, m);
            v += hv.cont(3, m);
            v += hv.cont(5, m);
            // A check that loses material still cuts more often than its history
            // says: about a third of a safe check's bonus (fitted on Enyo's own
            // quiet cutoffs, diag/order-data).
            if ((q.check_squares[pt] >> to) & 1)
                v += see_ge<Us>(b, ni, m, -36) ? 16384 : 5700;
            const int t = 42 * (static_cast<int>((q.threat_by_lesser[pt] >> from) & 1)
                              - static_cast<int>((q.threat_by_lesser[pt] >> to) & 1));
            v += PieceValueE[pt] * t;
            // Next to their king a piece usually just hangs to it (fitted on
            // Enyo's quiet cutoffs, diag/quiet-features).
            v -= ((q.their_king_zone >> to) & 1) * 13500;
            if (ply < low_ply_history_size)
                v += 8 * hv.lowply(m) / (1 + ply);
            p->score = v;
        }
    }

    void score_evasions()
    {
        for (ScoredMove * p = scored_begin; p < end; ++p) {
            const Move m = p->move;
            p->score = is_tactical(m) ? PieceValueE[victim(m)] + (1 << 28)
                                      : hv.main(m) + hv.cont(0, m);
        }
    }

    Context & c;
    const NodeInfo & ni;
    const HistoryView & hv;
    Move tt_move;
    // [moves, end_losing): losing captures; [next, end): moves not yet tried.
    ScoredMove *moves, *next, *end_losing, *end, *scored_begin = nullptr, *late_next = nullptr;
    Band band = Band::done, after_tt = Band::done;
    int threshold = 0;
    int depth;
    int ply;
    bool skip_quiets = false;
    bool defer_captures = false;
};

// ------------------------------------------------------------- histories --
inline int value_draw(uint64_t nodes) { return Value::draw - 1 + static_cast<int>(nodes & 0x2); }

// With contempt the engine scores a draw as -contempt on its own plies (so
// +contempt on the opponent's), which keeps it playing on in positions that
// are not worse instead of steering into repetitions. The lichess bot sets it
// from the rating difference.
inline int draw_bound(const Stack * ss)
{
    const int contempt = cfgmgr.root_repetition_contempt;
    return contempt <= 0 ? static_cast<int>(Value::draw) : (ss->ply & 1) ? contempt : -contempt;
}

inline int draw_score(const Stack * ss, uint64_t nodes)
{
    return cfgmgr.root_repetition_contempt <= 0 ? value_draw(nodes) : draw_bound(ss);
}

inline int value_to_tt(int v, int ply) { return is_win(v) ? v + ply : is_loss(v) ? v - ply : v; }

inline int value_from_tt(int v, int ply, int r50c)
{
    if (!is_valid(v))
        return Value::none;
    if (is_win(v)) {
        if (is_mate(v) && Value::mate - v > 100 - r50c)
            return tb_win_bound - 1;
        if (tb_score - v > 100 - r50c)
            return tb_win_bound - 1;
        return v - ply;
    }
    if (is_loss(v)) {
        if (is_mated(v) && Value::mate + v > 100 - r50c)
            return tb_loss_bound + 1;
        if (tb_score + v > 100 - r50c)
            return tb_loss_bound + 1;
        return v + ply;
    }
    return v;
}

template <typename State>
inline auto & pawn_correction(State & st, const NodeInfo & ni, Color us, const Board & b)
{
    const bool queen_present = (b.pt_bb[white][queen] | b.pt_bb[black][queen]) != 0;
    return st.correction_history[ni.pawn_key & (correction_history_size - 1)][us].pawn[queen_present];
}

inline int correction_value(const SearchState & st, const NodeInfo & ni, Color us, const Board & b, const Stack * ss)
{
    const Move m = (ss - 1)->current_move;
    const int pcv = pawn_correction(st, ni, us, b);
    const int micv = st.correction_history[ni.minor_key & (correction_history_size - 1)][us].minor;
    const int wnpcv = st.correction_history[ni.non_pawn_key[white] & (correction_history_size - 1)][us].non_pawn_white;
    const int bnpcv = st.correction_history[ni.non_pawn_key[black] & (correction_history_size - 1)][us].non_pawn_black;
    int cntcv = 64049;
    if (m) {
        const auto pc = static_cast<size_t>(piece_index(~us, b.pt_mb[m.dst_sq()]));
        cntcv = params::corr_cont * ((*(ss - 2)->continuation_correction_history)[pc][m.dst_sq()]
                        + (*(ss - 4)->continuation_correction_history)[pc][m.dst_sq()]);
    }
    return params::corr_pawn * pcv + params::corr_minor * micv + params::corr_non_pawn * (wnpcv + bnpcv) + cntcv;
}

inline int to_corrected_static_eval(int v, int cv)
{
    const int corr = static_cast<int>(static_cast<int64_t>(cv) * 100 / (int64_t{131072} * 208));
    return std::clamp(v + corr, tb_loss_bound + 1, tb_win_bound - 1);
}

constexpr std::array<std::pair<int, int>, 6> continuation_weights = {
    {{1, 520}, {2, 390}, {3, 145}, {4, 251}, {5, 66}, {6, 209}}};
constexpr int continuation_agreement[] = {94, 103, 110, 106, 119, 126, 121};
constexpr int near_continuation_step = 73;

struct HistoryWriter {
    SearchState & st;
    const NodeInfo & ni;
    const Board & b;

    int16_t & main(Color side, Move m) { return st.main_history[side][static_cast<size_t>(history_index(m))]; }
    int16_t & pawn(int pc, square_t to)
    {
        return st.pawn_history[ni.pawn_key & (pawn_history_size - 1)][static_cast<size_t>(pc)][to];
    }
    int16_t & capture(int pc, square_t to, PieceType victim)
    {
        return st.capture_history[static_cast<size_t>(pc)][to][victim];
    }

    void add_main(Color side, Move m, int v) { apply_bonus<main_history_limit>(main(side, m), v); }
    void add_pawn(int pc, square_t to, int v) { apply_bonus<pawn_history_limit>(pawn(pc, to), v); }
    void add_capture(int pc, square_t to, PieceType victim, int v)
    {
        apply_bonus<capture_history_limit>(capture(pc, to, victim), v);
    }
    void add_tt_move(int v) { apply_bonus<tt_move_history_limit>(st.tt_move_history, v); }

    static void add_continuation(Stack * ss, int pc, square_t to, int v)
    {
        int agreeing = 0;
        for (const auto [back, weight] : continuation_weights) {
            if (ss->in_check && back > 2)
                break;
            if (!(ss - back)->current_move)
                continue;
            auto & entry = (*(ss - back)->continuation_history)[static_cast<size_t>(pc)][to];
            agreeing += entry > 0;
            const int step = static_cast<int>(int64_t{v} * weight * continuation_agreement[agreeing] / 65536);
            apply_bonus<continuation_history_limit>(entry, step + near_continuation_step * (back < 2));
        }
    }

    void add_quiet(Color us, Stack * ss, Move move, int v)
    {
        add_main(us, move, v);
        if (ss->ply < low_ply_history_size)
            apply_bonus<main_history_limit>(st.low_ply_history[static_cast<size_t>(ss->ply)][static_cast<size_t>(history_index(move))],
                                            v * params::hist_low_ply / 1024);
        const int pc = piece_index(us, move.src_piece());
        add_continuation(ss, pc, move.dst_sq(), v * params::hist_cont / 1024);
        add_pawn(pc, move.dst_sq(), v * (v > -4 ? params::hist_pawn_bonus : params::hist_pawn_malus) / 1024);
    }

    void add_correction(Color us, Stack * ss, int v)
    {
        constexpr int non_pawn_weight = 186;
        auto & bundles = st.correction_history;
        apply_bonus<correction_history_limit>(pawn_correction(st, ni, us, b), v);
        apply_bonus<correction_history_limit>(bundles[ni.minor_key & (correction_history_size - 1)][us].minor, v * 150 / 128);
        apply_bonus<correction_history_limit>(bundles[ni.non_pawn_key[white] & (correction_history_size - 1)][us].non_pawn_white,
                                              v * non_pawn_weight / 128);
        apply_bonus<correction_history_limit>(bundles[ni.non_pawn_key[black] & (correction_history_size - 1)][us].non_pawn_black,
                                              v * non_pawn_weight / 128);
        if (const Move m = (ss - 1)->current_move) {
            const square_t to = m.dst_sq();
            const auto pc = static_cast<size_t>(piece_index(~us, b.pt_mb[to]));
            apply_bonus<correction_history_limit>((*(ss - 2)->continuation_correction_history)[pc][to], v * 130 / 128);
            apply_bonus<correction_history_limit>((*(ss - 4)->continuation_correction_history)[pc][to], v * 70 / 128);
        }
    }
};

struct SearchedList {
    Move m[searched_list_capacity];
    uint32_t effort[searched_list_capacity];
    uint64_t total_effort = 0;
    int n = 0;
    void push_back(Move x, uint32_t nodes)
    {
        if (n == searched_list_capacity)
            return;
        m[n] = x;
        effort[n++] = nodes;
        total_effort += nodes;
    }
    int size() const { return n; }

    // 1024 for a move that cost the average of the list.
    int relative_effort(int i) const
    {
        return static_cast<int>(1024 * uint64_t{effort[i]} * static_cast<uint64_t>(n) / total_effort);
    }
};

inline void reward_cutoff(HistoryWriter & h, Color us, Stack * ss, Move best_move, int prev_sq,
                          const SearchedList & quiets_searched, const SearchedList & captures_searched,
                          int depth, Move tt_move, bool pv_node)
{
    int gain = std::min(params::hist_bonus_mult * depth - params::hist_bonus_base, params::hist_bonus_max)
             + params::hist_bonus_tt * (best_move == tt_move) + (ss - 1)->stat_score / params::hist_bonus_stat_div;
    const int loss = std::min(params::hist_malus_mult * depth - params::hist_malus_base, params::hist_malus_max);

    if (!pv_node)
        gain += static_cast<int>(gain * uint64_t(quiets_searched.size() + captures_searched.size()) / 256);

    if (!is_tactical(best_move)) {
        h.add_quiet(us, ss, best_move, gain * params::hist_quiet_bonus / 1024);
        // A refuted quiet that took many nodes was the costlier mistake in
        // the ordering, so it is pushed further back.
        const int quiet_loss = loss * params::hist_quiet_malus / 1024;
        for (int i = 0; i < quiets_searched.size(); ++i) {
            const int share = std::min(params::hist_malus_even + quiets_searched.relative_effort(i) * params::hist_malus_effort / 1024,
                                       params::hist_malus_top);
            h.add_quiet(us, ss, quiets_searched.m[i], -quiet_loss * share / 1024);
        }
    } else
        h.add_capture(piece_index(us, best_move.src_piece()), best_move.dst_sq(), victim(best_move),
                      gain * params::hist_capt_bonus / 1024);

    const Move lm = last_move(h.b);
    if (prev_sq != 64 && ((ss - 1)->move_count == 1 + (ss - 1)->tt_hit) && !(lm && lm.dst_piece() != no_piece_type))
        HistoryWriter::add_continuation(ss - 1, piece_index(~us, h.b.pt_mb[prev_sq]), static_cast<square_t>(prev_sq),
                                        -loss * params::hist_prior_malus / 1024);

    for (int i = 0; i < captures_searched.size(); ++i) {
        const Move m = captures_searched.m[i];
        h.add_capture(piece_index(us, m.src_piece()), m.dst_sq(), victim(m), -loss * params::hist_capt_malus / 1024);
    }
}

inline int reduction(const SearchState & st, bool i, int d, int mn, int delta)
{
    const int reduction_scale = st.reductions[d] * st.reductions[mn];
    return reduction_scale - delta * params::lmr_delta / st.root_delta + !i * reduction_scale * params::lmr_not_improving / 512 + params::lmr_offset;
}

inline bool is_shuffling(Move move, Stack * ss, const Board & b)
{
    if (is_tactical(move) || rule50_count(b) < 10)
        return false;
    if (plies_from_null(b, 6) < 6 || ss->ply < 20)
        return false;
    return move.src_sq() == (ss - 2)->current_move.dst_sq()
        && (ss - 2)->current_move.src_sq() == (ss - 4)->current_move.dst_sq();
}

// The bundles the child node reads: fetched before the move is made, they
// arrive while the board and the features are updated.
inline void prefetch_corrections(const SearchState & st, const Board & b, const StructureKeys & keys, Color child)
{
    const NodeInfo ni {b, keys};
    for (const uint64_t key : {ni.pawn_key, ni.minor_key, ni.non_pawn_key[white], ni.non_pawn_key[black]})
        prefetch(&st.correction_history[key & (correction_history_size - 1)][child]);
}

// --------------------------------------------------------- make / unmake --
template <Color Us>
inline void do_move(Context & c, Move move, Stack * ss)
{
    tt::ttable.prefetch(prefetch_key<Us>(c.b, move));
    const bool capture = is_tactical(move);
    ++c.w.si.nodes;
    (ss + 1)->keys = keys_after<Us>(ss->keys, c.b, move);
    prefetch_corrections(c.st, c.b, (ss + 1)->keys, ~Us);
    apply_move<Us, true, true>(c.b, move, &c.w.si.nnue);
    tt::ttable.prefetch(tt_key(c.b));
    const auto pc = static_cast<size_t>(piece_index(Us, move.src_piece()));
    ss->current_move = move;
    ss->continuation_history = &c.st.continuation_history[ss->in_check][capture][pc][move.dst_sq()];
    ss->continuation_correction_history = &c.st.continuation_correction_history[pc][move.dst_sq()];
}

template <Color Us>
inline void undo_move(Context & c)
{
    revert_move<Us, true, true>(c.b, &c.w.si.nnue);
}

template <Color Us>
inline void do_null_move(Context & c, Stack * ss)
{
    c.w.si.nnue.push(c.b);
    (ss + 1)->keys = ss->keys;
    apply_null_move<Us>(c.b);
    // Enyo leaves the null entry's hash unset; the repetition code needs it.
    c.b.history[c.b.histply - 1].hash = c.b.hash;
    ss->current_move = Move{};
    ss->continuation_history = &c.st.continuation_history[0][0][0][0];
    ss->continuation_correction_history = &c.st.continuation_correction_history[0][0];
}

template <Color Us>
inline void undo_null_move(Context & c)
{
    revert_null_move<Us>(c.b);
    c.w.si.nnue.pop();
}

template <Color Us>
inline int clamped_evaluate(Context & c)
{
    const int v = static_cast<int>(evaluate<Us>(c.b, c.w));
    return std::clamp(v, tb_loss_bound + 1, tb_win_bound - 1);
}

template <Color Us>
inline bool tt_move_legal(Context & c, Move m)
{
    Movelist all;
    generate_legal_moves<Us>(c.b, all);
    return std::ranges::find(all, m) != all.end();
}

// -------------------------------------------------------------- qsearch ---
template <Color Us, NodeType node_type>
int qsearch(Context & c, Stack * ss, int alpha, int beta)
{
    static_assert(node_type != NodeType::Root);
    constexpr Color Them = ~Us;
    constexpr bool pv_node = node_type == NodeType::PV;
    Board & b = c.b;
    SearchState & st = c.st;

    if (alpha < draw_bound(ss) && upcoming_repetition(b, ss->ply)) {
        alpha = draw_score(ss, c.w.si.nodes);
        if (alpha >= beta)
            return alpha;
    }

    PvLine pv;
    Move best_move {};
    int best_value, value, futility_base;
    int move_count = 0;

    if constexpr (pv_node) {
        (ss + 1)->pv = &pv;
        ss->pv->clear();
    }
    ss->in_check = is_check<Us>(b);

    if (pv_node && st.sel_depth < ss->ply + 1)
        st.sel_depth = ss->ply + 1;

    if (is_draw<Us>(b, ss->ply, ss->in_check) || ss->ply >= MAX_PLY)
        return (ss->ply >= MAX_PLY && !ss->in_check) ? clamped_evaluate<Us>(c) : draw_bound(ss);

    const uint64_t pos_key = tt_key(b);
    tt::Transposition::Probe tt_data;
    const bool tt_hit = tt::ttable.read(pos_key, tt_data);
    ss->tt_hit = tt_hit;
    tt_data.move = tt_hit ? tt_data.move : Move{};
    tt_data.value = tt_hit ? value_from_tt(tt_data.value, ss->ply, rule50_count(b)) : Value::none;
    const bool pv_hit = tt_hit && tt_data.is_pv;

    if (!pv_node && tt_data.depth >= qs_depth && is_valid(tt_data.value)
        && (tt_data.bound & (tt_data.value >= beta ? bound_lower : bound_upper)))
        return tt_data.value;

    const NodeInfo ni(b, ss->keys);

    int unadjusted_static_eval = Value::none;
    if (ss->in_check)
        best_value = futility_base = -Value::infinite;
    else {
        const int correction = correction_value(st, ni, Us, b, ss);
        if (ss->tt_hit) {
            unadjusted_static_eval = is_valid(tt_data.eval) ? tt_data.eval : clamped_evaluate<Us>(c);
            ss->static_eval = best_value = to_corrected_static_eval(unadjusted_static_eval, correction);
            if (is_valid(tt_data.value) && !is_decisive(tt_data.value)
                && (tt_data.bound & (tt_data.value > best_value ? bound_lower : bound_upper)))
                best_value = tt_data.value;
        } else {
            unadjusted_static_eval = clamped_evaluate<Us>(c);
            ss->static_eval = best_value = to_corrected_static_eval(unadjusted_static_eval, correction);
        }

        if (best_value >= beta) {
            if (!is_decisive(best_value))
                best_value = (441 * best_value + 583 * beta) / 1024;
            if (!ss->tt_hit)
                tt::ttable.write(pos_key, Value::none, false, bound_lower, unsearched_depth, Move{},
                                 unadjusted_static_eval);
            return best_value;
        }
        if (best_value > alpha)
            alpha = best_value;
        futility_base = ss->static_eval + params::qs_futility_base;
    }

    const int prev_sq = (ss - 1)->current_move ? (ss - 1)->current_move.dst_sq() : 64;
    const HistoryView hv = history_view(c, ss, Us, ni);

    MovePicker<Us> mp(c, ni, hv, ss->in_check, tt_data.move, qs_depth, ss->ply);

    Move move;
    while ((move = mp.next_move())) {
        const bool capture = is_tactical(move);
        move_count++;

        if (!is_loss(best_value)) {
            if (move.dst_sq() != prev_sq && !is_loss(futility_base) && !is_promotion(move)
                && !node_gives_check<Us>(b, ni, &c.w.si.nnue, move)) {
                if (move_count > 2)
                    continue;
                const int futility_value = futility_base + PieceValueE[victim(move)];
                if (futility_value <= alpha) {
                    best_value = std::max(best_value, futility_value);
                    continue;
                }
                if (!see_ge<Us>(b, ni, move, alpha - futility_base)) {
                    best_value = std::max(best_value, std::min(alpha, futility_base));
                    continue;
                }
            }
            if (!capture)
                continue;
            if (!see_ge<Us>(b, ni, move, -params::qs_see_margin))
                continue;
        }

        do_move<Us>(c, move, ss);
        value = -qsearch<Them, node_type>(c, ss + 1, -beta, -alpha);
        undo_move<Us>(c);

        if (value > best_value) {
            best_value = value;
            if (value > alpha) {
                best_move = move;
                if constexpr (pv_node)
                    ss->pv->update(move, (ss + 1)->pv);
                if (value < beta)
                    alpha = value;
                else
                    break;
            }
        }
    }

    if (!move_count) {
        if (ss->in_check)
            return mated_in_ply(ss->ply);
        constexpr Direction Up = Us == white ? north : south;
        const Move lm = last_move(b);
        const bitboard_t empty = ~(b.color_bb[white] | b.color_bb[black]);
        if (!(shift<Up>(b.pt_bb[Us][pawn]) & empty) && !non_pawn_material(b, Us)
            && lm && lm.dst_piece() >= knight && generate_legal_moves<Us>(b).empty())
            best_value = Value::draw;
    }

    if (!is_decisive(best_value) && best_value > beta)
        best_value = (462 * best_value + 562 * beta) / 1024;

    tt::ttable.write(pos_key, value_to_tt(best_value, ss->ply), pv_hit,
                        best_value >= beta ? bound_lower : bound_upper, qs_depth, best_move,
                        unadjusted_static_eval);
    return best_value;
}

// --------------------------------------------------------------- search ---
// Phases are forced inline, so a node keeps one stack frame.
#define PHASE inline __attribute__((always_inline))

template <Color Us, NodeType node_type>
int negamax(Context & c, Stack * ss, int alpha, int beta, int depth, bool cut_node);

template <Color Us, NodeType node_type>
struct Node {
    static constexpr bool pv_node = node_type != NodeType::NonPV;
    static constexpr bool root_node = node_type == NodeType::Root;

    Node(Context & ctx, Stack * s, int a, int bt, int d, bool cut)
        : c(ctx), b(ctx.b), st(ctx.st), w(ctx.w), ss(s), alpha(a), beta(bt), depth(d), cut_node(cut),
          all_node(!(pv_node || cut)),
          seek_mate(st.root_depth >= 16 && std::abs(st.root_moves[st.pv_idx].score) >= 962),
          bare_king(b.color_bb[white] == b.pt_bb[white][king] || b.color_bb[black] == b.pt_bb[black][king]),
          prior_capture(last_move(b) && last_move(b).dst_piece() != no_piece_type),
          prev_sq((ss - 1)->current_move ? (ss - 1)->current_move.dst_sq() : 64),
          prior_reduction((ss - 1)->reduction),
          ni(b, ss->keys),
          correction(correction_value(st, ni, Us, b, ss)),
          hv(history_view(ctx, ss, Us, ni)),
          excluded_move(ss->excluded_move),
          pos_key(tt_key(b))
    {
        (ss - 1)->reduction = 0;
        ss->stat_score = 0;
        (ss + 2)->cutoff_count = 0;

        tt_hit = tt::ttable.read(pos_key, tt);
        ss->tt_hit = tt_hit;
        tt.move = root_node ? st.root_moves[st.pv_idx].pv[0] : tt_hit ? tt.move : Move{};
        tt.value = tt_hit ? value_from_tt(tt.value, ss->ply, rule50_count(b)) : Value::none;
        ss->tt_pv = excluded_move ? ss->tt_pv : pv_node || (tt_hit && tt.is_pv);
        tt_capture = tt.move && is_tactical(tt.move);
    }

    Context & c;
    Board & b;
    SearchState & st;
    Worker & w;
    Stack * const ss;
    int alpha, beta, depth;
    const bool cut_node, all_node;
    const bool seek_mate;
    // Against a bare king every position scores the same known win, so pruning
    // on the static eval cuts the mating lines before the search reaches them.
    const bool bare_king;
    const bool prior_capture;
    const int prev_sq;  // 64 without a previous move
    const int prior_reduction;
    const NodeInfo ni;
    const int correction;
    const HistoryView hv;
    const Move excluded_move;
    const uint64_t pos_key;
    tt::Transposition::Probe tt;
    bool tt_hit, tt_capture;
    int eval = Value::none;
    int unadjusted_static_eval = Value::none;
    bool improving = false, opponent_worsening = false;
    int best_value = -Value::infinite, max_value = Value::infinite;
    Move best_move {};
    int move_count = 0;
    int us_non_pawn_material = 0;
    int reduction_bias = 0;
    PvLine pv;
    SearchedList captures_searched, quiets_searched;
};

struct MoveStep {
    Move move;
    bool capture, gives_check;
    int moved_piece;
    square_t to;
    int new_depth;
    int extension = 0;
    int r;  // reduction in 1/1024 plies
};

template <Color Us, NodeType node_type>
PHASE std::optional<int> enter_node(Context & c, Stack * ss, int & alpha, int & beta)
{
    constexpr bool pv_node = node_type != NodeType::NonPV;
    constexpr bool root_node = node_type == NodeType::Root;
    Board & b = c.b;
    SearchState & st = c.st;
    Worker & w = c.w;

    if (!root_node && alpha < draw_bound(ss) && upcoming_repetition(b, ss->ply)) {
        alpha = draw_score(ss, w.si.nodes);
        if (alpha >= beta)
            return alpha;
    }

    ss->in_check = is_check<Us>(b);
    ss->move_count = 0;
    ss->follow_pv = root_node
                || ((ss - 1)->follow_pv
                    && (static_cast<size_t>(ss->ply - 1) < st.last_iteration_pv.size()
                        && (ss - 1)->current_move == st.last_iteration_pv[static_cast<size_t>(ss->ply - 1)]));

    (void)w.time_expired();  // sets the stop flag

    if (pv_node && st.sel_depth < ss->ply + 1)
        st.sel_depth = ss->ply + 1;

    if (!root_node) {
        if (thread::pool.stop.load(std::memory_order_relaxed) || is_draw<Us>(b, ss->ply, ss->in_check)
            || ss->ply >= MAX_PLY)
            return (ss->ply >= MAX_PLY && !ss->in_check) ? clamped_evaluate<Us>(c) : draw_score(ss, w.si.nodes);

        alpha = std::max(mated_in_ply(ss->ply), alpha);
        beta = std::min(mate_in_ply(ss->ply + 1), beta);
        if (alpha >= beta)
            return alpha;
    }
    return std::nullopt;
}

template <Color Us, NodeType node_type>
PHASE bool tt_cutoff(Node<Us, node_type> & n)
{
    constexpr Color Them = ~Us;
    constexpr bool pv_node = node_type != NodeType::NonPV;
    Stack * ss = n.ss;
    const auto & tt = n.tt;

    if (!pv_node && !n.excluded_move && tt.depth > n.depth - (tt.value <= n.beta) && is_valid(tt.value)
        && (tt.bound & (tt.value >= n.beta ? bound_lower : bound_upper))
        && (n.cut_node == (tt.value >= n.beta) || n.depth > 4)) {
        if (tt.move && tt.value >= n.beta) {
            if (!n.tt_capture)
                HistoryWriter{n.st, n.ni, n.b}.add_quiet(Us, ss, tt.move, std::min(params::tt_cut_bonus_mult * n.depth, params::tt_cut_bonus_max));
            if (n.prev_sq != 64 && (ss - 1)->move_count < 5 && !n.prior_capture)
                HistoryWriter::add_continuation(ss - 1, piece_index(Them, n.b.pt_mb[n.prev_sq]),
                                              static_cast<square_t>(n.prev_sq), -params::tt_cut_malus);
        }
        if (rule50_count(n.b) < 96) {
            if (n.depth >= 7 && tt.move && tt_move_legal<Us>(n.c, tt.move) && !is_decisive(tt.value)) {
                apply_move<Us, true, false>(n.b, tt.move);
                const uint64_t next_pos_key = tt_key(n.b);
                tt::Transposition::Probe tt_next;
                const bool hit_next = tt::ttable.read(next_pos_key, tt_next);
                revert_move<Us, true, false>(n.b);
                const int next_value = hit_next ? tt_next.value : Value::none;
                if (!is_valid(next_value))
                    return true;
                if ((tt.value >= n.beta) == (-next_value >= n.beta))
                    return true;
            } else
                return true;
        }
    } else if (!pv_node && !n.excluded_move && tt.depth > n.depth - (tt.value <= n.beta) && is_valid(tt.value)
               && tt.bound != bound_exact && (tt.bound & (tt.value >= n.beta ? bound_upper : bound_lower))
               && n.depth > 5) {
        tt::ttable.penalize(n.pos_key);
    }
    return false;
}

template <Color Us, NodeType node_type>
PHASE void evaluate_node(Node<Us, node_type> & n)
{
    Stack * ss = n.ss;
    if (ss->in_check)
        ss->static_eval = n.eval = (ss - 2)->static_eval;
    else if (n.excluded_move)
        n.unadjusted_static_eval = n.eval = ss->static_eval;
    else if (ss->tt_hit) {
        n.unadjusted_static_eval = is_valid(n.tt.eval) ? n.tt.eval : clamped_evaluate<Us>(n.c);
        ss->static_eval = n.eval = to_corrected_static_eval(n.unadjusted_static_eval, n.correction);
        if (is_valid(n.tt.value) && (n.tt.bound & (n.tt.value > n.eval ? bound_lower : bound_upper)))
            n.eval = n.tt.value;
    } else {
        n.unadjusted_static_eval = clamped_evaluate<Us>(n.c);
        ss->static_eval = n.eval = to_corrected_static_eval(n.unadjusted_static_eval, n.correction);
        tt::ttable.write(n.pos_key, Value::none, ss->tt_pv, bound_none, unsearched_depth, Move{},
                         n.unadjusted_static_eval);
    }

    n.improving = ss->static_eval > (ss - 2)->static_eval;
    n.opponent_worsening = ss->static_eval > -(ss - 1)->static_eval;

    if (n.prior_reduction >= 3 && !n.opponent_worsening)
        n.depth++;
    if (n.prior_reduction >= 2 && n.depth >= 2 && ss->static_eval + (ss - 1)->static_eval > params::hindsight_margin)
        n.depth--;
}

template <Color Us, NodeType node_type>
PHASE std::optional<int> probe_tablebase(Node<Us, node_type> & n)
{
    constexpr bool pv_node = node_type != NodeType::NonPV;
    constexpr bool root_node = node_type == NodeType::Root;
    if constexpr (Constexpr::use_syzygy) {
        Board & b = n.b;
        if (!root_node && !n.excluded_move && cfgmgr.use_syzygy && !n.w.si.suppress_tablebase_cutoffs) {
            const int cardinality = static_cast<int>(syzygy::largest());
            const int pieces_count = count_bits(b.color_bb[white] | b.color_bb[black]);
            if (cardinality > 0 && pieces_count <= cardinality && (pieces_count < cardinality || n.depth >= 1)
                && rule50_count(b) == 0 && !b.gamestate.can_castle(CastlingRights::any_castling)) {
                const auto status = syzygy::WDL_probe(b);
                if (status != syzygy::Status::Error) {
                    const int tb_value = tb_score - n.ss->ply;
                    const int value = status == syzygy::Status::Loss ? -tb_value
                                    : status == syzygy::Status::Win  ? tb_value
                                                                     : Value::draw;
                    const int bnd = status == syzygy::Status::Loss ? bound_upper
                                  : status == syzygy::Status::Win  ? bound_lower
                                                                   : bound_exact;
                    if (bnd == bound_exact || (bnd == bound_lower ? value >= n.beta : value <= n.alpha)) {
                        tt::ttable.write(n.pos_key, value_to_tt(value, n.ss->ply), n.ss->tt_pv, bnd,
                                         std::min(MAX_PLY - 1, n.depth + 6), Move{});
                        return value;
                    }
                    if (pv_node) {
                        if (bnd == bound_lower)
                            n.best_value = value, n.alpha = std::max(n.alpha, n.best_value);
                        else
                            n.max_value = value;
                    }
                }
            }
        }
    }
    return std::nullopt;
}

template <Color Us, NodeType node_type>
PHASE void credit_previous_move(Node<Us, node_type> & n)
{
    constexpr Color Them = ~Us;
    Stack * ss = n.ss;
    const Move prev = (ss - 1)->current_move;
    if (prev && !(ss - 1)->in_check && !n.prior_capture) {
        const int eval_diff = std::clamp(-((ss - 1)->static_eval + ss->static_eval), -91, 93) + 29;
        HistoryWriter h {n.st, n.ni, n.b};
        h.add_main(Them, prev, eval_diff * params::eval_diff_main);
        if (!n.tt_hit && n.b.pt_mb[n.prev_sq] != pawn && !is_promotion(prev))
            h.add_pawn(piece_index(Them, n.b.pt_mb[n.prev_sq]), static_cast<square_t>(n.prev_sq),
                       eval_diff * params::eval_diff_pawn);
    }
}

template <Color Us, NodeType node_type>
PHASE std::optional<int> prune_node(Node<Us, node_type> & n)
{
    constexpr Color Them = ~Us;
    constexpr bool pv_node = node_type != NodeType::NonPV;
    Context & c = n.c;
    Stack * ss = n.ss;
    const int depth = n.depth;
    const int beta = n.beta;
    const int eval = n.eval;

    if (!pv_node && eval < n.alpha - params::razor_mult * depth * depth)
        return qsearch<Us, NodeType::NonPV>(c, ss, n.alpha, beta);

    if (!ss->tt_pv && depth < (n.seek_mate ? 6 : 19) && eval >= beta && (!n.tt.move || n.tt_capture)
        && !is_loss(beta) && !is_win(eval)) {
        int futility_mult = std::min(params::rfp_mult_base + depth * 2, params::rfp_mult_cap);
        futility_mult -= params::rfp_tt_miss * !ss->tt_hit;
        const int futility_margin = futility_mult * depth
                                 - (params::rfp_improving * n.improving + params::rfp_worsening * n.opponent_worsening) * futility_mult / 1024
                                 + std::abs(n.correction) / 412700;
        if (eval - futility_margin >= beta)
            return (params::rfp_beta_weight * beta + (1024 - params::rfp_beta_weight) * eval) / 1024;
    }

    if (n.cut_node && ss->static_eval >= beta - params::nmp_depth_mult * depth - params::nmp_improving * n.improving + params::nmp_base && !n.excluded_move
        && non_pawn_material(n.b, Us) && ss->ply >= n.st.nmp_min_ply && beta >= -962) {
        const int R = params::nmp_r_base + depth / params::nmp_r_div + std::max((ss->static_eval - beta) / 123, 0);
        do_null_move<Us>(c, ss);
        const int null_value = -negamax<Them, NodeType::NonPV>(c, ss + 1, -beta, -beta + 1, depth - R, false);
        undo_null_move<Us>(c);

        if (null_value >= beta && !is_win(null_value)) {
            if (n.st.nmp_min_ply || depth < 16)
                return null_value;
            n.st.nmp_min_ply = ss->ply + 3 * (depth - R) / 4;
            const int v = negamax<Us, NodeType::NonPV>(c, ss, beta - 1, beta, depth - R, false);
            n.st.nmp_min_ply = 0;
            if (v >= beta)
                return null_value;
        }
    }

    n.improving |= ss->static_eval >= beta;

    if (!ss->follow_pv && !n.all_node && n.depth >= 6 && !n.tt.move)
        n.depth--;

    const int prob_cut_beta = beta + params::probcut_margin - params::probcut_improving * n.improving;
    if (n.depth >= 3 && !is_decisive(beta) && !(is_valid(n.tt.value) && n.tt.value < prob_cut_beta)) {
        MovePicker<Us> mp(c, n.ni, n.hv, n.tt.move, prob_cut_beta - ss->static_eval);
        const int prob_cut_depth = n.depth - (n.improving ? 5 : 3);
        Move move;
        while ((move = mp.next_move())) {
            if (move == n.excluded_move)
                continue;
            do_move<Us>(c, move, ss);
            int value = -qsearch<Them, NodeType::NonPV>(c, ss + 1, -prob_cut_beta, -prob_cut_beta + 1);
            if (value >= prob_cut_beta && prob_cut_depth > 0)
                value = -negamax<Them, NodeType::NonPV>(c, ss + 1, -prob_cut_beta, -prob_cut_beta + 1, prob_cut_depth,
                                                       !n.cut_node);
            undo_move<Us>(c);
            if (value >= prob_cut_beta) {
                tt::ttable.write(n.pos_key, value_to_tt(value, ss->ply), ss->tt_pv, bound_lower, prob_cut_depth + 1,
                                 move, n.unadjusted_static_eval);
                if (!is_decisive(value))
                    return value - (prob_cut_beta - beta);
            }
        }
    }
    return std::nullopt;
}

template <Color Us, NodeType node_type>
PHASE std::optional<int> tt_probcut(Node<Us, node_type> & n)
{
    const int prob_cut_beta = n.beta + params::probcut_tt_margin;
    if ((n.tt.bound & bound_lower) && n.tt.depth >= n.depth - 4 && n.tt.value >= prob_cut_beta
        && !is_decisive(n.beta) && is_valid(n.tt.value) && !is_decisive(n.tt.value))
        return prob_cut_beta;
    return std::nullopt;
}

template <Color Us, NodeType node_type>
PHASE MoveStep begin_move(Node<Us, node_type> & n, Move move)
{
    constexpr bool pv_node = node_type != NodeType::NonPV;
    Stack * ss = n.ss;
    ss->move_count = ++n.move_count;
    if (pv_node)
        (ss + 1)->pv = nullptr;

    MoveStep m;
    m.move = move;
    m.capture = is_tactical(move);
    m.moved_piece = piece_index(Us, move.src_piece());
    m.gives_check = node_gives_check<Us>(n.b, n.ni, &n.w.si.nnue, move);
    m.to = move.dst_sq();
    m.new_depth = n.depth - 1;

    const int delta = n.beta - n.alpha;
    m.r = reduction(n.st, n.improving, n.depth, n.move_count, delta);
    if (ss->tt_pv)
        m.r += params::lmr_ttpv_base;
    return m;
}

constexpr int capture_futility_depth = 8;
constexpr int quiet_futility_depth = 12;

template <Color Us, NodeType node_type>
PHASE bool prune_capture(Node<Us, node_type> & n, const MoveStep & m, int lmr_depth)
{
    const Move move = m.move;
    const PieceType captured_piece = victim(move);
    const int capt_hist = n.hv.capt(move, captured_piece);

    if (!m.gives_check && lmr_depth < capture_futility_depth) {
        const int futility_value = n.ss->static_eval + params::fut_cap_base + params::fut_cap_mult * lmr_depth
                                 + PieceValueE[captured_piece] + params::fut_cap_hist * capt_hist / 1024;
        if (futility_value <= n.alpha)
            return true;
    }

    const int margin = params::see_cap_mult * n.depth + capt_hist * params::see_cap_hist / 1024;
    return (n.alpha >= Value::draw || n.us_non_pawn_material != PieceValueE[move.src_piece()])
        && !see_ge<Us>(n.b, n.ni, move, -margin);
}

template <Color Us, NodeType node_type>
PHASE bool prune_quiet(Node<Us, node_type> & n, const MoveStep & m, int lmr_depth)
{
    Stack * ss = n.ss;
    const Move move = m.move;
    const int depth = n.depth;

    int history = n.hv.cont(0, move) + n.hv.cont(1, move) + n.hv.pawn(move);
    if (history < -params::hist_prune * depth)
        return true;

    history += params::hist_main_mult * n.hv.main(move) / 32;
    const int d_index = std::min(depth, static_cast<int>(lmr_divisor.size())) - 1;
    lmr_depth += history / lmr_divisor[static_cast<size_t>(d_index)];

    const int futility_value =
        ss->static_eval + params::fut_mult * lmr_depth + params::fut_above_alpha * (ss->static_eval > n.alpha) + params::fut_base;
    if (!ss->in_check && lmr_depth < quiet_futility_depth && futility_value <= n.alpha) {
        if (n.best_value <= futility_value && !is_decisive(n.best_value) && !is_win(futility_value))
            n.best_value = futility_value;
        return true;
    }

    lmr_depth = std::max(lmr_depth, 0);
    return !see_ge<Us>(n.b, n.ni, move, -params::see_quiet_mult * lmr_depth * lmr_depth);
}

// True skips the move.
template <Color Us, NodeType node_type>
PHASE bool prune_move(Node<Us, node_type> & n, MovePicker<Us> & mp, const MoveStep & m)
{
    constexpr bool pv_node = node_type != NodeType::NonPV;
    const int depth = n.depth;

    if (!n.us_non_pawn_material || is_loss(n.best_value))
        return false;

    const int quiet_move_limit = (3 + depth * depth) / (2 - n.improving);
    if (n.move_count >= quiet_move_limit)
        mp.skip_quiet_moves();

    const int lmr_depth = m.new_depth - m.r / 1024;
    if (m.capture || m.gives_check)
        return prune_capture(n, m, lmr_depth);
    if (!n.ss->follow_pv || !pv_node)
        return prune_quiet(n, m, lmr_depth);
    return false;
}

// A value means the node returns it.
template <Color Us, NodeType node_type>
PHASE std::optional<int> extend_move(Node<Us, node_type> & n, MoveStep & m)
{
    constexpr bool pv_node = node_type != NodeType::NonPV;
    constexpr bool root_node = node_type == NodeType::Root;
    Stack * ss = n.ss;
    const auto & tt = n.tt;

    if (!root_node && m.move == tt.move && !n.excluded_move && n.depth >= 6 + ss->tt_pv && is_valid(tt.value)
        && !is_decisive(tt.value) && (tt.bound & bound_lower) && tt.depth >= n.depth - 3
        && !is_shuffling(m.move, ss, n.b) && !n.seek_mate) {
        const int singular_beta = tt.value - (params::se_margin_base + params::se_margin_ttpv * (ss->tt_pv && !pv_node)) * n.depth / 63;
        const int singular_depth = m.new_depth / 2;

        ss->excluded_move = m.move;
        const int value = negamax<Us, NodeType::NonPV>(n.c, ss, singular_beta - 1, singular_beta, singular_depth, n.cut_node);
        ss->excluded_move = Move{};

        if (value < singular_beta) {
            const int corr_val_adj = std::abs(n.correction) / 412600;
            const int double_margin = -1 + params::se_double_pv * pv_node - params::se_double_quiet * !n.tt_capture - corr_val_adj
                                    - 565 * n.st.tt_move_history / 114178 - (ss->ply > n.st.root_depth) * 18;
            const int triple_margin = params::se_triple_base + params::se_triple_pv * pv_node - params::se_triple_quiet * !n.tt_capture + params::se_triple_ttpv * ss->tt_pv - corr_val_adj
                                    - (ss->ply > n.st.root_depth) * 21;
            m.extension = 1 + (value < singular_beta - double_margin) + (value < singular_beta - triple_margin);
            n.depth++;
        } else if (value >= n.beta && !is_decisive(value)) {
            HistoryWriter{n.st, n.ni, n.b}.add_tt_move(-params::ttmh_multicut_base - params::ttmh_multicut_depth * n.depth);
            if (!ss->in_check && value > ss->static_eval) {
                const int bonus = std::clamp((value - ss->static_eval) * singular_depth * params::se_corr_bonus / 1024,
                                             -correction_history_limit / 4, correction_history_limit / 4);
                HistoryWriter{n.st, n.ni, n.b}.add_correction(Us, ss, bonus);
            }
            return value;
        } else if (tt.value >= n.beta || n.cut_node)
            m.extension = -3;
    }
    return std::nullopt;
}

// In 1/1024 plies.
template <Color Us, NodeType node_type>
PHASE void adjust_reduction(Node<Us, node_type> & n, MoveStep & m)
{
    constexpr bool pv_node = node_type != NodeType::NonPV;
    Stack * ss = n.ss;
    const auto & tt = n.tt;
    const int depth = n.depth;
    int & r = m.r;

    if (ss->tt_pv)
        r -= params::lmr_ttpv + pv_node * params::lmr_ttpv_pv + (tt.value > n.alpha) * params::lmr_ttpv_alpha
           + (tt.depth >= depth) * (params::lmr_ttpv_depth + n.cut_node * params::lmr_ttpv_cut);

    r += n.reduction_bias;
    r -= n.move_count * params::lmr_move_count;

    if ((ss + 1)->cutoff_count > 1)
        r += params::lmr_cutoff + params::lmr_cutoff_cnt * ((ss + 1)->cutoff_count > 2) + params::lmr_all_node * n.all_node;
    else if (m.move == tt.move)
        r -= params::lmr_tt_move;

    if (m.capture) {
        const PieceType captured = m.move.dst_piece();
        ss->stat_score = params::stat_capt_value * PieceValueE[captured] / 128 + n.hv.capt(m.move, captured);
    } else
        ss->stat_score = (params::stat_main * n.hv.main(m.move) + params::stat_cont0 * n.hv.cont(0, m.move) + params::stat_cont1 * n.hv.cont(1, m.move)) / 1024;

    // Weighed by how much each raised the odds that a late move beat alpha in
    // unreduced searches; history counts twice as much for a capture.
    r -= ss->stat_score * (m.capture ? params::lmr_capture_stat : params::lmr_quiet_stat) / 1024;
    r -= params::lmr_check * m.gives_check;

    if (!m.capture && !is_decisive(n.alpha))
        r += std::clamp(n.alpha - n.eval, -31, 46) * params::lmr_eval_gap / 4;

    if (n.all_node)
        r += r * params::lmr_all_node_scale / (256 * depth + 268);
}

template <Color Us, NodeType node_type>
PHASE int search_move(Node<Us, node_type> & n, MoveStep & m)
{
    constexpr Color Them = ~Us;
    constexpr bool pv_node = node_type != NodeType::NonPV;
    Context & c = n.c;
    Stack * ss = n.ss;
    const auto & tt = n.tt;
    const int alpha = n.alpha;
    int value = Value::none;

    do_move<Us>(c, m.move, ss);

    m.new_depth += m.extension;

    if (pv_node || n.depth > 1)
        adjust_reduction(n, m);

    if (n.depth >= 2 && n.move_count > 1) {
        const int d = std::max(1, std::min(m.new_depth - m.r / 1024, m.new_depth + 2)) + pv_node;

        ss->reduction = m.new_depth - d;
        value = -negamax<Them, NodeType::NonPV>(c, ss + 1, -(alpha + 1), -alpha, d, true);
        ss->reduction = 0;

        if (value > alpha) {
            const bool do_deeper_search = d < m.new_depth && value > n.best_value + params::lmr_deeper_margin;
            const bool do_shallower_search = value < n.best_value + 4;
            m.new_depth += do_deeper_search - do_shallower_search;
            if (m.new_depth > d)
                value = -negamax<Them, NodeType::NonPV>(c, ss + 1, -(alpha + 1), -alpha, m.new_depth, !n.cut_node);
            HistoryWriter::add_continuation(ss, m.moved_piece, m.to, params::research_cont);
        }
    }
    else if (!pv_node || n.move_count > 1) {
        constexpr int one_ply_less = 5234, two_plies_less = 5487;
        if (!tt.move)
            m.r += params::lmr_no_tt_research;
        value = -negamax<Them, NodeType::NonPV>(c, ss + 1, -(alpha + 1), -alpha,
                                               m.new_depth - (m.r > one_ply_less) - (m.r > two_plies_less && m.new_depth > 2),
                                               !n.cut_node);
    }

    if (pv_node && (n.move_count == 1 || value > alpha)) {
        (ss + 1)->pv = &n.pv;
        (ss + 1)->pv->clear();
        if (m.move == tt.move
            && ((is_valid(tt.value) && is_decisive(tt.value) && tt.depth > 0) || tt.depth > 1))
            m.new_depth = std::max(m.new_depth, 1);
        value = -negamax<Them, NodeType::PV>(c, ss + 1, -n.beta, -alpha, m.new_depth, false);
    }

    undo_move<Us>(c);
    return value;
}

template <Color Us, NodeType node_type>
PHASE void update_root_move(Node<Us, node_type> & n, Move move, int value, uint64_t node_count)
{
    SearchState & st = n.st;
    Worker & w = n.w;
    Stack * ss = n.ss;
    const int alpha = n.alpha, beta = n.beta;

    RootMove & rm = *std::find(st.root_moves.begin(), st.root_moves.end(), move);
    const uint64_t N = w.si.nodes - node_count;
    rm.effort += N;
    const uint64_t E_prev = std::max(uint64_t(1), rm.effort - N);
    constexpr uint64_t Scale = 32, chi_numerator = 3, chi_denominator = 2, min_weight = 12, max_weight = 24;
    const uint64_t wgt = std::clamp((Scale * N * chi_denominator) / (N * chi_denominator + chi_numerator * E_prev),
                                    min_weight, max_weight);
    const uint64_t w_mss = std::min(wgt, uint64_t(16));
    const int64_t v2 = int64_t(value) * std::abs(value);
    if (rm.average_score == -Value::infinite)
        rm.average_score = value;
    else
        rm.average_score = static_cast<int>((int64_t(value) * int64_t(wgt) + int64_t(rm.average_score) * int64_t(Scale - wgt))
                                           / int64_t(Scale));
    if (rm.mean_squared_score == -int64_t(Value::infinite) * Value::infinite)
        rm.mean_squared_score = v2;
    else
        rm.mean_squared_score = (v2 * int64_t(w_mss) + rm.mean_squared_score * int64_t(Scale - w_mss)) / int64_t(Scale);

    if (n.move_count == 1 || value > alpha) {
        rm.score = rm.uci_score = value;
        rm.sel_depth = st.sel_depth;
        rm.inexact_lower = rm.inexact_upper = false;
        if (value >= beta) {
            rm.inexact_lower = true;
            rm.uci_score = beta;
        } else if (value <= alpha) {
            rm.inexact_upper = true;
            rm.uci_score = alpha;
        }
        rm.pv.resize(1);
        if ((ss + 1)->pv)
            for (int i = 0; i < (ss + 1)->pv->length; ++i)
                rm.pv.push_back((ss + 1)->pv->moves[i]);
        if (n.move_count > 1 && !st.pv_idx)
            ++st.best_move_changes;

        // A root move that raised alpha is published at once, so an
        // interrupted iteration can keep it (search_position).
        if (value > alpha) {
            w.bestmove = move;
            w.bestmove_scored = true;
            w.bestmove_lowerbound = value >= beta;
            w.bestmove_value = static_cast<Value>(value);
            const int len = std::min<int>(static_cast<int>(rm.pv.size()), MAX_PLY);
            for (int i = 0; i < len; ++i)
                w.pvline.table[0][i] = rm.pv[static_cast<size_t>(i)];
            w.pvline.len[0] = static_cast<uint8_t>(len);
        }
    } else
        rm.score = -Value::infinite;
}

// True on a beta cutoff.
template <Color Us, NodeType node_type>
PHASE bool record_move(Node<Us, node_type> & n, const MoveStep & m, int value, uint32_t effort)
{
    constexpr bool pv_node = node_type != NodeType::NonPV;
    constexpr bool root_node = node_type == NodeType::Root;
    Stack * ss = n.ss;

    // Promote an equal alternative now and then.
    const int inc = (value == n.best_value && ss->ply + 2 >= n.st.root_depth && (int(n.w.si.nodes) & 14) == 0
                     && !is_win(std::abs(value) + 1));

    if (value + inc > n.best_value) {
        n.best_value = value;
        if (value + inc > n.alpha) {
            n.best_move = m.move;
            if (pv_node && !root_node)
                ss->pv->update(m.move, (ss + 1)->pv);
            if (value >= n.beta) {
                ss->cutoff_count += (m.extension < 2) || pv_node;
                return true;
            }
            if (n.depth > 3 && n.depth < 12 && !is_decisive(value))
                n.depth -= 3;
            n.alpha = value;
        }
    }

    if (m.move != n.best_move && n.move_count <= searched_list_capacity) {
        if (m.capture)
            n.captures_searched.push_back(m.move, effort);
        else
            n.quiets_searched.push_back(m.move, effort);
    }
    return false;
}

template <Color Us, NodeType node_type>
PHASE int finish_node(Node<Us, node_type> & n)
{
    constexpr Color Them = ~Us;
    constexpr bool pv_node = node_type != NodeType::NonPV;
    constexpr bool root_node = node_type == NodeType::Root;
    Board & b = n.b;
    SearchState & st = n.st;
    Stack * ss = n.ss;
    const int depth = n.depth;
    int best_value = n.best_value;
    const Move best_move = n.best_move;

    if (best_value >= n.beta && !is_decisive(best_value) && !is_decisive(n.alpha))
        best_value = (best_value * depth + n.beta) / (depth + 1);

    HistoryWriter h {st, n.ni, b};
    if (!n.move_count)
        best_value = n.excluded_move ? n.alpha : ss->in_check ? mated_in_ply(ss->ply) : Value::draw;
    else if (best_move) {
        const int history_depth = depth + (!ss->in_check && ss->static_eval <= best_value);
        reward_cutoff(h, Us, ss, best_move, n.prev_sq, n.quiets_searched, n.captures_searched, history_depth,
                      n.tt.move, pv_node);
        if (!pv_node)
            h.add_tt_move(best_move == n.tt.move ? params::ttmh_good : -params::ttmh_bad);
    } else if (!n.prior_capture && n.prev_sq != 64) {
        int bonus_scale = -params::prior_base;
        bonus_scale -= (ss - 1)->stat_score / 98;
        bonus_scale += std::min(params::prior_depth * depth, params::prior_depth_cap);
        bonus_scale += params::prior_late * ((ss - 1)->move_count > 9);
        bonus_scale += 142 * (!ss->in_check && best_value <= ss->static_eval - 51);
        bonus_scale += 159 * (!(ss - 1)->in_check && best_value <= -(ss - 1)->static_eval - 33);
        bonus_scale = std::max(bonus_scale, 0);
        const int scaled_bonus = std::min(150 * depth - 85, 1337) * bonus_scale;
        const int ppc = piece_index(Them, b.pt_mb[n.prev_sq]);
        HistoryWriter::add_continuation(ss - 1, ppc, static_cast<square_t>(n.prev_sq), scaled_bonus * params::prior_cont / 16384);
        h.add_main(Them, (ss - 1)->current_move, scaled_bonus * params::prior_main / 32768);
        if (b.pt_mb[n.prev_sq] != pawn && !is_promotion((ss - 1)->current_move))
            h.add_pawn(ppc, static_cast<square_t>(n.prev_sq), scaled_bonus * params::prior_pawn / 8192);
    } else if (n.prior_capture && n.prev_sq != 64) {
        const PieceType captured_piece = last_move(b).dst_piece();
        h.add_capture(piece_index(Them, b.pt_mb[n.prev_sq]), static_cast<square_t>(n.prev_sq), captured_piece,
                      params::prior_capt);
    }

    if (pv_node)
        best_value = std::min(best_value, n.max_value);

    if (best_value <= n.alpha)
        ss->tt_pv = ss->tt_pv || (ss - 1)->tt_pv;

    if (!n.excluded_move && !(root_node && st.pv_idx))
        tt::ttable.write(n.pos_key, value_to_tt(best_value, ss->ply), ss->tt_pv,
                         best_value >= n.beta   ? bound_lower
                         : pv_node && best_move ? bound_exact
                                                : bound_upper,
                         n.move_count != 0 ? depth : std::min(MAX_PLY - 1, depth + 6), best_move,
                         n.unadjusted_static_eval);

    if (!ss->in_check && (best_value > ss->static_eval) == bool(best_move)
        && !(best_move && is_capture(best_move) && see_ge<Us>(b, n.ni, best_move, 0))) {
        const int bonus = std::clamp((best_value - ss->static_eval) * depth * (best_move ? params::corr_bonus_best : params::corr_bonus_none) / 128,
                                     -correction_history_limit / 4, correction_history_limit / 4);
        h.add_correction(Us, ss, params::corr_update * bonus / 1024);
    }

    return best_value;
}

template <Color Us, NodeType node_type>
int negamax(Context & c, Stack * ss, int alpha, int beta, int depth, const bool cut_node)
{
    constexpr bool pv_node = node_type != NodeType::NonPV;
    constexpr bool root_node = node_type == NodeType::Root;
    SearchState & st = c.st;

    if (depth <= 0)
        return qsearch<Us, pv_node ? NodeType::PV : NodeType::NonPV>(c, ss, alpha, beta);
    depth = std::min(depth, MAX_PLY - 1);  // extensions can grow it past the stack

    if (const auto v = enter_node<Us, node_type>(c, ss, alpha, beta))
        return *v;

    Node<Us, node_type> n(c, ss, alpha, beta, depth, cut_node);

    // When the hindsight adjustment in evaluate_node cannot change the depth,
    // the cutoff is tried before the static evaluation, which it does not
    // depend on.
    const bool depth_fixed = n.prior_reduction < 2;
    if (depth_fixed && tt_cutoff(n))
        return n.tt.value;
    evaluate_node(n);
    if (!depth_fixed && tt_cutoff(n))
        return n.tt.value;

    if (const auto v = probe_tablebase(n))
        return *v;

    if (!ss->in_check) {
        credit_previous_move(n);
        if (!n.bare_king)
            if (const auto v = prune_node(n))
                return *v;
    }

    if (const auto v = tt_probcut(n))
        return *v;

    MovePicker<Us> mp(c, n.ni, n.hv, ss->in_check, n.tt.move, n.depth, ss->ply);
    n.us_non_pawn_material = !root_node && !n.bare_king ? non_pawn_material(c.b, Us) : 0;
    n.reduction_bias = params::lmr_base - std::abs(n.correction) / params::lmr_corr_div
                     + n.cut_node * (params::lmr_cut + params::lmr_cut_no_tt * !n.tt.move)
                     + n.tt_capture * params::lmr_tt_capture;

    Move move;
    while ((move = mp.next_move())) {
        if (move == n.excluded_move)
            continue;
        if (root_node
            && std::find(st.root_moves.begin() + static_cast<std::ptrdiff_t>(st.pv_idx),
                         st.root_moves.begin() + static_cast<std::ptrdiff_t>(st.pv_last), move)
                   == st.root_moves.begin() + static_cast<std::ptrdiff_t>(st.pv_last))
            continue;

        MoveStep m = begin_move(n, move);
        if (prune_move(n, mp, m))
            continue;
        if (const auto v = extend_move(n, m))
            return *v;

        const uint64_t node_count = c.w.si.nodes;
        const int value = search_move(n, m);

        if (thread::pool.stop.load(std::memory_order_relaxed))
            return Value::draw;

        if constexpr (root_node)
            update_root_move(n, move, value, node_count);

        if (record_move(n, m, value, static_cast<uint32_t>(c.w.si.nodes - node_count)))
            break;
    }

    return finish_node(n);
}

#undef PHASE

inline void reset_frames(SearchState & st)
{
    Stack * ss = st.stack + 7;
    for (auto & f : st.stack)
        f = Stack{};
    for (int i = 7; i > 0; --i) {
        (ss - i)->continuation_history = &st.continuation_history[0][0][0][0];
        (ss - i)->continuation_correction_history = &st.continuation_correction_history[0][0];
        (ss - i)->static_eval = Value::none;
    }
    for (int i = 0; i <= MAX_PLY + 2; ++i)
        (ss + i)->ply = i;
    ss->pv = &st.root_pv;
}

// Quiescent rather than static: a static eval of Qd8+ counts the queen that
// Kxd8 is about to win back.
template <Color Us>
int score_after(Worker & w, Move move)
{
    SearchState & st = state_for(w.id);
    Board & b = w.si.board;
    Context c {w, b, st};
    (void)cuckoo();
    reset_frames(st);
    Stack * ss = st.stack + 7;
    PvLine pv;
    ss->keys = compute_keys(b);
    ss->in_check = is_check<Us>(b);
    (ss + 1)->pv = &pv;
    do_move<Us>(c, move, ss);
    const int v = -qsearch<~Us, NodeType::PV>(c, ss + 1, -Value::infinite, Value::infinite);
    undo_move<Us>(c);
    return v;
}

// ------------------------------------------------ one ID iteration (root) --
template <Color Us>
int iteration(Worker & w, int depth)
{
    SearchState & st = state_for(w.id);
    Board & b = w.si.board;
    Context c {w, b, st};
    (void)cuckoo();

    Stack * ss = st.stack + 7;
    if (depth == 1) {
        st.root_moves.clear();
        const Movelist & roots = w.si.has_searchmoves ? w.si.searchmoves : w.root_moves;
        Movelist sorted = roots;
        canonical_order<Us>(sorted);
        for (const Move m : sorted)
            st.root_moves.emplace_back(m);
        reset_frames(st);
        st.search_again_counter = 0;
        st.nmp_min_ply = 0;
        st.best_move_changes = 0;
        for (auto & row : st.low_ply_history)
            row.fill(102);
        for (const Color col : {white, black})
            for (auto & h : st.main_history[col])
                h = static_cast<int16_t>(h * 729 / 1024);
    }
    if (st.root_moves.empty())
        return Value::draw;

    st.root_depth = depth;
    ss->keys = compute_keys(b);
    for (auto & rm : st.root_moves) {
        rm.previous_score = rm.score;
        rm.previous_pv = rm.pv;
    }
    st.pv_idx = 0;
    st.pv_last = st.root_moves.size();
    st.last_iteration_pv = st.root_moves[0].previous_pv;
    st.sel_depth = 0;

    auto & rm0 = st.root_moves[st.pv_idx];
    int64_t delta = 2 + w.id % 8 / 2 + static_cast<int64_t>(std::abs(static_cast<double>(rm0.mean_squared_score)) / 4900.0);
    const int avg = rm0.average_score;
    // The window can grow past any score; capped so alpha and beta stay ints.
    const auto window = [](int64_t d) { return static_cast<int>(std::min<int64_t>(d, 4 * Value::infinite)); };
    int alpha = std::max<int>(avg - window(delta), -Value::infinite);
    int beta = std::min<int>(avg + window(delta), Value::infinite);

    w.optimism[Us] = params::optimism_mult * avg / (std::abs(avg) + params::optimism_div);
    w.optimism[~Us] = -w.optimism[Us];

    int best_value = -Value::infinite;
    int failed_high_count = 0;
    while (true) {
        const int adjusted_depth = std::max(1, st.root_depth - failed_high_count - 3 * (st.search_again_counter + 1) / 4);
        st.root_delta = beta - alpha;
        best_value = negamax<Us, NodeType::Root>(c, ss, alpha, beta, adjusted_depth, false);

        std::stable_sort(st.root_moves.begin() + static_cast<std::ptrdiff_t>(st.pv_idx),
                         st.root_moves.begin() + static_cast<std::ptrdiff_t>(st.pv_last));

        if (thread::pool.stop.load(std::memory_order_relaxed))
            break;

        if (best_value <= alpha) {
            beta = alpha;
            alpha = std::max<int>(best_value - window(delta), -Value::infinite);
            failed_high_count = 0;
        } else if (best_value >= beta) {
            alpha = std::max(beta - window(delta), alpha);
            beta = std::min<int>(best_value + window(delta), Value::infinite);
            ++failed_high_count;
        } else
            break;

        delta += std::max<int64_t>(1, 47 * delta / 128);
    }

    const auto & best = st.root_moves[0];
    if (!thread::pool.stop.load(std::memory_order_relaxed)) {
        w.bestmove = best.pv[0];
        const int len = std::min<int>(static_cast<int>(best.pv.size()), MAX_PLY);
        for (int i = 0; i < len; ++i)
            w.pvline.table[0][i] = best.pv[static_cast<size_t>(i)];
        w.pvline.len[0] = static_cast<uint8_t>(len);
    }
    return best.score == -Value::infinite ? best_value : best.score;
}

RootSummary best_root_move(int thread_id)
{
    const SearchState & st = state_for(thread_id);
    if (st.root_moves.empty())
        return {};
    const RootMove & rm = st.root_moves[0];
    return {st.root_moves.size(), rm.effort, rm.score};
}

uint64_t take_best_move_changes(int thread_id)
{
    SearchState & st = state_for(thread_id);
    const uint64_t changes = st.best_move_changes;
    st.best_move_changes = 0;
    return changes;
}

void count_search_again(int thread_id)
{
    ++state_for(thread_id).search_again_counter;
}

} // namespace search

Value aspiration_window(Worker & worker, int depth)
{
    return static_cast<Value>(worker.si.board.side == white
        ? search::iteration<white>(worker, depth)
        : search::iteration<black>(worker, depth));
}

Value score_after(Worker & worker, Move move)
{
    return static_cast<Value>(worker.si.board.side == white
        ? search::score_after<white>(worker, move)
        : search::score_after<black>(worker, move));
}

void clear_search_states()
{
    search::clear_corrections(search::shared_corrections());
    for (auto & s : search::states())
        if (s)
            s->clear();
}

void prepare_search_states(int threads)
{
    for (int id = 0; id < threads; ++id)
        (void)search::state_for(id);
}

} // namespace enyo
