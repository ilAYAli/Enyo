// Derived from Stockfish 19's search (GPLv3, like Enyo).
//
// Included from search.cpp inside namespace enyo for evaluate<Us>,
// move_gives_check<Us> and the other helpers.
//
// The search constants were tuned in internal units of 208 per pawn while the
// eval is in centipawns, so constants that meet an eval go through
// from_internal(), and eval differences that feed histories, reductions or
// correction histories go through to_internal() to keep the tuned ranges.

namespace search {

// ---------------------------------------------------------------- units ---
constexpr int from_internal(int internal)
{
    return internal >= 0 ? (internal * 100 + 104) / 208 : -((-internal * 100 + 104) / 208);
}
constexpr int to_internal(int enyo_units)
{
    return enyo_units * 208 / 100;
}

// ---------------------------------------------------------------- values --
constexpr int VALUE_ZERO = 0;
constexpr int VALUE_DRAW = 0;
constexpr int VALUE_NONE = Value::none;          // 32767
constexpr int VALUE_INFINITE = Value::infinite;  // 32766
constexpr int VALUE_MATE = Value::mate;          // 30000
constexpr int VALUE_MATE_IN_MAX_PLY = VALUE_MATE - MAX_PLY;
constexpr int VALUE_TB = VALUE_MATE_IN_MAX_PLY - 1;
constexpr int VALUE_TB_WIN_IN_MAX_PLY = VALUE_TB - MAX_PLY;
constexpr int VALUE_TB_LOSS_IN_MAX_PLY = -VALUE_TB_WIN_IN_MAX_PLY;
constexpr int DEPTH_QS = 0;
constexpr int DEPTH_UNSEARCHED = -2;

constexpr int BOUND_NONE = 0, BOUND_UPPER = 1, BOUND_LOWER = 2, BOUND_EXACT = 3;

constexpr bool is_valid(int v) { return v != VALUE_NONE; }
constexpr bool is_win(int v) { return v >= VALUE_TB_WIN_IN_MAX_PLY; }
constexpr bool is_loss(int v) { return v <= VALUE_TB_LOSS_IN_MAX_PLY; }
constexpr bool is_decisive(int v) { return is_win(v) || is_loss(v); }
constexpr bool is_mate(int v) { return v >= VALUE_MATE_IN_MAX_PLY; }
constexpr bool is_mated(int v) { return v <= -VALUE_MATE_IN_MAX_PLY; }
// Enyo's mate convention (mate - 1 - ply), so UCI "mate N" output stays right.
constexpr int mate_in_ply(int ply) { return static_cast<int>(enyo::mate_in(ply)); }
constexpr int mated_in_ply(int ply) { return static_cast<int>(enyo::mated_in(ply)); }

// In internal units for ordering scores, statScore and material, and through
// from_internal() wherever they meet an eval (SEE, futility).
constexpr int PieceValueInternal[piece_type_nb] = {0, 208, 781, 825, 1276, 2538, 0};
constexpr int PieceValueE[piece_type_nb] = {0, 100, 375, 397, 613, 1220, 0};

constexpr std::array<int, 16> lmrDivisor = {3637, 2787, 2761, 2939, 3171, 3347, 3147, 2762,
                                            2772, 3106, 3107, 3060, 3112, 2991, 3090, 3542};

constexpr int CORRECTION_HISTORY_LIMIT = 1024;
constexpr int LOW_PLY_HISTORY_SIZE = 5;
constexpr int PAWN_HISTORY_SIZE = 8192;
constexpr int CORRHIST_SIZE = 65536;
constexpr int SEARCHEDLIST_CAPACITY = 32;

// --------------------------------------------------------------- helpers --
inline int pcidx(Color c, PieceType pt) { return static_cast<int>(c) * 8 + static_cast<int>(pt); }
inline bool is_promotion(Move m) { return (m.flags() & Move::Flags::promote) != 0; }
inline bool is_normal(Move m) { return m.flags() == Move::Flags::generic; }
inline bool is_capture(Move m) { return m.dst_piece() != no_piece_type; }
// Queen promotions are ordered and pruned with the captures.
inline bool capture_stage(Move m)
{
    return m.dst_piece() != no_piece_type || (is_promotion(m) && m.promo_piece() == queen);
}
// pos.piece_on(to) before the move: empty for en passant.
inline PieceType piece_on_to(Move m)
{
    return (m.flags() & Move::Flags::enpassant) ? no_piece_type : m.dst_piece();
}
// History index: the move without its piece fields, so histories stay small.
inline int mraw(Move m)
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

template <int D>
inline void upd(int16_t & e, int bonus)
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
// colour mirror; nonPawn[c] hashes c's pieces on colour-relative squares. So
// a position and its colour mirror share table entries.
struct StructureKeys {
    uint64_t pawns = 0, pawnsMirror = 0, minors = 0, minorsMirror = 0;
    uint64_t nonPawn[color_nb] = {0, 0};

    void toggle(const zobrist::zbrs & z, Color c, PieceType pt, square_t s)
    {
        if (pt == pawn) {
            pawns ^= z.psq_[c][pawn][s];
            pawnsMirror ^= z.psq_[~c][pawn][s ^ 56];
            return;
        }
        nonPawn[c] ^= z.psq_[white][pt][c == white ? s : s ^ 56];
        if (pt <= bishop) {
            minors ^= z.psq_[c][pt][s];
            minorsMirror ^= z.psq_[~c][pt][s ^ 56];
        }
    }
};

struct Stack {
    PvLine * pv;
    PieceToHistory * continuationHistory;
    CorrPieceTo * continuationCorrectionHistory;
    int ply;
    Move currentMove;
    Move excludedMove;
    int staticEval;
    int statScore;
    int moveCount;
    bool inCheck;
    bool ttPv;
    bool ttHit;
    bool followPV;
    int cutoffCnt;
    int reduction;
    StructureKeys keys;
};

struct RootMove {
    explicit RootMove(Move m) { pv.push_back(m); }
    bool operator==(const Move & m) const { return pv[0] == m; }
    bool operator<(const RootMove & m) const
    {
        return m.score != score ? m.score < score : m.previousScore < previousScore;
    }
    uint64_t effort = 0;
    int score = -VALUE_INFINITE;
    int previousScore = -VALUE_INFINITE;
    int averageScore = -VALUE_INFINITE;
    int64_t meanSquaredScore = -int64_t(VALUE_INFINITE) * VALUE_INFINITE;
    int uciScore = -VALUE_INFINITE;
    bool inexactLower = false;
    bool inexactUpper = false;
    int selDepth = 0;
    std::vector<Move> pv, previousPV;
};

struct ExtMove {
    Move move;
    int value;
};

struct CorrBundle {
    int16_t pawn, minor, nonPawnWhite, nonPawnBlack;
};

struct SearchState {
    std::array<std::array<int16_t, 65536>, color_nb> mainHistory;         // D 7183
    std::array<std::array<int16_t, 65536>, LOW_PLY_HISTORY_SIZE> lowPlyHistory;  // D 7183
    std::array<std::array<std::array<int16_t, piece_type_nb>, square_nb>, 16> captureHistory;  // D 10692
    PieceToHistory continuationHistory[2][2][16][square_nb];             // D 30000
    std::array<PieceToHistory, PAWN_HISTORY_SIZE> pawnHistory;           // D 8192
    std::array<std::array<CorrBundle, color_nb>, CORRHIST_SIZE> correctionHistory;  // D 1024
    CorrPieceTo continuationCorrectionHistory[16][square_nb];            // D 1024
    int16_t ttMoveHistory;                                                // D 8192
    int reductions[MAX_MOVES];

    std::vector<RootMove> rootMoves;
    size_t pvIdx = 0, pvLast = 0;
    int selDepth = 0, nmpMinPly = 0, rootDepth = 0, rootDelta = 1;
    uint64_t bestMoveChanges = 0;
    int searchAgainCounter = 0;
    std::vector<Move> lastIterationIdxPV;
    Stack stack[MAX_PLY + 10];
    PvLine rootPV;
    std::vector<ExtMove> arena = std::vector<ExtMove>(size_t{4096} * MAX_MOVES);
    size_t arena_top = 0;

    void clear()
    {
        for (auto & c : mainHistory) c.fill(-5);
        for (auto & a : captureHistory) for (auto & b : a) b.fill(-742);
        for (auto & a : correctionHistory) for (auto & b : a) b = {-5, -5, -5, -5};
        for (auto & a : pawnHistory) for (auto & b : a) b.fill(-1338);
        for (auto & a : continuationHistory)
            for (auto & b : a)
                for (auto & c : b)
                    for (auto & h : c)
                        for (auto & r : h)
                            r.fill(-586);
        ttMoveHistory = 0;
        for (auto & a : continuationCorrectionHistory)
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

// Search threads look up their state concurrently at the start of each
// iteration; the lock keeps resize and creation from racing (a race left a
// worker without its state or corrupted the vector with Threads > 1).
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

// Built once, on first use, as a function-local static: its initialisation
// is thread-safe. The tables used to be filled by whichever search thread first
// saw them unbuilt; with Threads > 1 several threads ran init() at once and
// could leave a displacement chain cycling forever, so the main thread never
// reached its node check and `go nodes` hung. Zobrist keys are fixed
// (zobrist::zbrs seeds its PRNG with a constant), so a fresh set matches every board.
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

// Plies since the last null move (or since the first stored position),
// capped at `limit`: min(pliesFromNull, limit), without walking the whole game.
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

// min(rule50, pliesFromNull), limited to the positions Enyo's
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
    const uint64_t originalKey = b.hash;
    uint64_t other = originalKey ^ key_at(b, 1) ^ ck.side;
    const bitboard_t occupied = b.color_bb[white] | b.color_bb[black];
    for (int i = 3; i <= end; i += 2) {
        other ^= key_at(b, i - 1) ^ key_at(b, i) ^ ck.side;
        if (other != 0)
            continue;
        const uint64_t moveKey = originalKey ^ key_at(b, i);
        int j = Cuckoo::H1(moveKey);
        bool found = ck.key[static_cast<size_t>(j)] == moveKey;
        if (!found) {
            j = Cuckoo::H2(moveKey);
            found = ck.key[static_cast<size_t>(j)] == moveKey;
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
    return PieceValueInternal[knight] * count_bits(b.pt_bb[c][knight])
         + PieceValueInternal[bishop] * count_bits(b.pt_bb[c][bishop])
         + PieceValueInternal[rook] * count_bits(b.pt_bb[c][rook])
         + PieceValueInternal[queen] * count_bits(b.pt_bb[c][queen]);
}

// The move that led to this position (null or none: empty move).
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

// Per-node position data: table keys, and the pins SEE needs (computed on
// first use).
struct NodeInfo {
    NodeInfo(const Board & board, const StructureKeys & k)
        : pawnKey(k.pawns + k.pawnsMirror + 0x5d1f3a7c9b2e4f61ULL), minorKey(k.minors + k.minorsMirror),
          nonPawnKey {k.nonPawn[white], k.nonPawn[black]}, b(board)
    {}

    uint64_t pawnKey, minorKey, nonPawnKey[color_nb];

    // blockers[c]: pieces shielding c's king from a slider; pinners[c]: c's
    // sliders pinning a piece to the enemy king.
    void need_pins() const
    {
        if (pinsReady)
            return;
        blockers[white] = slider_blockers(b, black, white, pinners[black]);
        blockers[black] = slider_blockers(b, white, black, pinners[white]);
        pinsReady = true;
    }
    mutable bitboard_t blockers[color_nb];
    mutable bitboard_t pinners[color_nb];

private:
    const Board & b;
    mutable bool pinsReady = false;
};

inline bitboard_t attackers_to(const Board & b, square_t sq, bitboard_t occ)
{
    bitboard_t a = 0;
    a |= pawn_attack_table[white][sq] & b.pt_bb[white][pawn];
    a |= pawn_attack_table[black][sq] & b.pt_bb[black][pawn];
    a |= knight_attack_table[sq]       & (b.pt_bb[white][knight] | b.pt_bb[black][knight]);
    a |= king_attack_table[sq]         & (b.pt_bb[white][king]   | b.pt_bb[black][king]);
    const bitboard_t bishops_queens = b.pt_bb[white][bishop] | b.pt_bb[black][bishop]
                                    | b.pt_bb[white][queen]  | b.pt_bb[black][queen];
    const bitboard_t rooks_queens   = b.pt_bb[white][rook]   | b.pt_bb[black][rook]
                                    | b.pt_bb[white][queen]  | b.pt_bb[black][queen];
    a |= get_bishop_attacks(sq, occ) & bishops_queens;
    a |= get_rook_attacks(sq, occ)   & rooks_queens;
    return a & occ;
}

template <Color Us>
bool see_ge(const Board & b, const NodeInfo & ni, Move m, int threshold)
{
    if (!is_normal(m))
        return VALUE_ZERO >= threshold;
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
    bitboard_t stmAttackers, bb;
    int res = 1;
    const auto lsb_bb = [](bitboard_t x) { return x & (0 - x); };

    while (true) {
        stm = ~stm;
        attackers &= occupied;
        if (!(stmAttackers = attackers & b.color_bb[stm]))
            break;
        if (ni.pinners[~stm] & occupied) {
            stmAttackers &= ~ni.blockers[stm];
            if (!stmAttackers)
                break;
        }
        res ^= 1;
        if ((bb = stmAttackers & (b.pt_bb[white][pawn] | b.pt_bb[black][pawn]))) {
            if ((swap = PieceValueE[pawn] - swap) < res)
                break;
            occupied ^= lsb_bb(bb);
            attackers |= get_bishop_attacks(to, occupied) & bishops_queens;
        } else if ((bb = stmAttackers & (b.pt_bb[white][knight] | b.pt_bb[black][knight]))) {
            if ((swap = PieceValueE[knight] - swap) < res)
                break;
            occupied ^= lsb_bb(bb);
        } else if ((bb = stmAttackers & (b.pt_bb[white][bishop] | b.pt_bb[black][bishop]))) {
            if ((swap = PieceValueE[bishop] - swap) < res)
                break;
            occupied ^= lsb_bb(bb);
            attackers |= get_bishop_attacks(to, occupied) & bishops_queens;
        } else if ((bb = stmAttackers & (b.pt_bb[white][rook] | b.pt_bb[black][rook]))) {
            if ((swap = PieceValueE[rook] - swap) < res)
                break;
            occupied ^= lsb_bb(bb);
            attackers |= get_rook_attacks(to, occupied) & rooks_queens;
        } else if ((bb = stmAttackers & (b.pt_bb[white][queen] | b.pt_bb[black][queen]))) {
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

// The keys are unique, so sorting the captures and the quiets separately
// gives the same order as sorting the whole list and then splitting it.
template <Color Us>
inline void canonical_order(ExtMove * begin, ExtMove * end)
{
    const auto n = static_cast<size_t>(end - begin);
    if (n < 2)
        return;
    uint64_t a[MAX_MOVES];
    for (size_t i = 0; i < n; ++i)
        a[i] = (uint64_t{canonical_key<Us>(begin[i].move)} << 32) | begin[i].move.data;
    if (n <= 12) {
        for (size_t i = 1; i < n; ++i) {
            const uint64_t x = a[i];
            size_t j = i;
            for (; j > 0 && a[j - 1] > x; --j)
                a[j] = a[j - 1];
            a[j] = x;
        }
    } else
        std::sort(a, a + n);
    for (size_t i = 0; i < n; ++i)
        begin[i].move = Move(static_cast<uint32_t>(a[i]));
}

struct Ctx {
    Worker & w;
    Board & b;
    SearchState & st;
};

// History view: the history reads of one node.
struct HV {
    const SearchState & st;
    Color us;
    const PieceToHistory * ch[6];
    size_t pawnIdx;
    int ply;

    int main(Move m) const { return st.mainHistory[us][static_cast<size_t>(mraw(m))]; }
    int cont(int k, Move m) const { return (*ch[k])[static_cast<size_t>(pcidx(us, m.src_piece()))][m.dst_sq()]; }
    int pawn(Move m) const
    {
        return st.pawnHistory[pawnIdx][static_cast<size_t>(pcidx(us, m.src_piece()))][m.dst_sq()];
    }
    int lowply(Move m) const
    {
        return ply >= LOW_PLY_HISTORY_SIZE ? 0 : st.lowPlyHistory[static_cast<size_t>(ply)][static_cast<size_t>(mraw(m))];
    }
    int capt(Move m, PieceType captured) const
    {
        return st.captureHistory[static_cast<size_t>(pcidx(us, m.src_piece()))][m.dst_sq()][captured];
    }
};

inline HV make_hv(const Ctx & c, const Stack * ss, Color us, const NodeInfo & ni)
{
    HV hv {c.st, us, {}, ni.pawnKey & (PAWN_HISTORY_SIZE - 1), ss->ply};
    for (int k = 0; k < 6; ++k)
        hv.ch[k] = (ss - k - 1)->continuationHistory;
    return hv;
}

// ------------------------------------------------------------ MovePicker --
// Move buffers come from a LIFO arena in SearchState (search frames stay small:
// Enyo's search threads run on the default 512 KB stack).
template <Color Us>
class MovePicker {
public:
    enum Stages {
        MAIN_TT, CAPTURE_INIT, GOOD_CAPTURE, QUIET_INIT, GOOD_QUIET, BAD_CAPTURE, BAD_QUIET,
        EVASION_TT, EVASION_INIT, EVASION,
        PROBCUT_TT, PROBCUT_INIT, PROBCUT,
        QSEARCH_TT, QCAPTURE_INIT, QCAPTURE
    };

    // Main search and quiescence search.
    MovePicker(Ctx & c, const NodeInfo & ni, const HV & hv, bool in_check, Move ttm, int d, int pl)
        : c(c), ni(ni), hv(hv), ttMove(ttm), depth(d), ply(pl)
    {
        acquire();
        Movelist legal;
        if (in_check || depth > 0)
            generate_legal_moves<Us>(c.b, legal);
        else
            generate_legal_tactical_moves<Us>(c.b, legal);
        bool tt_ok = ttm && std::ranges::find(legal, ttm) != legal.end();
        if (ttm && !tt_ok && !in_check && depth <= 0 && !capture_stage(ttm) && !is_promotion(ttm)) {
            // A quiet TT move in qsearch: pseudo_legal() needs the full list.
            Movelist all;
            generate_legal_moves<Us>(c.b, all);
            tt_ok = std::ranges::find(all, ttm) != all.end();
        }
        if (in_check) {
            for (const Move m : legal)
                moves[nAll++] = {m, 0};
            nCapt = nAll;
            stage = EVASION_TT + !tt_ok;
        } else {
            for (const Move m : legal)
                if (capture_stage(m))
                    moves[nAll++] = {m, 0};
            nCapt = nAll;
            if (depth > 0)
                for (const Move m : legal)
                    if (!capture_stage(m))
                        moves[nAll++] = {m, 0};
            stage = (depth > 0 ? MAIN_TT : QSEARCH_TT) + !tt_ok;
        }
        cur = endCur = endBadCaptures = endCaptures = endGenerated = moves;
    }

    // ProbCut: captures with SEE >= threshold.
    MovePicker(Ctx & c, const NodeInfo & ni, const HV & hv, Move ttm, int th)
        : c(c), ni(ni), hv(hv), ttMove(ttm), threshold(th), depth(0), ply(0)
    {
        acquire();
        Movelist legal;
        generate_legal_tactical_moves<Us>(c.b, legal);
        const bool tt_ok = ttm && capture_stage(ttm) && std::ranges::find(legal, ttm) != legal.end();
        for (const Move m : legal)
            if (capture_stage(m))
                moves[nAll++] = {m, 0};
        nCapt = nAll;
        cur = endCur = endBadCaptures = endCaptures = endGenerated = moves;
        stage = PROBCUT_TT + !tt_ok;
    }

    ~MovePicker() { c.st.arena_top -= MAX_MOVES; }
    MovePicker(const MovePicker &) = delete;
    MovePicker & operator=(const MovePicker &) = delete;

    void skip_quiet_moves() { skipQuiets = true; }

    Move next_move()
    {
        constexpr int goodQuietThreshold = -14000;
    top:
        switch (stage) {
            case MAIN_TT:
            case EVASION_TT:
            case QSEARCH_TT:
            case PROBCUT_TT:
                ++stage;
                return ttMove;

            case CAPTURE_INIT:
            case PROBCUT_INIT:
            case QCAPTURE_INIT:
                canonical_order<Us>(moves, moves + nCapt);
                cur = endBadCaptures = moves;
                endCur = endCaptures = score_captures();
                partial_insertion_sort(cur, endCur, std::numeric_limits<int>::min());
                ++stage;
                goto top;

            case GOOD_CAPTURE:
                if (select([&]() {
                        if (see_ge<Us>(c.b, ni, cur->move, from_internal(-cur->value / 18)))
                            return true;
                        std::swap(*endBadCaptures++, *cur);
                        return false;
                    }))
                    return (cur - 1)->move;
                ++stage;
                [[fallthrough]];

            case QUIET_INIT:
                if (!skipQuiets) {
                    canonical_order<Us>(moves + nCapt, moves + nAll);
                    endCur = endGenerated = score_quiets();
                    partial_insertion_sort(cur, endCur, -3560 * depth);
                }
                ++stage;
                [[fallthrough]];

            case GOOD_QUIET:
                if (!skipQuiets && select([&]() { return cur->value > goodQuietThreshold; }))
                    return (cur - 1)->move;
                cur = moves;
                endCur = endBadCaptures;
                ++stage;
                [[fallthrough]];

            case BAD_CAPTURE:
                if (select([]() { return true; }))
                    return (cur - 1)->move;
                cur = endCaptures;
                endCur = endGenerated;
                ++stage;
                [[fallthrough]];

            case BAD_QUIET:
                if (!skipQuiets)
                    return select([&]() { return cur->value <= goodQuietThreshold; });
                return Move{};

            case EVASION_INIT:
                canonical_order<Us>(moves, moves + nAll);
                cur = moves;
                endCur = endGenerated = score_evasions();
                partial_insertion_sort(cur, endCur, std::numeric_limits<int>::min());
                ++stage;
                [[fallthrough]];

            case EVASION:
            case QCAPTURE:
                return select([]() { return true; });

            case PROBCUT:
                return select([&]() { return see_ge<Us>(c.b, ni, cur->move, threshold); });
        }
        return Move{};
    }

private:
    void acquire()
    {
        auto & st = c.st;
        if (st.arena_top + MAX_MOVES > st.arena.size()) {
            std::print("info string sfsearch: move arena exhausted\n");
            std::abort();
        }
        moves = st.arena.data() + st.arena_top;
        st.arena_top += MAX_MOVES;
    }

    template <typename Pred>
    Move select(Pred filter)
    {
        for (; cur < endCur; ++cur)
            if (cur->move != ttMove && filter())
                return (cur++)->move;
        return Move{};
    }

    static void partial_insertion_sort(ExtMove * begin, ExtMove * end, int limit)
    {
        for (ExtMove *sortedEnd = begin, *p = begin + 1; p < end; ++p)
            if (p->value >= limit) {
                ExtMove tmp = *p, *q;
                *p = *++sortedEnd;
                for (q = sortedEnd; q != begin && (q - 1)->value < tmp.value; --q)
                    *q = *(q - 1);
                *q = tmp;
            }
    }

    struct QuietTerms {
        bitboard_t threatByLesser[piece_type_nb] = {};
        bitboard_t check_squares[piece_type_nb] = {};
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
        q.threatByLesser[knight] = q.threatByLesser[bishop] = by_pawn;
        q.threatByLesser[rook] = by_minor | by_pawn;
        q.threatByLesser[queen] = by_rook | q.threatByLesser[rook];

        const square_t ksq = lsb(b.pt_bb[Them][king]);
        q.check_squares[pawn] = pawn_attack_table[Us][ksq];
        q.check_squares[knight] = knight_attack_table[ksq];
        q.check_squares[bishop] = get_bishop_attacks(ksq, occ);
        q.check_squares[rook] = get_rook_attacks(ksq, occ);
        q.check_squares[queen] = q.check_squares[bishop] | q.check_squares[rook];
        return q;
    }

    // Captures (and queen promotions) sit in moves[0, nCapt).
    ExtMove * score_captures()
    {
        for (int i = 0; i < nCapt; ++i) {
            const Move m = moves[i].move;
            const PieceType captured = piece_on_to(m);
            moves[i].value = hv.capt(m, captured) + 7 * PieceValueInternal[captured];
        }
        return moves + nCapt;
    }

    // Quiets (and underpromotions) sit in moves[nCapt, nAll); cur == moves + nCapt here.
    ExtMove * score_quiets()
    {
        const QuietTerms q = quiet_terms();
        const Board & b = c.b;
        for (int i = nCapt; i < nAll; ++i) {
            const Move m = moves[i].move;
            const square_t from = m.src_sq(), to = m.dst_sq();
            const PieceType pt = m.src_piece();
            int v = 2 * hv.main(m);
            v += 2 * hv.pawn(m);
            v += hv.cont(0, m);
            v += hv.cont(1, m);
            v += hv.cont(2, m);
            v += hv.cont(3, m);
            v += hv.cont(5, m);
            v += (((q.check_squares[pt] >> to) & 1) && see_ge<Us>(b, ni, m, from_internal(-75))) * 16384;
            const int t = 20 * (static_cast<int>((q.threatByLesser[pt] >> from) & 1)
                              - static_cast<int>((q.threatByLesser[pt] >> to) & 1));
            v += PieceValueInternal[pt] * t;
            if (ply < LOW_PLY_HISTORY_SIZE)
                v += 8 * hv.lowply(m) / (1 + ply);
            moves[i].value = v;
        }
        return moves + nAll;
    }

    ExtMove * score_evasions()
    {
        for (int i = 0; i < nAll; ++i) {
            const Move m = moves[i].move;
            if (capture_stage(m))
                moves[i].value = PieceValueInternal[piece_on_to(m)] + (1 << 28);
            else
                moves[i].value = hv.main(m) + hv.cont(0, m);
        }
        return moves + nAll;
    }

    Ctx & c;
    const NodeInfo & ni;
    const HV & hv;
    Move ttMove;
    ExtMove * moves = nullptr;
    ExtMove *cur, *endCur, *endBadCaptures, *endCaptures, *endGenerated;
    int nCapt = 0, nAll = 0;
    int stage = 0;
    int threshold = 0;
    int depth;
    int ply;
    bool skipQuiets = false;
};

// ------------------------------------------------------------- histories --
inline int value_draw(uint64_t nodes) { return VALUE_DRAW - 1 + static_cast<int>(nodes & 0x2); }

inline int value_to_tt(int v, int ply) { return is_win(v) ? v + ply : is_loss(v) ? v - ply : v; }

inline int value_from_tt(int v, int ply, int r50c)
{
    if (!is_valid(v))
        return VALUE_NONE;
    if (is_win(v)) {
        if (is_mate(v) && VALUE_MATE - v > 100 - r50c)
            return VALUE_TB_WIN_IN_MAX_PLY - 1;
        if (VALUE_TB - v > 100 - r50c)
            return VALUE_TB_WIN_IN_MAX_PLY - 1;
        return v - ply;
    }
    if (is_loss(v)) {
        if (is_mated(v) && VALUE_MATE + v > 100 - r50c)
            return VALUE_TB_LOSS_IN_MAX_PLY + 1;
        if (VALUE_TB + v > 100 - r50c)
            return VALUE_TB_LOSS_IN_MAX_PLY + 1;
        return v + ply;
    }
    return v;
}

inline int correction_value(const SearchState & st, const NodeInfo & ni, Color us, const Board & b, const Stack * ss)
{
    const Move m = (ss - 1)->currentMove;
    const int pcv = st.correctionHistory[ni.pawnKey & (CORRHIST_SIZE - 1)][us].pawn;
    const int micv = st.correctionHistory[ni.minorKey & (CORRHIST_SIZE - 1)][us].minor;
    const int wnpcv = st.correctionHistory[ni.nonPawnKey[white] & (CORRHIST_SIZE - 1)][us].nonPawnWhite;
    const int bnpcv = st.correctionHistory[ni.nonPawnKey[black] & (CORRHIST_SIZE - 1)][us].nonPawnBlack;
    int cntcv = 64049;
    if (m) {
        const auto pc = static_cast<size_t>(pcidx(~us, b.pt_mb[m.dst_sq()]));
        cntcv = 8761 * ((*(ss - 2)->continuationCorrectionHistory)[pc][m.dst_sq()]
                        + (*(ss - 4)->continuationCorrectionHistory)[pc][m.dst_sq()]);
    }
    return 15341 * pcv + 10569 * micv + 12906 * (wnpcv + bnpcv) + cntcv;
}

inline int to_corrected_static_eval(int v, int cv)
{
    const int corr = static_cast<int>(static_cast<int64_t>(cv) * 100 / (int64_t{131072} * 208));
    return std::clamp(v + corr, VALUE_TB_LOSS_IN_MAX_PLY + 1, VALUE_TB_WIN_IN_MAX_PLY - 1);
}

// bonus in internal units.
inline void update_correction_history(SearchState & st, const NodeInfo & ni, Color us, const Board & b, Stack * ss, int bonus)
{
    const Move m = (ss - 1)->currentMove;
    constexpr int nonPawnWeight = 186;
    upd<CORRECTION_HISTORY_LIMIT>(st.correctionHistory[ni.pawnKey & (CORRHIST_SIZE - 1)][us].pawn, bonus);
    upd<CORRECTION_HISTORY_LIMIT>(st.correctionHistory[ni.minorKey & (CORRHIST_SIZE - 1)][us].minor, bonus * 150 / 128);
    upd<CORRECTION_HISTORY_LIMIT>(st.correctionHistory[ni.nonPawnKey[white] & (CORRHIST_SIZE - 1)][us].nonPawnWhite,
                                  bonus * nonPawnWeight / 128);
    upd<CORRECTION_HISTORY_LIMIT>(st.correctionHistory[ni.nonPawnKey[black] & (CORRHIST_SIZE - 1)][us].nonPawnBlack,
                                  bonus * nonPawnWeight / 128);
    if (m) {
        const square_t to = m.dst_sq();
        const auto pc = static_cast<size_t>(pcidx(~us, b.pt_mb[to]));
        upd<CORRECTION_HISTORY_LIMIT>((*(ss - 2)->continuationCorrectionHistory)[pc][to], bonus * 130 / 128);
        upd<CORRECTION_HISTORY_LIMIT>((*(ss - 4)->continuationCorrectionHistory)[pc][to], bonus * 70 / 128);
    }
}

inline void update_continuation_histories(Stack * ss, int pc, square_t to, int bonus)
{
    static constexpr std::array<std::pair<int, int>, 6> conthist_bonuses = {
        {{1, 520}, {2, 390}, {3, 145}, {4, 251}, {5, 66}, {6, 209}}};
    constexpr int CMHCMultipliers[] = {94, 103, 110, 106, 119, 126, 121};
    int positiveCount = 0;
    for (const auto [i, weight] : conthist_bonuses) {
        if (ss->inCheck && i > 2)
            break;
        if ((ss - i)->currentMove) {
            auto & entry = (*(ss - i)->continuationHistory)[static_cast<size_t>(pc)][to];
            if (entry > 0)
                positiveCount++;
            const int multiplier = CMHCMultipliers[positiveCount];
            upd<30000>(entry, static_cast<int>(int64_t{bonus} * weight * multiplier / 65536) + 73 * (i < 2));
        }
    }
}

inline void update_quiet_histories(SearchState & st, const NodeInfo & ni, Color us, Stack * ss, Move move, int bonus)
{
    upd<7183>(st.mainHistory[us][static_cast<size_t>(mraw(move))], bonus);
    if (ss->ply < LOW_PLY_HISTORY_SIZE)
        upd<7183>(st.lowPlyHistory[static_cast<size_t>(ss->ply)][static_cast<size_t>(mraw(move))], bonus * 712 / 1024);
    const int pc = pcidx(us, move.src_piece());
    update_continuation_histories(ss, pc, move.dst_sq(), bonus * 750 / 1024);
    upd<8192>(st.pawnHistory[ni.pawnKey & (PAWN_HISTORY_SIZE - 1)][static_cast<size_t>(pc)][move.dst_sq()],
              bonus * (bonus > -4 ? 1104 : 459) / 1024);
}

struct SearchedList {
    Move m[SEARCHEDLIST_CAPACITY];
    int n = 0;
    void push_back(Move x) { if (n < SEARCHEDLIST_CAPACITY) m[n++] = x; }
    int size() const { return n; }
};

inline void update_all_stats(Ctx & c, const NodeInfo & ni, Color us, Stack * ss, Move bestMove, int prevSq,
                             const SearchedList & quietsSearched, const SearchedList & capturesSearched,
                             int depth, Move ttMove, bool PvNode)
{
    auto & st = c.st;
    const Board & b = c.b;
    int movedPiece = pcidx(us, bestMove.src_piece());

    int bonus = std::min(133 * depth - 81, 1487) + 364 * (bestMove == ttMove) + (ss - 1)->statScore / 28;
    const int malus = std::min(968 * depth - 235, 2244);

    if (!PvNode)
        bonus += static_cast<int>(bonus * uint64_t(quietsSearched.size() + capturesSearched.size()) / 256);

    if (!capture_stage(bestMove)) {
        update_quiet_histories(st, ni, us, ss, bestMove, bonus * 899 / 1024);
        int actualMalus = malus * 1159 / 1024;
        for (int i = 0; i < quietsSearched.size(); ++i) {
            actualMalus = actualMalus * 921 / 1024;
            update_quiet_histories(st, ni, us, ss, quietsSearched.m[i], -actualMalus);
        }
    } else {
        const PieceType captured = piece_on_to(bestMove);
        upd<10692>(st.captureHistory[static_cast<size_t>(movedPiece)][bestMove.dst_sq()][captured], bonus * 1427 / 1024);
    }

    const Move lm = last_move(b);
    if (prevSq != 64 && ((ss - 1)->moveCount == 1 + (ss - 1)->ttHit) && !(lm && lm.dst_piece() != no_piece_type))
        update_continuation_histories(ss - 1, pcidx(~us, b.pt_mb[prevSq]), static_cast<square_t>(prevSq),
                                      -malus * 713 / 1024);

    for (int i = 0; i < capturesSearched.size(); ++i) {
        const Move m = capturesSearched.m[i];
        movedPiece = pcidx(us, m.src_piece());
        upd<10692>(st.captureHistory[static_cast<size_t>(movedPiece)][m.dst_sq()][piece_on_to(m)], -malus * 1489 / 1024);
    }
}

inline int reduction(const SearchState & st, bool i, int d, int mn, int delta)
{
    const int reductionScale = st.reductions[d] * st.reductions[mn];
    return reductionScale - delta * 577 / st.rootDelta + !i * reductionScale * 197 / 512 + 982;
}

inline bool is_shuffling(Move move, Stack * ss, const Board & b)
{
    if (capture_stage(move) || rule50_count(b) < 10)
        return false;
    if (plies_from_null(b, 6) < 6 || ss->ply < 20)
        return false;
    return move.src_sq() == (ss - 2)->currentMove.dst_sq()
        && (ss - 2)->currentMove.src_sq() == (ss - 4)->currentMove.dst_sq();
}

// --------------------------------------------------------- make / unmake --
template <Color Us>
inline void do_move(Ctx & c, Move move, Stack * ss)
{
    const bool capture = capture_stage(move);
    ++c.w.si.nodes;
    (ss + 1)->keys = keys_after<Us>(ss->keys, c.b, move);
    apply_move<Us, true, true>(c.b, move, &c.w.si.nnue);
    tt::ttable.prefetch(c.b.hash);
    const auto pc = static_cast<size_t>(pcidx(Us, move.src_piece()));
    ss->currentMove = move;
    ss->continuationHistory = &c.st.continuationHistory[ss->inCheck][capture][pc][move.dst_sq()];
    ss->continuationCorrectionHistory = &c.st.continuationCorrectionHistory[pc][move.dst_sq()];
}

template <Color Us>
inline void undo_move(Ctx & c)
{
    revert_move<Us, true, true>(c.b, &c.w.si.nnue);
}

template <Color Us>
inline void do_null_move(Ctx & c, Stack * ss)
{
    c.w.si.nnue.push(c.b);
    (ss + 1)->keys = ss->keys;
    apply_null_move<Us>(c.b);
    // Enyo leaves the null entry's hash unset; the repetition code needs it.
    c.b.history[c.b.histply - 1].hash = c.b.hash;
    ss->currentMove = Move{};
    ss->continuationHistory = &c.st.continuationHistory[0][0][0][0];
    ss->continuationCorrectionHistory = &c.st.continuationCorrectionHistory[0][0];
}

template <Color Us>
inline void undo_null_move(Ctx & c)
{
    revert_null_move<Us>(c.b);
    c.w.si.nnue.pop();
}

template <Color Us>
inline int clamped_evaluate(Ctx & c)
{
    const int v = static_cast<int>(evaluate<Us>(c.b, c.w));
    return std::clamp(v, VALUE_TB_LOSS_IN_MAX_PLY + 1, VALUE_TB_WIN_IN_MAX_PLY - 1);
}

template <Color Us>
inline bool tt_move_legal(Ctx & c, Move m)
{
    Movelist all;
    generate_legal_moves<Us>(c.b, all);
    return std::ranges::find(all, m) != all.end();
}

// -------------------------------------------------------------- qsearch ---
template <Color Us, NodeType nodeType>
int qsearch(Ctx & c, Stack * ss, int alpha, int beta)
{
    static_assert(nodeType != NodeType::Root);
    constexpr Color Them = ~Us;
    constexpr bool PvNode = nodeType == NodeType::PV;
    Board & b = c.b;
    SearchState & st = c.st;

    if (alpha < VALUE_DRAW && upcoming_repetition(b, ss->ply)) {
        alpha = value_draw(c.w.si.nodes);
        if (alpha >= beta)
            return alpha;
    }

    PvLine pv;
    Move bestMove {};
    int bestValue, value, futilityBase;
    int moveCount = 0;

    if constexpr (PvNode) {
        (ss + 1)->pv = &pv;
        ss->pv->clear();
    }
    ss->inCheck = is_check<Us>(b);

    if (PvNode && st.selDepth < ss->ply + 1)
        st.selDepth = ss->ply + 1;

    if (is_draw<Us>(b, ss->ply, ss->inCheck) || ss->ply >= MAX_PLY)
        return (ss->ply >= MAX_PLY && !ss->inCheck) ? clamped_evaluate<Us>(c) : VALUE_DRAW;

    const uint64_t posKey = b.hash;
    tt::Transposition::Probe ttData;
    const bool ttHit = tt::ttable.read(posKey, ttData);
    ss->ttHit = ttHit;
    ttData.move = ttHit ? ttData.move : Move{};
    ttData.value = ttHit ? value_from_tt(ttData.value, ss->ply, rule50_count(b)) : VALUE_NONE;
    const bool pvHit = ttHit && ttData.is_pv;

    if (!PvNode && ttData.depth >= DEPTH_QS && is_valid(ttData.value)
        && (ttData.bound & (ttData.value >= beta ? BOUND_LOWER : BOUND_UPPER)))
        return ttData.value;

    const NodeInfo ni(b, ss->keys);

    if (ss->inCheck)
        bestValue = futilityBase = -VALUE_INFINITE;
    else {
        const int correctionValue = correction_value(st, ni, Us, b, ss);
        if (ss->ttHit) {
            const int unadjustedStaticEval = clamped_evaluate<Us>(c);  // no eval slot in Enyo's TT
            ss->staticEval = bestValue = to_corrected_static_eval(unadjustedStaticEval, correctionValue);
            if (is_valid(ttData.value) && !is_decisive(ttData.value)
                && (ttData.bound & (ttData.value > bestValue ? BOUND_LOWER : BOUND_UPPER)))
                bestValue = ttData.value;
        } else {
            const int unadjustedStaticEval = clamped_evaluate<Us>(c);
            ss->staticEval = bestValue = to_corrected_static_eval(unadjustedStaticEval, correctionValue);
        }

        if (bestValue >= beta) {
            if (!is_decisive(bestValue))
                bestValue = (441 * bestValue + 583 * beta) / 1024;
            if (!ss->ttHit)
                tt::ttable.write(posKey, VALUE_NONE, false, BOUND_LOWER, DEPTH_UNSEARCHED, Move{});
            return bestValue;
        }
        if (bestValue > alpha)
            alpha = bestValue;
        futilityBase = ss->staticEval + from_internal(params::qs_futility_base);
    }

    const int prevSq = (ss - 1)->currentMove ? (ss - 1)->currentMove.dst_sq() : 64;
    const HV hv = make_hv(c, ss, Us, ni);

    MovePicker<Us> mp(c, ni, hv, ss->inCheck, ttData.move, DEPTH_QS, ss->ply);

    Move move;
    while ((move = mp.next_move())) {
        const bool givesCheck = move_gives_check<Us>(b, &c.w.si.nnue, move);
        const bool capture = capture_stage(move);
        moveCount++;

        if (!is_loss(bestValue)) {
            if (!givesCheck && move.dst_sq() != prevSq && !is_loss(futilityBase) && !is_promotion(move)) {
                if (moveCount > 2)
                    continue;
                const int futilityValue = futilityBase + PieceValueE[piece_on_to(move)];
                if (futilityValue <= alpha) {
                    bestValue = std::max(bestValue, futilityValue);
                    continue;
                }
                if (!see_ge<Us>(b, ni, move, alpha - futilityBase)) {
                    bestValue = std::max(bestValue, std::min(alpha, futilityBase));
                    continue;
                }
            }
            if (!capture)
                continue;
            if (!see_ge<Us>(b, ni, move, from_internal(-params::qs_see_margin)))
                continue;
        }

        do_move<Us>(c, move, ss);
        value = -qsearch<Them, nodeType>(c, ss + 1, -beta, -alpha);
        undo_move<Us>(c);

        if (value > bestValue) {
            bestValue = value;
            if (value > alpha) {
                bestMove = move;
                if constexpr (PvNode)
                    ss->pv->update(move, (ss + 1)->pv);
                if (value < beta)
                    alpha = value;
                else
                    break;
            }
        }
    }

    if (!moveCount) {
        if (ss->inCheck)
            return mated_in_ply(ss->ply);
        constexpr Direction Up = Us == white ? north : south;
        const Move lm = last_move(b);
        const bitboard_t empty = ~(b.color_bb[white] | b.color_bb[black]);
        if (!(shift<Up>(b.pt_bb[Us][pawn]) & empty) && !non_pawn_material(b, Us)
            && lm && lm.dst_piece() >= knight && generate_legal_moves<Us>(b).empty())
            bestValue = VALUE_DRAW;
    }

    if (!is_decisive(bestValue) && bestValue > beta)
        bestValue = (462 * bestValue + 562 * beta) / 1024;

    tt::ttable.write(posKey, value_to_tt(bestValue, ss->ply), pvHit,
                        bestValue >= beta ? BOUND_LOWER : BOUND_UPPER, DEPTH_QS, bestMove);
    return bestValue;
}

// --------------------------------------------------------------- search ---
template <Color Us, NodeType nodeType>
int negamax(Ctx & c, Stack * ss, int alpha, int beta, int depth, const bool cutNode)
{
    constexpr Color Them = ~Us;
    constexpr bool PvNode = nodeType != NodeType::NonPV;
    constexpr bool rootNode = nodeType == NodeType::Root;
    const bool allNode = !(PvNode || cutNode);
    Board & b = c.b;
    SearchState & st = c.st;
    Worker & w = c.w;
    const bool seekMate = st.rootDepth >= 16 && std::abs(st.rootMoves[st.pvIdx].score) >= from_internal(2000);

    // Dive into quiescence search when the depth reaches zero
    if (depth <= 0)
        return qsearch<Us, PvNode ? NodeType::PV : NodeType::NonPV>(c, ss, alpha, beta);

    // Limit the depth if extensions made it too large
    depth = std::min(depth, MAX_PLY - 1);

    // Check if we have an upcoming move that draws by repetition
    if (!rootNode && alpha < VALUE_DRAW && upcoming_repetition(b, ss->ply)) {
        alpha = value_draw(w.si.nodes);
        if (alpha >= beta)
            return alpha;
    }

    PvLine pv;
    Move move, bestMove;
    int extension, newDepth;
    int bestValue, value, eval, maxValue, probCutBeta;
    bool givesCheck, improving, priorCapture, opponentWorsening;
    bool capture, ttCapture;
    int priorReduction;
    int movedPiece;
    SearchedList capturesSearched, quietsSearched;

    ss->inCheck = is_check<Us>(b);
    {
        const Move lm = last_move(b);
        priorCapture = lm && lm.dst_piece() != no_piece_type;
    }
    ss->moveCount = 0;
    bestValue = -VALUE_INFINITE;
    maxValue = VALUE_INFINITE;

    ss->followPV = rootNode
                || ((ss - 1)->followPV
                    && (static_cast<size_t>(ss->ply - 1) < st.lastIterationIdxPV.size()
                        && (ss - 1)->currentMove == st.lastIterationIdxPV[static_cast<size_t>(ss->ply - 1)]));

    // Check for the available remaining time (sets the stop flag)
    (void)w.time_expired();

    if (PvNode && st.selDepth < ss->ply + 1)
        st.selDepth = ss->ply + 1;

    if (!rootNode) {
        if (thread::pool.stop.load(std::memory_order_relaxed) || is_draw<Us>(b, ss->ply, ss->inCheck)
            || ss->ply >= MAX_PLY)
            return (ss->ply >= MAX_PLY && !ss->inCheck) ? clamped_evaluate<Us>(c) : value_draw(w.si.nodes);

        alpha = std::max(mated_in_ply(ss->ply), alpha);
        beta = std::min(mate_in_ply(ss->ply + 1), beta);
        if (alpha >= beta)
            return alpha;
    }

    const int prevSq = (ss - 1)->currentMove ? (ss - 1)->currentMove.dst_sq() : 64;
    bestMove = Move{};
    priorReduction = (ss - 1)->reduction;
    (ss - 1)->reduction = 0;
    ss->statScore = 0;
    (ss + 2)->cutoffCnt = 0;

    const NodeInfo ni(b, ss->keys);
    const int correctionValue = correction_value(st, ni, Us, b, ss);
    const HV hv = make_hv(c, ss, Us, ni);

    const Move excludedMove = ss->excludedMove;
    const uint64_t posKey = b.hash;
    tt::Transposition::Probe ttData;
    const bool ttHit = tt::ttable.read(posKey, ttData);
    ss->ttHit = ttHit;
    ttData.move = rootNode ? st.rootMoves[st.pvIdx].pv[0] : ttHit ? ttData.move : Move{};
    ttData.value = ttHit ? value_from_tt(ttData.value, ss->ply, rule50_count(b)) : VALUE_NONE;
    ss->ttPv = excludedMove ? ss->ttPv : PvNode || (ttHit && ttData.is_pv);
    ttCapture = ttData.move && capture_stage(ttData.move);

    // When the hindsight adjustment below cannot change the depth, the cutoff
    // is tried before the static evaluation, which it does not depend on.
    const auto ttCutoff = [&]() -> bool {
        if (!PvNode && !excludedMove && ttData.depth > depth - (ttData.value <= beta) && is_valid(ttData.value)
            && (ttData.bound & (ttData.value >= beta ? BOUND_LOWER : BOUND_UPPER))
            && (cutNode == (ttData.value >= beta) || depth > 4)) {
            if (ttData.move && ttData.value >= beta) {
                if (!ttCapture)
                    update_quiet_histories(st, ni, Us, ss, ttData.move, std::min(112 * depth, 695));
                if (prevSq != 64 && (ss - 1)->moveCount < 5 && !priorCapture)
                    update_continuation_histories(ss - 1, pcidx(Them, b.pt_mb[prevSq]), static_cast<square_t>(prevSq),
                                                  -2210);
            }
            if (rule50_count(b) < 96) {
                if (depth >= 7 && ttData.move && tt_move_legal<Us>(c, ttData.move) && !is_decisive(ttData.value)) {
                    apply_move<Us, true, false>(b, ttData.move);
                    const uint64_t nextPosKey = b.hash;
                    tt::Transposition::Probe ttDataNext;
                    const bool hitNext = tt::ttable.read(nextPosKey, ttDataNext);
                    revert_move<Us, true, false>(b);
                    const int nextValue = hitNext ? ttDataNext.value : VALUE_NONE;
                    if (!is_valid(nextValue))
                        return true;
                    if ((ttData.value >= beta) == (-nextValue >= beta))
                        return true;
                } else
                    return true;
            }
        } else if (!PvNode && !excludedMove && ttData.depth > depth - (ttData.value <= beta) && is_valid(ttData.value)
                   && ttData.bound != BOUND_EXACT && (ttData.bound & (ttData.value >= beta ? BOUND_UPPER : BOUND_LOWER))
                   && depth > 5) {
            tt::ttable.penalize(posKey);
        }
        return false;
    };
    const bool depthFixed = priorReduction < 2;
    if (depthFixed && ttCutoff())
        return ttData.value;

    int unadjustedStaticEval = VALUE_NONE;
    if (ss->inCheck)
        ss->staticEval = eval = (ss - 2)->staticEval;
    else if (excludedMove)
        unadjustedStaticEval = eval = ss->staticEval;
    else if (ss->ttHit) {
        unadjustedStaticEval = clamped_evaluate<Us>(c);  // Enyo's TT has no eval slot
        ss->staticEval = eval = to_corrected_static_eval(unadjustedStaticEval, correctionValue);
        if (is_valid(ttData.value) && (ttData.bound & (ttData.value > eval ? BOUND_LOWER : BOUND_UPPER)))
            eval = ttData.value;
    } else {
        unadjustedStaticEval = clamped_evaluate<Us>(c);
        ss->staticEval = eval = to_corrected_static_eval(unadjustedStaticEval, correctionValue);
        tt::ttable.write(posKey, VALUE_NONE, ss->ttPv, BOUND_NONE, DEPTH_UNSEARCHED, Move{});
    }
    (void)unadjustedStaticEval;

    improving = ss->staticEval > (ss - 2)->staticEval;
    opponentWorsening = ss->staticEval > -(ss - 1)->staticEval;

    // Hindsight adjustment of reductions based on static evaluation difference
    if (priorReduction >= 3 && !opponentWorsening)
        depth++;
    if (priorReduction >= 2 && depth >= 2 && ss->staticEval + (ss - 1)->staticEval > from_internal(166))
        depth--;

    if (!depthFixed && ttCutoff())
        return ttData.value;

    if constexpr (Constexpr::use_syzygy) {
        if (!rootNode && !excludedMove && cfgmgr.use_syzygy && !w.si.suppress_tablebase_cutoffs) {
            const int cardinality = static_cast<int>(syzygy::largest());
            const int piecesCount = count_bits(b.color_bb[white] | b.color_bb[black]);
            if (cardinality > 0 && piecesCount <= cardinality && (piecesCount < cardinality || depth >= 1)
                && rule50_count(b) == 0 && !b.gamestate.can_castle(CastlingRights::any_castling)) {
                const auto status = syzygy::WDL_probe(b);
                if (status != syzygy::Status::Error) {
                    const int tbValue = VALUE_TB - ss->ply;
                    value = status == syzygy::Status::Loss ? -tbValue
                          : status == syzygy::Status::Win  ? tbValue
                                                           : VALUE_DRAW;
                    const int bnd = status == syzygy::Status::Loss ? BOUND_UPPER
                                  : status == syzygy::Status::Win  ? BOUND_LOWER
                                                                   : BOUND_EXACT;
                    if (bnd == BOUND_EXACT || (bnd == BOUND_LOWER ? value >= beta : value <= alpha)) {
                        tt::ttable.write(posKey, value_to_tt(value, ss->ply), ss->ttPv, bnd,
                                            std::min(MAX_PLY - 1, depth + 6), Move{});
                        return value;
                    }
                    if (PvNode) {
                        if (bnd == BOUND_LOWER)
                            bestValue = value, alpha = std::max(alpha, bestValue);
                        else
                            maxValue = value;
                    }
                }
            }
        }
    }

    if (!ss->inCheck) {
        // Use static evaluation difference to improve quiet move ordering
        const Move prev = (ss - 1)->currentMove;
        if (prev && !(ss - 1)->inCheck && !priorCapture) {
            const int evalDiff = std::clamp(-to_internal((ss - 1)->staticEval + ss->staticEval), -189, 194) + 60;
            upd<7183>(st.mainHistory[Them][static_cast<size_t>(mraw(prev))], evalDiff * 11);
            if (!ttHit && b.pt_mb[prevSq] != pawn && !is_promotion(prev))
                upd<8192>(st.pawnHistory[ni.pawnKey & (PAWN_HISTORY_SIZE - 1)]
                              [static_cast<size_t>(pcidx(Them, b.pt_mb[prevSq]))][static_cast<size_t>(prevSq)],
                          evalDiff * 13);
        }
    }

    if (!ss->inCheck) {
        if (!PvNode && eval < alpha - from_internal(params::razor_mult * depth * depth))
            return qsearch<Us, NodeType::NonPV>(c, ss, alpha, beta);

        if (!ss->ttPv && depth < (seekMate ? 6 : 19) && eval >= beta && (!ttData.move || ttCapture)
            && !is_loss(beta) && !is_win(eval)) {
            int futilityMult = std::min(params::rfp_mult_base + depth * 4, params::rfp_mult_cap);
            futilityMult -= params::rfp_tt_miss * !ss->ttHit;
            const int futilityMargin = futilityMult * depth
                                     - (params::rfp_improving * improving + params::rfp_worsening * opponentWorsening) * futilityMult / 1024
                                     + std::abs(correctionValue) / 198435;
            if (eval - from_internal(futilityMargin) >= beta)
                return (params::rfp_beta_weight * beta + (1024 - params::rfp_beta_weight) * eval) / 1024;
        }

        if (cutNode && ss->staticEval >= beta + from_internal(-params::nmp_depth_mult * depth - params::nmp_improving * improving + params::nmp_base) && !excludedMove
            && non_pawn_material(b, Us) && ss->ply >= st.nmpMinPly && beta >= from_internal(-2000)) {
            const int R = params::nmp_r_base + depth / params::nmp_r_div + std::max(to_internal(ss->staticEval - beta) / 256, 0);
            do_null_move<Us>(c, ss);
            const int nullValue = -negamax<Them, NodeType::NonPV>(c, ss + 1, -beta, -beta + 1, depth - R, false);
            undo_null_move<Us>(c);

            if (nullValue >= beta && !is_win(nullValue)) {
                if (st.nmpMinPly || depth < 16)
                    return nullValue;
                st.nmpMinPly = ss->ply + 3 * (depth - R) / 4;
                const int v = negamax<Us, NodeType::NonPV>(c, ss, beta - 1, beta, depth - R, false);
                st.nmpMinPly = 0;
                if (v >= beta)
                    return nullValue;
            }
        }

        improving |= ss->staticEval >= beta;

        if (!ss->followPV && !allNode && depth >= 6 && !ttData.move)
            depth--;

        probCutBeta = beta + from_internal(params::probcut_margin - params::probcut_improving * improving);
        if (depth >= 3 && !is_decisive(beta) && !(is_valid(ttData.value) && ttData.value < probCutBeta)) {
            MovePicker<Us> mp(c, ni, hv, ttData.move, probCutBeta - ss->staticEval);
            const int probCutDepth = depth - (improving ? 5 : 3);
            while ((move = mp.next_move())) {
                if (move == excludedMove)
                    continue;
                do_move<Us>(c, move, ss);
                value = -qsearch<Them, NodeType::NonPV>(c, ss + 1, -probCutBeta, -probCutBeta + 1);
                if (value >= probCutBeta && probCutDepth > 0)
                    value = -negamax<Them, NodeType::NonPV>(c, ss + 1, -probCutBeta, -probCutBeta + 1, probCutDepth,
                                                           !cutNode);
                undo_move<Us>(c);
                if (value >= probCutBeta) {
                    tt::ttable.write(posKey, value_to_tt(value, ss->ply), ss->ttPv, BOUND_LOWER, probCutDepth + 1,
                                        move);
                    if (!is_decisive(value))
                        return value - (probCutBeta - beta);
                }
            }
        }
    }

    // moves_loop: when in check, search starts here

    probCutBeta = beta + from_internal(params::probcut_tt_margin);
    if ((ttData.bound & BOUND_LOWER) && ttData.depth >= depth - 4 && ttData.value >= probCutBeta
        && !is_decisive(beta) && is_valid(ttData.value) && !is_decisive(ttData.value))
        return probCutBeta;

    MovePicker<Us> mp(c, ni, hv, ss->inCheck, ttData.move, depth, ss->ply);

    value = bestValue;
    int moveCount = 0;

    while ((move = mp.next_move())) {
        if (move == excludedMove)
            continue;

        if (rootNode
            && std::find(st.rootMoves.begin() + static_cast<std::ptrdiff_t>(st.pvIdx),
                         st.rootMoves.begin() + static_cast<std::ptrdiff_t>(st.pvLast), move)
                   == st.rootMoves.begin() + static_cast<std::ptrdiff_t>(st.pvLast))
            continue;

        ss->moveCount = ++moveCount;

        if (PvNode)
            (ss + 1)->pv = nullptr;

        extension = 0;
        capture = capture_stage(move);
        movedPiece = pcidx(Us, move.src_piece());
        givesCheck = move_gives_check<Us>(b, &w.si.nnue, move);
        const square_t to = move.dst_sq();

        // Calculate new depth for this move
        newDepth = depth - 1;

        // A null window stays 1 so null-window nodes reduce as tuned.
        const int delta = (beta - alpha == 1) ? 1 : to_internal(beta - alpha);
        int r = reduction(st, improving, depth, moveCount, delta);

        if (ss->ttPv)
            r += 929;

        if (!rootNode && non_pawn_material(b, Us) && !is_loss(bestValue)) {
            if (moveCount >= (3 + depth * depth) / (2 - improving))
                mp.skip_quiet_moves();

            int lmrDepth = newDepth - r / 1024;

            if (capture || givesCheck) {
                const PieceType capturedPiece = piece_on_to(move);
                const int captHist = hv.capt(move, capturedPiece);

                // Futility pruning for captures
                if (!givesCheck && lmrDepth < 8) {
                    const int futilityValue = ss->staticEval
                        + from_internal(params::fut_cap_base + params::fut_cap_mult * lmrDepth + PieceValueInternal[capturedPiece] + params::fut_cap_hist * captHist / 1024);
                    if (futilityValue <= alpha)
                        continue;
                }

                // SEE based pruning for captures and checks.
                const int margin = params::see_cap_mult * depth + captHist * params::see_cap_hist / 1024;
                if ((alpha >= VALUE_DRAW || non_pawn_material(b, Us) != PieceValueInternal[move.src_piece()])
                    && !see_ge<Us>(b, ni, move, -from_internal(margin)))
                    continue;
            } else if (!ss->followPV || !PvNode) {
                const int dIndex = std::min(depth, static_cast<int>(lmrDivisor.size())) - 1;
                int history = hv.cont(0, move) + hv.cont(1, move) + hv.pawn(move);

                // Continuation history based pruning
                if (history < -params::hist_prune * depth)
                    continue;

                history += params::hist_main_mult * hv.main(move) / 32;
                lmrDepth += history / lmrDivisor[static_cast<size_t>(dIndex)];

                const int futilityValue =
                    ss->staticEval + from_internal(params::fut_mult * lmrDepth + params::fut_above_alpha * (ss->staticEval > alpha) + params::fut_base);

                // Futility pruning: parent node
                if (!ss->inCheck && lmrDepth < 12 && futilityValue <= alpha) {
                    if (bestValue <= futilityValue && !is_decisive(bestValue) && !is_win(futilityValue))
                        bestValue = futilityValue;
                    continue;
                }

                lmrDepth = std::max(lmrDepth, 0);

                // Prune moves with negative SEE
                if (!see_ge<Us>(b, ni, move, -from_internal(params::see_quiet_mult * lmrDepth * lmrDepth)))
                    continue;
            }
        }

        if (!rootNode && move == ttData.move && !excludedMove && depth >= 6 + ss->ttPv && is_valid(ttData.value)
            && !is_decisive(ttData.value) && (ttData.bound & BOUND_LOWER) && ttData.depth >= depth - 3
            && !is_shuffling(move, ss, b) && !seekMate) {
            const int singularBeta = ttData.value - from_internal((params::se_margin_base + params::se_margin_ttpv * (ss->ttPv && !PvNode)) * depth / 63);
            const int singularDepth = newDepth / 2;

            ss->excludedMove = move;
            value = negamax<Us, NodeType::NonPV>(c, ss, singularBeta - 1, singularBeta, singularDepth, cutNode);
            ss->excludedMove = Move{};

            if (value < singularBeta) {
                const int corrValAdj = std::abs(correctionValue) / 198368;
                const int doubleMargin = from_internal(-2 + params::se_double_pv * PvNode - params::se_double_quiet * !ttCapture - corrValAdj
                                             - 1175 * st.ttMoveHistory / 114178 - (ss->ply > st.rootDepth) * 38);
                const int tripleMargin = from_internal(params::se_triple_base + params::se_triple_pv * PvNode - params::se_triple_quiet * !ttCapture + 81 * ss->ttPv - corrValAdj
                                             - (ss->ply > st.rootDepth) * 43);
                extension = 1 + (value < singularBeta - doubleMargin) + (value < singularBeta - tripleMargin);
                depth++;
            } else if (value >= beta && !is_decisive(value)) {
                // Multi-cut pruning
                upd<8192>(st.ttMoveHistory, -421 - 110 * depth);
                if (!ss->inCheck && value > ss->staticEval) {
                    const int bonus = std::clamp(to_internal(value - ss->staticEval) * singularDepth * 177 / 1024,
                                                 -CORRECTION_HISTORY_LIMIT / 4, CORRECTION_HISTORY_LIMIT / 4);
                    update_correction_history(st, ni, Us, b, ss, bonus);
                }
                return value;
            } else if (ttData.value >= beta || cutNode)
                extension = -3;
        }

        const uint64_t nodeCount = rootNode ? w.si.nodes : 0;

        do_move<Us>(c, move, ss);

        newDepth += extension;

        if (ss->ttPv)
            r -= params::lmr_ttpv + PvNode * params::lmr_ttpv_pv + (ttData.value > alpha) * 885
               + (ttData.depth >= depth) * (816 + cutNode * 940);

        r += params::lmr_base;
        r -= moveCount * params::lmr_move_count;
        r -= std::abs(correctionValue) / 26310;

        if (cutNode)
            r += params::lmr_cut + params::lmr_cut_no_tt * !ttData.move;

        if (ttCapture)
            r += params::lmr_tt_capture;

        if ((ss + 1)->cutoffCnt > 1)
            r += params::lmr_cutoff + params::lmr_cutoff_cnt * ((ss + 1)->cutoffCnt > 2) + params::lmr_all_node * allNode;
        else if (move == ttData.move)
            r -= params::lmr_tt_move;

        if (capture) {
            const PieceType captured = move.dst_piece();  // pos.captured_piece() after the move
            ss->statScore = 873 * PieceValueInternal[captured] / 128 + hv.capt(move, captured);
        } else
            ss->statScore = (2252 * hv.main(move) + 1126 * hv.cont(0, move) + 1093 * hv.cont(1, move)) / 1024;

        r -= ss->statScore * params::lmr_stat_div / 4096;

        if (!capture && !is_decisive(alpha))
            r += 3 * std::clamp(to_internal(alpha - eval), -64, 96);

        if (allNode)
            r += r * 276 / (256 * depth + 268);

        if (depth >= 2 && moveCount > 1) {
            const int d = std::max(1, std::min(newDepth - r / 1024, newDepth + 2)) + PvNode;

            ss->reduction = newDepth - d;
            value = -negamax<Them, NodeType::NonPV>(c, ss + 1, -(alpha + 1), -alpha, d, true);
            ss->reduction = 0;

            if (value > alpha) {
                const bool doDeeperSearch = d < newDepth && value > bestValue + from_internal(params::lmr_deeper_margin);
                const bool doShallowerSearch = value < bestValue + from_internal(8);
                newDepth += doDeeperSearch - doShallowerSearch;
                if (newDepth > d)
                    value = -negamax<Them, NodeType::NonPV>(c, ss + 1, -(alpha + 1), -alpha, newDepth, !cutNode);
                update_continuation_histories(ss, movedPiece, to, 1334);
            }
        }
        else if (!PvNode || moveCount > 1) {
            if (!ttData.move)
                r += 1127;
            value = -negamax<Them, NodeType::NonPV>(c, ss + 1, -(alpha + 1), -alpha,
                                                   newDepth - (r > 5234) - (r > 5487 && newDepth > 2), !cutNode);
        }

        if (PvNode && (moveCount == 1 || value > alpha)) {
            (ss + 1)->pv = &pv;
            (ss + 1)->pv->clear();
            if (move == ttData.move
                && ((is_valid(ttData.value) && is_decisive(ttData.value) && ttData.depth > 0) || ttData.depth > 1))
                newDepth = std::max(newDepth, 1);
            value = -negamax<Them, NodeType::PV>(c, ss + 1, -beta, -alpha, newDepth, false);
        }

        undo_move<Us>(c);

        if (thread::pool.stop.load(std::memory_order_relaxed))
            return VALUE_ZERO;

        if constexpr (rootNode) {
            RootMove & rm = *std::find(st.rootMoves.begin(), st.rootMoves.end(), move);
            const uint64_t N = w.si.nodes - nodeCount;
            rm.effort += N;
            w.root_move_nodes[move.src_sq()][move.dst_sq()] += N;
            const uint64_t E_prev = std::max(uint64_t(1), rm.effort - N);
            constexpr uint64_t Scale = 32, ChiNumerator = 3, ChiDenominator = 2, MinWeight = 12, MaxWeight = 24;
            const uint64_t wgt = std::clamp((Scale * N * ChiDenominator) / (N * ChiDenominator + ChiNumerator * E_prev),
                                            MinWeight, MaxWeight);
            const uint64_t w_mss = std::min(wgt, uint64_t(16));
            const int64_t v2 = int64_t(value) * std::abs(value);
            if (rm.averageScore == -VALUE_INFINITE)
                rm.averageScore = value;
            else
                rm.averageScore = static_cast<int>((int64_t(value) * int64_t(wgt) + int64_t(rm.averageScore) * int64_t(Scale - wgt))
                                                   / int64_t(Scale));
            if (rm.meanSquaredScore == -int64_t(VALUE_INFINITE) * VALUE_INFINITE)
                rm.meanSquaredScore = v2;
            else
                rm.meanSquaredScore = (v2 * int64_t(w_mss) + rm.meanSquaredScore * int64_t(Scale - w_mss)) / int64_t(Scale);

            if (moveCount == 1 || value > alpha) {
                rm.score = rm.uciScore = value;
                rm.selDepth = st.selDepth;
                rm.inexactLower = rm.inexactUpper = false;
                if (value >= beta) {
                    rm.inexactLower = true;
                    rm.uciScore = beta;
                } else if (value <= alpha) {
                    rm.inexactUpper = true;
                    rm.uciScore = alpha;
                }
                rm.pv.resize(1);
                if ((ss + 1)->pv)
                    for (int i = 0; i < (ss + 1)->pv->length; ++i)
                        rm.pv.push_back((ss + 1)->pv->moves[i]);
                if (moveCount > 1 && !st.pvIdx)
                    ++st.bestMoveChanges;

                // Enyo glue: publish a root move that raised alpha, so an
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
                rm.score = -VALUE_INFINITE;
        }

        // Promote an equal alternative now and then.
        const int inc = (value == bestValue && ss->ply + 2 >= st.rootDepth && (int(w.si.nodes) & 14) == 0
                         && !is_win(std::abs(value) + 1));

        if (value + inc > bestValue) {
            bestValue = value;
            if (value + inc > alpha) {
                bestMove = move;
                if (PvNode && !rootNode)
                    ss->pv->update(move, (ss + 1)->pv);
                if (value >= beta) {
                    ss->cutoffCnt += (extension < 2) || PvNode;
                    break;
                }
                if (depth > 3 && depth < 12 && !is_decisive(value))
                    depth -= 3;
                alpha = value;
            }
        }

        if (move != bestMove && moveCount <= SEARCHEDLIST_CAPACITY) {
            if (capture)
                capturesSearched.push_back(move);
            else
                quietsSearched.push_back(move);
        }
    }

    if (bestValue >= beta && !is_decisive(bestValue) && !is_decisive(alpha))
        bestValue = (bestValue * depth + beta) / (depth + 1);

    if (!moveCount)
        bestValue = excludedMove ? alpha : ss->inCheck ? mated_in_ply(ss->ply) : VALUE_DRAW;
    else if (bestMove) {
        update_all_stats(c, ni, Us, ss, bestMove, prevSq, quietsSearched, capturesSearched, depth, ttData.move, PvNode);
        if (!PvNode)
            upd<8192>(st.ttMoveHistory, bestMove == ttData.move ? 918 : -747);
    } else if (!priorCapture && prevSq != 64) {
        int bonusScale = -241;
        bonusScale -= (ss - 1)->statScore / 98;
        bonusScale += std::min(59 * depth, 420);
        bonusScale += 186 * ((ss - 1)->moveCount > 9);
        bonusScale += 142 * (!ss->inCheck && bestValue <= ss->staticEval - from_internal(106));
        bonusScale += 159 * (!(ss - 1)->inCheck && bestValue <= -(ss - 1)->staticEval - from_internal(68));
        bonusScale = std::max(bonusScale, 0);
        const int scaledBonus = std::min(150 * depth - 85, 1337) * bonusScale;
        const int ppc = pcidx(Them, b.pt_mb[prevSq]);
        update_continuation_histories(ss - 1, ppc, static_cast<square_t>(prevSq), scaledBonus * 263 / 16384);
        upd<7183>(st.mainHistory[Them][static_cast<size_t>(mraw((ss - 1)->currentMove))], scaledBonus * 215 / 32768);
        if (b.pt_mb[prevSq] != pawn && !is_promotion((ss - 1)->currentMove))
            upd<8192>(st.pawnHistory[ni.pawnKey & (PAWN_HISTORY_SIZE - 1)][static_cast<size_t>(ppc)]
                          [static_cast<size_t>(prevSq)],
                      scaledBonus * 324 / 8192);
    } else if (priorCapture && prevSq != 64) {
        const PieceType capturedPiece = last_move(b).dst_piece();
        upd<10692>(st.captureHistory[static_cast<size_t>(pcidx(Them, b.pt_mb[prevSq]))][static_cast<size_t>(prevSq)]
                       [capturedPiece],
                   892);
    }

    if (PvNode)
        bestValue = std::min(bestValue, maxValue);

    if (bestValue <= alpha)
        ss->ttPv = ss->ttPv || (ss - 1)->ttPv;

    if (!excludedMove && !(rootNode && st.pvIdx))
        tt::ttable.write(posKey, value_to_tt(bestValue, ss->ply), ss->ttPv,
                            bestValue >= beta    ? BOUND_LOWER
                            : PvNode && bestMove ? BOUND_EXACT
                                                 : BOUND_UPPER,
                            moveCount != 0 ? depth : std::min(MAX_PLY - 1, depth + 6), bestMove);

    // Adjust correction history
    if (!ss->inCheck && !(bestMove && is_capture(bestMove)) && (bestValue > ss->staticEval) == bool(bestMove)) {
        const int bonus = std::clamp(to_internal(bestValue - ss->staticEval) * depth * (bestMove ? 12 : 18) / 128,
                                     -CORRECTION_HISTORY_LIMIT / 4, CORRECTION_HISTORY_LIMIT / 4);
        update_correction_history(st, ni, Us, b, ss, 1061 * bonus / 1024);
    }

    return bestValue;
}

inline void reset_frames(SearchState & st)
{
    Stack * ss = st.stack + 7;
    for (auto & f : st.stack)
        f = Stack{};
    for (int i = 7; i > 0; --i) {
        (ss - i)->continuationHistory = &st.continuationHistory[0][0][0][0];
        (ss - i)->continuationCorrectionHistory = &st.continuationCorrectionHistory[0][0];
        (ss - i)->staticEval = VALUE_NONE;
    }
    for (int i = 0; i <= MAX_PLY + 2; ++i)
        (ss + i)->ply = i;
    ss->pv = &st.rootPV;
}

// Quiescent rather than static: a static eval of Qd8+ counts the queen that
// Kxd8 is about to win back.
template <Color Us>
int score_after(Worker & w, Move move)
{
    SearchState & st = state_for(w.id);
    Board & b = w.si.board;
    Ctx c {w, b, st};
    (void)cuckoo();
    reset_frames(st);
    Stack * ss = st.stack + 7;
    PvLine pv;
    ss->keys = compute_keys(b);
    ss->inCheck = is_check<Us>(b);
    (ss + 1)->pv = &pv;
    do_move<Us>(c, move, ss);
    const int v = -qsearch<~Us, NodeType::PV>(c, ss + 1, -VALUE_INFINITE, VALUE_INFINITE);
    undo_move<Us>(c);
    return v;
}

// ------------------------------------------------ one ID iteration (root) --
// search_position keeps the loop over depths, time management, output and
// bestmove; this is one depth with its aspiration windows.
template <Color Us>
int iteration(Worker & w, int depth)
{
    SearchState & st = state_for(w.id);
    Board & b = w.si.board;
    Ctx c {w, b, st};
    (void)cuckoo();

    Stack * ss = st.stack + 7;
    if (depth == 1) {
        // New `go`: root moves, stack, per-go history scaling.
        st.rootMoves.clear();
        const Movelist & roots = w.si.has_searchmoves ? w.si.searchmoves : w.root_moves;
        Movelist sorted = roots;
        canonical_order<Us>(sorted);
        for (const Move m : sorted)
            st.rootMoves.emplace_back(m);
        reset_frames(st);
        st.searchAgainCounter = 0;
        st.nmpMinPly = 0;
        st.bestMoveChanges = 0;
        for (auto & row : st.lowPlyHistory)
            row.fill(102);
        for (const Color col : {white, black})
            for (auto & h : st.mainHistory[col])
                h = static_cast<int16_t>(h * 729 / 1024);
    }
    if (st.rootMoves.empty())
        return VALUE_DRAW;

    st.rootDepth = depth;
    ss->keys = compute_keys(b);
    for (auto & rm : st.rootMoves) {
        rm.previousScore = rm.score;
        rm.previousPV = rm.pv;
    }
    st.pvIdx = 0;
    st.pvLast = st.rootMoves.size();
    st.lastIterationIdxPV = st.rootMoves[0].previousPV;
    st.selDepth = 0;

    auto & rm0 = st.rootMoves[st.pvIdx];
    const double msq_internal = static_cast<double>(rm0.meanSquaredScore) * 2.08 * 2.08;
    int64_t delta = 5 + w.id % 8 + static_cast<int64_t>(std::abs(msq_internal) / 10193.0);
    const int avg = rm0.averageScore;
    const auto dE = [](int64_t d) { return static_cast<int>(std::min<int64_t>(d * 100 / 208, 4 * VALUE_INFINITE)); };
    int alpha = std::max(avg - dE(delta), -VALUE_INFINITE);
    int beta = std::min(avg + dE(delta), VALUE_INFINITE);

    {
        const int avg_internal = to_internal(avg);
        const int opt_internal = 114 * avg_internal / (std::abs(avg_internal) + 85);
        w.optimism[Us] = from_internal(opt_internal);
        w.optimism[~Us] = -w.optimism[Us];
    }

    int bestValue = -VALUE_INFINITE;
    int failedHighCnt = 0;
    while (true) {
        const int adjustedDepth = std::max(1, st.rootDepth - failedHighCnt - 3 * (st.searchAgainCounter + 1) / 4);
        st.rootDelta = to_internal(beta - alpha);
        bestValue = negamax<Us, NodeType::Root>(c, ss, alpha, beta, adjustedDepth, false);

        std::stable_sort(st.rootMoves.begin() + static_cast<std::ptrdiff_t>(st.pvIdx),
                         st.rootMoves.begin() + static_cast<std::ptrdiff_t>(st.pvLast));

        if (thread::pool.stop.load(std::memory_order_relaxed))
            break;

        if (bestValue <= alpha) {
            beta = alpha;
            alpha = std::max(bestValue - dE(delta), -VALUE_INFINITE);
            failedHighCnt = 0;
        } else if (bestValue >= beta) {
            alpha = std::max(beta - dE(delta), alpha);
            beta = std::min(bestValue + dE(delta), VALUE_INFINITE);
            ++failedHighCnt;
        } else
            break;

        delta += 47 * delta / 128;
    }

    // Publish the iteration's best line to Enyo's ID loop.
    const auto & best = st.rootMoves[0];
    if (!thread::pool.stop.load(std::memory_order_relaxed)) {
        w.bestmove = best.pv[0];
        const int len = std::min<int>(static_cast<int>(best.pv.size()), MAX_PLY);
        for (int i = 0; i < len; ++i)
            w.pvline.table[0][i] = best.pv[static_cast<size_t>(i)];
        w.pvline.len[0] = static_cast<uint8_t>(len);
    }
    return best.score == -VALUE_INFINITE ? bestValue : best.score;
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
    for (auto & s : search::states())
        if (s)
            s->clear();
}
