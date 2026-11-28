#pragma once

#include <algorithm>
#include <limits>
#include <utility>

#include "board.hpp"
#include "search.hpp"
#include "movelist.hpp"
#include "movegen.hpp"
#include "types.hpp"
#include "thread.hpp"
#include "see.hpp"

namespace enyo {

enum SearchType { QSEARCH, ABSEARCH };

// Victim weight in capture ordering: Enyo's own piece values (types.hpp),
// scaled so a pawn capture sits around one history unit (1600).
inline static constexpr int capture_victim_value(PieceType pt) {
    return 16 * piece_value(pt);
}

inline static constexpr int mvvlva(Move move) {
    constexpr std::array<std::array<int, piece_type_nb>, piece_type_nb> MVV_LVA = {{
        // attacker ... ->
        //no_pt    P     N     B     R     Q   K    // victim:
        {   0,     0,    0,    0,    0,    0,  0 }, // no_piece_type
        {   0,  1500, 1400, 1300, 1200, 1100,  0 }, // P
        {   0,  2500, 2400, 2300, 2200, 2100,  0 }, // N
        {   0,  3500, 3400, 3300, 3200, 3100,  0 }, // B
        {   0,  4500, 4400, 4300, 4200, 4100,  0 }, // R
        {   0,  5500, 5400, 5300, 5200, 5100,  0 }, // Q
        {   0,     0,    0,    0,    0,    0,  0 }, // K
    }};
    return MVV_LVA
        [static_cast<size_t>(move.dst_piece())]
        [static_cast<size_t>(move.src_piece())];
}


enum MoveScores : int {
    TT_SCORE            = 10'000'000,
    PV_SCORE            = 9'000'000,
    PROMOTE_SCORE       = 8'000'000,
    CAPTURE_SCORE       = 7'000'000,
    KILLER1_SCORE       = 6'000'000,
    KILLER2_SCORE       = 5'000'000,
    COUNTER_SCORE       = 4'500'000,
    CASTLE_SCORE        = 4'000'000,
    DRAW_SCORE          = 0,
    NEGATIVE_SCORE      = -10'000'000
};


static inline bool is_castle(Move move) {
    const auto src_sq = move.src_sq();
    const auto dst_sq = move.dst_sq();
    const auto src_file = 1ULL << src_sq;
    const auto dst_file = 1ULL << dst_sq;
    return ((move.src_piece() == king)
        && ((src_file & file_e) && (dst_file & (file_c | file_g))));
}

struct PrioritizedMoves {
    struct Entry {
        int score;
        Move move;
        uint16_t order;  // generation index: breaks score ties the same way on every platform
    };

    void clear() {
        size = 0;
        picked = 0;
        best_score = std::numeric_limits<int>::min();
        best_is_unique = false;
        tail_sorted = false;
    }

    void add(Move move, int score) {
        assert(size < entries.size());
        entries[size] = Entry {score, move, static_cast<uint16_t>(size)};
        if (size == 0 || score > best_score) {
            best_score = score;
            best_index = size;
            best_is_unique = true;
        } else if (score == best_score) {
            best_is_unique = false;
        }
        ++size;
    }

    // Strict total order: higher score first, ties to the earlier generated
    // move. Every pick below yields exactly the sequence a full sort would.
    static bool better(const Entry & lhs, const Entry & rhs) {
        return lhs.score != rhs.score ? lhs.score > rhs.score : lhs.order < rhs.order;
    }

    // Most nodes cut off after the first few moves, so pick the best
    // remaining entry on demand and only sort the tail once a node keeps
    // going (selection is O(n) per pick; a full sort up front was ~5% of
    // search time).
    Move next() {
        if (picked == size)
            return Move {};

        if (picked == 0 && best_is_unique) {
            std::swap(entries[0], entries[best_index]);
            return entries[picked++].move;
        }

        if (picked < selection_picks) {
            std::size_t best = picked;
            for (std::size_t i = picked + 1; i < size; ++i)
                if (better(entries[i], entries[best]))
                    best = i;
            std::swap(entries[picked], entries[best]);
            return entries[picked++].move;
        }

        if (!tail_sorted) {
            std::sort(entries.begin() + static_cast<std::ptrdiff_t>(picked),
                      entries.begin() + static_cast<std::ptrdiff_t>(size), better);
            tail_sorted = true;
        }
        return entries[picked++].move;
    }

    Move operator[](std::size_t index) const {
        assert(index < picked);
        return entries[index].move;
    }

    std::size_t count() const {
        return size;
    }

private:
    static constexpr std::size_t selection_picks = 4;

    std::array<Entry, MAX_MOVES> entries;
    std::size_t size = 0;
    std::size_t picked = 0;
    std::size_t best_index = 0;
    int best_score = std::numeric_limits<int>::min();
    bool best_is_unique = false;
    bool tail_sorted = false;
};

// Continuation-history slices from further back (3, 4, 6 plies), each with
// an ordering weight; null slices are skipped.
struct DeepConthist {
    const Worker::CmhPieceTable * slice[3] {};
    int weight[3] {};
};

// The node's pawn-structure and low-ply history rows with their ordering
// weights (percent); null rows are off.
struct NodeHist {
    Worker::CmhPieceTable * pawn {};
    Worker::CmhPieceTable * pawn_them {};
    int pawn_weight {};
    Worker::SquarePairTable * low_ply {};
    int low_ply_weight {};

    int pawn_score(Move move) const {
        return pawn ? pawn_weight * (*pawn)[static_cast<size_t>(move.src_piece())][move.dst_sq()] / 100 : 0;
    }

    int low_ply_score(Move move) const {
        return low_ply ? low_ply_weight * (*low_ply)[move.src_sq()][move.dst_sq()] / 100 : 0;
    }
};

template <Color Us, SearchType ST>
static inline void prioritize_moves(
    PrioritizedMoves & out,
    Worker& worker,
    const Movelist& moves,
    Move tt_move = 0,
    const Move * killers = nullptr,
    Move countermove = Move{},
    const typename Worker::CmhPieceTable * cmh_slice = nullptr,
    const typename Worker::CmhPieceTable * fmh_slice = nullptr,
    const DeepConthist * deep = nullptr,
    const NodeHist * node_hist = nullptr)
{
    auto & board = worker.si.board;
    out.clear();

    // Threat term for quiet moves: squares attacked by an enemy piece
    // cheaper than the moving piece (pawns threaten minors, pawns and minors
    // threaten rooks, up to rooks threatening queens).
    std::array<bitboard_t, piece_type_nb> threat_by_lesser {};
    if constexpr (ST == ABSEARCH) {
        constexpr Color Them = ~Us;
        const bitboard_t occ = board.color_bb[white] | board.color_bb[black];
        bitboard_t by_pawn = 0, by_minor = 0, by_rook = 0;
        for (auto bb = board.pt_bb[Them][pawn]; bb;)
            by_pawn |= pawn_attack_table[Us][pop_lsb(bb)];  // a Them pawn's attacks
        for (auto bb = board.pt_bb[Them][knight]; bb;)
            by_minor |= knight_attack_table[pop_lsb(bb)];
        for (auto bb = board.pt_bb[Them][bishop]; bb;)
            by_minor |= get_bishop_attacks(pop_lsb(bb), occ);
        for (auto bb = board.pt_bb[Them][rook]; bb;)
            by_rook |= get_rook_attacks(pop_lsb(bb), occ);
        threat_by_lesser[knight] = threat_by_lesser[bishop] = by_pawn;
        threat_by_lesser[rook] = by_pawn | by_minor;
        threat_by_lesser[queen] = by_pawn | by_minor | by_rook;
    }

    // Squares from which each of our piece types would give direct check.
    std::array<bitboard_t, piece_type_nb> check_squares {};
    if constexpr (ST == ABSEARCH) {
        constexpr Color Them = ~Us;
        const bitboard_t occ = board.color_bb[white] | board.color_bb[black];
        const square_t ksq = lsb(board.pt_bb[Them][king]);
        check_squares[pawn]   = pawn_attack_table[Us][ksq];  // where our pawn hits ksq
        check_squares[knight] = knight_attack_table[ksq];
        check_squares[bishop] = get_bishop_attacks(ksq, occ);
        check_squares[rook]   = get_rook_attacks(ksq, occ);
        check_squares[queen]  = check_squares[bishop] | check_squares[rook];
    }

    for (const auto move : moves) {
        int score = DRAW_SCORE;
        // In QSEARCH, reject a quiet (non-capture, non-promotion) tt_move
        // before it can inherit TT_SCORE and bypass the capture/promo
        // filter below. Previously the `move == tt_move` branch fired
        // first, letting a quiet tt_move into qsearch and forcing the
        // next node into the in-check all-evasions branch — a recursion
        // explosion that burned the hard-time budget. See
        // odonata-bot vs EnyoBot JCKXOwix replay experiment.
        //
        // Narrow fix: only reject *quiet* tt_move in QSEARCH. tt_move
        // captures still get TT_SCORE (and, as before, bypass the SEE
        // filter) — changing that is a separate question.
        if constexpr (ST == QSEARCH) {
            if (move == tt_move
                && move.dst_piece() == no_piece_type
                && (move.flags() & Move::Flags::promote) == 0)
                continue;
        }
        if (move == tt_move) {
            score = TT_SCORE;
        } else if (move.dst_piece() != no_piece_type) {
            if constexpr (ST == QSEARCH) {
                if (!see_ge<Us>(board, move))
                    continue;
            }
            // Losing captures (SEE < 0) go below killers, counters and
            // quiets: searching QxP-defended before good quiet moves
            // wastes nodes at every ABSEARCH node. MVV-LVA orders within
            // Victim value + capture history (moving piece, destination,
            // victim) replaces MVV-LVA.
            const int capture_value = cfgmgr.ord_cap_victim * piece_value(move.dst_piece())
                + worker.capture_history[Us][static_cast<size_t>(move.src_piece())]
                                        [move.dst_sq()][static_cast<size_t>(move.dst_piece())];
            if (ST == ABSEARCH && !see_ge<Us>(board, move))
                score = NEGATIVE_SCORE + capture_value;
            else
                score = CAPTURE_SCORE + capture_value;
        } else if (move.flags() & Move::Flags::promote) {
            score = (move.promo_piece() == queen) ? PROMOTE_SCORE : DRAW_SCORE;
        } else if constexpr (ST == QSEARCH) {
            continue;
        } else {
            const bool band = cfgmgr.ord_killer_band;
            if (band && killers && move == killers[0]) {
                score = KILLER1_SCORE;
            } else if (band && killers && move == killers[1]) {
                score = KILLER2_SCORE;
            } else if (band && countermove && move == countermove) {
                score = COUNTER_SCORE;
            } else if (is_castle(move)) {
                score = CASTLE_SCORE;
            } else {
                // UCI ord_*: ordering weights (percent; defaults reproduce the fixed weights).
                score = cfgmgr.ord_w_main * worker.history[Us][move.src_sq()][move.dst_sq()] / 100;
                // Escape an attack by a cheaper piece: bonus; step into one:
                // penalty, weighted by the moving piece's value (a knight
                // about half a history maximum, a queen more than one).
                {
                    const auto pt = move.src_piece();
                    const bitboard_t threat = threat_by_lesser[static_cast<size_t>(pt)];
                    const int escapes = static_cast<int>((threat >> move.src_sq()) & 1)
                                      - static_cast<int>((threat >> move.dst_sq()) & 1);
                    score += cfgmgr.ord_threat * piece_value(pt) * escapes;
                }
                // A quiet move that gives direct check and does not simply
                // lose the piece: about one full main-history value.
                if (((check_squares[static_cast<size_t>(move.src_piece())] >> move.dst_sq()) & 1)
                    && see_ge<Us>(board, move, -40)) {
                    score += cfgmgr.ord_check;
                }
                // UCI ord_killer_band 0: killers and the counter move are ranked as quiets
                // with a bonus instead of sitting in fixed bands above them.
                if (!band) {
                    if (killers && (move == killers[0] || move == killers[1]))
                        score += cfgmgr.ord_killer_bonus;
                    else if (countermove && move == countermove)
                        score += cfgmgr.ord_counter_bonus;
                }
                if (cmh_slice) {
                    score += cfgmgr.ord_w_cmh * (*cmh_slice)[static_cast<size_t>(move.src_piece())][move.dst_sq()] / 100;
                }
                if (fmh_slice) {
                    score += cfgmgr.ord_w_fmh * (*fmh_slice)[static_cast<size_t>(move.src_piece())][move.dst_sq()] / 100;
                }
                if (deep) {
                    for (int k = 0; k < 3; k++)
                        if (deep->slice[k])
                            score += deep->weight[k]
                                   * (*deep->slice[k])[static_cast<size_t>(move.src_piece())][move.dst_sq()];
                }
                if (node_hist)
                    score += node_hist->pawn_score(move) + node_hist->low_ply_score(move);
                // UCI ord_bad_quiet N > 0: quiets scoring below -N go after the losing captures.
                if (cfgmgr.ord_bad_quiet > 0 && score < -cfgmgr.ord_bad_quiet)
                    score += 2 * NEGATIVE_SCORE;
            }
        }

        out.add(move, score);
    }

}


} // enyo ns
