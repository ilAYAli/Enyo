#include <format>
#include <print>
#include "search.hpp"
#include "fen.hpp"
#include <chrono>
#include <algorithm>
#include <cassert>
#include <thread>
#include <iostream>
#include <iterator>
#include <memory>
#include <mutex>
#include <numeric>
#include <vector>
#include <unistd.h>

#include "nnue.hpp"
#include "probe.hpp"
#include "types.hpp"
#include "uci.hpp"
#include "util.hpp"
#include "movegen.hpp"
#include "config.hpp"
#include "tt.hpp"

using namespace enyo;
using namespace eventlog;

namespace enyo {

namespace {

// Whether `move` checks the opponent, from bitboards: our attackers after
// the move (moved or promoted piece on its new square, discovered sliders
// through the vacated square) against their king. Castling and en passant
// are rare and keep the exact make/unmake test.
template <Color Us>
bool move_gives_check(Board & b, NNUE::Net * nnue, Move move)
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

const char* tablebase_verdict(syzygy::Status status)
{
    switch (status) {
        case syzygy::Status::Win:  return "win";
        case syzygy::Status::Loss: return "loss";
        default:                   return "draw";
    }
}

void log_tablebase_root_hit(syzygy::Status status, int dtz)
{
    const char* verdict = tablebase_verdict(status);
    if (dtz >= 0)
        ucilog("info depth 1 string tbhit {} dtz {}\n", verdict, dtz);
    else
        ucilog("info depth 1 string tbhit {}\n", verdict);
}

const char* tablebase_score_uci(syzygy::Status status)
{
    switch (status) {
        case syzygy::Status::Win:  return "cp 20000";
        case syzygy::Status::Loss: return "cp -20000";
        default:                   return "cp 0";
    }
}

void log_tablebase_root_bestmove(syzygy::Status status, Move move)
{
    ucilog("info depth 1 score {} nodes 1 nps 0 time 0 hashfull {} pv {}\n",
        tablebase_score_uci(status), tt::ttable.get_hashfull(), move);
}

bool side_to_move_in_check(Board const & board)
{
    return board.side == white ? is_check<white>(board) : is_check<black>(board);
}

void log_terminal_root_bestmove(Board const & board)
{
    const int score = side_to_move_in_check(board)
        ? -static_cast<int>(Value::mate)
        : static_cast<int>(Value::draw);
    ucilog("info depth 0 score cp {} nodes 0 nps 0 time 0 hashfull {} pv 0000\n",
        score, tt::ttable.get_hashfull());
    ucilog("bestmove 0000\n");
}

}

bool is_repetition(const Board & b, int draw)
{
    if (b.half_moves < 2)
        return false;

    const int begin = b.histply - b.half_moves;
    int matches = 0;
    for (int index = b.histply - 1; index >= begin; index -= 2) {
        if (b.history[index].hash == b.hash
            && static_cast<size_t>(++matches) > static_cast<size_t>(draw))
            return true;
    }
    return false;
}

bool is_fifty_move_draw(const Board & b)
{
    return b.half_moves + static_cast<int>(b.gamestate.half_moves) >= 100;
}

// The same rule, as the search has to see it. Checkmate on the hundredth
// halfmove is still checkmate, so a side that is mated does not escape on the
// clock; that costs a movegen, but only in the position where the clock has
// actually run out and the side to move is in check.
template <Color Us>
bool fifty_move_draw_at_node(Board & b, bool in_check)
{
    if (!is_fifty_move_draw(b))
        return false;
    return !in_check || !generate_legal_moves<Us>(b).empty();
}

std::string root_pv_string_until_terminal(Board const & root, QuadraticPV const & pvline)
{
    Board board { root };
    std::string out;
    const int len = pvline.len[0];
    for (int ply = 0; ply < len; ++ply) {
        const Move move = pvline.table[0][ply];
        if (!move)
            break;

        if (!out.empty())
            out.push_back(' ');
        std::format_to(std::back_inserter(out), "{}", move);

        if (board.side == white) apply_move<white>(board, move);
        else                     apply_move<black>(board, move);
        if (is_fifty_move_draw(board))
            break;
    }
    return out;
}

// Decay a score as the halfmove clock runs down, so that holding a won position
// is worth less than converting it. Without this an endgame that is winning but
// not yet won scores the same at clock 0 as at clock 90, leaving the search no
// reason to prefer the captures and pawn moves that reset the clock — it
// shuffles until a tablebase or the 50-move rule intervenes.
//
// Applied here rather than inside the evaluator because Net::Evaluate caches
// by board hash, and the hash does not cover the halfmove clock: a scaled value
// in that cache would be replayed at the wrong clock. ss->static_eval is stack
// state and the TT stores no static eval, so nothing else re-reads this across
// clocks.
//
// The clock is the one board2pos() hands to Syzygy, so this and the tablebase
// root plan in plan_tablebase_win() agree on how much budget is left.
Value scale_by_halfmove_clock(const Board & b, Value score)
{
    const auto clock = b.half_moves + static_cast<int>(b.gamestate.half_moves);
    const auto scale = cfgmgr.rule50_eval_scale;
    const auto remaining = std::clamp(scale - clock, 0, scale);
    return static_cast<Value>(static_cast<int>(score) * remaining / scale);
}

// Known win: a bare king against mating material without pawns. The nets
// score such positions nearly alike whatever the kings do, so without this the
// search has no notion of progress, walks the kings around and runs into
// repetitions and the 50-move rule (KQvK took 38 moves in testing; KBNvK was
// not converted at all). The terms are the textbook ones: lone king towards
// the edge, kings together and, with bishop and knight, towards a corner of
// the bishop's colour. Positions with pawns make progress by pushing them.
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
    // A known win: the score is the technique alone, the net is not asked.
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
        b, static_cast<Value>(worker.si.nnue.Evaluate(b, worker.optimism[Us])));
}

int tablebase_status_rank(syzygy::Status status)
{
    switch (status) {
        case syzygy::Status::Win:  return 2;
        case syzygy::Status::Draw: return 1;
        case syzygy::Status::Loss: return 0;
        default:                   return -1;
    }
}

// Ranks drawn and lost tablebase roots. Won roots never come here: they go
// through plan_tablebase_win(), which must not let eval-based tie-breaks
// override DTZ.
struct TablebaseRootCandidate {
    syzygy::RootMove root;
    Value eval;
};

bool better_tablebase_root_candidate(
    const TablebaseRootCandidate & candidate,
    const TablebaseRootCandidate & current)
{
    const auto candidate_rank = tablebase_status_rank(candidate.root.status);
    const auto current_rank = tablebase_status_rank(current.root.status);
    if (candidate_rank != current_rank)
        return candidate_rank > current_rank;

    const bool candidate_has_dtz = candidate.root.dtz >= 0;
    const bool current_has_dtz = current.root.dtz >= 0;

    if (candidate_has_dtz != current_has_dtz)
        return candidate_has_dtz;
    if (candidate_has_dtz && candidate.root.dtz != current.root.dtz)
        return candidate.root.dtz > current.root.dtz;
    return candidate.eval > current.eval;
}

std::vector<TablebaseRootCandidate> order_tablebase_root_candidates(
    Worker & worker,
    const std::vector<syzygy::RootMove> & moves)
{
    std::vector<TablebaseRootCandidate> candidates;
    candidates.reserve(moves.size());

    // The scores have to separate the candidates, so the ranking qsearch must
    // not be allowed to short-circuit on a cached tablebase bound: those are
    // the same flat value for every move of a given result.
    auto & si = worker.si;
    const auto saved_suppress = si.suppress_tablebase_cutoffs;
    si.suppress_tablebase_cutoffs = true;

    for (const auto tb_move : moves) {
        candidates.emplace_back(TablebaseRootCandidate {
            .root = tb_move,
            .eval = score_after(worker, tb_move.move),
        });
    }

    si.suppress_tablebase_cutoffs = saved_suppress;

    std::ranges::stable_sort(candidates, [](const auto & lhs, const auto & rhs) {
        return better_tablebase_root_candidate(lhs, rhs);
    });

    return candidates;
}

// ---- Converting a tablebase win -------------------------------------------
//
// A won root (Syzygy WDL win under the current halfmove clock, full DTZ for
// every root move) is converted under three hard guarantees, in this order:
//   1. never play a move that leaves the win,
//   2. never let the 50-move rule draw it,
//   3. never allow a threefold repetition,
// and, within those, as fast as possible.
//
// Why the rules below are sufficient:
// * "Safe" moves are wins whose DTZ fits the clock (dtz + rule50 <= 99, or a
//   zeroing move). After any safe move and any non-zeroing reply, the
//   DTZ-optimal move is again safe (DTZ drops by at least two plies while the
//   clock rises by two), so playing only safe moves can never run into the
//   50-move rule. Pyrrhic's own Win flag (<= 100) is the fallback for the
//   off-by-one rounding Syzygy DTZ values may carry.
// * DTZ-optimal play strictly lowers the DTZ of every position the winner
//   reaches until the next zeroing move, and a zeroing move makes all earlier
//   positions unreachable. So under DTZ-optimal play no position recurs.
// * Before any position has recurred, the winner may also pick a non-optimal
//   safe move (a mate the search proved), but never one that recreates a
//   position of the current segment. Only the loser can then cause a
//   recurrence, and the first time it does, every later move is strictly
//   DTZ-optimal: from then on positions are new, so nothing reaches three.
// * Speed: a mate the search proves beats DTZ; otherwise lowest DTZ, which is
//   the fastest conversion the tables know. Eval never overrides DTZ: an
//   NNUE-based "keeps material" test demoted the DTZ-1 pawn push in
//   https://lichess.org/2Ug5ZCcK and the king shuffle that followed drew by
//   threefold in a won KPvK.

// First history index of the current irreversible segment: the position the
// last zeroing move produced. is_repetition()'s window starts one later.
int segment_first_index(const Board & b)
{
    return std::max(0, b.histply - b.half_moves - 1);
}

int occurrences_in_segment(const Board & b, uint64_t hash)
{
    int count = 0;
    for (int i = segment_first_index(b); i < b.histply; ++i)
        count += b.history[i].hash == hash;
    return count;
}

bool segment_has_repetition(const Board & b)
{
    for (int i = segment_first_index(b); i < b.histply; ++i) {
        for (int j = i + 2; j < b.histply; j += 2) {
            if (b.history[i].hash == b.history[j].hash)
                return true;
        }
    }
    return false;
}

struct TablebaseWinMove {
    Move move;
    int dtz;
    bool revisits;        // recreates a position of the current segment
    bool allows_third;    // it, or some reply to it, is a third occurrence
};

template <Color Us>
TablebaseWinMove classify_tablebase_win_move(Board & b, syzygy::RootMove const & root)
{
    TablebaseWinMove out { .move = root.move, .dtz = root.dtz, .revisits = false, .allows_third = false };

    apply_move<Us, true, false>(b, root.move);
    const int earlier = occurrences_in_segment(b, b.hash) - 1;
    out.revisits = earlier >= 1;
    out.allows_third = earlier >= 2;
    if (!out.allows_third) {
        for (const auto reply : generate_legal_moves<~Us>(b)) {
            apply_move<~Us, true, false>(b, reply);
            const bool third = occurrences_in_segment(b, b.hash) >= 3;
            revert_move<~Us, true, false>(b);
            if (third) {
                out.allows_third = true;
                break;
            }
        }
    }
    revert_move<Us, true, false>(b);
    return out;
}

struct TablebaseWinPlan {
    Movelist candidates;   // what the search may pick from to prove a mate
    Movelist fastest;      // the lowest-DTZ candidates
    Move move {};          // played unless the search proves a mate
    int dtz = -1;
    bool strict = false;   // DTZ-optimal only, no search
};

TablebaseWinPlan plan_tablebase_win(Board & b, std::vector<syzygy::RootMove> const & roots)
{
    TablebaseWinPlan plan;
    const int rule50 = b.half_moves + static_cast<int>(b.gamestate.half_moves);

    std::vector<TablebaseWinMove> wins;
    for (const auto & root : roots) {
        if (root.status != syzygy::Status::Win || root.dtz <= 0)
            continue;
        wins.push_back(b.side == white
            ? classify_tablebase_win_move<white>(b, root)
            : classify_tablebase_win_move<black>(b, root));
    }

    // dtz 1 is a zeroing move or a mate: the clock no longer matters.
    std::vector<TablebaseWinMove> safe;
    for (const auto & win : wins) {
        if (win.dtz == 1 || win.dtz + rule50 <= 99)
            safe.push_back(win);
    }
    if (safe.empty())
        safe = wins;
    if (safe.empty())
        return plan;

    std::vector<TablebaseWinMove> fresh;
    for (const auto & win : safe) {
        if (!win.revisits && !win.allows_third)
            fresh.push_back(win);
    }

    plan.strict = fresh.empty() || segment_has_repetition(b);

    std::vector<TablebaseWinMove> pool;
    if (plan.strict) {
        for (const auto & win : safe) {
            if (!win.allows_third)
                pool.push_back(win);
        }
        if (pool.empty())
            pool = safe;
    } else {
        pool = std::move(fresh);
    }

    // DTZ ties between promotions are not ties in time to mate: promote to
    // the strongest piece the tables still call a win.
    const auto promotion_value = [](Move move) {
        if (move.flags() != Move::Flags::promote)
            return 0;
        switch (move.promo_piece()) {
            case queen:  return 4;
            case rook:   return 3;
            case bishop: return 2;
            default:     return 1;
        }
    };
    plan.dtz = std::ranges::min_element(pool, {}, &TablebaseWinMove::dtz)->dtz;
    for (const auto & win : pool) {
        if (win.dtz == plan.dtz) {
            plan.fastest.emplace(win.move);
            if (!plan.move || promotion_value(win.move) > promotion_value(plan.move))
                plan.move = win.move;
        }
    }
    if (plan.strict)
        plan.candidates = plan.fastest;
    else {
        for (const auto & win : pool)
            plan.candidates.emplace(win.move);
    }
    return plan;
}

// The move a planned tablebase win plays once the search is done: a mate the
// last completed iteration proved, else the search's pick among the fastest
// moves, else the first fastest move.
Move tablebase_win_choice(TablebaseWinPlan const & plan, Move searched, Value value, const char *& reason)
{
    const auto contains = [](Movelist const & moves, Move move) {
        return move && std::ranges::find(moves, move) != moves.end();
    };
    if (mate_in_moves(value) > 0 && contains(plan.candidates, searched)) {
        reason = "proven mate";
        return searched;
    }
    if (contains(plan.fastest, searched)) {
        reason = "lowest dtz";
        return searched;
    }
    reason = "lowest dtz, search overruled";
    return plan.move;
}

#include "negamax.inc"

namespace {

Move find_immediate_mate(
    Board const & root,
    Movelist const & candidates,
    Movelist const & legal_root)
{
    for (const auto move : candidates) {
        if (!move || std::ranges::find(legal_root, move) == legal_root.end())
            continue;

        Board child {root};
        if (root.side == white) {
            apply_move<white>(child, move);
            if (is_check<black>(child) && generate_legal_moves<black>(child).empty())
                return move;
        } else {
            apply_move<black>(child, move);
            if (is_check<white>(child) && generate_legal_moves<white>(child).empty())
                return move;
        }
    }

    return Move {};
}


}

void search_position(Worker & worker)
{
    auto & si = worker.si;
    auto & board = si.board;

    const auto legal_fallback = board.side == white
        ? generate_legal_moves<white>(board)
        : generate_legal_moves<black>(board);

    worker.root_moves = legal_fallback;
    worker.optimism = {};
    if (legal_fallback.empty()) {
        if (worker.id == 0)
            log_terminal_root_bestmove(board);
        return;
    }

    const auto is_legal_root_move = [&](Move move) {
        return std::ranges::find(legal_fallback, move) != legal_fallback.end();
    };
    const auto is_active_root_move = [&](Move move) {
        if (!is_legal_root_move(move))
            return false;
        return !si.has_searchmoves
            || std::ranges::find(si.searchmoves, move) != si.searchmoves.end();
    };
    const auto active_root_fallback = [&]() {
        if (si.has_searchmoves) {
            for (const auto move : si.searchmoves) {
                if (is_legal_root_move(move))
                    return move;
            }
        }
        return legal_fallback.empty() ? Move{} : legal_fallback[0];
    };

    worker.pvline.clear();

    if (worker.id == 0) {
        eventlog::log<eventlog::Log::debug>(
            "search_position start: fen={}, legal_moves={}, legal[0]={}\n",
            board.fen(),
            legal_fallback.size(),
            legal_fallback.empty() ? Move{} : legal_fallback[0]);
    }

    const auto& root_candidates = si.has_searchmoves ? si.searchmoves : legal_fallback;
    if (worker.id == 0) {
        const auto mate_move = find_immediate_mate(board, root_candidates, legal_fallback);
        if (mate_move && is_active_root_move(mate_move)) {
            thread::pool.stop = true;
            ucilog("info depth 1 score mate 1 nodes 1 nps 0 time 0 hashfull {} pv {}\n",
                tt::ttable.get_hashfull(), mate_move);
            ucilog("bestmove {}\n", mate_move);
            return;
        }
    }

    // Root WDL is the correctness gate: it tells us which root moves keep
    // the win. With a full DTZ ranking, a won root is converted by
    // plan_tablebase_win(), which guarantees the win against the 50-move rule
    // and threefold repetition; the search only gets to propose a proven mate.
    TablebaseWinPlan tb_win_plan;
    if (Constexpr::use_syzygy && cfgmgr.use_syzygy) {
        const auto num_pieces = count_bits(board.color_bb[white] | board.color_bb[black]);
        const auto tb_max = static_cast<int>(syzygy::largest());
        if (tb_max > 0
         && num_pieces <= tb_max
         && !board.gamestate.can_castle(CastlingRights::any_castling)) {
            syzygy::Status tb_status = syzygy::Status::Error;
            int tb_dtz = -1;
            auto [tb_score, tb_move] = syzygy::DTZ_probe(board, tb_status, &tb_dtz);
            (void)tb_score;
            if (tb_status == syzygy::Status::Error)
                tb_status = syzygy::WDL_probe(board);

            if (tb_status != syzygy::Status::Error) {
                const char* verdict = tablebase_verdict(tb_status);
                if (worker.id == 0)
                    log_tablebase_root_hit(tb_status, tb_dtz);
                const auto root_candidate_count = root_candidates.size();
                bool let_search_choose = false;
                bool wdl_filter_complete = false;

                const auto use_root_filter = [&](const Movelist & filtered, const char * description) {
                    if (filtered.empty())
                        return false;

                    si.searchmoves = filtered;
                    si.has_searchmoves = true;
                    if (tb_status == syzygy::Status::Win && num_pieces <= 5)
                        si.suppress_tablebase_cutoffs = true;
                    if (worker.id == 0)
                        ucilog("info string tbhit {} {} root moves {}/{}\n",
                            verdict, description, filtered.size(), root_candidate_count);
                    return true;
                };

                bool tb_root_complete = false;
                const auto tb_root_moves = (worker.id == 0 && tb_dtz >= 0)
                    ? syzygy::root_moves(board, root_candidates, &tb_root_complete)
                    : std::vector<syzygy::RootMove>{};
                const bool has_dtz_ranking = tb_root_complete && !tb_root_moves.empty()
                    && std::ranges::all_of(tb_root_moves, [](const auto & move) {
                        return move.dtz >= 0;
                    });

                if (worker.id == 0 && has_dtz_ranking) {
                    if (tb_status == syzygy::Status::Win) {
                        auto plan = plan_tablebase_win(board, tb_root_moves);
                        if (plan.move && is_active_root_move(plan.move)) {
                            ucilog("info string tbhit win plan {} dtz {} candidates {} fastest {}\n",
                                plan.strict ? "strict" : "free", plan.dtz,
                                plan.candidates.size(), plan.fastest.size());
                            // Nothing for the search to decide: play it now.
                            if (plan.strict || plan.candidates.size() == 1) {
                                thread::pool.stop = true;
                                log_tablebase_root_bestmove(tb_status, plan.move);
                                ucilog("info string tbhit win plays {} (lowest dtz)\n", plan.move);
                                ucilog("bestmove {}\n", plan.move);
                                return;
                            }
                            tb_win_plan = std::move(plan);
                            let_search_choose = use_root_filter(tb_win_plan.candidates, "safe win");
                        }
                    } else {
                        const auto ordered = order_tablebase_root_candidates(worker, tb_root_moves);
                        const auto best = ordered.empty() ? Move{} : ordered.front().root.move;
                        if (best && is_active_root_move(best)) {
                            thread::pool.stop = true;
                            log_tablebase_root_bestmove(tb_status, best);
                            ucilog("bestmove {}\n", best);
                            return;
                        }
                    }
                }

                if (tb_status == syzygy::Status::Win && !let_search_choose) {
                    const auto filtered = syzygy::root_WDL_filter(board, root_candidates, &wdl_filter_complete);
                    if (wdl_filter_complete && !filtered.empty()) {
                        let_search_choose = use_root_filter(filtered, "winning");
                        if (worker.id == 0)
                            ucilog("info string tbhit {} WDL root filter complete {}/{}\n",
                                verdict, filtered.size(), root_candidate_count);
                    }
                }

                if (worker.id == 0 && !let_search_choose) {
                    if (tb_move && is_active_root_move(tb_move)) {
                        thread::pool.stop = true;
                        log_tablebase_root_bestmove(tb_status, tb_move);
                        ucilog("bestmove {}\n", tb_move);
                        return;
                    }

                    bool filter_complete = false;
                    const auto filtered = syzygy::root_WDL_filter(board, root_candidates, &filter_complete);
                    if (!filtered.empty() && filtered.size() < root_candidate_count) {
                        let_search_choose = use_root_filter(filtered, "WDL-filtered");
                    }
                    if (filter_complete && !filtered.empty()) {
                        ucilog("info string tbhit {} WDL root filter complete {}/{}\n",
                            verdict, filtered.size(), root_candidate_count);
                    }

                    // Fallback for Loss: WDL filter can't distinguish losing moves
                    // (all have the same rank). Probe each child individually for DTZ
                    // to find the move that maximises resistance.
                    if (tb_status == syzygy::Status::Loss && !let_search_choose) {
                        int best_child_dtz = -1;
                        Move best_resistance {};
                        for (const auto root_move : root_candidates) {
                            Board child {board};
                            if (board.side == white) apply_move<white>(child, root_move);
                            else                     apply_move<black>(child, root_move);
                            syzygy::Status child_status;
                            int child_dtz = -1;
                            syzygy::DTZ_probe(child, child_status, &child_dtz);
                            if (child_status == syzygy::Status::Win && child_dtz > best_child_dtz) {
                                best_child_dtz = child_dtz;
                                best_resistance = root_move;
                            }
                        }
                        if (best_resistance && is_active_root_move(best_resistance)) {
                            thread::pool.stop = true;
                            ucilog("info string tbhit loss best-resistance {} dtz {}\n",
                                best_resistance, best_child_dtz);
                            log_tablebase_root_bestmove(tb_status, best_resistance);
                            ucilog("bestmove {}\n", best_resistance);
                            return;
                        }
                    }
                }
            }
        }
    }

    struct Mate {
        int moves { MAX_PLY };
        Move move {};
    } shortest_mate;

    Value value = Value::draw;
    auto const max_depth = std::min(si.depth, MAX_PLY);

    // Instability extension state.
    // `bestmove_changed_last_iter` is re-set at the end of every
    // iteration based on the most recent search result.
    // `used_instability_extension` is sticky for the duration of
    // this `go`: once we've granted an extra iteration past soft,
    // we won't grant another in the same move regardless of
    // subsequent flips. The hard cap remains the ultimate bound.
    bool bestmove_changed_last_iter = false;
    bool used_instability_extension = false;
    Value prev_iter_value = Value::none;
    bool score_swung_last_iter = false;
    const int score_swing_cp = cfgmgr.tm_volatility_threshold;
    Move last_legal_bestmove {};
    bool score_info_emitted = false;
    // Dedup consecutive "info depth ..." lines: once a forced line has no
    // more legal alternatives to search (e.g. deep in a mate sequence),
    // successive iterations re-confirm the same score and PV all the way
    // to max_depth. Logging-only: the search itself still runs every
    // iteration unchanged, only the redundant reprint is suppressed.
    std::string last_reported_score_info;
    std::string last_reported_pv;
    // The last completed iteration's line when the dedup above held it
    // back; printed before bestmove so the final info shows the depth
    // actually reached, not the last depth whose score or PV changed.
    std::string suppressed_info;

    // Root search publishes worker.bestmove while the current iteration is
    // still in progress. If time cuts an iteration short, report the last
    // completed iteration's move so UCI bestmove matches the last completed PV.
    const auto restore_completed_bestmove = [&] {
        if (worker.id == 0)
            worker.bestmove = is_active_root_move(last_legal_bestmove)
                ? last_legal_bestmove
                : Move{};
    };

    for (auto depth = 1; depth <= max_depth; ++depth) {
        if (worker.time_expired()) {
            restore_completed_bestmove();
            break;
        }

        // Soft limit: stop starting new iterations once the optimum budget is
        // used. The current-best move is already committed, so this gives us
        // cheap, principled "stop between iterations" behavior. The hard
        // limit (watchdog + time_expired) still aborts mid-iteration if we
        // blow through the emergency budget.
        //
        // Instability extension: if the last completed iteration either
        // changed the bestmove OR swung the score by >= 100 cp, grant
        // one more iteration past soft. A low-time guard prevents the
        // extension when the clock is thin: we need uci_time >=
        // 10 * uci_inc + 1000 ms to have enough slack for a deeper
        // search without risking a flag. Fires at most once per `go`.
        if (worker.id == 0 && depth > 1 && si.soft_time_expired()) {
            const int uci_time = si.board.side == white ? si.wtime : si.btime;
            const int uci_inc  = si.board.side == white
                ? (si.winc != -1 ? si.winc : 0)
                : (si.binc != -1 ? si.binc : 0);
            const bool enough_time = uci_inc > 0
                ? uci_time >= 10 * uci_inc + 1000
                : uci_time >= 5000;
            const bool may_extend =
                   (bestmove_changed_last_iter || score_swung_last_iter)
                && enough_time
                && !used_instability_extension;
            if (!may_extend) {
                thread::pool.stop = true;
                break;
            }
            // Extension fires exactly once per `go` — mark the sticky
            // flag so subsequent post-soft iterations can't extend
            // again even if bestmove keeps flipping.
            used_instability_extension = true;
        }

        // si.nodes is cumulative for the whole search: it is what "info nodes",
        // nps and "go nodes" limits report and test. Resetting it here made
        // all of them count only the current iteration.
        const uint64_t iteration_start_nodes = si.nodes;
        si.depth = depth;
        worker.root_move_nodes = {};

        // Snapshot the previous iteration's bestmove *before* the call.
        // The root search publishes worker.bestmove incrementally on
        // every alpha-improvement (see NodeType::Root block below), so by
        // the time control returns, worker.bestmove already equals the
        // current iteration's pvbm. The TM instability check (further
        // down) needs the pre-iteration value to detect bestmove changes.
        const Move bestmove_before_iter = worker.bestmove;
        const Value completed_value = value;
        worker.bestmove_scored = false;

        value = aspiration_window(worker, depth);

        if (worker.time_expired()) {
            // Interrupted iteration. Keep its best move if
            // a root move finished its search and raised alpha before the
            // stop: the first move searched is the previous best, so any
            // later move that replaced it scored better at this depth. An
            // unresolved fail-low never raised alpha and keeps the previous
            // move, as does an unproven loss score.
            const bool keep_partial =
                   worker.id == 0
                && worker.bestmove_scored
                && is_active_root_move(worker.bestmove)
                && worker.bestmove_value > -Value::mate_in_max_ply;
            if (!keep_partial) {
                restore_completed_bestmove();
                value = completed_value;
                break;
            }

            value = worker.bestmove_value;
            if (worker.bestmove != last_legal_bestmove) {
                // Report the partial iteration so the last info PV leads
                // with the move played.
                const auto mate_distance = mate_in_moves(value);
                si.update_elapsed_time();
                std::string info_string = std::format(
                    "info depth {} score {}{} nodes {} nps {} time {} hashfull {} pv {}",
                    depth,
                    mate_distance ? std::format("mate {}", mate_distance) : std::format("cp {}", uci_cp(value, board)),
                    worker.bestmove_lowerbound ? " lowerbound" : "",
                    thread::pool.get_nodes(),
                    thread::pool.get_nps(),
                    std::chrono::duration_cast<std::chrono::milliseconds>(si.elapsed_time).count(),
                    tt::ttable.get_hashfull(),
                    worker.pvline.bestmove() == worker.bestmove
                        ? root_pv_string_until_terminal(board, worker.pvline)
                        : std::format("{}", worker.bestmove));
                ucilog("{}\n", info_string);
                score_info_emitted = true;
                suppressed_info.clear();
                last_legal_bestmove = worker.bestmove;
            }
            break;
        }

        if (worker.id)
            continue;

        if (is_active_root_move(worker.bestmove))
            last_legal_bestmove = worker.bestmove;

        const auto pvbm = worker.pvline.bestmove();
        auto mate_distance = mate_in_moves(value);
        if (pvbm) {
            if (!is_active_root_move(pvbm)) {
                eventlog::log<eventlog::Log::error>(
                    "pv bestmove={} is NOT legal/active at root, depth={}. "
                    "prev_bestmove={} last_legal_bestmove={} pv_str='{}' len[0]={} fen={}\n",
                    pvbm,
                    depth,
                    bestmove_before_iter,
                    last_legal_bestmove,
                    worker.pvline.str(),
                    static_cast<int>(worker.pvline.len[0]),
                    board.fen());
                worker.bestmove = last_legal_bestmove;
            } else {
                if (mate_distance > 0 && mate_distance < shortest_mate.moves)
                    shortest_mate = {mate_distance, pvbm};
                worker.bestmove = pvbm;
                last_legal_bestmove = pvbm;
            }
            // TM: record whether this iteration changed the bestmove,
            // for the next iteration's soft-time extension check. Only
            // meaningful from depth 2 onward (depth 1 has no previous).
            // Compare against the pre-iteration snapshot, not the
            // just-updated worker.bestmove — the latter is rewritten
            // mid-iteration by the Root incremental-publish path.
            bestmove_changed_last_iter =
                (depth > 1)
                && is_active_root_move(worker.bestmove)
                && worker.bestmove != bestmove_before_iter;
            // TM: track score volatility for the next iteration's
            // soft-time extension check. A sharp swing (>= 100 cp)
            // means the tree is re-evaluating a key branch — worth
            // one more iteration of confirmation. Mate-range scores
            // are excluded: the encoding (mate - ply) produces huge
            // swings that don't reflect evaluation instability.
            const bool either_mate =
                   std::abs(value) >= Value::mate_in_max_ply
                || std::abs(prev_iter_value) >= Value::mate_in_max_ply;
            score_swung_last_iter =
                   (depth > 1)
                && prev_iter_value != Value::none
                && !either_mate
                && std::abs(value - prev_iter_value) >= score_swing_cp;
            prev_iter_value = value;

            // Node-fraction time management: rescale the soft deadline off
            // this iteration's node split before the next iteration's
            // soft_time_expired() check runs. Gated on soft_time_budget
            // being clock-derived (nodesmove/no-time-limit searches leave
            // it at -1) and on depth so early iterations — where node
            // counts are tiny and the fraction is noisy — don't move the
            // deadline around.
            if (depth >= cfgmgr.node_tm_depth_gate
                && si.soft_time_budget.count() >= 0
                && is_active_root_move(worker.bestmove)
                && si.nodes > iteration_start_nodes) {
                const uint64_t bestmove_nodes =
                    worker.root_move_nodes[worker.bestmove.src_sq()][worker.bestmove.dst_sq()];
                const double node_fraction = std::min(
                    1.0, static_cast<double>(bestmove_nodes)
                       / static_cast<double>(si.nodes - iteration_start_nodes));
                const double scale = std::clamp(
                    (cfgmgr.node_tm_scale_base - cfgmgr.node_tm_scale_mult * node_fraction) / 100.0,
                    0.5, 1.5);
                const auto scaled_soft = std::chrono::duration_cast<std::chrono::milliseconds>(
                    si.soft_time_budget * scale);
                const auto hard_budget = std::chrono::duration_cast<std::chrono::milliseconds>(
                    si.stoptime - si.starttime);
                si.soft_stoptime = si.starttime + std::min(scaled_soft, hard_budget);
            }
        } else {
            eventlog::log<eventlog::Log::error>(
                "pvbm empty at depth {}. pv_str='{}' len[0]={} table[0][0]={} prev_bestmove={} score={} fen={}\n",
                depth,
                worker.pvline.str(),
                static_cast<int>(worker.pvline.len[0]),
                worker.pvline.table[0][0],
                bestmove_before_iter,
                value,
                board.fen());
        }

        if (!is_legal_root_move(worker.bestmove)) {
            eventlog::log<eventlog::Log::error>(
                "worker.bestmove={} is NOT legal at root, depth={}. pvbm={} prev_bestmove={} pv_str='{}' len[0]={} fen={}\n",
                worker.bestmove,
                depth,
                pvbm,
                bestmove_before_iter,
                worker.pvline.str(),
                static_cast<int>(worker.pvline.len[0]),
                board.fen());
            worker.bestmove = last_legal_bestmove;
        }

        const std::string score_info = mate_distance
            ? std::format("mate {}", mate_distance)
            : std::format("cp {}", uci_cp(value, board));

        si.update_elapsed_time();

        const auto info_pv = is_active_root_move(pvbm)
            ? root_pv_string_until_terminal(board, worker.pvline)
            : std::format("{}", is_active_root_move(worker.bestmove)
                ? worker.bestmove
                : active_root_fallback());

        const bool result_unchanged =
            depth > 1 && score_info == last_reported_score_info && info_pv == last_reported_pv;
        last_reported_score_info = score_info;
        last_reported_pv = info_pv;

        std::string info_string = std::format("info depth {} score {} nodes {} nps {} time {} hashfull {}",
            depth,
            score_info,
            thread::pool.get_nodes(),
            thread::pool.get_nps(),
            std::chrono::duration_cast<std::chrono::milliseconds>(si.elapsed_time).count(),
            tt::ttable.get_hashfull());

        if (!info_pv.empty())
            info_string += std::format(" pv {}", info_pv);

        if (result_unchanged) {
            suppressed_info = std::move(info_string);
        } else {
            ucilog("{}\n", info_string);
            score_info_emitted = true;
            suppressed_info.clear();
        }

        if (shortest_mate.moves == 1) {
            eventlog::log<eventlog::Log::info>("Breaking search loop: found mate in 1, shortest_mate.move={}, worker.bestmove={}\n", 
                shortest_mate.move, worker.bestmove);
            break;
        }
    }
    
    if (worker.id == 0) {
        si.update_elapsed_time();
        if (si.has_searchmoves)
            ucilog("info string forced score {}\n", uci_cp(value, board));

        Move out = is_active_root_move(shortest_mate.move) ? shortest_mate.move : worker.bestmove;

        if (!is_active_root_move(out) && is_active_root_move(last_legal_bestmove))
            out = last_legal_bestmove;

        if (!is_active_root_move(out)) {
            const auto fallback = active_root_fallback();
            eventlog::log<eventlog::Log::error>(
                "bestmove fallback fired. pre_fallback_out={} worker.bestmove={} shortest_mate.move={} "
                "last_legal_bestmove={} pvline.bestmove()={} pv_str='{}' len[0]={} legal_fallback[0]={} "
                "active_fallback={} fen={}\n",
                out,
                worker.bestmove,
                shortest_mate.move,
                last_legal_bestmove,
                worker.pvline.bestmove(),
                worker.pvline.str(),
                static_cast<int>(worker.pvline.len[0]),
                legal_fallback.empty() ? Move{} : legal_fallback[0],
                fallback,
                board.fen());
            out = fallback;
        }

        if (tb_win_plan.move) {
            // The plan is the guarantee; the search may override it only
            // with a proven mate.
            const char * reason = "";
            out = tablebase_win_choice(tb_win_plan, worker.bestmove, value, reason);
            ucilog("info string tbhit win plays {} ({})\n", out, reason);
        }

        if (!suppressed_info.empty())
            ucilog("{}\n", suppressed_info);

        if (!score_info_emitted) {
            ucilog("info depth 1 score cp 0 nodes {} nps {} time {} hashfull {} pv {}\n",
                thread::pool.get_nodes(),
                thread::pool.get_nps(),
                std::chrono::duration_cast<std::chrono::milliseconds>(si.elapsed_time).count(),
                tt::ttable.get_hashfull(),
                out);
        } else if (out != worker.bestmove) {
            // The move played is not the one the last PV led with: a
            // tablebase win plan overruled the search, or a shorter mate or
            // a fallback replaced it. Report it so the last info PV starts
            // with bestmove, as GUIs and fastchess expect.
            const auto mate_distance = mate_in_moves(value);
            ucilog("info depth {} score {} nodes {} nps {} time {} hashfull {} pv {}\n",
                si.depth,
                mate_distance ? std::format("mate {}", mate_distance) : std::format("cp {}", uci_cp(value, board)),
                thread::pool.get_nodes(),
                thread::pool.get_nps(),
                std::chrono::duration_cast<std::chrono::milliseconds>(si.elapsed_time).count(),
                tt::ttable.get_hashfull(),
                out);
        }
        ucilog("bestmove {}\n", out);
    }
}

} // enyo ns
