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
#include <unistd.h>

#include "nnue.hpp"
#include "probe.hpp"
#include "types.hpp"
#include "uci.hpp"
#include "util.hpp"
#include "movegen.hpp"
#include "movepicker.hpp"
#include "config.hpp"
#include "tt.hpp"
#include "see.hpp"

using namespace enyo;
using namespace eventlog;

namespace enyo {

namespace {

void update_history_score(int16_t & entry, int bonus)
{
    constexpr int max_history = 16384;
    bonus = std::clamp(bonus, -max_history, max_history);
    entry += static_cast<int16_t>(bonus - (entry * std::abs(bonus)) / max_history);
}

// hist_update_v2 keeps every table in Enyo's 16384 range but moves it as
// Stockfish moves its own table of range R: bonuses are given in Stockfish's
// units and scaled by 16384 / R, which leaves the gravity update unchanged up
// to the factor. Continuation entries thus learn about four times slower than
// main-history entries per unit of bonus, as in Stockfish.
namespace hist_v2 {

constexpr int main_range = 7183;
constexpr int cont_range = 30000;
constexpr int pawn_range = 8192;
constexpr int capture_range = 10692;

void add(int16_t & entry, int bonus, int range)
{
    update_history_score(entry, bonus * 16384 / range);
}

// Continuation entries of a move by Us played from frame s, keyed by the
// moves 1-6 plies before it (odd plies: opponent moves in cmh, even: own
// moves in fmh). The bonus grows with the number of tables that already
// like the move; in check only the two nearest plies learn.
template <Color Us>
void cont_update(Worker & worker, const Stack * s, PieceType pt, square_t to, int bonus)
{
    static constexpr std::array<int, 6> ply_weight = {520, 390, 145, 251, 66, 209};
    static constexpr std::array<int, 7> agreement_scale = {94, 103, 110, 106, 119, 126, 121};
    int agreeing = 0;
    for (int i = 1; i <= 6; i++) {
        if (s->in_check && i > 2)
            break;
        const Move m = (s - i)->move;
        if (!m)
            continue;
        auto & table = (i & 1) ? worker.cmh : worker.fmh;
        int16_t & entry = table[Us][static_cast<size_t>(m.src_piece())][m.dst_sq()][static_cast<size_t>(pt)][to];
        agreeing += entry > 0;
        add(entry, bonus * ply_weight[static_cast<size_t>(i - 1)] * agreement_scale[static_cast<size_t>(agreeing)] / 65536
                   + 73 * (i == 1),
            cont_range);
    }
}

template <Color Us>
void quiet_update(Worker & worker, const Stack * ss, const NodeHist & node_hist, Move move, int bonus)
{
    add(worker.history[Us][move.src_sq()][move.dst_sq()], bonus, main_range);
    if (node_hist.low_ply)
        add((*node_hist.low_ply)[move.src_sq()][move.dst_sq()], bonus * 712 / 1024, main_range);
    cont_update<Us>(worker, ss, move.src_piece(), move.dst_sq(), bonus * 750 / 1024);
    if (node_hist.pawn)
        add((*node_hist.pawn)[static_cast<size_t>(move.src_piece())][move.dst_sq()],
            bonus * (bonus > -4 ? 1104 : 459) / 1024, pawn_range);
}

void capture_update(Worker & worker, Color us, Move move, int bonus)
{
    add(worker.capture_history[us][static_cast<size_t>(move.src_piece())][move.dst_sq()]
                              [static_cast<size_t>(move.dst_piece())],
        bonus, capture_range);
}

// Moves searched before the best one, for the malus (Stockfish keeps 32).
struct Tried {
    std::array<Move, 32> moves;
    int size = 0;

    void push(Move move) {
        if (size < static_cast<int>(moves.size()))
            moves[static_cast<size_t>(size++)] = move;
    }

    auto begin() const { return moves.begin(); }
    auto end() const { return moves.begin() + size; }
};

// A best move was found (beta cutoff or exact PV score): bonus to it, malus
// to the quiets and captures searched before it, and malus to the
// opponent's quiet move that led here when it was their first choice.
template <Color Us>
void best_move_update(Worker & worker, const Stack * ss, const NodeHist & node_hist, Move best, Move tt_move,
                      int depth, bool pv_node, const Tried & quiets, const Tried & captures)
{
    int bonus = std::min(133 * depth - 81, 1487) + 364 * (best == tt_move) + (ss - 1)->stat_score / 28;
    const int malus = std::min(968 * depth - 235, 2244);
    if (!pv_node)
        bonus += bonus * (quiets.size + captures.size) / 256;

    const bool best_quiet = best.dst_piece() == no_piece_type && (best.flags() & Move::Flags::promote) == 0;
    if (best_quiet) {
        quiet_update<Us>(worker, ss, node_hist, best, bonus * 899 / 1024);
        int quiet_malus = malus * 1159 / 1024;
        for (const Move m : quiets) {
            quiet_malus = quiet_malus * 921 / 1024;
            quiet_update<Us>(worker, ss, node_hist, m, -quiet_malus);
        }
    } else if (best.dst_piece() != no_piece_type) {
        capture_update(worker, Us, best, bonus * 1427 / 1024);
    }

    const Move prev = (ss - 1)->move;
    if (prev && prev.dst_piece() == no_piece_type
        && (ss - 1)->move_count == 1 + static_cast<int>((ss - 1)->tthit))
        cont_update<~Us>(worker, ss - 1, prev.src_piece(), prev.dst_sq(), -malus * 713 / 1024);

    for (const Move m : captures)
        capture_update(worker, Us, m, -malus * 1489 / 1024);
}

// Every move failed low: the opponent's move that led here refuted us. A quiet
// one gets a bonus that grows with how unexpected the refutation was (late
// in their list, low history, our eval already below the result).
template <Color Us>
void fail_low_update(Worker & worker, const Stack * ss, const NodeHist & node_hist, int depth, int best_value)
{
    constexpr Color Them = ~Us;
    const Move prev = (ss - 1)->move;
    if (!prev)
        return;
    if (prev.dst_piece() != no_piece_type) {
        add(worker.capture_history[Them][static_cast<size_t>(prev.src_piece())][prev.dst_sq()]
                                  [static_cast<size_t>(prev.dst_piece())],
            892, capture_range);
        return;
    }
    int scale = -241 - (ss - 1)->stat_score / 98 + std::min(59 * depth, 420) + 186 * ((ss - 1)->move_count > 9);
    if (!ss->in_check && ss->static_eval != Value::none)
        scale += 142 * (best_value <= ss->static_eval - 51);
    if (!(ss - 1)->in_check && (ss - 1)->static_eval != Value::none)
        scale += 159 * (best_value <= -(ss - 1)->static_eval - 33);
    scale = std::max(scale, 0);
    const int bonus = std::min(150 * depth - 85, 1337) * scale;
    cont_update<Them>(worker, ss - 1, prev.src_piece(), prev.dst_sq(), bonus * 263 / 16384);
    add(worker.history[Them][prev.src_sq()][prev.dst_sq()], bonus * 215 / 32768, main_range);
    if (node_hist.pawn_them && prev.src_piece() != pawn && (prev.flags() & Move::Flags::promote) == 0)
        add((*node_hist.pawn_them)[static_cast<size_t>(prev.src_piece())][prev.dst_sq()], bonus * 324 / 8192,
            pawn_range);
}

// The opponent's quiet move changed the static eval in their favour (or
// against them): learn that for their move from the two static evals.
template <Color Us>
void eval_change_update(Worker & worker, const Stack * ss, const NodeHist & node_hist)
{
    constexpr Color Them = ~Us;
    const Move prev = (ss - 1)->move;
    if (!prev || prev.dst_piece() != no_piece_type || (ss - 1)->in_check
        || (ss - 1)->static_eval == Value::none || ss->static_eval == Value::none)
        return;
    const int sum = static_cast<int>((ss - 1)->static_eval) + static_cast<int>(ss->static_eval);
    const int change = std::clamp(-sum * 208 / 100, -189, 194) + 60;
    add(worker.history[Them][prev.src_sq()][prev.dst_sq()], change * 11, main_range);
    if (node_hist.pawn_them && !ss->tthit && prev.src_piece() != pawn && (prev.flags() & Move::Flags::promote) == 0)
        add((*node_hist.pawn_them)[static_cast<size_t>(prev.src_piece())][prev.dst_sq()], change * 13, pawn_range);
}

}

// ml_v2: piece values on the eval's scale (a pawn about 100), for futility
// of a capture against alpha.
constexpr int ml_eval_piece_value(PieceType pt)
{
    constexpr std::array<int, piece_type_nb> value = {0, 100, 375, 397, 613, 1220, 0};
    return value[static_cast<size_t>(pt)];
}

// ml_v2: quiet history worth one ply of reduced depth, per node depth 1-16
// (deeper nodes use the last), in continuation-history units, times
// ml_hist_div percent.
int ml_history_divisor(int depth)
{
    constexpr std::array<int, 16> divisor = {1986, 1522, 1508, 1605, 1732, 1828, 1719, 1508,
                                             1514, 1696, 1697, 1671, 1700, 1634, 1688, 1934};
    const size_t index = static_cast<size_t>(std::clamp(depth, 1, 16) - 1);
    return std::max(1, divisor[index] * cfgmgr.ml_hist_div / 100);
}

// Reverse futility margin. Default: rfp_margin per ply. Optional shapes
// (config.hpp): a per-ply margin that grows with depth up to rfp_margin, and
// a smaller margin when the position has no TT entry.
int rfp_margin(int depth, bool tthit)
{
    int per_ply = cfgmgr.rfp_margin_step > 0
        ? std::min(cfgmgr.rfp_margin_base + cfgmgr.rfp_margin_step * depth, cfgmgr.rfp_margin)
        : cfgmgr.rfp_margin;
    if (!tthit)
        per_ply -= cfgmgr.rfp_no_tt;
    return per_ply * depth;
}

uint64_t mix_corr_key(uint64_t key, uint64_t bitboard, uint64_t salt)
{
    return key ^ (bitboard + salt + (key << 6) + (key >> 2));
}

// Where the static eval of a position is looked up in the correction
// tables: the pawn structure of both sides, and each colour's pieces on
// their own. Eval error tied to a pawn skeleton or to one side's piece
// placement is then learned separately and recognised again when the rest
// of the board differs. The move that led to the position (piece, to)
// keys a third table; a null move or the game start leaves it unused.
struct CorrIndex {
    size_t pawn;
    std::array<size_t, color_nb> nonpawn;
    Move prev_move;
};

uint64_t pawn_structure_hash(const Board & b)
{
    const uint64_t key = mix_corr_key(
        b.pt_bb[white][pawn] * 0x9E3779B97F4A7C15ULL, b.pt_bb[black][pawn], 0xD1B54A32D192ED03ULL);
    return key ^ (key >> 32);
}

CorrIndex corr_index(const Board & b)
{
    CorrIndex index;
    index.pawn = pawn_structure_hash(b) & (Worker::corr_size - 1);
    for (const Color c : {white, black}) {
        uint64_t key = b.pt_bb[c][knight] * 0x94D049BB133111EBULL;
        key = mix_corr_key(key, b.pt_bb[c][bishop], 0xBF58476D1CE4E5B9ULL);
        key = mix_corr_key(key, b.pt_bb[c][rook],   0xFF51AFD7ED558CCDULL);
        key = mix_corr_key(key, b.pt_bb[c][queen],  0xC4CEB9FE1A85EC53ULL);
        key = mix_corr_key(key, b.pt_bb[c][king],   0x2545F4914F6CDD1DULL);
        index.nonpawn[c] = (key ^ (key >> 32)) & (Worker::corr_size - 1);
    }
    index.prev_move = b.histply > 0 ? b.history[b.histply - 1].move : Move{};
    return index;
}

template <Color Us>
NodeHist node_history(Worker & worker, const Stack * ss)
{
    NodeHist node_hist {};
    if (cfgmgr.hist_pawn && worker.pawn_history) {
        auto & row = (*worker.pawn_history)[pawn_structure_hash(worker.si.board) & (Worker::pawn_history_size - 1)];
        node_hist.pawn = &row[Us];
        node_hist.pawn_them = &row[~Us];
        node_hist.pawn_weight = cfgmgr.hist_pawn;
    }
    if (cfgmgr.hist_lowply && ss->ply < Worker::low_ply_count) {
        node_hist.low_ply = &worker.low_ply_history[static_cast<size_t>(ss->ply)];
        node_hist.low_ply_weight = cfgmgr.hist_lowply / (1 + ss->ply);
    }
    return node_hist;
}

// Combined static-eval correction in eval units.
int corr_history_adjustment(const Worker & worker, Color us, const CorrIndex & index)
{
    if (!cfgmgr.feature_corrhist)
        return 0;
    const auto stm = static_cast<size_t>(us);
    int sum = 2 * worker.pawn_corr_history[stm][index.pawn]
        + worker.nonpawn_corr_history[stm][white][index.nonpawn[white]]
        + worker.nonpawn_corr_history[stm][black][index.nonpawn[black]];
    if (index.prev_move)
        sum += worker.cont_corr_history[stm][static_cast<size_t>(index.prev_move.src_piece())]
            [index.prev_move.dst_sq()];
    return sum / cfgmgr.corr_hist_div;
}

// Returns a ply-aware draw score incorporating contempt. At even ply (engine's
// move) draws are penalised; at odd ply the penalty is mirrored so the parent
// node (engine) also sees draws as slightly negative after negation.
Value contempt_draw_score(const Stack * ss)
{
    const int c = cfgmgr.root_repetition_contempt;
    if (c <= 0)
        return Value::draw;
    return static_cast<Value>((ss->ply & 1) ? c : -c);
}

template <Color Us>
bool low_material_check_net(Board const & b)
{
    const int total_pieces = count_bits(b.color_bb[white] | b.color_bb[black]);
    return total_pieces <= 8
        && (b.pt_bb[Us][queen] | b.pt_bb[Us][rook]);
}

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

bool is_tablebase_tt_value(Value value)
{
    const auto v = static_cast<int>(value);
    return (v >= static_cast<int>(Value::tb_win_in_max_ply) - MAX_PLY
            && v < static_cast<int>(Value::mate_in_max_ply))
        || (v <= static_cast<int>(Value::tb_loss_in_max_ply) + MAX_PLY
            && v > static_cast<int>(Value::mated_in_max_ply));
}

}

int lmr_reductions[MAX_PLY][MAX_MOVES];
// lmr_v2: lmr_v2_log / 128 * ln(n) for a depth or a move count n; a
// reduction's base is the product of the two, in 1024ths of a ply.
int lmr_v2_factor[MAX_MOVES];

void init_search() {
    const int lmr_divisor = cfgmgr.lmr_divisor;
    const int lmr_base = cfgmgr.lmr_base;
    lmr_reductions[0][0] = 0;
    for (int depth = 1; depth < MAX_PLY; depth++) {
        for (int move = 1; move < MAX_MOVES; move++) {
            lmr_reductions[depth][move] =
                static_cast<int>(
                std::max(0.0, std::log(depth)
                    * std::log(move) / double(lmr_divisor / 100.0)
                    + double(lmr_base / 100.0)
                ));
        }
    }
    lmr_v2_factor[0] = 0;
    for (int n = 1; n < MAX_MOVES; n++)
        lmr_v2_factor[n] = static_cast<int>(cfgmgr.lmr_v2_log / 128.0 * std::log(n));
    cfgmgr.lmr_dirty = false;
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

// Draw by repetition as the search has to see it, `ply` plies below the root.
// A position whose earlier occurrence is inside the search tree is a draw on
// its second occurrence: whoever repeated it once can repeat it again. One whose
// earlier occurrences are all in the game history (the root included) needs two
// of them, a real threefold. Scoring a twofold of a game position as a draw
// made the search shun the only winning line in a won KPvK, because it passed
// through a position seen once before, and walk into a threefold instead
// (https://lichess.org/2Ug5ZCcK). The window starts at the position the last
// zeroing move produced, which is_repetition() leaves out.
bool is_repetition_draw(const Board & b, int ply)
{
    if (b.half_moves < 4)
        return false;

    const int first = std::max(0, b.histply - b.half_moves - 1);
    const int root_index = b.histply - 1 - ply;
    int earlier = 0;
    for (int index = b.histply - 3; index >= first; index -= 2) {
        if (b.history[index].hash != b.hash)
            continue;
        if (index > root_index || ++earlier >= 2)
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
        // two corners and falls off steeply (Stockfish's KBNK shape).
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

template <Color Us, NodeType Node>
Value qsearch(Board & b, Worker & worker, Stack * ss, int depth, int alpha, int beta);

// Quiescent, not static: ranking tablebase root moves means knowing what a move
// is worth after the forced recaptures. A static eval scores Qd8+ as queen plus
// rook, because the queen is still on the board when it runs — it cannot see
// that Kxd8 is the whole point of the move.
template <Color Us>
Value root_qsearch_score_after(Board & b, Worker & worker, Stack * ss, Move move)
{
    auto & si = worker.si;
    apply_move<Us, true, true>(b, move, &si.nnue);
    const auto score = -qsearch<~Us, NodeType::NonPV>(
        b, worker, ss + 1, 0, -Value::infinite, Value::infinite);
    revert_move<Us, true, true>(b, &si.nnue);
    return score;
}

Value root_qsearch_score_after(Board & b, Worker & worker, Stack * ss, Move move)
{
    return b.side == white
        ? root_qsearch_score_after<white>(b, worker, ss, move)
        : root_qsearch_score_after<black>(b, worker, ss, move);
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
    Board & b,
    Worker & worker,
    Stack * ss,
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
            .eval = root_qsearch_score_after(b, worker, ss, tb_move.move),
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

template <Color Us, NodeType Node>
Value qsearch(Board & b, Worker & worker, Stack * ss, int depth, int alpha, int beta)
{
    constexpr Color Them = ~Us;
    constexpr bool pv_node = Node != NodeType::NonPV;
    tt::ttable.qnodes++;
    int q_move_count = 0;

    auto & si = worker.si;
    if constexpr (pv_node) {
        if (ss->ply < MAX_PLY)
            worker.pvline.setlen(ss->ply);
    }

    if (worker.time_expired()) {
        return Value::draw;
    }

    // negamax sets ss->in_check for the frame it hands us, but recursive
    // qsearch->qsearch calls use ss+1, which was never touched by negamax.
    // Compute it here so the in-check path below is reliable at every ply.
    // Mirrors negamax's MAX_PLY handling — returning a raw static eval
    // while in check would be as wrong here as it was in the stand-pat
    // branch below.
    ss->in_check = is_check<Us>(b);
    if (ss->ply >= MAX_PLY) {
        return ss->in_check
            ? Value::draw
            : evaluate<Us>(b, worker);
    }

    if (is_repetition_draw(b, ss->ply) || fifty_move_draw_at_node<Us>(b, ss->in_check)) {
        return contempt_draw_score(ss);
    }

    Move tt_move {};
    auto tt_value = Value::none;
    auto tthit = tt::ttable.probe(b.hash);
    ss->tthit = tthit.has_value();
    tt::ttable.qprobes++;
    if (ss->tthit) {
        tt::ttable.qhits++;
        tt_value = tt::value_from(tthit->value, ss->ply);
        tt_move = tthit->move;

        const bool can_use_tt_cut =
            !si.suppress_tablebase_cutoffs || !is_tablebase_tt_value(tt_value);
        if (Node != NodeType::PV && tt_value != Value::none && can_use_tt_cut) {
            // Mask off the wasPv bit: entries stored from PV nodes carry
            // it in flag bit 2, and raw equality would never match.
            const int tthit_bound = tt::bound_of(tthit->flag);
            if (tthit_bound == tt::type::ExactBound
            || (tthit_bound == tt::type::UpperBound && (tt_value <= alpha))
            || (tthit_bound == tt::type::LowerBound && (tt_value >= beta))) {
                tt::ttable.qcuts++;
                return tt_value;
            }
        }
    }

    // In-check qsearch must not stand-pat (the position is forcing, so the
    // static eval is not a valid lower bound), and the move iteration must
    // consider every legal evasion — including quiets — not just captures.
    // The QSEARCH movepicker path skips non-capturing / non-promoting moves
    // (movepicker.hpp:85), which would filter out legal king moves and
    // blocks. Use ABSEARCH prioritization on the in-check branch so all
    // legal evasions are searched.
    Value best_value;
    Movelist lm;
    if (ss->in_check) {
        ss->eval = Value::none;
        best_value = -Value::infinite;
        generate_legal_moves<Us>(b, lm);
        if (lm.empty())
            return mated_in(ss->ply);
    } else {
        best_value = ss->eval = static_cast<Value>(
            evaluate<Us>(b, worker)
            + corr_history_adjustment(worker, Us, corr_index(b)));
        if (best_value >= beta) {
            // No TT store here. A stand-pat cutoff is a static eval, not a
            // search result; now that the TT accepts move-less bound entries
            // storing it would go live, and doing so (even at depth 0)
            // regressed the hypersion blunder-replay gate. Re-adding this is
            // its own SPRT candidate, not a freebie (UCI qs_standpat_store).
            if (cfgmgr.qs_standpat_store && !thread::pool.stop.load(std::memory_order_relaxed))
                tt::ttable.store(b.hash, Move{}, tt::value_to(best_value, ss->ply), tt::type::LowerBound, 0);
            return best_value;
        }

        if (best_value > alpha)
            alpha = best_value;

        generate_legal_tactical_moves<Us>(b, lm);
    }

    PrioritizedMoves mp;
    if (ss->in_check)
        prioritize_moves<Us, ABSEARCH>(mp, worker, lm, tt_move);
    else
        prioritize_moves<Us, QSEARCH>(mp, worker, lm, tt_move);
    Move best_move {};
    // UCI qs_movecount / qs_futility / qs_see_gap: Stockfish's qsearch pruning (off by default;
    // margins in Enyo units = Stockfish internal / 2.08). Not in check, not for checks, recaptures
    // on the last move's square or promotions.
    const int qs_fut_base = ss->in_check || !cfgmgr.qs_futility ? 0 : static_cast<int>(ss->eval) + cfgmgr.qs_futility;
    const Move qs_prev = (ss - 1)->move;
    int qs_tried = 0;
    while (const auto move = mp.next()) {
        if ((si.nodes & 1023U) == 0 && worker.time_expired())
            return Value::draw;

        if ((cfgmgr.qs_movecount || cfgmgr.qs_futility) && !ss->in_check
            && best_value > -Constexpr::mate_value + MAX_PLY
            && !(qs_prev && move.dst_sq() == qs_prev.dst_sq())
            && !(move.flags() & Move::Flags::promote)
            && !move_gives_check<Us>(b, &si.nnue, move)) {
            ++qs_tried;
            if (cfgmgr.qs_movecount && qs_tried > cfgmgr.qs_movecount)
                continue;
            if (cfgmgr.qs_futility) {
                // Stockfish's PieceValue in Enyo units.
                static constexpr int sf_value[] = {0, 100, 375, 397, 613, 1220, 0};
                const int fut_value = qs_fut_base + sf_value[static_cast<size_t>(move.dst_piece())];
                if (fut_value <= alpha) {
                    best_value = std::max(best_value, static_cast<Value>(fut_value));
                    continue;
                }
                if (cfgmgr.qs_see_gap && !see_ge<Us>(b, move, alpha - qs_fut_base)) {
                    best_value = std::max(best_value, static_cast<Value>(std::min(alpha, qs_fut_base)));
                    continue;
                }
            }
        }

        si.nodes++;
        q_move_count++;

        apply_move<Us, true, true>(b, move, &si.nnue);
        tt::ttable.prefetch(b.hash);
        auto score = -qsearch<Them, Node>(b, worker, ss + 1, depth +1, -beta, -alpha);
        revert_move<Us, true, true>(b, &si.nnue);

        if (score > best_value) {
            best_value = score;
            if (score > alpha) {
                best_move = move;
                if constexpr (pv_node)
                    worker.pvline.setmove(move, ss->ply);

                if (score < beta)
                    alpha = score;
                else {
                    tt::ttable.qfh++;
                    tt::ttable.qfh1 += q_move_count == 1;
                    break;
                }
            }
        }
    }
    // qsearch results are stored at a fixed depth of 0 (Stockfish's
    // DEPTH_QS), whatever qsearch's own ply counter says. Its `depth`
    // counts up (each capture passes depth + 1, and razoring enters with
    // depth > 0), so storing it made captures-only bounds look like
    // depth-1..3 main-search results: negamax took `tte->depth >= depth`
    // cutoffs on values that never saw a quiet move. At depth 0 only
    // qsearch reuses them (negamax nodes have depth >= 1). Fail-low upper
    // bounds are not stored: with single-entry TT slots, storing one at
    // nearly every qsearch node evicted deep entries and lost Elo
    // (-4.3 +-7.6).
    if (!thread::pool.stop.load(std::memory_order_relaxed)) {
        if (best_move && best_value >= beta) {
            tt::ttable.store(
                b.hash,
                best_move,
                tt::value_to(best_value, ss->ply),
                tt::type::LowerBound,
                0
            );
        }
    }

    return best_value;
}

template <Color Us, NodeType NT>
Value negamax(int depth, Worker & worker, Stack * ss, Value alpha, Value beta, bool cut_node)
{
    // cut_node: this null-window node is expected to fail high. Children
    // alternate: reduced LMR searches are cut nodes, full-depth null-window
    // searches, null move and probcut flip the flag, singular verification
    // keeps it, PV searches clear it.
    assert(!(NT != NodeType::NonPV && cut_node));
    tt::ttable.nodes++;

    if (ss->ply < MAX_PLY)
        worker.pvline.setlen(ss->ply);

    if (worker.time_expired()) {
        return Value::draw;
    }

    constexpr Color Them = ~Us;
    constexpr bool pv_node = NT != NodeType::NonPV;
    auto & b = worker.si.board;
    auto & si = worker.si;
    Value value = Value::none;
    Move best_move {};
    Value best_value = -Value::infinite;

    if (ss->ply >= MAX_PLY) {
        ss->in_check = is_check<Us>(b);
        return !ss->in_check
            ? evaluate<Us>(b, worker)
            : Value::draw;
    }

    ss->in_check = is_check<Us>(b);
    ss->eval = Value::none;

    if (depth <= 0) {
        return qsearch<Us, NT != NodeType::NonPV ? NodeType::PV : NodeType::NonPV>(
            b, worker, ss, depth, alpha, beta
        );
    }

    // Children accumulate their beta cutoffs here (ss->cutoffCnt++ on
    // fail-high); LMR reads it as "how refutable are this node's
    // children". Reset for the new subtree. UCI lmr_v2: the count spans the
    // children of this node and of its earlier siblings, so a node resets
    // its grandchildren's frame instead.
    const bool lmr_v2 = cfgmgr.lmr_v2 != 0;
    if (ss->ply < MAX_PLY - 1) {
        if (lmr_v2)
            (ss + 2)->cutoffCnt = 0;
        else
            (ss + 1)->cutoffCnt = 0;
    }
    const int prior_reduction = (ss - 1)->reduction;
    (ss - 1)->reduction = 0;
    ss->stat_score = 0;
    if constexpr (NT == NodeType::Root)
        worker.root_delta = std::max(1, static_cast<int>(beta) - static_cast<int>(alpha));
    if (cfgmgr.ml_v2) {
        const int parent_ply = ss->ply - 1;
        ss->on_prev_pv = NT == NodeType::Root
            || ((ss - 1)->on_prev_pv && parent_ply < worker.prev_pv_len
                && (ss - 1)->move == worker.prev_pv[static_cast<size_t>(parent_ply)]);
    }

    if (NT != NodeType::Root) {
        if (is_repetition_draw(b, ss->ply) || fifty_move_draw_at_node<Us>(b, ss->in_check)) {
            return contempt_draw_score(ss);
        }

        alpha = std::max(alpha, mated_in(ss->ply));
        beta = std::min(beta, mate_in(ss->ply));
        if (alpha >= beta) {
            return alpha;
        }
    }

    const NodeHist node_hist = node_history<Us>(worker, ss);
    const bool hist_v2 = cfgmgr.hist_update_v2 != 0;

    // tt lookup:
    Move tt_move {};
    auto tt_value = -Value::none;
    auto tte = tt::ttable.probe(b.hash);
    ss->tthit = tte.has_value();
    tt::ttable.probes++;
    ss->ttPv = NT != NodeType::NonPV;
    if (ss->tthit) {
        tt::ttable.hit++;
        tt_value = tt::value_from(tte->value, ss->ply);
        tt_move = tte->move;
        ss->ttPv = ss->ttPv || tt::was_pv_of(tte->flag);
        const int tte_bound = tt::bound_of(tte->flag);
        const bool can_use_tt_cut =
            !si.suppress_tablebase_cutoffs || !is_tablebase_tt_value(tt_value);
        const bool can_tt_cut =
            can_use_tt_cut
            // A singular verification search probes the same position it
            // is verifying; the stored entry is what's being questioned,
            // so it must not answer.
            && ss->excluded_move == Move{}
            && tt_value != Value::none
            && tte->depth >= depth - (tt_value <= beta ? cfgmgr.tt_cut_depth_slack : 0)
            && (cfgmgr.tt_cut_rule50 == 0
                || b.half_moves + static_cast<int>(b.gamestate.half_moves) < cfgmgr.tt_cut_rule50)
            && (tte_bound == tt::type::ExactBound
             || (tte_bound == tt::type::UpperBound && tt_value <= alpha)
             || (tte_bound == tt::type::LowerBound && tt_value >= beta));
        // Only non-PV nodes may stop on a stored bound. On the PV (and at
        // the root) a cutoff freezes the line on a score from an earlier
        // search: lichess 6k0g6vVI move 53 kept Rc3+ at +1.45 for 18
        // iterations while the winning Rh2 was never searched again.
        if constexpr (NT == NodeType::NonPV) {
            if (can_tt_cut) {
                tt::ttable.cut++;
                if (hist_v2 && tt_move && tt_value >= beta) {
                    if (tt_move.dst_piece() == no_piece_type && (tt_move.flags() & Move::Flags::promote) == 0)
                        hist_v2::quiet_update<Us>(worker, ss, node_hist, tt_move, std::min(112 * depth, 695));
                    const Move prev = (ss - 1)->move;
                    if (prev && prev.dst_piece() == no_piece_type && (ss - 1)->move_count < 5)
                        hist_v2::cont_update<Them>(worker, ss - 1, prev.src_piece(), prev.dst_sq(), -2210);
                } else if (cfgmgr.tt_cut_hist_bonus > 0
                    && tt_value >= beta
                    && tt_move
                    && tt_move.dst_piece() == no_piece_type
                    && (tt_move.flags() & Move::Flags::promote) == 0) {
                    const int bonus = std::min(cfgmgr.hist_bonus_cap, depth * depth * cfgmgr.hist_bonus_scale)
                                    * cfgmgr.tt_cut_hist_bonus / 100;
                    update_history_score(worker.history[Us][tt_move.src_sq()][tt_move.dst_sq()], bonus);
                }
                return tt_value;
            }
        }
    }

    // tb lookup:
    if constexpr (Constexpr::use_syzygy) {
        auto & board = worker.si.board;
        if (cfgmgr.use_syzygy) {
            const auto num_pieces = count_bits(board.color_bb[Us] | board.color_bb[Them]);
            const auto tb_max = static_cast<int>(syzygy::largest());
            if (NT != NodeType::Root
                && !worker.si.suppress_tablebase_cutoffs
                && ss->excluded_move == Move{}
                && tb_max > 0
                && num_pieces <= tb_max
                && !board.gamestate.can_castle(CastlingRights::any_castling)) {

                const auto status = syzygy::WDL_probe(board);
                // Below a WDL-only won root every winning line scores the
                // same table win, so the search cannot see progress and
                // shuffles into the 50-move rule. There, a position with as
                // many pieces as the root that the root side still wins is
                // left to the search; draws, losses and positions with fewer
                // pieces (DTZ territory) still cut.
                const bool search_wdl_only_win =
                    worker.si.wdl_only_win_pieces != 0
                    && num_pieces >= worker.si.wdl_only_win_pieces
                    && status == (Us == worker.si.wdl_only_winner
                        ? syzygy::Status::Win : syzygy::Status::Loss);
                if (status != syzygy::Status::Error && !search_wdl_only_win) {
                    Value tb_value = Value::draw;
                    auto tb_flag = tt::type::ExactBound;
                    switch (status) {
                        // Ply-scaled, like mate scores: a flat constant makes
                        // every conversion into a won table position score the
                        // same, so search has no reason to enter one now
                        // rather than thirty moves from now. The band stays
                        // inside what is_tablebase_tt_value() recognises
                        // because ss->ply < MAX_PLY.
                        case syzygy::Status::Win:
                            tb_value = Value::tb_win_in_max_ply - ss->ply;
                            tb_flag = tt::type::LowerBound;
                            break;
                        case syzygy::Status::Loss:
                            tb_value = Value::tb_loss_in_max_ply + ss->ply;
                            tb_flag = tt::type::UpperBound;
                            break;
                        default: // Draw
                            break;
                    }

                    if (tb_flag == tt::type::ExactBound
                    || (tb_flag == tt::type::LowerBound && tb_value >= beta)
                    || (tb_flag == tt::type::UpperBound && tb_value <= alpha)) {
                        // Only store exact (draw) results. Win/Loss bounds at
                        // the inflated depth would win every depth-preferred
                        // replacement fight in their single-slot bucket, so
                        // the real search result (with its tt_move) could
                        // never be stored for that position again this age —
                        // move ordering collapses in the TB region. Verified
                        // by uci_root.wdl_only_lost_tablebase_root_keeps_
                        // cutoffs_fast: ~4x node blowup with bound stores on.
                        // Re-probing the WDL table on revisit is cheap.
                        if (tb_flag == tt::type::ExactBound) {
                            tt::ttable.store(
                                b.hash,
                                Move{},
                                tt::value_to(tb_value, ss->ply),
                                tb_flag,
                                std::min(depth + tb_max, MAX_PLY)
                            );
                        }
                        return tb_value;
                    }
                }
            }
        }
    }

    // depth extension
    CorrIndex corr_idx{}; // set below in the non-check path
    int corr_value = 0;   // its eval correction (lmr_v2)
    bool improving = true;
    if (ss->in_check) {
        improving = false;
        // No static eval exists for an in-check node. Storing draw here
        // made descendants two plies down treat 0 as a real eval when
        // computing `improving`; none makes them fall through to ss-4.
        ss->eval = Value::none;
        ss->static_eval = Value::none;
        // Check extension, capped like the singular extension: a long
        // non-repeating sequence of checks (queen endings) otherwise keeps
        // full depth on every evasion and the tree grows without bound
        // (bench position 15: 74M nodes at depth 11 with one tie order).
        if (cfgmgr.feature_extensions && ss->ply < 2 * si.depth) {
            tt::ttable.ds(tt::Transposition::DS_EXT, depth);
            depth++;
        }
        goto moves_loop;
    }

    // Static eval for this node. Downstream heuristics — improving,
    // razoring, reverse-futility, null-move threshold — all assume
    // ss->eval is a static positional evaluation. Previously the
    // tthit branch set ss->eval = tt_value directly, then a bitwise-
    // broken refinement fell through without correcting:
    //
    //   ss->eval = tt_value;
    //   if (ss->eval == Value::none) ss->eval = evaluate(...);
    //   if (tt_value != Value::none
    //       && (tte->flag != NoneBound)
    //       & (tt_value > ss->eval ? LowerBound : UpperBound))
    //       ss->eval = tt_value;
    //
    // The `&` was a bitwise AND between a bool and a bound enum
    // value; with LowerBound=1 / UpperBound=2 it was truthy only
    // when tt_value > ss->eval, so the refinement was a noop and
    // ss->eval kept the raw tt_value. Under instrumentation (see
    // search/instrumentation branch), ~15% of ss->eval values on
    // a startpos depth-8 search were Lower/Upper bounds feeding
    // pruning — a search bound, often a mate score or far out-of-
    // window value, passed as a static eval.
    //
    // Fix (Stockfish-style): compute raw static eval as the
    // baseline; TT-correct it only when the stored bound strictly
    // tightens the raw eval in the same direction.
    //   - ExactBound: always more informed than raw eval.
    //   - UpperBound with tt_value < raw: tighter upper bound.
    //   - LowerBound with tt_value > raw: tighter lower bound.
    // Other combinations would widen, not tighten, so raw wins.
    corr_idx = corr_index(b);
    corr_value = corr_history_adjustment(worker, Us, corr_idx);
    ss->eval = static_cast<Value>(evaluate<Us>(b, worker) + corr_value);
    ss->static_eval = ss->eval;
    if (hist_v2)
        hist_v2::eval_change_update<Us>(worker, ss, node_hist);
    if (ss->tthit && tt_value != Value::none) {
        const int b_ = tt::bound_of(tte->flag);
        if (b_ == tt::type::ExactBound
        || (b_ == tt::type::UpperBound && tt_value < ss->eval)
        || (b_ == tt::type::LowerBound && tt_value > ss->eval)) {
            ss->eval = tt_value;
        }
    }

    // (ss-2) is none when that ancestor was in check; fall back to the
    // last frame with a real eval, (ss-4). Root padding (stack+4) makes
    // the deeper read safe at every ply.
    // UCI improving_static 1: compare static evals, as Stockfish does; 0 (old
    // default) compares ss->eval, which already holds a tightening TT bound.
    if (cfgmgr.improving_static)
        improving = (ss - 2)->static_eval != Value::none
            ? ss->static_eval > (ss - 2)->static_eval
            : (ss - 4)->static_eval != Value::none && ss->static_eval > (ss - 4)->static_eval;
    else
        improving = (ss - 2)->eval != Value::none
            ? ss->eval > (ss - 2)->eval
            : (ss - 4)->eval != Value::none && ss->eval > (ss - 4)->eval;

    // UCI lmr_v2: hindsight on the parent's reduction. Reduced by three or
    // more plies while the opponent's eval did not get worse, this node gets
    // back a ply; reduced by two or more in a position both sides' static
    // evals call good for us, it loses one.
    if (lmr_v2 && cfgmgr.lmr_v2_hindsight && (ss - 1)->static_eval != Value::none) {
        const int eval_sum = static_cast<int>(ss->static_eval) + static_cast<int>((ss - 1)->static_eval);
        if (prior_reduction >= 3 && eval_sum <= 0)
            depth++;
        if (prior_reduction >= 2 && depth >= 2 && eval_sum > cfgmgr.lmr_v2_hindsight_margin)
            depth--;
    }

    // NonPV + TT-miss unconditional depth reduction. Looks like a
    // "shortcut to qsearch at depth 1/2" hack but is load-bearing:
    // instrumentation at startpos d12 showed ~12k fires at d0-2 and
    // ~1.5k at d3+. Two variants SPRT'd in May 2026 on top of 8306e70:
    //   A — remove entirely:  -9.0 ±21 Elo over 500 games, LLR -1.23.
    //   B — gate depth >= 4: -54.4 ±38 Elo at n=175, LLR -1.67, killed.
    // B confirms the shallow fires are providing real selectivity; the
    // deeper fires on their own are harmful. Don't "simplify" this
    // without fresh instrumentation finding a concrete bug.
    // UCI tt_miss_reduce / tt_miss_reduce_min_depth (default on, every depth).
    if (NT == NodeType::NonPV && !ss->tthit
        && cfgmgr.tt_miss_reduce && depth >= cfgmgr.tt_miss_reduce_min_depth)
        depth--;

    if (depth <= 0) {
        return qsearch<Us, NT != NodeType::NonPV ? NodeType::PV : NodeType::NonPV>(
            b, worker, ss, depth, alpha, beta
        );
    }
    tt::ttable.ds(tt::Transposition::DS_N, depth);

    // IIR: Internal Iterative Reductions. An expected cut node with no TT
    // move, or only an upper bound, has nothing to cut with; search it
    // shallower (two plies without a move, one with an upper-bound move).
    if (!cfgmgr.feature_iir) {
    } else if (cut_node
        && depth >= cfgmgr.iir_cut_depth
        && (!tt_move || tt::bound_of(tte->flag) == tt::type::UpperBound))
        depth -= 1 + !tt_move;
    else if (depth >= 3 && (cfgmgr.iir_tt_move ? !tt_move : !ss->tthit))
        depth--;

    tt::ttable.ds(tt::Transposition::DS_EV, depth);
    if (tt_move)
        tt::ttable.ds(tt::Transposition::DS_TTM, depth);
    if (improving)
        tt::ttable.ds(tt::Transposition::DS_IMP, depth);
    // razoring:
    if (cfgmgr.feature_razoring && depth < cfgmgr.razor_depth
    && (ss->eval - cfgmgr.razor_margin + (cfgmgr.razor_depth_factor * depth)) < alpha) {
        tt::ttable.ds(tt::Transposition::DS_RAZOR, depth);
        return qsearch<Us, NodeType::NonPV>(b, worker, ss, depth, alpha, beta);
    }

    // Reverse futility pruning: the static eval is so far above beta that a
    // shallow search is not expected to bring it back down.
    //   - Not in PV nodes, where the exact value matters.
    //   - Not inside a singular verification search: that search asks
    //     whether any move other than the TT move reaches singular_beta, and
    //     a static cutoff would answer for the excluded move itself.
    //   - Not when eval or beta is a mate or tablebase score; those are not
    //     static evaluations.
    // Fail-soft like the rest of negamax: return a value between eval and
    // beta instead of beta itself.
    static constexpr int rfp_score_limit = static_cast<int>(Value::tb_win_in_max_ply) - MAX_PLY;
    if (!pv_node
        && ss->excluded_move == Move{}
        && cfgmgr.feature_rfp
        && depth < cfgmgr.rfp_depth
        && std::abs(static_cast<int>(beta)) < rfp_score_limit
        && std::abs(static_cast<int>(ss->eval)) < rfp_score_limit
        && !(cfgmgr.rfp_skip_ttpv && ss->ttPv)
        && !(cfgmgr.rfp_skip_tt_quiet && tt_move && tt_move.dst_piece() == no_piece_type)
        && ((ss->eval >= beta ? tt::ttable.ds(tt::Transposition::DS_RFPE, depth) : void()), true)
        && ss->eval - rfp_margin(depth, ss->tthit) + cfgmgr.rfp_improving * improving >= beta) {
        tt::ttable.ds(tt::Transposition::DS_RFP, depth);
        const auto rfp_value = static_cast<Value>((cfgmgr.rfp_beta_weight * static_cast<int>(beta)
                                   + (1024 - cfgmgr.rfp_beta_weight) * static_cast<int>(ss->eval)) / 1024);
        // UCI tt_store_prune: leave an entry for the pruned node.
        if (cfgmgr.tt_store_prune && !ss->tthit && !thread::pool.stop.load(std::memory_order_relaxed))
            tt::ttable.store(b.hash, Move{}, tt::value_to(rfp_value, ss->ply), tt::type::LowerBound, depth);
        return rfp_value;
    }

    // todo: futility pruning

    { // null move search
        if ((si.nodes & 1023U) == 0 && worker.time_expired())
            return Value::draw;

        const bool have_big_pieces = static_cast<bool>(
            b.pt_bb[Us][knight]
          | b.pt_bb[Us][bishop]
          | b.pt_bb[Us][rook]
          | b.pt_bb[Us][queen]
        );
        const bool tt_rules_out_nmp = ss->tthit
            && tt_value != Value::none
            && (tt::bound_of(tte->flag) & tt::type::UpperBound)
            && tt_value < beta;

        if (cfgmgr.feature_nmp && have_big_pieces
            && depth >= 3
            && ss->eval >= beta
            && (ss-1)->move != Move{}
            && ss->excluded_move == Move{}
            && !tt_rules_out_nmp
            && std::abs(beta) < Constexpr::mate_value - MAX_PLY) {

            int R = cfgmgr.nmp_base
                  + std::min(4, depth / cfgmgr.nmp_depth_div)
                  + std::min(Value(3), (ss->eval - beta) / cfgmgr.nmp_eval_div);
            if (depth - R <= 0)
                tt::ttable.ds(tt::Transposition::DS_Q, depth);
            worker.si.nnue.push(b);
            if (cfgmgr.ss_move_fix)
                ss->move = Move{};
            apply_null_move<Us>(b);
            auto nullscore = -negamax<Them, NodeType::NonPV>(depth -R, worker, ss + 1, -beta, -beta + 1, !cut_node);
            ss->move = Move{};
            revert_null_move<Us>(b);
            worker.si.nnue.pop();

            if (nullscore >= beta) {
                // Unproven mate scores from the reduced null search are
                // clamped to beta; otherwise fail-soft.
                if (nullscore >= (Constexpr::mate_value - MAX_PLY))
                    nullscore = beta;
                // UCI tt_store_prune: leave an entry for the pruned node.
                if (cfgmgr.tt_store_prune && ss->excluded_move == Move{}
                    && !thread::pool.stop.load(std::memory_order_relaxed))
                    tt::ttable.store(b.hash, Move{}, tt::value_to(nullscore, ss->ply), tt::type::LowerBound, depth);
                tt::ttable.ds(tt::Transposition::DS_NMP, depth);
                return nullscore;
            }
        }
    }

    { // probcut
        const Value probcut_margin = static_cast<Value>(cfgmgr.probcut_margin);
        const int probcut_reduction = cfgmgr.probcut_reduction;
        const Value probcut_beta = beta + probcut_margin;

        if (NT == NodeType::NonPV
            && cfgmgr.feature_probcut
            && depth >= 5
            && !ss->in_check
            // The excluded (TT) move is a tactical move candidate here,
            // so probcut inside a singular verification could "refute"
            // the position with the very move being verified.
            && ss->excluded_move == Move{}
            && ss->eval + probcut_margin >= beta
            && std::abs(beta) < Constexpr::mate_value - MAX_PLY) {
            Movelist probcut_lm;
            generate_legal_tactical_moves<Us>(b, probcut_lm);
            PrioritizedMoves probcut_mp;
            prioritize_moves<Us, QSEARCH>(
                probcut_mp, worker, probcut_lm, tt_move);

            while (const auto move = probcut_mp.next()) {
                if ((si.nodes & 1023U) == 0 && worker.time_expired())
                    return Value::draw;

                si.nodes++;
                if (cfgmgr.ss_move_fix)
                    ss->move = move;
                apply_move<Us, true, true>(b, move, &worker.si.nnue);
                tt::ttable.prefetch(b.hash);
                Value probcut_value = -qsearch<Them, NodeType::NonPV>(
                    b, worker, ss + 1, 0, -probcut_beta, -probcut_beta + 1);

                if (probcut_value >= probcut_beta) {
                    probcut_value = -negamax<Them, NodeType::NonPV>(
                        depth - probcut_reduction,
                        worker,
                        ss + 1,
                        -probcut_beta,
                        -probcut_beta + 1,
                        !cut_node);
                }

                revert_move<Us, true, true>(b, &worker.si.nnue);
                if (thread::pool.stop.load(std::memory_order_relaxed))
                    return Value::draw;

                if (probcut_value >= probcut_beta) {
                    // Remember the refuting capture so a revisit cuts on
                    // the TT instead of re-running the verification
                    // search. The verification ran at depth-4, so the
                    // bound is good for depth-3.
                    tt::ttable.store(
                        b.hash,
                        move,
                        tt::value_to(probcut_value, ss->ply),
                        tt::type::LowerBound,
                        depth - probcut_reduction + 1
                    );
                    tt::ttable.ds(tt::Transposition::DS_PROBCUT, depth);
                    return probcut_value;
                }
            }
        }
    }

moves_loop:
    tt::ttable.ds(tt::Transposition::DS_LOOP, depth);
    if (ss->tthit)
        tt::ttable.ds(tt::Transposition::DS_LOOP_HIT, depth);
    if (tt_move)
        tt::ttable.ds(tt::Transposition::DS_LOOP_TTM, depth);
    Movelist lm;
    if constexpr (NT == NodeType::Root) {
        if (!si.searchmoves.empty())
            lm = si.searchmoves;
        else if (!worker.root_moves.empty())
            lm = worker.root_moves;
        else
            generate_legal_moves<Us>(b, lm);
    } else {
        generate_legal_moves<Us>(b, lm);
    }
    if (lm.empty()) {
        if (ss->in_check)
            return mated_in(ss->ply);
        return Value::draw;
    }

    const Move prev_move = (ss-1)->move;
    const Move cm = prev_move ? worker.countermove[Us][prev_move.src_sq()][prev_move.dst_sq()] : Move{};
    const Worker::CmhPieceTable * cmh_slice = prev_move
        ? &worker.cmh[Us][static_cast<size_t>(prev_move.src_piece())][prev_move.dst_sq()]
        : nullptr;
    const Move followup_move = (ss-2)->move;
    const Worker::CmhPieceTable * fmh_slice = followup_move
        ? &worker.fmh[Us][static_cast<size_t>(followup_move.src_piece())][followup_move.dst_sq()]
        : nullptr;
    // Continuation history from 3, 4 and 6 plies back (off unless weighted):
    // ply 3 is an opponent move like ply 1 (counter-move table), plies 4 and
    // 6 are our own moves like ply 2 (follow-up table).
    DeepConthist deep {};
    {
        const int weights[3] = { cfgmgr.cont_hist_ply3, cfgmgr.cont_hist_ply4, cfgmgr.cont_hist_ply6 };
        const int plies[3] = { 3, 4, 6 };
        for (int i = 0; i < 3; i++) {
            const Move m = weights[i] ? (ss - plies[i])->move : Move{};
            if (!m)
                continue;
            auto & table = plies[i] == 3 ? worker.cmh : worker.fmh;
            deep.slice[i] = &table[Us][static_cast<size_t>(m.src_piece())][m.dst_sq()];
            deep.weight[i] = weights[i];
        }
    }
    PrioritizedMoves mp;
    prioritize_moves<Us, ABSEARCH>(mp, worker, lm, tt_move, ss->killers, cm, cmh_slice, fmh_slice, &deep, &node_hist);
    // Quiet history of a move as LMR, futility and the late-cutoff counters
    // read it: main + counter-move + follow-up (+ pawn structure).
    const auto quiet_history = [&](Move move) {
        int h = worker.history[Us][move.src_sq()][move.dst_sq()];
        if (cmh_slice)
            h += (*cmh_slice)[static_cast<size_t>(move.src_piece())][move.dst_sq()];
        if (fmh_slice)
            h += (*fmh_slice)[static_cast<size_t>(move.src_piece())][move.dst_sq()];
        return h + node_hist.pawn_score(move);
    };
    hist_v2::Tried quiets_tried, captures_tried;
    if (tt_move)
        tt::ttable.ttmove_nodes++;

    // UCI ml_v2: move-loop pruning state. Once enough moves are tried the
    // remaining quiets are passed over unsearched and uncounted (never in
    // check); a side with only king and pawns is not pruned at all.
    const bool ml_v2 = cfgmgr.ml_v2 != 0;
    const bool ml_has_pieces = (b.pt_bb[Us][knight] | b.pt_bb[Us][bishop]
                              | b.pt_bb[Us][rook] | b.pt_bb[Us][queen]) != 0;
    bool skip_quiets = false;

    // UCI ml_v2: whether to pass over `move` unsearched (the gate, non-root
    // with pieces and a non-losing best value, is checked by the caller).
    // Captures, promotions and checks are judged on material: futility of
    // the victim against alpha, then SEE against a depth- and
    // history-scaled loss. Other quiets are judged on history: very bad
    // continuation history prunes outright, then history moves the reduced
    // depth that sizes a futility margin and an allowed SEE loss. May set
    // skip_quiets, which passes over every later quiet.
    const auto ml_prune_move = [&](Move move, bool is_quiet, bool is_capture) -> bool {
        if (!ss->in_check
            && ss->move_count >= (cfgmgr.ml_lmp_base + depth * depth) / (2 - improving))
            skip_quiets = true;

        const int table_r = lmr_reductions[std::min(depth, MAX_PLY - 1)][std::min(ss->move_count, MAX_MOVES - 1)];
        const int r1024 = table_r * (1024 + cfgmgr.ml_rd_noimp * !improving)
                        + cfgmgr.ml_rd_ttpv * ss->ttPv
                        - cfgmgr.ml_rd_pv * pv_node;
        int reduced = depth - 1 - r1024 / 1024;
        const bool gives_check = move_gives_check<Us>(b, &worker.si.nnue, move);

        if (!is_quiet || gives_check) {
            const PieceType victim = move.dst_piece();
            const int cap_hist = is_capture
                ? worker.capture_history[Us][static_cast<size_t>(move.src_piece())][move.dst_sq()]
                                        [static_cast<size_t>(victim)]
                : 0;
            // In check the node has no static eval; the one two plies up
            // stands in for it.
            const Value fut_eval = ss->in_check ? (ss - 2)->static_eval : ss->static_eval;
            if (!gives_check && reduced < cfgmgr.ml_cfut_depth && fut_eval != Value::none) {
                const int fut_value = static_cast<int>(fut_eval) + cfgmgr.ml_cfut_base
                    + cfgmgr.ml_cfut_mult * reduced + ml_eval_piece_value(victim)
                    + cap_hist * cfgmgr.ml_cfut_hist / 1024;
                if (fut_value <= alpha) {
                    tt::ttable.ds(tt::Transposition::DS_FUT, depth);
                    return true;
                }
            }
            // Moving our last piece while behind: keep even a losing exchange.
            const PieceType mover = move.src_piece();
            const bool last_piece = mover != pawn && mover != king
                && count_bits(b.pt_bb[Us][knight] | b.pt_bb[Us][bishop]
                          | b.pt_bb[Us][rook] | b.pt_bb[Us][queen]) == 1;
            const int see_margin = cfgmgr.ml_csee_mult * depth + cap_hist * cfgmgr.ml_csee_hist / 1024;
            if ((alpha >= Value::draw || !last_piece) && !see_ge<Us, true>(b, move, -see_margin)) {
                tt::ttable.ds(tt::Transposition::DS_SEE, depth);
                return true;
            }
            return false;
        }

        if (cfgmgr.ml_pv_guard && pv_node && ss->on_prev_pv)
            return false;

        // Continuation history in Enyo's units, the pawn table at its
        // smaller share of Stockfish's range.
        int hist = 0;
        if (cmh_slice)
            hist += (*cmh_slice)[static_cast<size_t>(move.src_piece())][move.dst_sq()];
        if (fmh_slice)
            hist += (*fmh_slice)[static_cast<size_t>(move.src_piece())][move.dst_sq()];
        if (node_hist.pawn)
            hist += (*node_hist.pawn)[static_cast<size_t>(move.src_piece())][move.dst_sq()] * cfgmgr.ml_pawn_w / 100;
        if (hist < -cfgmgr.ml_cont_prune * depth) {
            tt::ttable.ds(tt::Transposition::DS_HIST, depth);
            return true;
        }

        hist += worker.history[Us][move.src_sq()][move.dst_sq()] * cfgmgr.ml_main_w / 100;
        reduced += hist / ml_history_divisor(depth);

        if (!ss->in_check && reduced < cfgmgr.ml_fut_depth && ss->static_eval != Value::none) {
            const int fut_value = static_cast<int>(ss->static_eval) + cfgmgr.ml_fut_base
                + cfgmgr.ml_fut_mult * reduced + cfgmgr.ml_fut_above * (ss->static_eval > alpha);
            if (fut_value <= alpha) {
                constexpr int decisive = Constexpr::mate_value - MAX_PLY;
                if (best_value <= fut_value && std::abs(best_value) < decisive && fut_value < decisive)
                    best_value = static_cast<Value>(fut_value);
                tt::ttable.ds(tt::Transposition::DS_FUT, depth);
                return true;
            }
        }

        reduced = std::max(reduced, 0);
        if (!see_ge<Us, true>(b, move, -cfgmgr.ml_see_quiet * reduced * reduced)) {
            tt::ttable.ds(tt::Transposition::DS_SEE, depth);
            return true;
        }
        return false;
    };

    bool do_fullsearch = false;
    ss->move_count = 0;

    // Learn the eval's systematic error for this pawn structure from the
    // search result. Skip when the bound direction cannot say anything
    // about the static eval, when a tactical best move explains the gap,
    // or near mate/TB scores.
    const auto update_corr_history = [&](Value best) {
        if (ss->in_check
            || ss->excluded_move != Move{}
            || ss->static_eval == Value::none
            || std::abs(static_cast<int>(best)) >= Value::mate_in_max_ply)
            return;
        // A tactical best move explains the eval gap; nothing to learn.
        if (best_move && (best_move.dst_piece() != no_piece_type
                       || (best_move.flags() & Move::Flags::promote) != 0))
            return;
        // Bound direction must be able to say something about the eval:
        // a fail-high at or below static eval / a fail-low at or above it
        // only bounds the score on the side the eval already satisfies.
        if (best >= beta && best <= ss->static_eval)
            return;
        if (!best_move && best >= ss->static_eval)
            return;
        const int bonus = std::clamp(
            (static_cast<int>(best) - static_cast<int>(ss->static_eval)) * depth / cfgmgr.corr_bonus_div,
            -256, 256);
        update_history_score(worker.pawn_corr_history[Us][corr_idx.pawn], bonus);
        for (const Color c : {white, black})
            update_history_score(
                worker.nonpawn_corr_history[Us][c][corr_idx.nonpawn[c]], bonus);
        if (corr_idx.prev_move)
            update_history_score(
                worker.cont_corr_history[Us][static_cast<size_t>(corr_idx.prev_move.src_piece())]
                    [corr_idx.prev_move.dst_sq()],
                bonus);
    };

    while (const auto move = mp.next()) {
        // Inside a singular verification search: the whole point is to ask
        // "how good is this position without the TT move?".
        if (move == ss->excluded_move)
            continue;

        const bool is_quiet = move.dst_piece() == no_piece_type && move.flags() != Move::Flags::promote;
        const bool is_capture = move.dst_piece() != no_piece_type;

        if (skip_quiets && is_quiet)
            continue;

        if ((si.nodes & 1023U) == 0 && worker.time_expired()) {
            return Value::draw;
        }

        ss->move = move;
        ss->move_count++;

        // Lazy: move_gives_check does a full apply+revert; only pay for it
        // after all cheaper pruning conditions have already been satisfied.
        // is_quiet is baked in so captures short-circuit without evaluation.
        bool pqc_computed = false, pqc_value = false;
        const auto protect_quiet_check = [&]() -> bool {
            if (!pqc_computed) {
                pqc_computed = true;
                pqc_value = is_quiet
                    && low_material_check_net<Us>(b)
                    && move_gives_check<Us>(b, &worker.si.nnue, move);
            }
            return pqc_value;
        };

        // Depth the move would get after LMR (Stockfish's lmrDepth), for the
        // futility_lmr shape.
        const int lmr_depth = depth - 1
            - lmr_reductions[std::min(depth, MAX_PLY - 1)][std::min(ss->move_count, MAX_MOVES - 1)];

        // Futility pruning: skip quiet moves at shallow depth when static
        // eval plus a depth-scaled margin is still below alpha.
        if (!ml_v2
            && !pv_node
            && !ss->in_check
            && is_quiet
            && cfgmgr.feature_futility
            && ss->move_count > 1
            && ss->eval != Value::none
            && std::abs(alpha) < Constexpr::mate_value - MAX_PLY) {
            int fut_depth = depth;
            bool in_range = depth <= cfgmgr.futility_depth;
            if (cfgmgr.futility_lmr) {
                fut_depth = lmr_depth;
                if (cfgmgr.futility_hist_div > 0)
                    fut_depth += quiet_history(move) / cfgmgr.futility_hist_div;
                in_range = fut_depth < cfgmgr.futility_depth;
            }
            const int fut_value = static_cast<int>(ss->eval) + cfgmgr.futility_base
                + cfgmgr.futility_above_alpha * (ss->eval > alpha)
                + cfgmgr.futility_margin * fut_depth;
            if (in_range && fut_value <= alpha && !protect_quiet_check()) {
                if (cfgmgr.futility_best_value && fut_value > best_value
                    && std::abs(fut_value) < Constexpr::mate_value - MAX_PLY)
                    best_value = static_cast<Value>(fut_value);
                tt::ttable.ds(tt::Transposition::DS_FUT, depth);
                continue;
            }
        }

        // LMP: Late Move Pruning
        const bool lmp_sf_here = cfgmgr.lmp_sf && depth >= cfgmgr.lmp_sf_min_depth;
        if (!ml_v2
            && !pv_node
            && !ss->in_check
            && is_quiet
            && cfgmgr.feature_lmp
            && depth <= (lmp_sf_here ? cfgmgr.lmp_sf_depth : cfgmgr.lmp_depth)
            && best_value > -Constexpr::mate_value + MAX_PLY
            // UCI lmp_sf: Stockfish's count, move_count >= (lmp_sf_base + d^2) / (2 - improving),
            // from lmp_sf_min_depth on (Enyo's count below it).
            && (lmp_sf_here
                ? ss->move_count >= (cfgmgr.lmp_sf_base + depth * depth) / (2 - improving)
                : ss->move_count > (improving
                    ? cfgmgr.lmp_improving_base + depth * depth
                    : cfgmgr.lmp_base + depth * depth))
            && !protect_quiet_check()) {
            tt::ttable.ds(tt::Transposition::DS_LMP, depth);
            continue;
        }

        // History pruning: at shallow depth, skip quiets the continuation
        // histories actively hate. Complements LMP, which counts moves
        // but ignores their quality.
        if (!ml_v2
            && !pv_node
            && !ss->in_check
            && is_quiet
            && depth <= 4
            && ss->move_count > 1
            && best_value > -Constexpr::mate_value + MAX_PLY
            && (cmh_slice || fmh_slice)) {
            int ch = 0;
            if (cmh_slice)
                ch += (*cmh_slice)[static_cast<size_t>(move.src_piece())][move.dst_sq()];
            if (fmh_slice)
                ch += (*fmh_slice)[static_cast<size_t>(move.src_piece())][move.dst_sq()];
            ch += node_hist.pawn_score(move);
            if (cfgmgr.feature_hist_prune && ch < -cfgmgr.hist_prune_mult * depth && !protect_quiet_check()) {
                tt::ttable.ds(tt::Transposition::DS_HIST, depth);
                continue;
            }
        }

        // SEE pruning: at shallow depth, skip captures that lose more
        // material than a depth-scaled bound. Move ordering already
        // banishes SEE-losing captures to the bottom band; this skips
        // their subtrees entirely instead of merely searching them last.
        // (Quiets can't be SEE-pruned here: see_ge on a non-capture is
        // `threshold <= 0` — it never evaluates the moved piece hanging.)
        // Checking captures are exempt: a sacrifice that gives check can
        // be the start of a forcing line SEE cannot see. The gives-check
        // probe does a full make/unmake, so it runs last, only on moves
        // every other clause already agreed to prune.
        if (!ml_v2
            && !pv_node
            && !ss->in_check
            && is_capture
            && cfgmgr.feature_see_prune
            && depth <= cfgmgr.see_prune_depth
            && ss->move_count > 1
            && best_value > -Constexpr::mate_value + MAX_PLY
            && !see_ge<Us>(b, move, -cfgmgr.see_prune_margin * depth)
            && !move_gives_check<Us>(b, &worker.si.nnue, move)) {
            tt::ttable.ds(tt::Transposition::DS_SEE, depth);
            continue;
        }

        if (ml_v2 && NT != NodeType::Root && ml_has_pieces
            && best_value > -Constexpr::mate_value + MAX_PLY
            && ml_prune_move(move, is_quiet, is_capture)) {
            continue;
        }

        // Singular extension: if the TT move's stored lower bound is well
        // above what every other move can reach (verified by a reduced
        // search of this same position with the TT move excluded), the
        // move is forced-ish — search it one ply deeper. If instead the
        // verification proves another move also beats beta, two moves
        // refute this node: fail high without searching further (multicut).
        int extension = 0;
        bool se_depth_bump = false;
        if (NT != NodeType::Root
            && cfgmgr.feature_singular
            && depth >= cfgmgr.se_depth + (cfgmgr.se_sf ? static_cast<int>(ss->ttPv) : 0)
            && move == tt_move
            // An extended TT move searches at new_depth == depth, so a
            // chain of singular nodes never loses depth; without a ply
            // cap the chain only terminates at MAX_PLY (observed: 10x
            // test-suite wall time). Cap extensions to twice the current
            // iteration depth, as Stockfish does.
            && ss->ply < 2 * si.depth
            && ss->excluded_move == Move{}
            && ss->tthit
            && tt_value != Value::none
            && std::abs(tt_value) < Constexpr::mate_value - 2 * MAX_PLY
            && !is_tablebase_tt_value(tt_value)
            && (tt::bound_of(tte->flag) & tt::type::LowerBound)
            && tte->depth >= depth - (cfgmgr.se_sf ? 3 : cfgmgr.se_entry_slack)) {

            const int margin_mult = cfgmgr.se_margin_mult
                + ((ss->ttPv && !pv_node) ? cfgmgr.se_margin_ttpv : 0);
            // UCI se_sf: Stockfish 19's margin (59 + 66 * ttPv-not-PV) * depth / 63, in Enyo units.
            const auto singular_beta = cfgmgr.se_sf
                ? static_cast<Value>(static_cast<int>(tt_value)
                      - (28 + 32 * (ss->ttPv && !pv_node)) * depth / 63)
                : static_cast<Value>(static_cast<int>(tt_value) - margin_mult * depth);
            const int singular_depth = (depth - 1) / 2;
            // The verification runs on this same stack frame; save the
            // move-loop state it will clobber.
            const int saved_move_count = ss->move_count;

            ss->excluded_move = move;
            const Value singular_value = negamax<Us, NodeType::NonPV>(
                singular_depth, worker, ss, singular_beta - 1, singular_beta, cut_node);
            ss->excluded_move = Move{};
            ss->move_count = saved_move_count;
            ss->move = move;

            if (worker.time_expired())
                return Value::draw;

            if (cfgmgr.se_sf && singular_value < singular_beta) {
                // Stockfish 19: 1 + double + triple (margins in Enyo units), and the node's
                // own depth grows by one.
                const bool tt_capture = tt_move.dst_piece() != no_piece_type;
                const bool beyond_root_depth = ss->ply > si.depth;
                const int double_margin = -1 + 98 * pv_node - 73 * !tt_capture - 18 * beyond_root_depth;
                const int triple_margin = 34 + 134 * pv_node - 90 * !tt_capture + 39 * ss->ttPv
                                        - 21 * beyond_root_depth;
                extension = 1 + (singular_value < singular_beta - double_margin)
                              + (singular_value < singular_beta - triple_margin);
                se_depth_bump = true;
            } else if (cfgmgr.se_sf && singular_value >= beta
                       && std::abs(static_cast<int>(singular_value)) < Constexpr::mate_value - MAX_PLY) {
                return singular_value;
            } else if (cfgmgr.se_sf) {
                if (tt_value >= beta || cut_node)
                    extension = -3;
            } else if (singular_value < singular_beta) {
                extension = 1;
                // Double extension: every alternative missed the window
                // by a wide margin, so the TT move is not merely best but
                // the only move. Extending +2 grows depth along the path;
                // the per-path doubleExtensions cap bounds the growth on
                // top of the global ply < 2 * si.depth cap.
                if (!pv_node
                    && singular_value < singular_beta - static_cast<Value>(cfgmgr.se_double_margin)
                    && (ss - 1)->doubleExtensions <= cfgmgr.se_double_cap) {
                    extension = 2;
                    if (cfgmgr.se_triple_margin > 0
                        && singular_value < singular_beta - static_cast<Value>(cfgmgr.se_triple_margin))
                        extension = 3;
                }
            } else if (singular_beta >= beta) {
                return singular_beta;
            } else if (tt_value >= beta) {
                // Not singular and the TT bound already beats beta: some
                // alternative also reaches singular_beta, so this node is
                // very likely to fail high regardless — search the TT
                // move shallower rather than deeper (negative extension).
                extension = -1;
            } else if (cut_node) {
                // Not singular and the TT bound is below beta, but this
                // node is expected to fail high: some other move likely
                // does it, so give the TT move less depth.
                extension = -cfgmgr.se_cut_node_reduction;
            }
        }
        ss->doubleExtensions = (ss - 1)->doubleExtensions + (extension >= 2);
        int new_depth = depth -1 + extension;
        // Stockfish raises the node's depth after a singular extension; the TT move's own
        // new depth above is computed from the old depth.
        if (se_depth_bump)
            depth++;
        tt::ttable.ds(tt::Transposition::DS_SEARCHED, depth);
        if (extension > 0)
            tt::ttable.ds(tt::Transposition::DS_EXT, depth, static_cast<uint64_t>(extension));

        // Snapshot for node-fraction time management: nodes spent in this
        // root move's whole subtree (LMR + any re-search) get attributed to
        // it below, regardless of which of the branches under "make move"
        // actually ran.
        const uint64_t root_nodes_before = si.nodes;

        // Ensure protect_quiet_check is evaluated against the pre-move board;
        // it may be needed in LMR below (after apply_move where b is the child).
        if (is_quiet) protect_quiet_check();

        // Combined history of this move (hist_update_v2, hist_lmr_stat), in
        // Stockfish's statScore units when the tables follow hist_update_v2:
        // continuation entries count twice, a capture by victim value and
        // capture history.
        // UCI lmr_v2 supersedes it with Stockfish's weights, each table entry
        // scaled to Stockfish's range; a queen promotion counts as a capture.
        const bool v2_capture = is_capture
            || ((move.flags() & Move::Flags::promote) && move.promo_piece() == queen);
        if (lmr_v2) {
            if (v2_capture) {
                ss->stat_score = ml_eval_piece_value(move.dst_piece()) * cfgmgr.lmr_v2_stat_victim / 100
                    + worker.capture_history[Us][static_cast<size_t>(move.src_piece())][move.dst_sq()]
                                            [static_cast<size_t>(move.dst_piece())]
                          * cfgmgr.lmr_v2_stat_caphist / 1024;
            } else {
                int stat = (worker.history[Us][move.src_sq()][move.dst_sq()] + node_hist.pawn_score(move))
                         * cfgmgr.lmr_v2_stat_main;
                if (cmh_slice)
                    stat += (*cmh_slice)[static_cast<size_t>(move.src_piece())][move.dst_sq()] * cfgmgr.lmr_v2_stat_cmh;
                if (fmh_slice)
                    stat += (*fmh_slice)[static_cast<size_t>(move.src_piece())][move.dst_sq()] * cfgmgr.lmr_v2_stat_fmh;
                ss->stat_score = stat / 1024;
            }
        } else if (hist_v2 || cfgmgr.hist_lmr_stat) {
            if (is_quiet) {
                int stat = worker.history[Us][move.src_sq()][move.dst_sq()] + node_hist.pawn_score(move);
                if (cmh_slice)
                    stat += 2 * (*cmh_slice)[static_cast<size_t>(move.src_piece())][move.dst_sq()];
                if (fmh_slice)
                    stat += 2 * (*fmh_slice)[static_cast<size_t>(move.src_piece())][move.dst_sq()];
                ss->stat_score = stat;
            } else if (is_capture) {
                ss->stat_score = 14 * piece_value(move.dst_piece())
                    + 2 * worker.capture_history[Us][static_cast<size_t>(move.src_piece())][move.dst_sq()]
                                                [static_cast<size_t>(move.dst_piece())] / 3;
            } else {
                ss->stat_score = 0;
            }
        }

        // make move. Count the node here, as Stockfish does, not when the
        // move is picked: a move the pruning above skips is never searched,
        // and counting it made "go nodes" and nps cover ~20% fewer real nodes.
        si.nodes++;
        apply_move<Us, true, true>(b, move, &worker.si.nnue);
        tt::ttable.prefetch(b.hash);
        bool child_pv_valid = false;
        bool reduced_fail_high = false;

        // A root move that immediately creates a claimable repetition is a
        // voluntary draw. If the root static eval is not worse, treat that
        // draw as slightly worse than continuing play so Enyo does not pick
        // threefolds as equal-score tie breaks.
        const bool root_repetition =
            NT == NodeType::Root
            && cfgmgr.root_repetition_contempt > 0
            && ss->eval >= Value::draw
            && is_repetition_draw(b, ss->ply + 1);
        if (root_repetition) {
            worker.pvline.setlen(ss->ply + 1);
            value = static_cast<Value>(-cfgmgr.root_repetition_contempt);
        } else {
            // LMR: Late Move Reductions
            if (lmr_v2) {
                // UCI lmr_v2: Stockfish-style reductions in 1024ths of a ply.
                // A null-window search of a move after the first is reduced
                // from depth 2; one that beats alpha is searched again at
                // full depth, a ply deeper or shallower by how far it beat
                // the best value. An unreduced null-window search loses up to
                // two plies when its reduction would have been large; PV
                // nodes then search the first move and any move above alpha
                // with the full window.
                const auto & cfg = cfgmgr;
                const int window = static_cast<int>(beta) - static_cast<int>(alpha);
                // The window against the root's, both in Stockfish units; a
                // null window is 1 in either.
                const int window_sf = window == 1 ? 1 : window * 208 / 100;
                const int root_window_sf = std::max(1, worker.root_delta * 208 / 100);
                // The move's own depth factor is the node's depth before a
                // singular extension raised it.
                const int base = lmr_v2_factor[std::min(depth - se_depth_bump, MAX_MOVES - 1)]
                               * lmr_v2_factor[std::min(ss->move_count, MAX_MOVES - 1)];
                int r = base + !improving * base * cfg.lmr_v2_noimp / 512
                      - window_sf * cfg.lmr_v2_window / root_window_sf + cfg.lmr_v2_base;

                const bool all_node = !pv_node && !cut_node;
                const bool tt_deep = ss->tthit && tte->depth >= depth;
                if (ss->ttPv) {
                    // A missing TT value counts as above alpha.
                    const bool tt_above_alpha = !ss->tthit || tt_value == Value::none || tt_value > alpha;
                    r -= cfg.lmr_v2_ttpv + cfg.lmr_v2_ttpv_pv * pv_node + cfg.lmr_v2_ttpv_alpha * tt_above_alpha
                       + tt_deep * (cfg.lmr_v2_ttpv_depth + cfg.lmr_v2_ttpv_cut * cut_node);
                }
                r -= ss->move_count * cfg.lmr_v2_movecount;
                r -= std::abs(corr_value) * cfg.lmr_v2_corr / 100;
                if (cut_node)
                    r += cfg.lmr_v2_cut + cfg.lmr_v2_cut_nott * !tt_move;
                if (tt_move && (tt_move.dst_piece() != no_piece_type
                                || ((tt_move.flags() & Move::Flags::promote) && tt_move.promo_piece() == queen)))
                    r += cfg.lmr_v2_ttcapture;
                // Children of this node and its earlier siblings that failed
                // high: their moves keep getting refuted.
                if ((ss + 1)->cutoffCnt > 1)
                    r += cfg.lmr_v2_cutoff + cfg.lmr_v2_cutoff2 * ((ss + 1)->cutoffCnt > 2)
                       + cfg.lmr_v2_cutoff_all * all_node;
                else if (move == tt_move)
                    r -= cfg.lmr_v2_ttmove;
                r -= ss->stat_score * cfg.lmr_v2_stat / 4096;
                // A quiet far below alpha is reduced more, one near or above
                // it less. In check the eval two plies up stands in.
                constexpr int decisive = static_cast<int>(Value::tb_win_in_max_ply);
                if (!v2_capture && std::abs(static_cast<int>(alpha)) < decisive) {
                    const Value gap_eval = ss->in_check ? (ss - 2)->static_eval : ss->eval;
                    r += gap_eval == Value::none
                        ? -cfg.lmr_v2_gap_lo
                        : std::clamp((static_cast<int>(alpha) - static_cast<int>(gap_eval)) * cfg.lmr_v2_gap / 100,
                                     -cfg.lmr_v2_gap_lo, cfg.lmr_v2_gap_hi);
                }
                if (all_node)
                    r += r * cfg.lmr_v2_allnode / (256 * depth + 268);

                if (depth >= 2 && ss->move_count > 1) {
                    const int reduced = std::clamp(new_depth - r / 1024, 1, std::max(1, new_depth + 2)) + pv_node;
                    if (reduced < new_depth) {
                        tt::ttable.ds(tt::Transposition::DS_LMR, depth);
                        tt::ttable.ds(tt::Transposition::DS_RSUM, depth, static_cast<uint64_t>(new_depth - reduced));
                    }
                    if (worker.time_expired()) {
                        revert_move<Us, true, true>(b, &worker.si.nnue);
                        return Value::draw;
                    }
                    ss->reduction = new_depth - reduced;
                    value = -negamax<Them, NodeType::NonPV>(reduced, worker, ss + 1, -alpha - 1, -alpha, true);
                    ss->reduction = 0;
                    reduced_fail_high = value > alpha;
                    if (reduced_fail_high) {
                        const int v = static_cast<int>(value);
                        const int best = static_cast<int>(best_value);
                        new_depth += (reduced < new_depth && v > best + cfg.lmr_v2_deeper)
                                   - (v < best + cfg.lmr_v2_shallower);
                        if (new_depth > reduced) {
                            if (worker.time_expired()) {
                                revert_move<Us, true, true>(b, &worker.si.nnue);
                                return Value::draw;
                            }
                            value = -negamax<Them, NodeType::NonPV>(new_depth, worker, ss + 1, -alpha - 1, -alpha,
                                                                     !cut_node);
                        }
                    }
                } else if (!pv_node || ss->move_count > 1) {
                    if (!tt_move)
                        r += cfg.lmr_v2_nott;
                    if (worker.time_expired()) {
                        revert_move<Us, true, true>(b, &worker.si.nnue);
                        return Value::draw;
                    }
                    const int full_depth = new_depth - (r > cfg.lmr_v2_full1) - (r > cfg.lmr_v2_full2 && new_depth > 2);
                    value = -negamax<Them, NodeType::NonPV>(full_depth, worker, ss + 1, -alpha - 1, -alpha, !cut_node);
                }

                if (pv_node && (ss->move_count == 1 || value > alpha)) {
                    // A TT move with a searched entry is not dropped into qsearch.
                    if (move == tt_move && ss->tthit
                        && ((tt_value != Value::none && std::abs(static_cast<int>(tt_value)) >= decisive
                             && tte->depth > 0)
                            || tte->depth > 1))
                        new_depth = std::max(new_depth, 1);
                    if (worker.time_expired()) {
                        revert_move<Us, true, true>(b, &worker.si.nnue);
                        return Value::draw;
                    }
                    value = -negamax<Them, NodeType::PV>(new_depth, worker, ss + 1, -beta, -alpha, false);
                    child_pv_valid = true;
                }
            } else if (cfgmgr.feature_lmr
                && depth >= cfgmgr.lmr_min_depth
                && !ss->in_check
                && !protect_quiet_check()
                && ss->move_count > cfgmgr.lmr_min_moves + cfgmgr.lmr_pv_extra * pv_node) {
                int R = lmr_reductions[depth][ss->move_count];

                R += !improving;
                // Several children already failed high: this node's moves
                // keep getting refuted, so late ones deserve less effort.
                R += (ss + 1)->cutoffCnt > cfgmgr.lmr_cutoff_cnt;
                R -= NT != NodeType::NonPV;
                R -= is_capture;
                // Less reduction at positions previously identified as on
                // a principal variation. ttPv flows: PV-node entries are
                // stored with the was_pv bit set, the probe surfaces it
                // into ss->ttPv, and we lighten LMR by one ply here.
                R -= ss->ttPv;
                // Expected cut node: one move should refute it, so late
                // moves get much less effort. Less so on a former PV
                // position whose TT entry is deep enough to trust.
                if (cut_node)
                    R += cfgmgr.lmr_cut_node
                       - (ss->ttPv && ss->tthit && tte->depth >= depth);
                if (cfgmgr.hist_lmr_stat) {
                    // Unclamped, rounded to the nearest ply: a move every
                    // table loves can be searched to full depth or beyond.
                    const int div = cfgmgr.hist_lmr_stat;
                    const int stat = ss->stat_score;
                    R -= (stat + (stat >= 0 ? div / 2 : -div / 2)) / div;
                } else if (is_quiet) {
                    // Full quiet-stat sum (butterfly + cmh + fmh), the same
                    // signals move ordering uses; divisor doubled since the
                    // sum spans up to 3x the single-table range.
                    R -= std::clamp(quiet_history(move) / (2 * cfgmgr.lmr_hist_div), -2, 2);
                }
                if constexpr (NT == NodeType::Root) {
                    const bool advanced_pawn_push =
                        move.src_piece() == pawn
                        && !(frtab[move.src_sq()][1] & (Us == white ? rank_2 : rank_7));
                    if (is_quiet && (move.src_piece() == queen || advanced_pawn_push))
                        R = std::min(R, 1);
                }
                R = std::clamp(new_depth - R, 1, new_depth + 1);
                // tt_stats: count real reductions only, as the Stockfish build does.
                if (R < new_depth) {
                    tt::ttable.ds(tt::Transposition::DS_LMR, depth);
                    tt::ttable.ds(tt::Transposition::DS_RSUM, depth, static_cast<uint64_t>(new_depth - R));
                }

                if (worker.time_expired()) {
                    revert_move<Us, true, true>(b, &worker.si.nnue);
                    return Value::draw;
                }

                value = -negamax<Them, NodeType::NonPV>(R, worker, ss + 1, -alpha -1, -alpha, true);

                do_fullsearch = value > alpha && R < new_depth;
                reduced_fail_high = value > alpha;
            } else {
                do_fullsearch = !pv_node || ss->move_count > 1;
            }

            if (!lmr_v2 && do_fullsearch) {
                if (worker.time_expired()) {
                    revert_move<Us, true, true>(b, &worker.si.nnue);
                    return Value::draw;
                }

                value = -negamax<Them, NodeType::NonPV>(new_depth, worker, ss + 1, -alpha -1, -alpha, !cut_node);
            }
            // A reduced search that beat alpha: the move is better than its
            // place in the list said.
            if (hist_v2 && reduced_fail_high)
                hist_v2::cont_update<Us>(worker, ss, move.src_piece(), move.dst_sq(), 1334);

            // PVS: Principal Variation Search
            if (!lmr_v2 && NT != NodeType::NonPV && ((value > alpha && value < beta) || ss->move_count == 1)) {
                if (worker.time_expired()) {
                    revert_move<Us, true, true>(b, &worker.si.nnue);
                    return Value::draw;
                }

                value = -negamax<Them, NodeType::PV>(new_depth, worker, ss + 1, -beta, -alpha, false);
                child_pv_valid = true;
            }
        }

        // revert move
        revert_move<Us, true, true>(b, &worker.si.nnue);
        // tt_stats: first searched move by type (TT move, capture/promotion, quiet).
        const int move_kind = (tt_move && move == tt_move) ? 0 : !is_quiet ? 1 : 2;
        if (ss->move_count == 1)
            tt::ttable.ds(tt::Transposition::DS_F_TT + move_kind, depth);
        if (thread::pool.stop.load(std::memory_order_relaxed))
            return Value::draw;

        if constexpr (NT == NodeType::Root) {
            worker.root_move_nodes[move.src_sq()][move.dst_sq()] += si.nodes - root_nodes_before;
            Value & average = worker.root_move_average[move.src_sq()][move.dst_sq()];
            average = average == Value::none ? value : static_cast<Value>((value + average) / 2);
        }

        if (value > best_value) {
            best_value = value;

            if (value > alpha) {
                alpha = value;
                best_move = move;

                worker.pvline.setmove(move, ss->ply, child_pv_valid);

                // Publish the best root move incrementally. If the ID loop
                // is interrupted mid-iteration (hard-time fires after some
                // root moves have completed but before aspiration_window
                // returns), the post-loop emission would otherwise find
                // worker.bestmove still at its default sentinel and fall
                // back to legal_fallback[0]. Keeping this tied to every
                // alpha-improvement guarantees the published move is one
                // search actually scored.
                if constexpr (NT == NodeType::Root) {
                    worker.bestmove = move;
                    worker.bestmove_scored = true;
                    worker.bestmove_lowerbound = value >= beta;
                    worker.bestmove_value = value;
                }

                if (value >= beta) {
                    tt::ttable.fh++;
                    tt::ttable.fh1 += ss->move_count == 1;
                    tt::ttable.fhidx += static_cast<uint64_t>(ss->move_count);
                    tt::ttable.ds(tt::Transposition::DS_FH, depth);
                    // tt_stats: a quiet cutoff so late that Stockfish's LMP count would have
                    // skipped it, by kind: killer/counter, quiet check, history >= 0, history < 0.
                    if (tt::ttable.ds_on && is_quiet && !ss->in_check
                        && ss->move_count >= (3 + depth * depth) / (2 - improving)) {
                        tt::ttable.ds(tt::Transposition::DS_LATE, depth);
                        // UCI late_dump N: print every Nth depth-1 late quiet cutoff (diagnostic).
                        if (cfgmgr.late_dump > 0 && depth == 1) {
                            static uint64_t late_seen = 0;
                            if (late_seen++ % static_cast<uint64_t>(cfgmgr.late_dump) == 0) {
                                std::string before;
                                for (int i = 0; i < ss->move_count - 1; ++i)
                                    before += std::format("{} ", mp[static_cast<size_t>(i)]);
                                std::print("info string latecut fen {} | prev {} | cut {} | before {}| beta {} eval {} static {}\n",
                                           get_fen(b), prev_move, move, before, static_cast<int>(beta),
                                           static_cast<int>(ss->eval), static_cast<int>(ss->static_eval));
                            }
                        }
                        for (int i = 0; i < ss->move_count - 1; ++i) {
                            const auto pm = mp[static_cast<size_t>(i)];
                            tt::ttable.ds(pm.dst_piece() != no_piece_type ? tt::Transposition::DS_LATE_PRECAP
                                                                         : tt::Transposition::DS_LATE_PREQ, depth);
                        }
                        const int h = quiet_history(move);
                        if (move == ss->killers[0] || move == ss->killers[1] || (cm && move == cm))
                            tt::ttable.ds(tt::Transposition::DS_LATE_KC, depth);
                        else if (move_gives_check<Us>(b, &worker.si.nnue, move))
                            tt::ttable.ds(tt::Transposition::DS_LATE_CHECK, depth);
                        else
                            tt::ttable.ds(h >= 0 ? tt::Transposition::DS_LATE_HPOS : tt::Transposition::DS_LATE_HNEG, depth);
                    }
                    // UCI hist_prior_refute: the opponent's early quiet move (tried first,
                    // or right after its TT move) was refuted: malus to its continuation entry.
                    if (!hist_v2 && cfgmgr.hist_prior_refute && prev_move
                        && prev_move.dst_piece() == no_piece_type && prev_move.flags() != Move::Flags::promote
                        && (ss - 1)->move_count == 1 + static_cast<int>((ss - 1)->tthit)) {
                        if (const Move m2 = (ss - 2)->move)
                            update_history_score(
                                worker.cmh[Them][static_cast<size_t>(m2.src_piece())][m2.dst_sq()]
                                    [static_cast<size_t>(prev_move.src_piece())][prev_move.dst_sq()],
                                -std::min(cfgmgr.hist_bonus_cap, depth * depth * cfgmgr.hist_bonus_scale)
                                    * cfgmgr.hist_prior_refute / 100);
                    }
                    tt::ttable.ds((ss->move_count == 1 ? tt::Transposition::DS_FC_TT : tt::Transposition::DS_LC_TT)
                                  + move_kind, depth);
                    if (tt_move && move == tt_move)
                        tt::ttable.ds(tt::Transposition::DS_TTMCUT, depth);
                    if (ss->move_count == 1)
                        tt::ttable.ds(tt::Transposition::DS_FH1, depth);
                    tt::ttable.ds(tt::Transposition::DS_FHIDX, depth, static_cast<uint64_t>(ss->move_count));
                    if (is_quiet) {
                        tt::ttable.ds(tt::Transposition::DS_QFH, depth);
                        tt::ttable.ds(tt::Transposition::DS_QFHIDX, depth, static_cast<uint64_t>(ss->move_count));
                    }
                    // UCI lmr_v2: a cutoff by a move extended twice or more is
                    // not counted, except at PV nodes.
                    ss->cutoffCnt += !lmr_v2 || extension < 2 || pv_node;
                    if (tt_move && move == tt_move)
                        tt::ttable.ttmove_best++;
                    const int bonus = std::min(
                        cfgmgr.hist_bonus_cap,
                        depth * depth * cfgmgr.hist_bonus_scale);
                    // UCI hist_bonus_lin: quiet bonus in Stockfish's shape, linear in depth
                    // plus a TT-move term (Stockfish's values x 2.28); default the d^2 bonus.
                    const int qbonus = cfgmgr.hist_bonus_lin
                        ? std::min(cfgmgr.hist_bonus_mult * depth - cfgmgr.hist_bonus_sub, cfgmgr.hist_bonus_lin_cap)
                              + cfgmgr.hist_bonus_tt * (tt_move && move == tt_move)
                        : bonus;
                    if (is_quiet) {
                        if (move != ss->killers[0]) {
                            ss->killers[1] = ss->killers[0];
                            ss->killers[0] = move;
                        }

                        if (prev_move != Move{}) {
                            worker.countermove[Us][prev_move.src_sq()][prev_move.dst_sq()] = move;
                        }
                    }
                    if (hist_v2) {
                        hist_v2::best_move_update<Us>(worker, ss, node_hist, move, tt_move, depth, pv_node,
                                                      quiets_tried, captures_tried);
                    } else if (is_quiet) {
                        update_history_score(worker.history[Us][move.src_sq()][move.dst_sq()], qbonus);
                        if (node_hist.pawn)
                            update_history_score(
                                (*node_hist.pawn)[static_cast<size_t>(move.src_piece())][move.dst_sq()], qbonus);
                        if (node_hist.low_ply)
                            update_history_score((*node_hist.low_ply)[move.src_sq()][move.dst_sq()], qbonus);

                        Worker::CmhPieceTable * cmh_update = prev_move
                            ? &worker.cmh[Us][static_cast<size_t>(prev_move.src_piece())][prev_move.dst_sq()]
                            : nullptr;
                        if (cmh_update) {
                            update_history_score(
                                (*cmh_update)[static_cast<size_t>(move.src_piece())][move.dst_sq()],
                                qbonus);
                        }

                        Worker::CmhPieceTable * fmh_update = followup_move
                            ? &worker.fmh[Us][static_cast<size_t>(followup_move.src_piece())][followup_move.dst_sq()]
                            : nullptr;
                        if (fmh_update) {
                            update_history_score(
                                (*fmh_update)[static_cast<size_t>(move.src_piece())][move.dst_sq()],
                                qbonus);
                        }

                        for (int k = 0; k < 3; k++) {
                            if (deep.slice[k]) {
                                auto & entry = const_cast<Worker::CmhPieceTable &>(*deep.slice[k])
                                    [static_cast<size_t>(move.src_piece())][move.dst_sq()];
                                update_history_score(entry, qbonus);
                            }
                        }

                        // Malus for the quiets tried before the cutoff move. Default: half the
                        // bonus. UCI hist_malus_lin: Stockfish's shape, linear in depth and much
                        // larger than the bonus, decaying by 921/1024 per earlier quiet.
                        int malus = cfgmgr.hist_malus_lin
                            ? std::min(cfgmgr.hist_malus_mult * depth - cfgmgr.hist_malus_sub, cfgmgr.hist_malus_cap)
                                  * 1159 / 1024
                            : bonus * cfgmgr.hist_malus_pct / 100;
                        for (int i = 0; i < ss->move_count - 1; ++i) {
                            const auto prev = mp[static_cast<size_t>(i)];
                            if (prev.dst_piece() == no_piece_type && prev.flags() != Move::Flags::promote) {
                                if (cfgmgr.hist_malus_lin)
                                    malus = malus * 921 / 1024;
                                for (int k = 0; k < 3; k++) {
                                    if (deep.slice[k]) {
                                        auto & entry = const_cast<Worker::CmhPieceTable &>(*deep.slice[k])
                                            [static_cast<size_t>(prev.src_piece())][prev.dst_sq()];
                                        update_history_score(entry, -malus);
                                    }
                                }
                                update_history_score(worker.history[Us][prev.src_sq()][prev.dst_sq()], -malus);
                                if (node_hist.pawn)
                                    update_history_score(
                                        (*node_hist.pawn)[static_cast<size_t>(prev.src_piece())][prev.dst_sq()],
                                        -malus);
                                if (node_hist.low_ply)
                                    update_history_score((*node_hist.low_ply)[prev.src_sq()][prev.dst_sq()], -malus);
                                if (cmh_update) {
                                    update_history_score(
                                        (*cmh_update)[static_cast<size_t>(prev.src_piece())][prev.dst_sq()],
                                        -malus);
                                }
                                if (fmh_update) {
                                    update_history_score(
                                        (*fmh_update)[static_cast<size_t>(prev.src_piece())][prev.dst_sq()],
                                        -malus);
                                }
                            }
                        }
                    }

                    // Capture history: reward the capture that cut, and
                    // penalise the captures searched before the cutoff move
                    // (whether that move was quiet or a capture).
                    if (!hist_v2 && move.dst_piece() != no_piece_type) {
                        update_history_score(
                            worker.capture_history[Us][static_cast<size_t>(move.src_piece())]
                                                  [move.dst_sq()][static_cast<size_t>(move.dst_piece())],
                            bonus);
                    }
                    for (int i = 0; !hist_v2 && i < ss->move_count - 1; ++i) {
                        const auto prev = mp[static_cast<size_t>(i)];
                        if (prev.dst_piece() != no_piece_type) {
                            update_history_score(
                                worker.capture_history[Us][static_cast<size_t>(prev.src_piece())]
                                                      [prev.dst_sq()][static_cast<size_t>(prev.dst_piece())],
                                -bonus / 2);
                        }
                    }

                    // A singular verification search must not overwrite
                    // the entry it is verifying with its reduced-depth,
                    // offset-window result.
                    if (ss->excluded_move == Move{}) {
                        tt::ttable.store(
                            b.hash,
                            best_move,
                            tt::value_to(best_value, ss->ply),
                            tt::type::LowerBound,
                            depth,
                            ss->ttPv
                        );
                    }
                    // Fail-soft: return the real score, not beta. The
                    // parent gets the same bound the TT just stored.
                    update_corr_history(best_value);
                    return best_value;
                }
            }
        }
        if (hist_v2 && move != best_move) {
            if (is_quiet)
                quiets_tried.push(move);
            else if (is_capture)
                captures_tried.push(move);
        }
    }


    // Fail-low nodes leave best_move empty; best_value is still a genuine
    // upper bound over all legal moves (unlike qsearch's captures-only
    // subset), so store it. The TT keeps any previous move hint for the
    // same position when the stored move is empty. Singular verification
    // results (excluded_move set) stay out of the table entirely.
    if (tt_move && best_move == tt_move)
        tt::ttable.ttmove_best++;
    // UCI hist_prior_fl: this node failed low, so the opponent's quiet move that led
    // here was good for them: bonus to it in their main and continuation histories
    // (Stockfish's "prior quiet countermove that caused the fail low").
    if (hist_v2) {
        if (!thread::pool.stop.load(std::memory_order_relaxed)) {
            if (best_move)
                hist_v2::best_move_update<Us>(worker, ss, node_hist, best_move, tt_move, depth, pv_node,
                                              quiets_tried, captures_tried);
            else
                hist_v2::fail_low_update<Us>(worker, ss, node_hist, depth, best_value);
        }
    } else if (cfgmgr.hist_prior_fl && !best_move && ss->excluded_move == Move{}
        && !thread::pool.stop.load(std::memory_order_relaxed)
        && prev_move && prev_move.dst_piece() == no_piece_type && prev_move.flags() != Move::Flags::promote) {
        const int fl_bonus = std::min(cfgmgr.hist_bonus_cap, depth * depth * cfgmgr.hist_bonus_scale)
            * cfgmgr.hist_prior_fl / 100;
        const auto pp = static_cast<size_t>(prev_move.src_piece());
        update_history_score(worker.history[Them][prev_move.src_sq()][prev_move.dst_sq()], fl_bonus);
        if (const Move m2 = (ss - 2)->move)
            update_history_score(worker.cmh[Them][static_cast<size_t>(m2.src_piece())][m2.dst_sq()]
                                 [pp][prev_move.dst_sq()], fl_bonus);
        if (const Move m3 = (ss - 3)->move)
            update_history_score(worker.fmh[Them][static_cast<size_t>(m3.src_piece())][m3.dst_sq()]
                                 [pp][prev_move.dst_sq()], fl_bonus);
    }
    if (!thread::pool.stop.load(std::memory_order_relaxed)
        && ss->excluded_move == Move{}) {
        tt::ttable.store(
            b.hash,
            best_move,
            tt::value_to(best_value, ss->ply),
            best_value >= beta
                ? tt::type::LowerBound
                : tt::type::UpperBound,
            depth,
            ss->ttPv
        );
    }

    // Fail-soft: on fail-low this returns the sharpest upper bound the
    // search proved (== what the TT stores) instead of clamping to alpha,
    // so parents and the aspiration loop re-search less. qsearch already
    // returns best_value; negamax was the odd one out.
    update_corr_history(best_value);
    return best_value;
}


namespace {

template <Color Us>
Value aspiration_window(Value prev_eval, int depth, Worker & worker, Stack * ss)
{
    const Value initial_delta = static_cast<Value>(cfgmgr.asp_delta);
    constexpr Value infinite = Value::infinite;
    constexpr Value mate_value = Value::mate;
    if (depth < cfgmgr.asp_depth || std::abs(prev_eval) >= mate_value / 2) {
        return negamax<Us, NodeType::Root>(depth, worker, ss, -infinite, infinite, false);
    }

    Value alpha = prev_eval - initial_delta;
    Value beta = prev_eval + initial_delta;
    Value delta = initial_delta;
    Value score = Value::draw;

    while (true) {
        score = negamax<Us, NodeType::Root>(depth, worker, ss, alpha, beta, false);

        if (thread::pool.stop.load(std::memory_order_relaxed)) {
            return Value::draw;
        }

        if (score <= alpha) {
            beta = (alpha + beta) / 2;
            alpha = std::max(alpha - delta, -infinite);
        } else if (score >= beta) {
            beta = std::min(beta + delta, infinite);
        } else {
            break;
        }

        delta += delta / Value(2);
    }

    return score;
}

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
    // Seven padding entries below the root: continuation history reads up
    // to (ss-6)->move.
    constexpr int stack_pad = 7;
    Stack stack[MAX_PLY + stack_pad + 1];
    for (int i = 0; i < stack_pad; i++)
        stack[i].ply = stack_pad - i;
    for (int i = 0; i <= MAX_PLY; i++)
        stack[i + stack_pad].ply = i;
    Stack *ss = stack + stack_pad;

    const auto legal_fallback = board.side == white
        ? generate_legal_moves<white>(board)
        : generate_legal_moves<black>(board);

    worker.root_moves = legal_fallback;
    for (auto & row : worker.root_move_average)
        row.fill(Value::none);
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
                        const auto ordered = order_tablebase_root_candidates(board, worker, ss, tb_root_moves);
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
                        if (let_search_choose && tb_dtz < 0) {
                            si.wdl_only_win_pieces = num_pieces;
                            si.wdl_only_winner = board.side;
                        }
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
        // Root negamax now publishes worker.bestmove incrementally on
        // every alpha-improvement (see NodeType::Root block below), so by
        // the time control returns, worker.bestmove already equals the
        // current iteration's pvbm. The TM instability check (further
        // down) needs the pre-iteration value to detect bestmove changes.
        const Move bestmove_before_iter = worker.bestmove;
        const Value completed_value = value;
        worker.bestmove_scored = false;

        // Optimism from the running average of the move searched first,
        // the previous iteration's best; none before the first iteration.
        {
            const Move first = worker.bestmove;
            const int average = first
                ? worker.root_move_average[first.src_sq()][first.dst_sq()]
                : Value::none;
            const int optimism = average == Value::none
                ? 0
                : cfgmgr.optimism_scale * average / (std::abs(average) + cfgmgr.optimism_offset);
            worker.optimism[board.side] = optimism;
            worker.optimism[~board.side] = -optimism;
        }

        if (cfgmgr.ml_v2) {
            worker.prev_pv_len = worker.pvline.len[0];
            std::ranges::copy_n(std::ranges::begin(worker.pvline.table[0]), worker.prev_pv_len,
                                worker.prev_pv.begin());
        }

        value = si.board.side == white
            ? aspiration_window<white>(value, depth, worker, ss)
            : aspiration_window<black>(value, depth, worker, ss);

        if (worker.time_expired()) {
            // Interrupted iteration. As Stockfish does, keep its best move if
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
        if (cfgmgr.tt_stats) {
            const auto & t = tt::ttable;
            // Printed directly: ucilog hides info strings without debug logging,
            // and this line is only produced when asked for.
            std::print("info string ttstats probes={} hits={} cuts={} ttmove={} ttmove_best={} qprobes={} qhits={} qcuts={} hashfull={}"
                       " nodes={} qnodes={} fh={} fh1={} fhidx={} qfh={} qfh1={}\n",
                t.probes, t.hit, t.cut, t.ttmove_nodes, t.ttmove_best, t.qprobes, t.qhits, t.qcuts, t.get_hashfull(),
                t.nodes, t.qnodes, t.fh, t.fh1, t.fhidx, t.qfh, t.qfh1);
            static constexpr const char * ds_names[] = {"n", "q", "rfp", "razor", "nmp", "probcut", "fut",
                "cfut", "lmp", "see", "hist", "lmr", "rfpe", "imp", "ev", "fh", "fh1", "fhidx", "qfh", "qfhidx", "ttm", "ttmcut",
                "ftt", "fcap", "fq", "fctt", "fccap", "fcq", "lctt", "lccap", "lcq", "loop", "loophit", "loopttm", "rsum", "ext", "searched", "late", "latekc", "latecheck", "latehpos", "latehneg", "lateprecap", "latepreq"};
            static constexpr const char * ds_buckets[] = {"b1", "b2", "b3", "b4", "b5", "b6", "b9"};
            std::string ds = "info string depthstats";
            for (int c = 0; c < tt::Transposition::DS_NB; ++c)
                for (int k = 0; k < tt::Transposition::DS_BUCKETS; ++k)
                    ds += std::format(" {}.{}={}", ds_names[c], ds_buckets[k], t.depth_stats[c][k]);
            std::print("{}\n", ds);
            fflush(stdout);
        }
        ucilog("bestmove {}\n", out);
    }
}

} // enyo ns
