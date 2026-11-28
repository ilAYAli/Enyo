#pragma once

#include "types.hpp"
#include <cstdint>
#include <chrono>
#include <format>
#include <memory>
#include <print>
#include "board.hpp"
#include "movelist.hpp"

namespace enyo {

extern void init_search();

struct Stack {
    Move * pv {nullptr};
    int  ply {};
    Move move {};
    Move excluded_move {};
    Move killers[2] {};
    Value eval {};
    Value static_eval {};
    int move_count {};
    bool in_check {};
    bool ttPv {};
    bool tthit {};
    int doubleExtensions {};
    int cutoffCnt {};
    // History score of the move being searched from this frame (hist_update_v2,
    // hist_lmr_stat); the child reads its parent's to size its own updates.
    int stat_score {};
    // ml_v2: this node lies on the previous iteration's PV (every move from
    // the root to here was that PV's move).
    bool on_prev_pv {};
    // lmr_v2: plies the move being searched from this frame was reduced by;
    // the child reads and clears it (hindsight depth adjustment).
    int reduction {};
};

struct SearchInfo {
    explicit SearchInfo(const Board & b, int d = MAX_PLY)
        : board(b)
        , depth(d)
    {
        nnue.refresh();
    }
    SearchInfo() = default;

    void update_elapsed_time() {
        using namespace std::chrono;
        elapsed_time = duration_cast<milliseconds>(high_resolution_clock::now() - starttime);
    }

    bool time_expired() {
        using namespace std::chrono;
        const auto now = high_resolution_clock::now();
        elapsed_time = duration_cast<milliseconds>(now - starttime);
        return (starttime != stoptime) && now > stoptime;
    }

    // Soft limit: checked only between root iterations. Once crossed, the
    // current iteration is the last one we'll start — we don't abort it.
    bool soft_time_expired() {
        using namespace std::chrono;
        return (starttime != soft_stoptime) && high_resolution_clock::now() > soft_stoptime;
    }

    Board board{};
    NNUE::Net nnue = NNUE::Net{};

    std::chrono::high_resolution_clock::time_point starttime;
    std::chrono::high_resolution_clock::time_point stoptime;      // hard limit
    std::chrono::high_resolution_clock::time_point soft_stoptime; // optimum
    // Original soft budget from time management, before any node-fraction
    // rescaling. -1 when soft_stoptime isn't clock-derived (nodes_limit, no
    // time control, or the disabled-budget cases), so search_position knows
    // when it's safe to rescale soft_stoptime off this base.
    std::chrono::milliseconds soft_time_budget{-1};
    std::chrono::milliseconds elapsed_time{};
    int depth = MAX_PLY;
    int wtime = -1;
    int btime = -1;
    int winc = -1;
    int binc = -1;
    int movestogo {0};  // 0 = sudden-death (no movestogo sent by GUI)
    int movetime {-1};
    Movelist searchmoves{};
    bool has_searchmoves = false;
    bool suppress_tablebase_cutoffs = false;
    // A won root that only WDL covers (no DTZ): positions with this many
    // pieces that are still won for the root side are searched, not cut on
    // the table, so the eval and its halfmove-clock decay can tell progress
    // from shuffling. 0 = off.
    int wdl_only_win_pieces = 0;
    Color wdl_only_winner = white;

    uint64_t nodes {};
    uint64_t nodes_limit {};
};


enum class NodeType {
    NonPV,
    PV,
    Root
};


struct QuadraticPV {
    QuadraticPV() {
        clear();
    }

    void setmove(Move move, int ply, bool copy_tail = true) {
        table[ply][ply] = move;
        if (!copy_tail) {
            len[ply] = static_cast<uint8_t>(ply + 1);
            if (ply + 1 < MAX_PLY)
                table[ply][ply + 1] = Move {};
            return;
        }

        const int child_len = len[ply + 1];
        const int tail_begin = ply + 1;
        const int tail_len = std::max(0, child_len - tail_begin);
        std::ranges::copy_n(
            std::ranges::begin(table[ply + 1]) + tail_begin,
            tail_len,
            std::ranges::begin(table[ply]) + tail_begin);
        len[ply] = static_cast<uint8_t>(tail_begin + tail_len);
    }

    void setlen(int ply) {
        len[ply] = static_cast<uint8_t>(ply);
        table[ply][ply] = Move {};
    }

    void clear() {
        std::fill(std::begin(len), std::end(len), 0);
        std::fill(std::begin(table[0]), std::end(table[std::size(table) - 1]), Move{});
    }

    // Space-separated, no delimiters: std::format's range formatting would
    // render "[a, b, c]", so join by hand rather than post-process it.
    std::string str() const {
        std::string s;
        for (const auto & move : std::views::take(table[0], len[0])) {
            if (!s.empty())
                s += ' ';
            std::format_to(std::back_inserter(s), "{}", move);
        }
        return s;
    }

    constexpr Move bestmove() const {
        return len[0] > 0 ? table[0][0] : Move {};
    }

    uint8_t len[MAX_PLY] = {};
    Move table[MAX_PLY][MAX_PLY] = {};
};

struct Worker {
    Worker() = default;
    Worker(const SearchInfo & si, int thread_id)
        : si(si)
        , id(thread_id)
    {}

    bool time_expired();
    void start();

    SearchInfo si {};
    Stack * ss { nullptr };
    Move killers[2] { 0, 0 };
    Move bestmove{};
    // Set when a root move of the current iteration finished its search and
    // raised alpha, so bestmove carries a score from this iteration: exact,
    // or a lower bound when it failed high. Reset at the top of each
    // iteration; lets an interrupted iteration keep its best move.
    bool bestmove_scored = false;
    bool bestmove_lowerbound = false;
    Value bestmove_value = Value::none;
    Movelist root_moves {};
    QuadraticPV pvline {};
    // ml_v2: the PV of the last iteration, copied before each new one.
    std::array<Move, MAX_PLY> prev_pv {};
    int prev_pv_len = 0;
    // lmr_v2: the root's window (beta - alpha) in this iteration's search.
    int root_delta = 1;
    std::array<std::array<std::array<int16_t, square_nb>, square_nb>, color_nb> history{};
    // Capture history (Stockfish's captureHistory): [side][moving piece type]
    // [destination][captured piece type]. Orders captures together with the
    // victim's value; trained at every beta cutoff.
    using CaptureHistoryTable =
        std::array<std::array<std::array<std::array<int16_t, piece_type_nb>, square_nb>, piece_type_nb>, color_nb>;
    CaptureHistoryTable capture_history{};
    std::array<std::array<std::array<Move, square_nb>, square_nb>, color_nb> countermove{};
    using CmhPieceTable = std::array<std::array<int16_t, square_nb>, piece_type_nb>;
    std::array<std::array<std::array<CmhPieceTable, square_nb>, piece_type_nb>, color_nb> cmh{};
    // Nodes spent per root move (src/dst-indexed like history) during the
    // current iterative-deepening iteration, reset at the top of each depth
    // in search_position. Used for node-fraction time management: a
    // best move that ate most of the iteration's nodes means the search
    // has converged, so the next iteration's soft deadline can shrink.
    std::array<std::array<uint64_t, square_nb>, square_nb> root_move_nodes{};
    // Running average of each root move's search scores over the whole
    // `go` (src/dst-indexed, Value::none until searched): the score becomes
    // (score + average) / 2 each time the move finishes, as in Stockfish.
    std::array<std::array<Value, square_nb>, square_nb> root_move_average{};
    // Eval bias per side to move, in cp, set from the best root move's
    // average at the start of each iteration (see cfgmgr.optimism_scale).
    std::array<int, color_nb> optimism{};
    // Follow-up move history: like cmh but keyed by our own move two
    // plies back ((ss-2)->move) instead of the opponent's reply.
    std::array<std::array<std::array<CmhPieceTable, square_nb>, piece_type_nb>, color_nb> fmh{};
    // Quiet history per pawn structure (hist_pawn): [pawn hash bucket][side]
    // [piece][destination]. On the heap so it changes hands between searches
    // without a copy; null while hist_pawn is off.
    static constexpr size_t pawn_history_size = 2048;
    using PawnHistoryTable = std::array<std::array<CmhPieceTable, color_nb>, pawn_history_size>;
    std::unique_ptr<PawnHistoryTable> pawn_history;
    // Quiet history of the first plies below the root (hist_lowply), [ply]
    // [from][to]. Lives for one `go`: the root is new each time.
    static constexpr int low_ply_count = 5;
    using SquarePairTable = std::array<std::array<int16_t, square_nb>, square_nb>;
    std::array<SquarePairTable, low_ply_count> low_ply_history{};
    // Static-eval correction history, all indexed by side to move first.
    static constexpr size_t corr_size = 16384;
    // Keyed by the pawn structure of both sides.
    std::array<std::array<int16_t, corr_size>, color_nb> pawn_corr_history{};
    // Keyed by one colour's pieces (knights to king), one table per piece
    // colour, so a configuration on one wing is recognised whatever the
    // other side's pieces are doing.
    std::array<std::array<std::array<int16_t, corr_size>, color_nb>, color_nb> nonpawn_corr_history{};
    // Keyed by the move that led here (piece, destination).
    std::array<std::array<std::array<int16_t, square_nb>, piece_type_nb>, color_nb> cont_corr_history{};
    int id { };
};


bool is_repetition(const Board & b, int draw = 1);
bool is_repetition_draw(const Board & b, int ply);

template <Color Us, NodeType node>
Value negamax(
    int depth,
    Worker &,
    Stack *,
    Value alpha = static_cast<Value>(-Value::infinite),
    Value beta = Value::infinite,
    // Expected cut node: a null-window node whose parent expects it to
    // fail high. Never set on PV or root nodes.
    bool cut_node = false
);

template <Color Us, NodeType node>
Value qsearch(Board &, Worker &, Stack *, int depth, int alpha, int beta);

void search_position(Worker &);

} // enyo
