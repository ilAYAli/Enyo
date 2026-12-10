#pragma once

#include "types.hpp"
#include <cstdint>
#include <chrono>
#include <format>
#include <print>
#include "board.hpp"
#include "movelist.hpp"

namespace enyo {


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
    nnue::Net nnue = nnue::Net{};

    std::chrono::high_resolution_clock::time_point starttime;
    std::chrono::high_resolution_clock::time_point stoptime;      // hard limit
    std::chrono::high_resolution_clock::time_point soft_stoptime; // optimum
    // The budget before node-fraction rescaling; -1 when there is no clock to
    // rescale against.
    std::chrono::milliseconds soft_time_budget{-1};
    // Sudden death with increment: stockfish_allocation sets the budget and
    // the iteration loop's stop rule decides when to stop within it.
    bool stockfish_time = false;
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

    uint64_t nodes {};
    uint64_t nodes_limit {};
};


// What the time control carries from one search of a game to the next.
struct TimeHistory {
    int best_previous_score = Value::infinite;
    int best_previous_average = Value::infinite;
    double previous_time_reduction = 0.85;
    // Fixed on the game's first timed move from the clock it starts with.
    double original_time_adjust = -1;
};
TimeHistory & time_history();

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
    Move bestmove{};
    // A root move of this iteration raised alpha, so an interrupted iteration
    // can keep bestmove.
    bool bestmove_scored = false;
    bool bestmove_lowerbound = false;
    Value bestmove_value = Value::none;
    Movelist root_moves {};
    QuadraticPV pvline {};
    // Nodes per root move (from, to) in this iteration, for node-fraction time
    // management.
    std::array<std::array<uint64_t, square_nb>, square_nb> root_move_nodes{};
    // Eval bias per side to move, in cp, set from the best root move's
    // average at the start of each iteration.
    std::array<int, color_nb> optimism{};
    int id { };
};


bool is_repetition(const Board & b, int draw = 1);
inline bool is_fifty_move_draw(const Board & b)
{
    return b.half_moves + static_cast<int>(b.gamestate.half_moves) >= 100;
}

void search_position(Worker &);

Value aspiration_window(Worker &, int depth);
// Tablebase root moves are ranked by what they are worth after the recaptures.
Value score_after(Worker &, Move);
void clear_search_states();
void prepare_search_states(int threads);

} // enyo
