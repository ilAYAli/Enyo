#pragma once

// The search itself (negamax.cpp): what the iterative-deepening driver in
// search.cpp reads from a thread's search state between iterations.

#include <cstddef>
#include <cstdint>

namespace enyo::search {

// Eval differences in centipawns to the internal units (208 per pawn) the
// search constants were tuned in.
constexpr int to_internal(int enyo_units)
{
    return enyo_units * 208 / 100;
}

// The thread's best root move after an iteration; moves is 0 before the
// first one.
struct RootSummary {
    size_t moves = 0;
    uint64_t effort = 0;
    int score = 0;
    int average_score = 0;
};

RootSummary best_root_move(int thread_id);

// Best-move changes since the last call.
uint64_t take_best_move_changes(int thread_id);

void count_search_again(int thread_id);

} // namespace enyo::search
