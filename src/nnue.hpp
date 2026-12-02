#pragma once
#include "types.hpp"
#include "nnue/evaluator.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>

namespace enyo {
    class Board;
}

namespace nnue {

struct Net {
    static constexpr size_t max_ply = 512;

    size_t ply = 0;

    State state;

    inline void push(const enyo::Board & board) {
        if (enabled())
            state.prepare(board, ply);
        ply++;
        assert(ply < max_ply && "ply >= max_ply");
    }
    inline void pop() {
        assert(ply > 0 && "ply < 0");
        ply--;
    }

    void refresh();

    // Centipawns for the side to move; `optimism` biases the score toward the
    // search's root score.
    int evaluate(const enyo::Board & board, int optimism = 0);
};

// The net embedded at build time: ~/assets/nets/reference.nn (ENYO_EVAL_NET).
const unsigned char * embedded_network_data();
size_t embedded_network_size();

} // namespace nnue
