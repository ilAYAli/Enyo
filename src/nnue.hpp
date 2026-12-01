#pragma once
#include "types.hpp"
#include "nnue/stockfish/stockfish_nnue.hpp"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace enyo {
    class Board;
}

namespace NNUE {

struct Net {
    // Holds the net's terms, not the score: the score also depends on the
    // search's optimism. `key` is the hash with the index bits set, which
    // the slot already implies, so a zeroed entry matches no position.
    struct NetworkEvalCacheEntry {
        uint64_t key {};
        std::array<int, 2> terms {};
    };

    // Only decides whether the net runs, not its result, so any size searches
    // the same nodes. Small because the TT holds the static eval for most repeat
    // visits, and a larger table takes L3 from the weights (1<<14: 2% fewer
    // cycles per node than 1<<18).
    static constexpr size_t network_eval_cache_size = 1 << 14;
    static constexpr size_t max_ply = 512;

    size_t ply = 0;

    std::vector<NetworkEvalCacheEntry> network_eval_cache;
    Stockfish::State state;
    uint64_t eval_cache_generation = 0;
    void ensure_eval_cache_current();

    Net();

    inline void push(const enyo::Board & board) {
        if (Stockfish::Enabled())
            state.Prepare(board, ply);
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
    int Evaluate(const enyo::Board & board, int optimism = 0);
};

// The net embedded at build time: ~/assets/nets/reference.nn (ENYO_EVAL_NET).
const unsigned char * EmbeddedNetworkData();
size_t EmbeddedNetworkSize();

} // namespace NNUE
