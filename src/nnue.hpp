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

    // Direct-mapped hash-indexed Evaluate cache. Sizing is identity-safe: it
    // only changes whether a Propagate runs, not its result, so the node
    // signature is the same at every size.
    //
    // Sized for locality rather than peak hit rate. Hit rate saturates long
    // before the table stops fitting in cache: at bench depth 14, 1<<20 gives
    // 34.8% against 33.7% at 1<<18 — 1.1pp for four times the footprint, while
    // the extra 12 MB evicts NNUE weights from L3 on every probe. 1<<16..1<<18
    // measure alike, and 1<<18 keeps the most hit rate in that band.
    //
    // The win grows with contention for L3 and shrinks with search length, so a
    // rig running many concurrent games sees more of it than a single long
    // search does. Median per-process bench ms, 1<<20 vs 1<<18, N concurrent
    // single-threaded processes, 24 cores, 64 MB L3:
    //   depth 13, N=1: 1522 -> 1440 (5.4%)   N=24: 3603 -> 3085 (14.4%)
    //   depth 16, N=1: 10134 -> 10028 (1.1%) N=24: 20747 -> 20415 (1.6%)
    // Retune if L3 differs much from 64 MB.
    //
    // Since the TT keeps each position's static eval, most repeat visits never
    // reach this cache; what is left is worth less than the L3 it takes from
    // the weights (1<<14: 2% fewer cycles per node than 1<<18, same nodes).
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

    // Centipawns for the side to move; `optimism` as in Stockfish::Scale.
    int Evaluate(const enyo::Board & board, int optimism = 0);
};

// The build-time INCBIN blob of net/default.nn (a format-1 Enyo net).
const unsigned char * EmbeddedNetworkData();
size_t EmbeddedNetworkSize();

} // namespace NNUE
