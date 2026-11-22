#pragma once
#include "types.hpp"
#include "nnue/enyo/enyo_halfka_model.hpp"
#include "nnue/stockfish/stockfish_nnue.hpp"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

// PWA: remove this:
#pragma GCC diagnostic ignored "-Wsign-conversion"

namespace enyo {
    class Board;
}

namespace NNUE {

struct Net {
    struct NetworkEvalCacheEntry {
        uint64_t hash {};
        int32_t eval {};
        int32_t optimism_gain {};
        uint8_t valid {};
    };

    // Direct-mapped hash-indexed Evaluate2 cache. Sizing is identity-safe: it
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
    static constexpr size_t network_eval_cache_size = 1 << 18;
    static constexpr size_t accumulator_stack_size = 512;

    size_t currentAccumulator = 0;

    std::vector<Network::Accumulator> network_accumulator_stack;
    std::array<Network::AccumulatorKingState, 2 * 2 * Network::N_KING_BUCKETS> network_refresh_table;
    std::vector<NetworkEvalCacheEntry> network_eval_cache;
    Stockfish::State stockfish_state;
    uint64_t network_refresh_generation = 0;
    uint64_t network_eval_cache_generation = 0;
    uint64_t stockfish_eval_cache_generation = 0;
    void ensure_eval_cache_current();

    Net();

    // The native network marks the child accumulator lazily after the move,
    // so a push only advances the stack; Stockfish snapshots its own state.
    inline void push(const enyo::Board & board) {
        if (Stockfish::Enabled())
            stockfish_state.Prepare(board, currentAccumulator);
        currentAccumulator++;
        assert(currentAccumulator < accumulator_stack_size
            && "currentAccumulator >= accumulator_stack_size");
    }
    inline void pop() {
        assert(currentAccumulator > 0 && "currentAccumulator < 0");
        currentAccumulator--;
    }
    inline void reset_accumulators() {
        currentAccumulator = 0;
        if (Stockfish::Enabled())
            stockfish_state.Clear();
    }

    void refresh(enyo::Board &board);
    void refresh_network(enyo::Board &board);
    void refresh_network(enyo::Board &board, enyo::Color side);

    void mark_network_lazy_move(enyo::Move move,
                              enyo::square_t captured_square,
                              enyo::square_t kingSquare_White,
                              enyo::square_t kingSquare_Black);
    void ensure_network(enyo::Board &board);

    int Evaluate2(enyo::Board &board, enyo::Color side);
    int EvaluateStockfish(const enyo::Board & board);
    // Search optimism per side to move, in centipawns; added after the
    // caches so a new iteration's value applies at once.
    int optimism[2] {};
};

// The build-time INCBIN blob of net/default.nn (a format-1 Enyo net).
const unsigned char * EmbeddedNetworkData();
size_t EmbeddedNetworkSize();

// Enumerate active native feature indices for a given perspective (view).
// Each index is a row of Network::INPUT_WEIGHTS. Order matches Board's
// piece iteration: pop_lsb over color_bb[white] | color_bb[black], which is
// H1-indexed and LSB-first.
//
// Used by the `eval dump` UCI extension and by the Python parity test to
// verify that C++ and Python compute the same feature set.
void feature_indices(const enyo::Board & board,
                     enyo::Color view,
                     std::vector<int> & out);

} // namespace NNUE
