#include "nnue.hpp"
#include "board.hpp"

#define INCBIN_STYLE INCBIN_STYLE_CAMEL
#include "incbin/incbin.h"
INCBIN(EVAL, EVAL_FILE);

namespace NNUE {

Net::Net() {
    network_eval_cache.resize(network_eval_cache_size);
    // resize() already zero-filled the cache; a stale stamp would make the
    // first Evaluate walk all of it clearing entries that are already clear.
    eval_cache_generation = Stockfish::Generation();
}

void Net::refresh() {
    state.Clear();
}

void Net::ensure_eval_cache_current() {
    const uint64_t generation = Stockfish::Generation();
    if (eval_cache_generation == generation)
        return;
    for (auto & entry : network_eval_cache) {
        entry.hash = 0;
        entry.valid = 0;
    }
    eval_cache_generation = generation;
}

int32_t Net::Evaluate(const enyo::Board & board) {
    ensure_eval_cache_current();

    auto & entry = network_eval_cache[
        board.hash & (network_eval_cache_size - 1)];
    if (entry.hash == board.hash && entry.valid)
        return entry.eval;

    const int32_t eval = state.Evaluate(board, ply);
    if (entry.hash != board.hash) {
        entry.hash = board.hash;
        entry.valid = 0;
    }
    entry.eval = eval;
    entry.valid = 1;
    return eval;
}

const unsigned char * EmbeddedNetworkData() {
    return gEVALData;
}

size_t EmbeddedNetworkSize() {
    return gEVALSize;
}

} // namespace NNUE
