#include "nnue.hpp"
#include "board.hpp"

#include <algorithm>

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
    std::ranges::fill(network_eval_cache, NetworkEvalCacheEntry{});
    eval_cache_generation = generation;
}

int32_t Net::Evaluate(const enyo::Board & board, int optimism) {
    ensure_eval_cache_current();

    constexpr uint64_t index_mask = network_eval_cache_size - 1;
    auto & entry = network_eval_cache[board.hash & index_mask];
    const uint64_t key = board.hash | index_mask;
    if (entry.key != key)
        entry = {key, state.EvaluateTerms(board, ply)};
    return Stockfish::Scale(entry.terms, board, optimism);
}

const unsigned char * EmbeddedNetworkData() {
    return gEVALData;
}

size_t EmbeddedNetworkSize() {
    return gEVALSize;
}

} // namespace NNUE
