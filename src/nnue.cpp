#include "nnue.hpp"
#include "board.hpp"

#include <algorithm>

#define INCBIN_STYLE INCBIN_STYLE_CAMEL
#include "incbin/incbin.h"
INCBIN(EVAL, EVAL_FILE);

namespace nnue {

Net::Net() {
    network_eval_cache.resize(network_eval_cache_size);
    // resize() already zero-filled the cache; a stale stamp would make the
    // first evaluate walk all of it clearing entries that are already clear.
    eval_cache_generation = generation();
}

void Net::refresh() {
    state.clear();
}

void Net::ensure_eval_cache_current() {
    const uint64_t generation = nnue::generation();
    if (eval_cache_generation == generation)
        return;
    std::ranges::fill(network_eval_cache, NetworkEvalCacheEntry{});
    eval_cache_generation = generation;
}

int32_t Net::evaluate(const enyo::Board & board, int optimism) {
    ensure_eval_cache_current();

    constexpr uint64_t index_mask = network_eval_cache_size - 1;
    auto & entry = network_eval_cache[board.hash & index_mask];
    const uint64_t key = board.hash | index_mask;
    if (entry.key != key)
        entry = {key, state.evaluate_terms(board, ply)};
    return scale(entry.terms, board, optimism);
}

const unsigned char * embedded_network_data() {
    return gEVALData;
}

size_t embedded_network_size() {
    return gEVALSize;
}

} // namespace nnue
