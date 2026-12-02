#include "nnue.hpp"
#include "board.hpp"

#define INCBIN_STYLE INCBIN_STYLE_CAMEL
#include "incbin/incbin.h"
INCBIN(EVAL, EVAL_FILE);

namespace nnue {

void Net::refresh() {
    state.clear();
}

int32_t Net::evaluate(const enyo::Board & board, int optimism) {
    return scale(state.evaluate_terms(board, ply), board, optimism);
}

const unsigned char * embedded_network_data() {
    return gEVALData;
}

size_t embedded_network_size() {
    return gEVALSize;
}

} // namespace nnue
