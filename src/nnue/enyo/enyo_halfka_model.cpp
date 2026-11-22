// Weight storage and runtime state for the native network. Independent of
// the engine's Board type; the Board-aware parts live in enyo_halfka_board.cpp.

#include "enyo_halfka_model.hpp"

namespace Network {

const acc_t* INPUT_WEIGHTS = nullptr;
const acc_t* INPUT_BIASES  = nullptr;
alignas(64) int8_t  L1_WEIGHTS_SPARSE[N_L1 * N_L2];
alignas(64) int32_t L1_BIASES[N_L2];
alignas(64) int8_t  INT_L2_WEIGHTS[N_L3 * N_L2];
alignas(64) int8_t  INT_L2_SQUARED_WEIGHTS[N_L3 * N_L2];
alignas(64) int32_t INT_L2_BIASES[N_L3];
alignas(64) int32_t INT_OUTPUT_WEIGHTS[N_OUTPUT_BUCKETS * N_L3];
alignas(64) int32_t INT_OUTPUT_BIASES[N_OUTPUT_BUCKETS];
alignas(64) int32_t INT_SKIP_WEIGHTS[N_OUTPUT_BUCKETS * N_L2];
int      INT_L1_SHIFT = 0;
int      INT_L2_SHIFT = 6;
bool     INPUT_LAYOUT_SCRAMBLED = false;
bool     FULL_THREATS_ENABLED = false;
uint64_t NETWORK_GENERATION = 0;
bool     enabled = false;

void SetWeights(const acc_t* weights, const acc_t* biases) {
    INPUT_WEIGHTS = weights;
    INPUT_BIASES  = biases;
    INPUT_LAYOUT_SCRAMBLED = false;
    FULL_THREATS_ENABLED = false;
    ++NETWORK_GENERATION;
}

} // namespace Network
