#pragma once

#include "enyo_halfka_model.hpp"

namespace Network::EnyoStorage {

alignas(64) extern int16_t input_weights[N_FEATURES * N_HIDDEN];
alignas(64) extern int16_t input_biases[N_HIDDEN];
alignas(64) extern int8_t l1_weights[MAX_OUTPUT_BUCKETS * N_L1 * N_L2];
alignas(64) extern int8_t l1_weights_transposed[MAX_OUTPUT_BUCKETS * N_L1 * N_L2];
alignas(64) extern int8_t l1_weights_sparse[MAX_OUTPUT_BUCKETS * N_L1 * N_L2];
alignas(64) extern int32_t l1_biases[MAX_OUTPUT_BUCKETS * N_L2];
alignas(64) extern float l2_weights[MAX_OUTPUT_BUCKETS * N_L2 * N_L3];
alignas(64) extern float l2_weights_transposed[MAX_OUTPUT_BUCKETS * N_L2 * N_L3];
alignas(64) extern float l2_biases[MAX_OUTPUT_BUCKETS * N_L3];
alignas(64) extern float l2_squared_weights[MAX_OUTPUT_BUCKETS * N_L2 * N_L3];
alignas(64) extern float l2_squared_biases[MAX_OUTPUT_BUCKETS * N_L3];
alignas(64) extern float l2_output_skip_weights[MAX_OUTPUT_BUCKETS * N_L2];
alignas(64) extern float output_weights[MAX_OUTPUT_BUCKETS * MAX_OUTPUT_WIDTH * N_OUTPUT];
alignas(64) extern float output_biases[MAX_OUTPUT_BUCKETS * N_OUTPUT];
alignas(64) extern float psqt_weights[N_FEATURES * MAX_OUTPUT_BUCKETS];
alignas(64) extern float psqt_biases[MAX_OUTPUT_BUCKETS];
alignas(64) extern int16_t quantized_l2_weights[N_L2 * N_L3];
alignas(64) extern int32_t quantized_l2_biases[N_L3];
alignas(64) extern int16_t quantized_output_weights[N_L3 * N_OUTPUT];
alignas(64) extern int32_t quantized_output_bias;

void Clear();
void Activate(const NetworkLayout & layout, DenseLayerFormat format);

// Declares how much of the two feature-indexed tables the network about to be
// read occupies. `input_weights` is sized for the largest layout the engine can
// load (~166 MB) while a typical network fills the first ~24 MB, so Clear()
// zeroes only the span a previous network reached: everything past it is
// already zero, by induction from the Clear() before that one, and from the
// kernel for the first load.
//
// Call this before reading, not after. The span then covers every byte the read
// could touch even if it fails partway through.
void NoteFeatureTableBytes(size_t input_weight_bytes, size_t psqt_weight_bytes);

} // namespace Network::EnyoStorage
