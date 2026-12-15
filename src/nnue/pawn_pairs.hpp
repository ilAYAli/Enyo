#pragma once

#include "feature_types.hpp"

#include <array>

namespace enyo {
class Board;
}

namespace nnue::pawn_pairs {

inline constexpr uint32_t hash_value = 0x86f2b1ddu;
inline constexpr FeatureIndex dimensions = 4560;
inline constexpr FeatureIndex index_base = 59808;
inline constexpr size_t max_active_features = 256;
using ActiveFeatures = FeatureList<max_active_features>;

std::array<ActiveFeatures, 2> get_active_features(const enyo::Board & board);

// Appends one perspective's features, unsorted.
void list_features(const enyo::Board & board, enyo::Color perspective, ActiveFeatures & out);

/// Adds the pair-feature changes of a move to `deltas` (`board` is after the
/// move). Leaves them alone when no pawn moved, appeared or disappeared.
void append_incremental_deltas(
    const enyo::Board & board,
    enyo::Move move,
    enyo::PieceType captured_piece,
    enyo::square_t captured_square,
    const std::array<DeltaList<256> *, 2> deltas);

} // namespace nnue::pawn_pairs
