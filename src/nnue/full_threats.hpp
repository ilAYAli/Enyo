#pragma once

#include "feature_types.hpp"

#include <array>

namespace enyo {
class Board;
}

namespace nnue::full_threats {

inline constexpr uint32_t hash_value = 0x2e6b9d04u;
inline constexpr FeatureIndex dimensions = 59808;
inline constexpr size_t max_active_features = 256;
using ActiveFeatures = FeatureList<max_active_features>;

using IncrementalDelta = DeltaList<max_active_features>;

FeatureIndex make_index(
    enyo::Color perspective,
    uint8_t attacker,
    int from,
    int to,
    uint8_t attacked,
    int king_square);

std::array<ActiveFeatures, 2> get_active_features(const enyo::Board & board);

// Appends one perspective's features, unsorted.
void list_features(const enyo::Board & board, enyo::Color perspective, ActiveFeatures & out);

/// Both perspectives' feature changes for a single move.
/// `board` is the position after the move; `captured_*` identifies the
/// captured piece before it was removed (and therefore also handles en
/// passant).
void update_active_features_incrementally(
    const enyo::Board & board,
    enyo::Move move,
    enyo::PieceType captured_piece,
    enyo::square_t captured_square,
    const std::array<IncrementalDelta *, 2> deltas);

} // namespace nnue::full_threats
