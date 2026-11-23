#pragma once

#include "stockfish_types.hpp"

#include <array>

namespace enyo {
class Board;
}

namespace NNUE::Stockfish::FullThreats {

inline constexpr uint32_t hash_value = 0x2e6b9d04u;
inline constexpr FeatureIndex dimensions = 59808;
inline constexpr size_t max_active_features = 256;
using ActiveFeatures = FeatureList<max_active_features>;

using IncrementalDelta = DeltaList<max_active_features>;

FeatureIndex MakeIndex(
    enyo::Color perspective,
    uint8_t attacker,
    int from,
    int to,
    uint8_t attacked,
    int king_square);

std::array<ActiveFeatures, 2> GetActiveFeatures(const enyo::Board & board);

/// Both perspectives' feature changes for a single move, each list sorted.
/// `board` is the position after the move; `captured_*` identifies the
/// captured piece before it was removed (and therefore also handles en
/// passant).
void UpdateActiveFeaturesIncrementally(
    const enyo::Board & board,
    enyo::Move move,
    enyo::PieceType captured_piece,
    enyo::square_t captured_square,
    const std::array<IncrementalDelta *, 2> deltas);

} // namespace NNUE::Stockfish::FullThreats
