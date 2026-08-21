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

// The changed subset of a sorted active-feature list.  This is deliberately
// bounded by the total active-feature count: it is used to update an
// accumulator list in place without materialising the next full position.
struct IncrementalDelta {
    FeatureIndex removed[max_active_features];
    FeatureIndex added[max_active_features];
    size_t removed_size;
    size_t added_size;
};

FeatureIndex MakeIndex(
    enyo::Color perspective,
    uint8_t attacker,
    int from,
    int to,
    uint8_t attacked,
    int king_square);

std::array<ActiveFeatures, 2> GetActiveFeatures(const enyo::Board & board);

/// Updates both perspective lists for a single move. `board` is the position
/// after the move; `captured_*` identifies the captured piece before it was
/// removed (and therefore also handles en passant).  The lists stay sorted.
void UpdateActiveFeaturesIncrementally(
    const enyo::Board & board,
    enyo::Move move,
    enyo::PieceType captured_piece,
    enyo::square_t captured_square,
    const std::array<FeatureIndex *, 2> current_values,
    const std::array<size_t *, 2> current_sizes,
    std::array<IncrementalDelta, 2> & deltas);

/// Activates only the first occupied square revealed behind a bishop, rook, or
/// queen blocker. Direct attacks are deliberately excluded.
std::array<ActiveFeatures, 2> GetSliderXrayActiveFeatures(const enyo::Board & board);

} // namespace NNUE::Stockfish::FullThreats
