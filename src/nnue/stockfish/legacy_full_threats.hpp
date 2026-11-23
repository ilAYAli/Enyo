#pragma once

#include "full_threats.hpp"
#include "stockfish_types.hpp"

#include <array>

namespace enyo {
class Board;
}

namespace NNUE::Stockfish::LegacyFullThreats {

inline constexpr uint32_t hash_value = 0x8f234cb8u;
inline constexpr FeatureIndex dimensions = 60720;
inline constexpr size_t max_active_features = 128;
using ActiveFeatures = FeatureList<max_active_features>;

std::array<ActiveFeatures, 2> GetActiveFeatures(const enyo::Board & board);

/// Same contract as FullThreats::UpdateActiveFeaturesIncrementally, for the
/// legacy feature set.
void UpdateActiveFeaturesIncrementally(
    const enyo::Board & board,
    enyo::Move move,
    enyo::PieceType captured_piece,
    enyo::square_t captured_square,
    const std::array<FullThreats::IncrementalDelta *, 2> deltas);

} // namespace NNUE::Stockfish::LegacyFullThreats
