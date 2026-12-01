#pragma once

#include "full_threats.hpp"
#include "feature_types.hpp"

#include <array>

namespace enyo {
class Board;
}

namespace nnue::legacy_full_threats {

inline constexpr uint32_t hash_value = 0x8f234cb8u;
inline constexpr FeatureIndex dimensions = 60720;
inline constexpr size_t max_active_features = 128;
using ActiveFeatures = FeatureList<max_active_features>;

std::array<ActiveFeatures, 2> get_active_features(const enyo::Board & board);

/// Same contract as full_threats::update_active_features_incrementally, for the
/// legacy feature set.
void update_active_features_incrementally(
    const enyo::Board & board,
    enyo::Move move,
    enyo::PieceType captured_piece,
    enyo::square_t captured_square,
    const std::array<full_threats::IncrementalDelta *, 2> deltas);

} // namespace nnue::legacy_full_threats
