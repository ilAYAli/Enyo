#pragma once

#include "feature_types.hpp"

namespace enyo {
class Board;
}

namespace nnue::halfka_v2_hm {

inline constexpr uint32_t hash_value = 0x7f234cb8u;
inline constexpr FeatureIndex dimensions = 22528;
inline constexpr size_t max_active_features = 32;
using ActiveFeatures = FeatureList<max_active_features>;

FeatureIndex make_index(
    enyo::Color perspective,
    enyo::square_t square,
    enyo::PieceType piece,
    enyo::Color piece_color,
    enyo::square_t king_square);

ActiveFeatures get_active_features(const enyo::Board & board, enyo::Color perspective);

} // namespace nnue::halfka_v2_hm
