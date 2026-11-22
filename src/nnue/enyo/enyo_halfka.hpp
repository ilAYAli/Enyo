#pragma once

// Architecture-26 input_set 1: Enyo HalfKA, 32 king buckets x 12 piece planes
// x 64 squares = 24576 features per perspective. This is exactly the layout of
// Enyo's earlier native nets (architectures 24 and 25; king-bucket layout
// after Berserk). For perspective `view` (0 white, 1 black), with squares
// numbered a8 = 0 .. h1 = 63 (net = enyo_square ^ 63, Enyo being h1 = 0):
//
//   orient  = (king on files a-d ? 7 : 0) ^ (56 * view)
//   bucket  = KING_BUCKETS[orient ^ net(king)]    (table in enyo_halfka.cpp)
//   plane   = 6 * (piece colour != view) + (piece type - 1)
//             (own pawn..king = 0..5, opponent pawn..king = 6..11)
//   feature = bucket * 768 + plane * 64 + (orient ^ net(square))
//
// so every perspective sees its own back rank as rank 1 and its king on files
// e-h; buckets 0-3 are its own back rank, e/h file = 0/3, and each rank up
// adds 4. Unlike HalfKAv2_hm (input_set 0) the two kings keep separate planes.
// As there, every move of a perspective's own king changes its bucket or its
// orientation (d1-e1 keeps the bucket but flips the files) and so rewrites
// all of that perspective's features; the incremental update recomputes them.

#include "nnue/stockfish/stockfish_types.hpp"

namespace enyo {
class Board;
}

namespace NNUE::Enyo::HalfKa {

using Stockfish::FeatureIndex;

inline constexpr FeatureIndex dimensions = 32 * 12 * 64;
inline constexpr size_t max_active_features = 32;
using ActiveFeatures = Stockfish::FeatureList<max_active_features>;

FeatureIndex MakeIndex(
    enyo::Color perspective,
    enyo::square_t square,
    enyo::PieceType piece,
    enyo::Color piece_color,
    enyo::square_t king_square);

ActiveFeatures GetActiveFeatures(const enyo::Board & board, enyo::Color perspective);

} // namespace NNUE::Enyo::HalfKa
