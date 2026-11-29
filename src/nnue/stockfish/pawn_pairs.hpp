#pragma once

#include "stockfish_types.hpp"

#include <array>

namespace enyo {
class Board;
}

namespace NNUE::Stockfish::PawnPairs {

inline constexpr uint32_t hash_value = 0x86f2b1ddu;
inline constexpr FeatureIndex dimensions = 4560;
inline constexpr FeatureIndex index_base = 59808;
inline constexpr size_t max_active_features = 256;
using ActiveFeatures = FeatureList<max_active_features>;

std::array<ActiveFeatures, 2> GetActiveFeatures(const enyo::Board & board);

/// Adds the pair-feature changes of a move to `deltas` (`board` is after the
/// move). Leaves them alone when no pawn moved, appeared or disappeared.
void AppendIncrementalDeltas(
    const enyo::Board & board,
    enyo::Move move,
    enyo::PieceType captured_piece,
    enyo::square_t captured_square,
    const std::array<DeltaList<256> *, 2> deltas);

} // namespace NNUE::Stockfish::PawnPairs
