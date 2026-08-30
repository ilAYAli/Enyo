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

} // namespace NNUE::Stockfish::PawnPairs
