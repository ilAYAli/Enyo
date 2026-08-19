#pragma once

#include "nnue/load_result.hpp"

namespace enyo { class Board; }

namespace Network::Reckless {

// Reckless v60 raw networks are intentionally kept separate from Enyo's
// native container formats.  They use a different feature set and first-layer
// transform, but can still be evaluated by Enyo's search.
NNUE::LoadResult LoadNetwork(const char* path);
void Clear();
bool Loaded();
int Evaluate(const enyo::Board& board);

} // namespace Network::Reckless
