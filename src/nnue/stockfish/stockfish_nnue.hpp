#pragma once

#include "nnue/load_result.hpp"

#include <array>
#include <cstddef>
#include <memory>
#include <string_view>

namespace enyo {
class Board;
}

namespace NNUE::Stockfish {

class Model;

LoadResult LoadNetwork(const char * path);
// Makes `model` the active evaluator; native nets load through this too.
void Activate(std::unique_ptr<Model> model);
bool Enabled();
bool UsesPawnPairs();
uint64_t Generation();
std::string_view Description();

class State {
public:
    State();
    ~State();
    State(const State & other);
    State & operator=(const State & other);
    State(State && other) noexcept;
    State & operator=(State && other) noexcept;

    void Prepare(const enyo::Board & board, size_t ply);
    int Evaluate(const enyo::Board & board, size_t ply);
    // The net's PSQT and positional terms for the side to move, in Stockfish
    // internal units, before Evaluate's scaling (trainer parity checks).
    std::array<int, 2> EvaluateTerms(const enyo::Board & board, size_t ply);
    void Clear();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace NNUE::Stockfish
