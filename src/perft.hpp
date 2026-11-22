#pragma once
#include <print>

#include "board.hpp"
#include "movegen.hpp"
#include <cstdint>
#include <chrono>

namespace enyo {

static inline uint64_t print_leaf_nodes(Board & b)
{
    auto moves = b.side == white
        ? generate_legal_moves<white, false, false>(b)
        : generate_legal_moves<black, false, false>(b);
    for (auto const move : moves) {
        std::print("  {} {}\n", move, 1);
    }
    std::print("\n{}\n", moves.size());
    return moves.size();
}

template <Color Us, bool Verbose>
inline uint64_t perft_impl(Board & b, int depth)
{
    constexpr auto Them = ~Us;
    uint64_t total_leaf_nodes = 0;
    auto moves = generate_legal_moves<Us, false, false>(b);
    for (auto const move : moves) {
        if (depth == 1) return moves.size();

        apply_move<Us>(b, move);
        auto const leaf_nodes = perft_impl<Them, false>(b, depth - 1);
        if constexpr (Verbose) std::print("{} {}\n", move, leaf_nodes);
        total_leaf_nodes += leaf_nodes;
        revert_move<Us>(b);
    }
    return total_leaf_nodes;
}

template <bool Verbose = false>
uint64_t perft(Board & b, int depth)
{
    if (depth == 1) {
        return print_leaf_nodes(b);
    }

    auto start_time = std::chrono::high_resolution_clock::now();
    uint64_t const total_leaf_nodes = b.side == white
        ? perft_impl<white, Verbose>(b, depth)
        : perft_impl<black, Verbose>(b, depth);

    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = static_cast<double>(std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time).count());

    if constexpr (Verbose) {
        std::print("\n{} nodes in {:.6f} sec, ", total_leaf_nodes, duration / 1000.0);
        auto nodes_per_second = static_cast<int>(static_cast<double>(total_leaf_nodes) * 1000.0 / duration);
        std::print("{:0.6f} Mnps\n", nodes_per_second / 1000000.0);
    }

    return total_leaf_nodes;
}


} // enyo

