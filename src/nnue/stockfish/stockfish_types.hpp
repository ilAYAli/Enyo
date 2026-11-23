#pragma once

#include "types.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>

namespace NNUE::Stockfish {

using FeatureIndex = uint32_t;

constexpr int square_count = 64;
constexpr int piece_count = 16;
constexpr int output_buckets = 8;
constexpr int hidden_size = 1024;
// The other accumulator width an architecture-26 net may have.
constexpr int hidden_size_1280 = 1280;

constexpr int ToStockfishSquare(enyo::square_t square) {
    return static_cast<int>(square) ^ 7;
}

constexpr uint8_t ToStockfishPiece(enyo::Color color, enyo::PieceType piece) {
    return static_cast<uint8_t>(
        static_cast<int>(piece) + (static_cast<int>(color) << 3));
}

constexpr int PieceType(uint8_t piece) {
    return piece & 7;
}

constexpr int PieceColor(uint8_t piece) {
    return piece >> 3;
}

template<size_t Capacity>
struct FeatureList {
    std::array<FeatureIndex, Capacity> values{};
    size_t size = 0;

    void push(FeatureIndex index) {
        assert(size < values.max_size());
        values[size++] = index;
    }

    void sort() {
        std::sort(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(size));
    }
};

// One node's feature changes. Only [0, *_size) is ever read, so the arrays
// are left uninitialised: zeroing them costs stores on every update.
template<size_t Capacity>
struct DeltaList {
    std::array<FeatureIndex, Capacity> added;
    std::array<FeatureIndex, Capacity> removed;
    size_t added_size = 0;
    size_t removed_size = 0;

    void add(FeatureIndex index) {
        assert(added_size < Capacity);
        added[added_size++] = index;
    }
    void remove(FeatureIndex index) {
        assert(removed_size < Capacity);
        removed[removed_size++] = index;
    }
};

struct DeltaView {
    std::span<const FeatureIndex> added;
    std::span<const FeatureIndex> removed;

    template<size_t Capacity>
    DeltaView(const DeltaList<Capacity> & list)
        : added(list.added.data(), list.added_size), removed(list.removed.data(), list.removed_size)
    {}
    DeltaView(std::span<const FeatureIndex> added_, std::span<const FeatureIndex> removed_)
        : added(added_), removed(removed_)
    {}
};

} // namespace NNUE::Stockfish
