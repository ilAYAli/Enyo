#pragma once

#include "types.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>

namespace nnue {

using FeatureIndex = uint32_t;

constexpr int square_count = 64;
constexpr int piece_count = 16;
constexpr int output_buckets = 8;
constexpr int hidden_size = 1024;
// The other accumulator width an Enyo net may have.
constexpr int hidden_size_1280 = 1280;

constexpr int to_nnue_square(enyo::square_t square) {
    return static_cast<int>(square) ^ 7;
}

constexpr uint8_t to_nnue_piece(enyo::Color color, enyo::PieceType piece) {
    return static_cast<uint8_t>(
        static_cast<int>(piece) + (static_cast<int>(color) << 3));
}

constexpr int net_piece_type(uint8_t piece) {
    return piece & 7;
}

constexpr int net_piece_color(uint8_t piece) {
    return piece >> 3;
}

// The sizes come first: with them after a long array, every use of a list
// touches one more cache line.
template <size_t Capacity>
struct FeatureList {
    size_t size = 0;
    std::array<FeatureIndex, Capacity> values{};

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
template <size_t Capacity>
struct DeltaList {
    size_t added_size = 0;
    size_t removed_size = 0;
    std::array<FeatureIndex, Capacity> added;
    std::array<FeatureIndex, Capacity> removed;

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

    template <size_t Capacity>
    DeltaView(const DeltaList<Capacity> & list)
        : added(list.added.data(), list.added_size), removed(list.removed.data(), list.removed_size)
    {}
    DeltaView(std::span<const FeatureIndex> added_, std::span<const FeatureIndex> removed_)
        : added(added_), removed(removed_)
    {}
};

} // namespace nnue
