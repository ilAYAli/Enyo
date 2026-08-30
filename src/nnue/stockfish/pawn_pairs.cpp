#include "pawn_pairs.hpp"

#include "board.hpp"
#include "util.hpp"

#include <algorithm>

namespace NNUE::Stockfish::PawnPairs {
namespace {

constexpr int PawnId(enyo::Color color, int square) {
    return 48 * static_cast<int>(color) + square - 8;
}

FeatureIndex MakeIndex(
    enyo::Color perspective,
    enyo::Color color,
    int from,
    int to,
    enyo::Color paired_color,
    int king_square)
{
    const int orientation = (king_square % 8 < 4 ? 0 : 7)
        ^ (56 * static_cast<int>(perspective));
    const int from_oriented = (from ^ 7) ^ orientation;
    const int to_oriented = (to ^ 7) ^ orientation;
    const int id_a = PawnId(
        static_cast<enyo::Color>(static_cast<int>(color) ^ static_cast<int>(perspective)),
        from_oriented);
    const int id_b = PawnId(
        static_cast<enyo::Color>(static_cast<int>(paired_color) ^ static_cast<int>(perspective)),
        to_oriented);
    const int hi = std::max(id_a, id_b);
    const int lo = std::min(id_a, id_b);
    return static_cast<FeatureIndex>(index_base + hi * (hi - 1) / 2 + lo);
}

uint64_t PawnPairMask(int square) {
    const int file = square % 8;
    uint64_t mask = 0;
    for (int rank = 1; rank < 7; ++rank) {
        for (int adjacent_file = std::max(0, file - 1);
             adjacent_file <= std::min(7, file + 1); ++adjacent_file) {
            const int target = rank * 8 + adjacent_file;
            if (target != square)
                mask |= uint64_t{1} << target;
        }
    }
    return mask;
}

} // namespace

std::array<ActiveFeatures, 2> GetActiveFeatures(const enyo::Board & board) {
    const uint64_t white = board.pt_bb[enyo::white][enyo::pawn];
    const uint64_t black = board.pt_bb[enyo::black][enyo::pawn];
    const int king_square[2] = {
        ToStockfishSquare(enyo::lsb(board.pt_bb[enyo::white][enyo::king])),
        ToStockfishSquare(enyo::lsb(board.pt_bb[enyo::black][enyo::king])),
    };
    std::array<ActiveFeatures, 2> features;

    for (int perspective = enyo::white; perspective <= enyo::black; ++perspective) {
        auto & active = features[perspective];
        uint64_t first = white;
        while (first) {
            const int from = enyo::pop_lsb(first);
            uint64_t partners = PawnPairMask(from) & first;
            while (partners)
                active.push(MakeIndex(
                    static_cast<enyo::Color>(perspective), enyo::white, from,
                    enyo::pop_lsb(partners), enyo::white, king_square[perspective]));
            partners = PawnPairMask(from) & black;
            while (partners)
                active.push(MakeIndex(
                    static_cast<enyo::Color>(perspective), enyo::white, from,
                    enyo::pop_lsb(partners), enyo::black, king_square[perspective]));
        }

        uint64_t second = black;
        while (second) {
            const int from = enyo::pop_lsb(second);
            uint64_t partners = PawnPairMask(from) & second;
            while (partners)
                active.push(MakeIndex(
                    static_cast<enyo::Color>(perspective), enyo::black, from,
                    enyo::pop_lsb(partners), enyo::black, king_square[perspective]));
        }
        active.sort();
    }
    return features;
}

} // namespace NNUE::Stockfish::PawnPairs
