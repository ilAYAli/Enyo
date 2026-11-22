// King-bucket layout after Berserk (GPLv3), as in Enyo's earlier native nets.

#include "enyo_halfka.hpp"

#include "board.hpp"
#include "util.hpp"

#include <array>
#include <cstdint>

namespace NNUE::Enyo::HalfKa {
namespace {

constexpr int planes = 12;

// Indexed by the oriented king square, a8 = 0 from the perspective's side.
constexpr std::array<uint8_t, 64> king_buckets = {
    31, 30, 29, 28, 28, 29, 30, 31,
    27, 26, 25, 24, 24, 25, 26, 27,
    23, 22, 21, 20, 20, 21, 22, 23,
    19, 18, 17, 16, 16, 17, 18, 19,
    15, 14, 13, 12, 12, 13, 14, 15,
    11, 10,  9,  8,  8,  9, 10, 11,
     7,  6,  5,  4,  4,  5,  6,  7,
     3,  2,  1,  0,  0,  1,  2,  3,
};

constexpr int ToNetSquare(enyo::square_t square) {
    return static_cast<int>(square) ^ 63;
}

} // namespace

FeatureIndex MakeIndex(
    enyo::Color perspective,
    enyo::square_t square,
    enyo::PieceType piece,
    enyo::Color piece_color,
    enyo::square_t king_square)
{
    const int king = ToNetSquare(king_square);
    const int orient = ((king & 4) ? 0 : 7) ^ (56 * static_cast<int>(perspective));
    const int plane = 6 * static_cast<int>(piece_color != perspective)
        + static_cast<int>(piece) - static_cast<int>(enyo::pawn);
    return static_cast<FeatureIndex>(
        king_buckets[static_cast<size_t>(orient ^ king)] * planes * Stockfish::square_count
        + plane * Stockfish::square_count
        + (orient ^ ToNetSquare(square)));
}

ActiveFeatures GetActiveFeatures(const enyo::Board & board, enyo::Color perspective) {
    ActiveFeatures features;
    const auto king_square = static_cast<enyo::square_t>(
        enyo::lsb(board.pt_bb[perspective][enyo::king]));

    for (int color = enyo::white; color <= enyo::black; ++color) {
        for (int piece = enyo::pawn; piece <= static_cast<int>(enyo::king); ++piece) {
            uint64_t pieces = board.pt_bb[color][piece];
            while (pieces) {
                const auto square = static_cast<enyo::square_t>(enyo::pop_lsb(pieces));
                features.values[features.size++] = MakeIndex(
                    perspective,
                    square,
                    static_cast<enyo::PieceType>(piece),
                    static_cast<enyo::Color>(color),
                    king_square);
            }
        }
    }

    features.sort();
    return features;
}

} // namespace NNUE::Enyo::HalfKa
