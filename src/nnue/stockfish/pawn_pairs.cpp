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

std::array<ActiveFeatures, 2> FeaturesOf(uint64_t white, uint64_t black, const int (&king_square)[2]) {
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

void KingSquares(const enyo::Board & board, int (&out)[2]) {
    out[0] = ToStockfishSquare(enyo::lsb(board.pt_bb[enyo::white][enyo::king]));
    out[1] = ToStockfishSquare(enyo::lsb(board.pt_bb[enyo::black][enyo::king]));
}

} // namespace

std::array<ActiveFeatures, 2> GetActiveFeatures(const enyo::Board & board) {
    int king_square[2];
    KingSquares(board, king_square);
    return FeaturesOf(board.pt_bb[enyo::white][enyo::pawn], board.pt_bb[enyo::black][enyo::pawn], king_square);
}

void AppendIncrementalDeltas(
    const enyo::Board & board,
    enyo::Move move,
    enyo::PieceType captured_piece,
    enyo::square_t captured_square,
    const std::array<DeltaList<256> *, 2> deltas)
{
    const enyo::Color mover = move.src_color();
    const bool pawn_moved = move.src_piece() == enyo::pawn;
    if (!pawn_moved && captured_piece != enyo::pawn)
        return;

    uint64_t before[2] = {board.pt_bb[enyo::white][enyo::pawn], board.pt_bb[enyo::black][enyo::pawn]};
    if (pawn_moved) {
        before[mover] &= ~(uint64_t{1} << move.dst_sq());
        before[mover] |= uint64_t{1} << move.src_sq();
    }
    if (captured_piece == enyo::pawn)
        before[~mover] |= uint64_t{1} << captured_square;

    int king_square[2];
    KingSquares(board, king_square);
    const auto old_features = FeaturesOf(before[enyo::white], before[enyo::black], king_square);
    const auto new_features = GetActiveFeatures(board);
    for (int side = enyo::white; side <= enyo::black; ++side) {
        const auto & was = old_features[side];
        const auto & now = new_features[side];
        size_t i = 0, j = 0;
        while (i < was.size || j < now.size) {
            if (j == now.size || (i < was.size && was.values[i] < now.values[j]))
                deltas[side]->remove(was.values[i++]);
            else if (i == was.size || now.values[j] < was.values[i])
                deltas[side]->add(now.values[j++]);
            else
                ++i, ++j;
        }
    }
}

} // namespace NNUE::Stockfish::PawnPairs
