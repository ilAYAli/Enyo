#include "pawn_pairs.hpp"

#include "board.hpp"
#include "util.hpp"

#include <algorithm>
#include <array>

namespace nnue::pawn_pairs {
namespace {

constexpr int pawn_id(enyo::Color color, int square) {
    return 48 * static_cast<int>(color) + square - 8;
}

FeatureIndex make_index(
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
    const int id_a = pawn_id(
        static_cast<enyo::Color>(static_cast<int>(color) ^ static_cast<int>(perspective)),
        from_oriented);
    const int id_b = pawn_id(
        static_cast<enyo::Color>(static_cast<int>(paired_color) ^ static_cast<int>(perspective)),
        to_oriented);
    const int hi = std::max(id_a, id_b);
    const int lo = std::min(id_a, id_b);
    return static_cast<FeatureIndex>(index_base + hi * (hi - 1) / 2 + lo);
}

constexpr auto pawn_pair_masks = [] {
    std::array<uint64_t, 64> masks{};
    for (int square = 0; square < 64; ++square) {
        const int file = square % 8;
        for (int rank = 1; rank < 7; ++rank) {
            for (int adjacent_file = std::max(0, file - 1);
                 adjacent_file <= std::min(7, file + 1); ++adjacent_file) {
                const int target = rank * 8 + adjacent_file;
                if (target != square)
                    masks[square] |= uint64_t{1} << target;
            }
        }
    }
    return masks;
}();

uint64_t pawn_pair_mask(int square) {
    return pawn_pair_masks[square];
}

void push_features(
    uint64_t white, uint64_t black, enyo::Color perspective, int king_square, ActiveFeatures & active)
{
    uint64_t first = white;
    while (first) {
        const int from = enyo::pop_lsb(first);
        uint64_t partners = pawn_pair_mask(from) & first;
        while (partners)
            active.push(make_index(
                perspective, enyo::white, from,
                enyo::pop_lsb(partners), enyo::white, king_square));
        partners = pawn_pair_mask(from) & black;
        while (partners)
            active.push(make_index(
                perspective, enyo::white, from,
                enyo::pop_lsb(partners), enyo::black, king_square));
    }

    uint64_t second = black;
    while (second) {
        const int from = enyo::pop_lsb(second);
        uint64_t partners = pawn_pair_mask(from) & second;
        while (partners)
            active.push(make_index(
                perspective, enyo::black, from,
                enyo::pop_lsb(partners), enyo::black, king_square));
    }
}

void king_squares(const enyo::Board & board, int (&out)[2]) {
    out[0] = to_nnue_square(enyo::lsb(board.pt_bb[enyo::white][enyo::king]));
    out[1] = to_nnue_square(enyo::lsb(board.pt_bb[enyo::black][enyo::king]));
}

} // namespace

std::array<ActiveFeatures, 2> get_active_features(const enyo::Board & board) {
    int king_square[2];
    king_squares(board, king_square);
    std::array<ActiveFeatures, 2> features;
    for (const enyo::Color perspective : {enyo::white, enyo::black}) {
        push_features(board.pt_bb[enyo::white][enyo::pawn], board.pt_bb[enyo::black][enyo::pawn],
                      perspective, king_square[perspective], features[perspective]);
        features[perspective].sort();
    }
    return features;
}

void list_features(const enyo::Board & board, enyo::Color perspective, ActiveFeatures & out) {
    push_features(board.pt_bb[enyo::white][enyo::pawn], board.pt_bb[enyo::black][enyo::pawn], perspective,
                  to_nnue_square(enyo::lsb(board.pt_bb[perspective][enyo::king])), out);
}

void append_incremental_deltas(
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

    const uint64_t after[2] = {
        board.pt_bb[enyo::white][enyo::pawn], board.pt_bb[enyo::black][enyo::pawn]};
    uint64_t before[2] = {after[enyo::white], after[enyo::black]};
    if (pawn_moved) {
        before[mover] &= ~(uint64_t{1} << move.dst_sq());
        before[mover] |= uint64_t{1} << move.src_sq();
    }
    if (captured_piece == enyo::pawn)
        before[~mover] |= uint64_t{1} << captured_square;

    int king_square[2];
    king_squares(board, king_square);

    const uint64_t added[2] = {
        after[enyo::white] & ~before[enyo::white],
        after[enyo::black] & ~before[enyo::black]};
    const uint64_t removed[2] = {
        before[enyo::white] & ~after[enyo::white],
        before[enyo::black] & ~after[enyo::black]};

    for (int side = enyo::white; side <= enyo::black; ++side) {
        const auto generate = [&](uint64_t changed_white, uint64_t changed_black,
                                  const uint64_t * pawns, DeltaList<256> & out,
                                  bool is_added) {
            uint64_t changed = changed_white | changed_black;
            const uint64_t unchanged = (pawns[enyo::white] | pawns[enyo::black]) & ~changed;
            while (changed) {
                const int from = enyo::pop_lsb(changed);
                const uint64_t partners = pawn_pair_mask(from) & (unchanged | changed);
                const auto color = (pawns[enyo::black] & (uint64_t{1} << from))
                    ? enyo::black : enyo::white;
                const auto emit = [&](uint64_t pieces, enyo::Color paired_color) {
                    while (pieces) {
                        const FeatureIndex index = make_index(
                            static_cast<enyo::Color>(side), color, from,
                            enyo::pop_lsb(pieces), paired_color, king_square[side]);
                        if (is_added)
                            out.add(index);
                        else
                            out.remove(index);
                    }
                };
                emit(pawns[enyo::black] & partners, enyo::black);
                emit(pawns[enyo::white] & partners, enyo::white);
            }
        };

        generate(added[enyo::white], added[enyo::black], after, *deltas[side], true);
        generate(removed[enyo::white], removed[enyo::black], before,
                 *deltas[side], false);
    }
}

} // namespace nnue::pawn_pairs
