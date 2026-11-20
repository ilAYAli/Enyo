#pragma once

// Move-driven update of a sorted threat-feature list, shared by the FullThreats
// and LegacyFullThreats feature sets. `board` is the position after the move.
// Only attackers on a changed square, or able to reach one, can gain or lose a
// feature, so only they are re-enumerated before and after the move; the
// difference is applied to the sorted list in place and reported in `deltas`.
//
// Rules supplies the feature set's contract:
//   static bool IsTarget(enyo::PieceType attacker, enyo::PieceType attacked);
//   static FeatureIndex MakeIndex(enyo::Color, uint8_t attacker, int from,
//                                 int to, uint8_t attacked, int king_square);
//   static constexpr FeatureIndex dimensions;
//   static constexpr bool pawn_push;  // a pawn "threatens" a pawn straight ahead
// A king move that changes a perspective's orientation is not handled here:
// every feature of that perspective changes, and the caller must refresh.

#include "board.hpp"
#include "full_threats.hpp"
#include "magic/magic.hpp"
#include "precalc/knight_attacks.hpp"
#include "stockfish_types.hpp"
#include "util.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace NNUE::Stockfish::ThreatIncremental {

struct PieceOnSquare {
    enyo::Color color = enyo::white;
    enyo::PieceType type = enyo::no_piece_type;

    explicit operator bool() const { return type != enyo::no_piece_type; }
};

// Unlike FeatureList, local deltas do not need their backing arrays cleared.
// Keeping this trivial avoids zeroing 2 KB on every accumulator update.
struct IncrementalFeatures {
    FeatureIndex values[FullThreats::max_active_features];
    size_t size;

    void push(FeatureIndex index) {
        assert(size < FullThreats::max_active_features);
        values[size++] = index;
    }

    void sort() {
        std::sort(values, values + size);
    }
};

// RayBeyond()[from][through]: `through` and every square past it on the
// line from `from` (empty when the squares are not aligned).
inline const std::array<std::array<uint64_t, 64>, 64> & RayBeyond() {
    static const auto table = [] {
        std::array<std::array<uint64_t, 64>, 64> rays{};
        for (int from = 0; from < 64; ++from) {
            for (int through = 0; through < 64; ++through) {
                if (from == through)
                    continue;
                const int df = through % 8 - from % 8;
                const int dr = through / 8 - from / 8;
                if (df != 0 && dr != 0 && std::abs(df) != std::abs(dr))
                    continue;
                const int sf = (df > 0) - (df < 0);
                const int sr = (dr > 0) - (dr < 0);
                for (int file = through % 8, rank = through / 8;
                     file >= 0 && file < 8 && rank >= 0 && rank < 8;
                     file += sf, rank += sr)
                    rays[from][through] |= uint64_t{1} << (rank * 8 + file);
            }
        }
        return rays;
    }();
    return table;
}

// Insertion sort: the per-move change lists hold a handful of entries.
inline void SortSmall(FeatureIndex * values, size_t size) {
    for (size_t i = 1; i < size; ++i) {
        const FeatureIndex value = values[i];
        size_t j = i;
        for (; j > 0 && values[j - 1] > value; --j)
            values[j] = values[j - 1];
        values[j] = value;
    }
}

template <typename Rules>
void UpdateThreatsIncrementally(
    const enyo::Board & board,
    enyo::Move move,
    enyo::PieceType captured_piece,
    enyo::square_t captured_square,
    const std::array<FeatureIndex *, 2> current_values,
    const std::array<size_t *, 2> current_sizes,
    std::array<FullThreats::IncrementalDelta, 2> & deltas)
{
    // The move is replayed as single-piece steps, Stockfish style: each
    // removal or placement changes only the piece's own threats, the threats
    // onto its square, and the one slider ray per attacker that the square
    // opens or closes. Kings neither threaten nor are threatened, but they
    // still block rays.
    const enyo::Color mover = move.src_color();
    const enyo::square_t src = move.src_sq();
    const enyo::square_t dst = move.dst_sq();
    const bool capture = captured_piece != enyo::no_piece_type;
    const enyo::PieceType arrived = move.flags() == enyo::Move::Flags::promote
        ? move.promo_piece()
        : move.src_piece();

    // Mutable copy of the position, rewound to before the move.
    enyo::PieceType type_at[64];
    std::memcpy(type_at, board.pt_mb, sizeof(type_at));
    uint64_t by_color[2] = {board.color_bb[enyo::white], board.color_bb[enyo::black]};
    const auto put = [&](enyo::square_t sq, enyo::Color color, enyo::PieceType type) {
        type_at[sq] = type;
        by_color[color] |= uint64_t{1} << sq;
    };
    const auto clear = [&](enyo::square_t sq) {
        by_color[enyo::white] &= ~(uint64_t{1} << sq);
        by_color[enyo::black] &= ~(uint64_t{1} << sq);
    };

    enyo::square_t rook_from = enyo::nosquare;
    enyo::square_t rook_to = enyo::nosquare;
    if (move.flags() == enyo::Move::Flags::castle) {
        const bool kingside = dst < src;
        rook_from = mover == enyo::white
            ? (kingside ? enyo::h1 : enyo::a1)
            : (kingside ? enyo::h8 : enyo::a8);
        rook_to = mover == enyo::white
            ? (kingside ? enyo::f1 : enyo::d1)
            : (kingside ? enyo::f8 : enyo::d8);
    }

    clear(dst);
    put(src, mover, move.src_piece());
    if (capture)
        put(captured_square, ~mover, captured_piece);
    if (rook_from != enyo::nosquare) {
        clear(rook_to);
        put(rook_from, mover, enyo::rook);
    }

    const std::array<int, 2> king_square = {
        ToStockfishSquare(static_cast<enyo::square_t>(enyo::lsb(board.pt_bb[enyo::white][enyo::king]))),
        ToStockfishSquare(static_cast<enyo::square_t>(enyo::lsb(board.pt_bb[enyo::black][enyo::king]))),
    };

    std::array<IncrementalFeatures, 2> removed;
    std::array<IncrementalFeatures, 2> added;
    for (int side = enyo::white; side <= enyo::black; ++side) {
        removed[side].size = 0;
        added[side].size = 0;
    }

    const auto occupied = [&] { return by_color[enyo::white] | by_color[enyo::black]; };
    const auto color_at = [&](enyo::square_t sq) {
        return (by_color[enyo::black] >> sq) & 1 ? enyo::black : enyo::white;
    };
    const auto is_slider = [](enyo::PieceType type) {
        return type == enyo::bishop || type == enyo::rook || type == enyo::queen;
    };
    const auto slider_attacks = [](enyo::PieceType type, enyo::square_t sq, uint64_t occ) {
        if (type == enyo::bishop)
            return enyo::get_bishop_attacks(sq, occ);
        if (type == enyo::rook)
            return enyo::get_rook_attacks(sq, occ);
        return enyo::get_bishop_attacks(sq, occ) | enyo::get_rook_attacks(sq, occ);
    };

    // A feature from (attacker on `from`) onto (target on `to`), if it counts.
    const auto emit = [&](enyo::Color attacker_color, enyo::PieceType attacker,
                          enyo::square_t from, enyo::Color target_color,
                          enyo::PieceType target, enyo::square_t to, bool push,
                          std::array<IncrementalFeatures, 2> & out) {
        if (attacker == enyo::king || target == enyo::king || target == enyo::no_piece_type)
            return;
        if (push ? !Rules::pawn_push || target != enyo::pawn
                 : !Rules::IsTarget(attacker, target))
            return;
        const uint8_t attacker_sf = ToStockfishPiece(attacker_color, attacker);
        const uint8_t target_sf = ToStockfishPiece(target_color, target);
        for (int side = enyo::white; side <= enyo::black; ++side) {
            const FeatureIndex index = Rules::MakeIndex(
                static_cast<enyo::Color>(side), attacker_sf, from ^ 7, to ^ 7,
                target_sf, king_square[side]);
            if (index < Rules::dimensions)
                out[side].push(index);
        }
    };

    const auto pawn_forward = [](enyo::Color color, enyo::square_t sq) -> int {
        const int rank = sq / 8 + (color == enyo::white ? 1 : -1);
        return rank < 0 || rank >= 8 ? -1 : rank * 8 + sq % 8;
    };

    // Every feature of the piece on `sq` onto other pieces.
    const auto own_features = [&](enyo::square_t sq, std::array<IncrementalFeatures, 2> & out) {
        const enyo::Color color = color_at(sq);
        const enyo::PieceType type = type_at[sq];
        if (type == enyo::king)
            return;
        const uint64_t occ = occupied();
        uint64_t targets;
        if (type == enyo::pawn) {
            const int forward = pawn_forward(color, sq);
            if (forward < 0)
                return;
            targets = 0;
            const int file = sq % 8;
            if (file > 0)
                targets |= uint64_t{1} << (forward - 1);
            if (file < 7)
                targets |= uint64_t{1} << (forward + 1);
            if constexpr (Rules::pawn_push) {
                if ((occ >> forward) & 1)
                    emit(color, type, sq, color_at(static_cast<enyo::square_t>(forward)),
                         type_at[forward], static_cast<enyo::square_t>(forward), true, out);
            }
        } else if (type == enyo::knight) {
            targets = enyo::knight_attack_table[sq];
        } else {
            targets = slider_attacks(type, sq, occ);
        }
        targets &= occ;
        while (targets) {
            const auto to = static_cast<enyo::square_t>(enyo::pop_lsb(targets));
            emit(color, type, sq, color_at(to), type_at[to], to, false, out);
        }
    };

    // Every feature of other pieces onto the piece on `sq`.
    const auto features_onto = [&](enyo::square_t sq, std::array<IncrementalFeatures, 2> & out) {
        const enyo::Color color = color_at(sq);
        const enyo::PieceType type = type_at[sq];
        if (type == enyo::king)
            return;
        const uint64_t occ = occupied();
        const int file = sq % 8;
        for (const auto side : {enyo::white, enyo::black}) {
            const int behind_rank = sq / 8 - (side == enyo::white ? 1 : -1);
            if (behind_rank < 0 || behind_rank >= 8)
                continue;
            for (const int df : {-1, 0, 1}) {
                const int f = file + df;
                if (f < 0 || f >= 8)
                    continue;
                const auto from = static_cast<enyo::square_t>(behind_rank * 8 + f);
                if (!((by_color[side] >> from) & 1) || type_at[from] != enyo::pawn)
                    continue;
                if (df == 0) {
                    if constexpr (Rules::pawn_push)
                        emit(side, enyo::pawn, from, color, type, sq, true, out);
                } else {
                    emit(side, enyo::pawn, from, color, type, sq, false, out);
                }
            }
        }
        uint64_t knights = enyo::knight_attack_table[sq] & occ;
        while (knights) {
            const auto from = static_cast<enyo::square_t>(enyo::pop_lsb(knights));
            if (type_at[from] == enyo::knight)
                emit(color_at(from), enyo::knight, from, color, type, sq, false, out);
        }
        uint64_t sliders = (enyo::get_bishop_attacks(sq, occ) | enyo::get_rook_attacks(sq, occ)) & occ;
        while (sliders) {
            const auto from = static_cast<enyo::square_t>(enyo::pop_lsb(sliders));
            const enyo::PieceType attacker = type_at[from];
            if (is_slider(attacker) && ((slider_attacks(attacker, from, occ) >> sq) & 1))
                emit(color_at(from), attacker, from, color, type, sq, false, out);
        }
    };

    // Sliders whose ray runs through `sq` reach the next piece beyond it while
    // `sq` is empty. `opening`: the ray opens (feature onto the blocker added).
    const auto ray_through = [&](enyo::square_t sq, bool opening) {
        const uint64_t occ = occupied();                 // `sq` currently empty
        const uint64_t occ_with = occ | (uint64_t{1} << sq);
        const auto & beyond = RayBeyond();
        uint64_t sliders = (enyo::get_bishop_attacks(sq, occ) | enyo::get_rook_attacks(sq, occ)) & occ;
        while (sliders) {
            const auto from = static_cast<enyo::square_t>(enyo::pop_lsb(sliders));
            const enyo::PieceType attacker = type_at[from];
            if (!is_slider(attacker) || !((slider_attacks(attacker, from, occ_with) >> sq) & 1))
                continue;
            const uint64_t blocker = slider_attacks(attacker, from, occ)
                & beyond[from][sq] & ~(uint64_t{1} << sq) & occ;
            if (!blocker)
                continue;
            const auto to = static_cast<enyo::square_t>(enyo::lsb(blocker));
            emit(color_at(from), attacker, from, color_at(to), type_at[to], to, false,
                 opening ? added : removed);
        }
    };

    const auto remove_piece = [&](enyo::square_t sq) {
        own_features(sq, removed);
        features_onto(sq, removed);
        clear(sq);
        ray_through(sq, true);
    };
    const auto add_piece = [&](enyo::square_t sq, enyo::Color color, enyo::PieceType type) {
        ray_through(sq, false);
        put(sq, color, type);
        own_features(sq, added);
        features_onto(sq, added);
    };

    if (capture)
        remove_piece(captured_square);
    remove_piece(src);
    if (rook_from != enyo::nosquare) {
        remove_piece(rook_from);
        add_piece(rook_to, mover, enyo::rook);
    }
    add_piece(dst, mover, arrived);

    for (int side = enyo::white; side <= enyo::black; ++side) {
        auto & gone = removed[side];
        auto & come = added[side];
        SortSmall(gone.values, gone.size);
        SortSmall(come.values, come.size);
        auto & delta = deltas[side];
        delta.removed_size = 0;
        delta.added_size = 0;
        size_t g = 0;
        size_t c = 0;
        while (g < gone.size || c < come.size) {
            if (c == come.size || (g < gone.size && gone.values[g] < come.values[c]))
                delta.removed[delta.removed_size++] = gone.values[g++];
            else if (g == gone.size || come.values[c] < gone.values[g])
                delta.added[delta.added_size++] = come.values[c++];
            else {
                ++g;   // removed and re-added in the same move: no change
                ++c;
            }
        }
        if (delta.removed_size == 0 && delta.added_size == 0)
            continue;

        // One pass: (list - removed) + added, all three sorted.
        auto * values = current_values[side];
        size_t & size = *current_sizes[side];
        FeatureIndex source[FullThreats::max_active_features];
        std::memcpy(source, values, size * sizeof(FeatureIndex));
        size_t read = 0;
        size_t r = 0;
        size_t a = 0;
        size_t write = 0;
        while (read < size || a < delta.added_size) {
            if (read < size && r < delta.removed_size && source[read] == delta.removed[r]) {
                ++read;
                ++r;
            } else if (a < delta.added_size
                       && (read == size || delta.added[a] < source[read])) {
                assert(write < FullThreats::max_active_features);
                values[write++] = delta.added[a++];
            } else {
                values[write++] = source[read++];
            }
        }
        assert(r == delta.removed_size);
        size = write;
    }
}

} // namespace NNUE::Stockfish::ThreatIncremental
