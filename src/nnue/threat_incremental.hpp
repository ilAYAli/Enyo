#pragma once

// Move-driven threat-feature changes, shared by the FullThreats and
// LegacyFullThreats feature sets. `board` is the position after the move.
// Only attackers on a changed square, or able to reach one, can gain or lose a
// feature, so only they are re-enumerated before and after the move; the
// difference is reported in `deltas`.
//
// Rules supplies the feature set's contract:
//   static bool is_target(enyo::PieceType attacker, enyo::PieceType attacked);
//   static FeatureIndex make_index(enyo::Color, uint8_t attacker, int from,
//                                 int to, uint8_t attacked, int king_square);
//   static constexpr FeatureIndex dimensions;
//   static constexpr bool pawn_push;  // a pawn "threatens" a pawn straight ahead
// A king move that changes a perspective's orientation is not handled here:
// every feature of that perspective changes, and the caller must refresh.

#include "board.hpp"
#include "full_threats.hpp"
#include "magic/magic.hpp"
#include "precalc/knight_attacks.hpp"
#include "precalc/pawn_attacks.hpp"
#include "feature_types.hpp"
#include "util.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace nnue::threat_incremental {

struct PieceOnSquare {
    enyo::Color color = enyo::white;
    enyo::PieceType type = enyo::no_piece_type;

    explicit operator bool() const { return type != enyo::no_piece_type; }
};

// ray_beyond()[from][through]: `through` and every square past it on the
// line from `from` (empty when the squares are not aligned).
// At namespace scope, like target_table below: a function-local static would
// cost an initialisation-guard check on every slider step.
inline const auto ray_beyond_table = [] {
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

inline const std::array<std::array<uint64_t, 64>, 64> & ray_beyond() {
    return ray_beyond_table;
}

// target_table<Rules>[attacker][target], so whole target sets can be masked.
template <typename Rules>
inline const auto target_table = [] {
    std::array<std::array<bool, enyo::piece_type_nb>, enyo::piece_type_nb> table{};
    for (int a = enyo::pawn; a <= int{enyo::king}; ++a)
        for (int t = enyo::pawn; t <= int{enyo::king}; ++t)
            table[a][t] = a != enyo::king && t != enyo::king
                && Rules::is_target(static_cast<enyo::PieceType>(a), static_cast<enyo::PieceType>(t));
    return table;
}();

template <typename Rules>
void update_threats_incrementally(
    const enyo::Board & board,
    enyo::Move move,
    enyo::PieceType captured_piece,
    enyo::square_t captured_square,
    const std::array<full_threats::IncrementalDelta *, 2> deltas)
{
    // The move is replayed as single-piece steps: each removal or placement
    // changes only the piece's own threats, the threats onto its square, and the
    // one slider ray per attacker that the square opens or closes. Kings neither
    // threaten nor are threatened, but they still block rays.
    const enyo::Color mover = move.src_color();
    const enyo::square_t src = move.src_sq();
    const enyo::square_t dst = move.dst_sq();
    const bool capture = captured_piece != enyo::no_piece_type;
    const enyo::PieceType arrived = move.flags() == enyo::Move::Flags::promote
        ? move.promo_piece()
        : move.src_piece();

    // Mutable copy of the position, rewound to before the move. The type
    // bitboards let each scan visit only the pieces that can form a feature.
    enyo::PieceType type_at[64];
    std::memcpy(type_at, board.pt_mb, sizeof(type_at));
    uint64_t by_color[2] = {board.color_bb[enyo::white], board.color_bb[enyo::black]};
    uint64_t by_type[enyo::piece_type_nb] = {};
    for (int t = enyo::pawn; t <= int{enyo::king}; ++t)
        by_type[t] = board.pt_bb[enyo::white][t] | board.pt_bb[enyo::black][t];
    const auto put = [&](enyo::square_t sq, enyo::Color color, enyo::PieceType type) {
        type_at[sq] = type;
        by_color[color] |= uint64_t{1} << sq;
        by_type[type] |= uint64_t{1} << sq;
    };
    const auto clear = [&](enyo::square_t sq) {
        by_color[enyo::white] &= ~(uint64_t{1} << sq);
        by_color[enyo::black] &= ~(uint64_t{1} << sq);
        by_type[type_at[sq]] &= ~(uint64_t{1} << sq);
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
        to_nnue_square(static_cast<enyo::square_t>(enyo::lsb(board.pt_bb[enyo::white][enyo::king]))),
        to_nnue_square(static_cast<enyo::square_t>(enyo::lsb(board.pt_bb[enyo::black][enyo::king]))),
    };

    for (auto * delta : deltas) {
        delta->removed_size = 0;
        delta->added_size = 0;
    }

    const auto occupied = [&] { return by_color[enyo::white] | by_color[enyo::black]; };
    const auto color_at = [&](enyo::square_t sq) {
        return (by_color[enyo::black] >> sq) & 1 ? enyo::black : enyo::white;
    };

    const auto & is_target = target_table<Rules>;
    const auto targets_of = [&](enyo::PieceType attacker) {
        uint64_t mask = 0;
        for (int t = enyo::pawn; t < int{enyo::king}; ++t)
            if (is_target[attacker][t])
                mask |= by_type[t];
        return mask;
    };

    // A feature from (attacker on `from`) onto (target on `to`), if it counts.
    const auto emit = [&](enyo::Color attacker_color, enyo::PieceType attacker,
                          enyo::square_t from, enyo::Color target_color,
                          enyo::PieceType target, enyo::square_t to, bool push,
                          bool adding) {
        if (attacker == enyo::king || target == enyo::king || target == enyo::no_piece_type)
            return;
        if (push ? !Rules::pawn_push || target != enyo::pawn
                 : !Rules::is_target(attacker, target))
            return;
        const uint8_t attacker_sf = to_nnue_piece(attacker_color, attacker);
        const uint8_t target_sf = to_nnue_piece(target_color, target);
        for (int side = enyo::white; side <= enyo::black; ++side) {
            const FeatureIndex index = Rules::make_index(
                static_cast<enyo::Color>(side), attacker_sf, from ^ 7, to ^ 7,
                target_sf, king_square[side]);
            if (index < Rules::dimensions)
                adding ? deltas[side]->add(index) : deltas[side]->remove(index);
        }
    };

    const auto pawn_forward = [](enyo::Color color, enyo::square_t sq) -> int {
        const int rank = sq / 8 + (color == enyo::white ? 1 : -1);
        return rank < 0 || rank >= 8 ? -1 : rank * 8 + sq % 8;
    };

    // The slider attacks from a square, which do not depend on whether the
    // square itself is occupied: one lookup serves every step at the square.
    struct Lines {
        uint64_t diagonal;
        uint64_t straight;
    };

    // Every feature of the piece on `sq` onto other pieces.
    const auto own_features = [&](enyo::square_t sq, const Lines & lines, bool adding) {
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
            targets = enyo::pawn_attack_table[~color][sq];
            if constexpr (Rules::pawn_push) {
                if ((occ >> forward) & 1)
                    emit(color, type, sq, color_at(static_cast<enyo::square_t>(forward)),
                         type_at[forward], static_cast<enyo::square_t>(forward), true, adding);
            }
        } else if (type == enyo::knight) {
            targets = enyo::knight_attack_table[sq];
        } else {
            targets = (type == enyo::rook ? 0 : lines.diagonal)
                | (type == enyo::bishop ? 0 : lines.straight);
        }
        targets &= occ & targets_of(type);
        while (targets) {
            const auto to = static_cast<enyo::square_t>(enyo::pop_lsb(targets));
            emit(color, type, sq, color_at(to), type_at[to], to, false, adding);
        }
    };

    // Every feature of other pieces onto the piece on `sq`.
    const auto features_onto = [&](enyo::square_t sq, const Lines & lines, bool adding) {
        const enyo::Color color = color_at(sq);
        const enyo::PieceType type = type_at[sq];
        if (type == enyo::king)
            return;
        for (const auto side : {enyo::white, enyo::black}) {
            if (is_target[enyo::pawn][type]) {
                for (uint64_t pawns = enyo::pawn_attack_table[side][sq] & by_color[side] & by_type[enyo::pawn]; pawns;) {
                    const auto from = static_cast<enyo::square_t>(enyo::pop_lsb(pawns));
                    emit(side, enyo::pawn, from, color, type, sq, false, adding);
                }
            }
            if constexpr (Rules::pawn_push) {
                const int behind_rank = sq / 8 - (side == enyo::white ? 1 : -1);
                if (behind_rank >= 0 && behind_rank < 8) {
                    const auto from = static_cast<enyo::square_t>(behind_rank * 8 + sq % 8);
                    if (((by_color[side] & by_type[enyo::pawn]) >> from) & 1)
                        emit(side, enyo::pawn, from, color, type, sq, true, adding);
                }
            }
        }
        if (is_target[enyo::knight][type]) {
            for (uint64_t knights = enyo::knight_attack_table[sq] & by_type[enyo::knight]; knights;) {
                const auto from = static_cast<enyo::square_t>(enyo::pop_lsb(knights));
                emit(color_at(from), enyo::knight, from, color, type, sq, false, adding);
            }
        }
        // A piece seen along a line from `sq` attacks it when it moves along
        // such lines.
        for (uint64_t diagonal = lines.diagonal & (by_type[enyo::bishop] | by_type[enyo::queen]); diagonal;) {
            const auto from = static_cast<enyo::square_t>(enyo::pop_lsb(diagonal));
            emit(color_at(from), type_at[from], from, color, type, sq, false, adding);
        }
        for (uint64_t straight = lines.straight & (by_type[enyo::rook] | by_type[enyo::queen]); straight;) {
            const auto from = static_cast<enyo::square_t>(enyo::pop_lsb(straight));
            emit(color_at(from), type_at[from], from, color, type, sq, false, adding);
        }
    };

    // A piece moving along a slider's ray, with both squares on the same side
    // of the slider, opens the ray at `src` and closes it at `dst` onto the
    // same blocker: the two features cancel, so neither is emitted.
    const bool quiet = !capture || captured_square != dst;
    const auto along_move = [&](enyo::square_t slider) {
        const auto & beyond = ray_beyond();
        return ((beyond[slider][src] >> dst) & 1) || ((beyond[slider][dst] >> src) & 1);
    };

    // Sliders whose ray runs through `sq` reach the next piece beyond it while
    // `sq` is empty. `opening`: the ray opens (feature onto the blocker added).
    const auto ray_through = [&](enyo::square_t sq, const Lines & lines, bool opening, bool skip_along_move) {
        const uint64_t occ = occupied();                 // `sq` currently empty
        const auto & beyond = ray_beyond();
        const auto through = [&](uint64_t line, uint64_t sliders) {
            for (sliders &= line; sliders;) {
                const auto from = static_cast<enyo::square_t>(enyo::pop_lsb(sliders));
                if (skip_along_move && along_move(from))
                    continue;
                const uint64_t blocker = line & beyond[from][sq] & occ;
                if (!blocker)
                    continue;
                const auto to = static_cast<enyo::square_t>(enyo::lsb(blocker));
                emit(color_at(from), type_at[from], from, color_at(to), type_at[to], to, false, opening);
            }
        };
        through(lines.diagonal, by_type[enyo::bishop] | by_type[enyo::queen]);
        through(lines.straight, by_type[enyo::rook] | by_type[enyo::queen]);
    };

    const auto lines_from = [&](enyo::square_t sq) {
        const uint64_t occ = occupied();
        return Lines{enyo::get_bishop_attacks(sq, occ), enyo::get_rook_attacks(sq, occ)};
    };
    const auto remove_piece = [&](enyo::square_t sq, bool skip_along_move) {
        const Lines lines = lines_from(sq);
        own_features(sq, lines, false);
        features_onto(sq, lines, false);
        clear(sq);
        ray_through(sq, lines, true, skip_along_move);
    };
    const auto add_piece = [&](enyo::square_t sq, enyo::Color color, enyo::PieceType type, bool skip_along_move) {
        const Lines lines = lines_from(sq);
        ray_through(sq, lines, false, skip_along_move);
        put(sq, color, type);
        own_features(sq, lines, true);
        features_onto(sq, lines, true);
    };
    // The square stays occupied, so no ray through it opens or closes.
    const auto replace_piece = [&](enyo::square_t sq, enyo::Color color, enyo::PieceType type) {
        const Lines lines = lines_from(sq);
        own_features(sq, lines, false);
        features_onto(sq, lines, false);
        clear(sq);
        put(sq, color, type);
        own_features(sq, lines, true);
        features_onto(sq, lines, true);
    };

    const bool castling = rook_from != enyo::nosquare;
    if (capture && quiet)
        remove_piece(captured_square, false);
    remove_piece(src, quiet && !castling);
    if (castling) {
        remove_piece(rook_from, false);
        add_piece(rook_to, mover, enyo::rook, false);
    }
    if (quiet)
        add_piece(dst, mover, arrived, !castling);
    else
        replace_piece(dst, mover, arrived);
}

} // namespace nnue::threat_incremental
