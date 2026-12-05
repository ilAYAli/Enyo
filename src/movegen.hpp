#pragma once

#include <bit>
#include <format>
#include <print>
#include <cstdint>
#include "board.hpp"
#include "fen.hpp"
#include "pgn.hpp"
#include "eventlog.hpp"

#include "uci.hpp"
#include "magic/magic.hpp"
#include "precalc/pawn_attacks.hpp"
#include "precalc/knight_attacks.hpp"
#include "precalc/king_attacks.hpp"

#include "config.hpp"
#include "types.hpp"
#include "movelist.hpp"
#include "util.hpp"

using namespace enyo;

namespace {

template <Color Us>
static constexpr bitboard_t knight_moves(Board const & b, square_t square) {
    auto attacks = knight_attack_table[square] & ~b.color_bb[Us];
    return attacks;
}

template <Color Us>
static constexpr bitboard_t rook_moves(Board const & b, square_t square) {
    bitboard_t const p1 = b.color_bb[Us];
    bitboard_t const p2 = b.color_bb[~Us];
    const auto attacks = get_rook_attacks(square, p1|p2) & ~p1;
    return attacks;
}

template <Color Us>
static constexpr bitboard_t bishop_moves(Board const & b, square_t square) {
    bitboard_t const p1 = b.color_bb[Us];
    bitboard_t const p2 = b.color_bb[~Us];
    const auto attacks = get_bishop_attacks(square, p1|p2) & ~p1;
    return attacks;
}

template <Color Us>
static constexpr bitboard_t queen_moves(Board const & b, square_t square) {
    bitboard_t const p1 = b.color_bb[Us];
    bitboard_t const p2 = b.color_bb[~Us];
    const auto attacks =
        (get_bishop_attacks(square, p1|p2)
       | get_rook_attacks(square, p1|p2)) & ~p1;
    return attacks;
}

template <Color Us, bool CheckCastle>
static constexpr bitboard_t king_moves(Board const & b, square_t square) {
    bitboard_t valid_moves = king_attack_table[square] & ~b.color_bb[Us];

    constexpr square_t king_home = Us == white ? e1 : e8;
    if (square != king_home)
        return valid_moves;

    // TODO: consider less checks as it will be validated in legal_moves
    if constexpr (CheckCastle) {
        constexpr bitboard_t kingside_busy_mask  = 0x0600000000000006;
        constexpr bitboard_t queenside_busy_mask = 0x7000000000000070;
        const auto all_pieces = b.color_bb[white] | b.color_bb[black];
        if constexpr (Us == white) {
            if (b.gamestate.can_castle(CastlingRights::white_oo))
                if (!(all_pieces & (kingside_busy_mask & rank_1)))
                    if (b.pt_bb[white][rook] & (1ULL << h1))
                        valid_moves |= (1ULL << (square - 2));

            if (b.gamestate.can_castle(CastlingRights::white_ooo))
                if (!(all_pieces & (queenside_busy_mask & rank_1)))
                    if (b.pt_bb[white][rook] & (1ULL << a1))
                        valid_moves |= (1ULL << (square + 2));
        } else {
            if (b.gamestate.can_castle(CastlingRights::black_oo))
                if (!(all_pieces & (kingside_busy_mask & rank_8)))
                    if (b.pt_bb[black][rook] & (1ULL << h8))
                        valid_moves |= (1ULL << (square - 2));

            if (b.gamestate.can_castle(CastlingRights::black_ooo))
                if (!(all_pieces & (queenside_busy_mask & rank_8)))
                    if (b.pt_bb[black][rook] & (1ULL << a8))
                        valid_moves |= (1ULL << (square + 2));
        }
    }
    return valid_moves;
}

template<Color Us>
inline void restore_castling_rights(Board & b, Undo const & undo);

// Capturing a rook on its home square clears the opponent's castling right on
// that side.
template <Color Them, bool UpdateZobrist>
static inline void clear_captured_home_rook_right(Board & b, PieceType dst_piece, square_t dst)
{
    if (dst_piece != rook)
        return;
    if constexpr (Them == black) {
        if (dst == a8 && b.gamestate.can_castle(CastlingRights::black_ooo)) {
            b.gamestate.set_castle(CastlingRights::black_ooo, false);
            if constexpr (UpdateZobrist)
                b.hash ^= b.zbrs.castling_[2];
        } else if (dst == h8 && b.gamestate.can_castle(CastlingRights::black_oo)) {
            b.gamestate.set_castle(CastlingRights::black_oo, false);
            if constexpr (UpdateZobrist)
                b.hash ^= b.zbrs.castling_[3];
        }
    } else {
        if (dst == a1 && b.gamestate.can_castle(CastlingRights::white_ooo)) {
            b.gamestate.set_castle(CastlingRights::white_ooo, false);
            if constexpr (UpdateZobrist)
                b.hash ^= b.zbrs.castling_[0];
        } else if (dst == h1 && b.gamestate.can_castle(CastlingRights::white_oo)) {
            b.gamestate.set_castle(CastlingRights::white_oo, false);
            if constexpr (UpdateZobrist)
                b.hash ^= b.zbrs.castling_[1];
        }
    }
}

template <Color Us, bool UpdateZobrist>
static inline constexpr void apply_promotion(Board & b, enyo::Move move)
{
    constexpr auto Them = ~Us;
    const auto src_sq = move.src_sq();
    const auto dst_piece = move.dst_piece();
    const auto dst_sq = move.dst_sq();

    clear_captured_home_rook_right<Them, UpdateZobrist>(b, dst_piece, dst_sq);

    clr_piece<Us, UpdateZobrist>(b, pawn, src_sq);
    if (dst_piece != no_piece_type)
        clr_piece<Them, UpdateZobrist>(b, dst_piece, dst_sq);
    set_piece<Us, UpdateZobrist>(b, move.promo_piece(), dst_sq);
}


template <Color Us, bool UpdateZobrist>
static inline constexpr void revert_promotion(Board & b, Undo const& undo)
{
    constexpr auto Them = ~Us;
    const auto src_sq = undo.move.src_sq();
    const auto dst_piece = undo.move.dst_piece();
    const auto dst_sq = undo.move.dst_sq();

    clr_piece<Us, UpdateZobrist>(b, undo.move.promo_piece(), dst_sq);
    if (dst_piece != no_piece_type)
        set_piece<Them, UpdateZobrist>(b, dst_piece, dst_sq);
    set_piece<Us, UpdateZobrist>(b, pawn, src_sq);

    // apply_promotion may have cleared the opponent's castling right by capturing
    // a rook on its home square; undo.gamestate has the right to restore.
    if (dst_piece == rook)
        restore_castling_rights<Them>(b, undo);
}

template <Color Us, bool UpdateZobrist>
static constexpr bool apply_enpassant(Board & b, enyo::Move move, unsigned enpassant_square)
{
    constexpr auto Them = ~Us;
    const auto src = move.src_sq();
    const auto dst = move.dst_sq();

    square_t const target = static_cast<square_t>(enpassant_square + (Us == black ? 8 : -8U));

    clr_piece<Us, UpdateZobrist>(b, pawn, src);
    clr_piece<Them, UpdateZobrist>(b, pawn, target);
    set_piece<Us, UpdateZobrist>(b, pawn, dst);

    (void)enpassant_square;
    return true;
}

template <Color Us, bool UpdateZobrist>
static constexpr bool revert_enpassant(Board & b, Undo const & undo)
{
    constexpr auto Them = ~Us;
    const auto move = undo.move;
    const auto src = move.src_sq();
    const auto dst = move.dst_sq();

    square_t const target = static_cast<square_t>(undo.gamestate.enpassant_square + (Us == black ? 8 : -8U));

    clr_piece<Us, UpdateZobrist>(b, pawn, dst);
    set_piece<Them, UpdateZobrist>(b, pawn, target);
    set_piece<Us, UpdateZobrist>(b, pawn, src);

    return true;
}

template<Color Us>
static inline constexpr bool is_square_attacked(const Board & b, square_t sq)
{
    constexpr Color Them = ~Us;
    if (b.pt_bb[Them][pawn] & pawn_attack_table[Them][sq])
        return true;
    if (b.pt_bb[Them][knight] & knight_attack_table[sq])
        return true;
    if (b.pt_bb[Them][king] & king_attack_table[sq])
        return true;
    if (bishop_moves<Us>(b, sq) & (b.pt_bb[Them][bishop] | b.pt_bb[Them][queen]))
        return true;
    if (rook_moves<Us>(b, sq) & (b.pt_bb[Them][rook] | b.pt_bb[Them][queen]))
        return true;
    return false;
}

inline bitboard_t attackers_to(const Board & b, square_t sq, bitboard_t occ)
{
    bitboard_t a = 0;
    a |= pawn_attack_table[white][sq] & b.pt_bb[white][pawn];
    a |= pawn_attack_table[black][sq] & b.pt_bb[black][pawn];
    a |= knight_attack_table[sq]       & (b.pt_bb[white][knight] | b.pt_bb[black][knight]);
    a |= king_attack_table[sq]         & (b.pt_bb[white][king]   | b.pt_bb[black][king]);
    const bitboard_t bishops_queens = b.pt_bb[white][bishop] | b.pt_bb[black][bishop]
                                    | b.pt_bb[white][queen]  | b.pt_bb[black][queen];
    const bitboard_t rooks_queens   = b.pt_bb[white][rook]   | b.pt_bb[black][rook]
                                    | b.pt_bb[white][queen]  | b.pt_bb[black][queen];
    a |= get_bishop_attacks(sq, occ) & bishops_queens;
    a |= get_rook_attacks(sq, occ)   & rooks_queens;
    return a & occ;
}

template <Color Us>
inline bool has_legal_en_passant(const Board & b, square_t target)
{
    constexpr Color Them = ~Us;
    constexpr bitboard_t target_rank = Us == white ? rank_6 : rank_3;
    if (target >= square_nb || frtab[target][1] != target_rank)
        return false;

    bitboard_t sources = b.pt_bb[Us][pawn] & pawn_attack_table[Us][target];
    if (!sources)
        return false;

    const auto captured = static_cast<square_t>(Us == white ? target - 8 : target + 8);
    const bitboard_t captured_square = bitboard_t{1} << captured;
    const bitboard_t target_square = bitboard_t{1} << target;
    const bitboard_t occupied = b.color_bb[Us] | b.color_bb[Them];
    if (!(b.pt_bb[Them][pawn] & captured_square) || (occupied & target_square) || !b.pt_bb[Us][king])
        return false;

    const square_t king_square = lsb(b.pt_bb[Us][king]);
    const bitboard_t occupied_after_capture = (occupied & ~captured_square) | target_square;
    while (sources) {
        const bitboard_t source_square = bitboard_t{1} << pop_lsb(sources);
        if (!(attackers_to(b, king_square, occupied_after_capture & ~source_square) & b.color_bb[Them]))
            return true;
    }
    return false;
}

enum class CastleSide { Kingside, Queenside };

template <Color Us, CastleSide Side, bool UpdateZobrist>
inline void revert_castle(Board & b, Undo const & undo)
{
    // Only rights that were set before castling: the hash must undo exactly the
    // bits apply_castle changed.
    auto restore_right = [&](CastlingRights cr, int zbr_idx) {
        if (undo.gamestate.can_castle(cr) && !b.gamestate.can_castle(cr)) {
            b.gamestate.set_castle(cr, true);
            if constexpr (UpdateZobrist) {
                b.hash ^= b.zbrs.castling_[zbr_idx];
            }
        }
    };

    if constexpr (Us == white) {
        // ----[ white kingside ]-----------------------------------------------
        if constexpr (Side == CastleSide::Kingside) {
            restore_right(CastlingRights::white_oo,  1);
            restore_right(CastlingRights::white_ooo, 0);

            clr_piece<white, UpdateZobrist>(b, rook, f1);
            clr_piece<white, UpdateZobrist>(b, king, g1);
            set_piece<white, UpdateZobrist>(b, rook, h1);
            set_piece<white, UpdateZobrist>(b, king, e1);
        } else { //----[ white queenside ]--------------------------------------
            restore_right(CastlingRights::white_ooo, 0);
            restore_right(CastlingRights::white_oo,  1);

            clr_piece<white, UpdateZobrist>(b, rook, d1);
            clr_piece<white, UpdateZobrist>(b, king, c1);
            set_piece<white, UpdateZobrist>(b, rook, a1);
            set_piece<white, UpdateZobrist>(b, king, e1);
        }
    } else {
        //----[ black kingside ]------------------------------------------------
        if constexpr (Side == CastleSide::Kingside) {
            restore_right(CastlingRights::black_oo,  3);
            restore_right(CastlingRights::black_ooo, 2);

            clr_piece<black, UpdateZobrist>(b, rook, f8);
            clr_piece<black, UpdateZobrist>(b, king, g8);
            set_piece<black, UpdateZobrist>(b, rook, h8);
            set_piece<black, UpdateZobrist>(b, king, e8);
        } else { //----[ black queenside ]--------------------------------------
            restore_right(CastlingRights::black_ooo, 2);
            restore_right(CastlingRights::black_oo,  3);

            clr_piece<black, UpdateZobrist>(b, rook, d8);
            clr_piece<black, UpdateZobrist>(b, king, c8);
            set_piece<black, UpdateZobrist>(b, rook, a8);
            set_piece<black, UpdateZobrist>(b, king, e8);
        }
    }
}


template <Color Us, CastleSide Side, bool UpdateZobrist>
inline void apply_castle(Board & b)
{
    // Zobrist indices: [0]=white_ooo, [1]=white_oo, [2]=black_ooo, [3]=black_oo.
    // The other side's right may already be gone, so each is checked.
    auto clear_right = [&](CastlingRights cr, int zbr_idx) {
        if (b.gamestate.can_castle(cr)) {
            b.gamestate.set_castle(cr, false);
            if constexpr (UpdateZobrist) {
                b.hash ^= b.zbrs.castling_[zbr_idx];
            }
        }
    };

    if constexpr (Us == white) {
       if constexpr (Side == CastleSide::Kingside) { // white, kingside:
            clr_piece<white, UpdateZobrist>(b, king, e1);
            clr_piece<white, UpdateZobrist>(b, rook, h1);
            set_piece<white, UpdateZobrist>(b, king, g1);
            set_piece<white, UpdateZobrist>(b, rook, f1);
            clear_right(CastlingRights::white_oo,  1);
            clear_right(CastlingRights::white_ooo, 0);
        } else { // white, queenside:
            clr_piece<white, UpdateZobrist>(b, king, e1);
            clr_piece<white, UpdateZobrist>(b, rook, a1);
            set_piece<white, UpdateZobrist>(b, king, c1);
            set_piece<white, UpdateZobrist>(b, rook, d1);
            clear_right(CastlingRights::white_ooo, 0);
            clear_right(CastlingRights::white_oo,  1);
        }
    } else {
       if constexpr (Side == CastleSide::Kingside) { // black, kingside:
            clr_piece<black, UpdateZobrist>(b, king, e8);
            clr_piece<black, UpdateZobrist>(b, rook, h8);
            set_piece<black, UpdateZobrist>(b, king, g8);
            set_piece<black, UpdateZobrist>(b, rook, f8);
            clear_right(CastlingRights::black_oo,  3);
            clear_right(CastlingRights::black_ooo, 2);
        } else { // black, queenside:
            clr_piece<black, UpdateZobrist>(b, king, e8);
            clr_piece<black, UpdateZobrist>(b, rook, a8);
            set_piece<black, UpdateZobrist>(b, king, c8);
            set_piece<black, UpdateZobrist>(b, rook, d8);
            clear_right(CastlingRights::black_ooo, 2);
            clear_right(CastlingRights::black_oo,  3);
        }
    }
}

template <Color Us>
static inline void init_pinner_blocker_bb(Board & b)
{
    constexpr auto Them = ~Us;

    square_t const ksq = lsb(b.pt_bb[Us][king]);

    b.blockers_bb[Us] = 0;
    b.pinners_bb[Them] = 0;

    bitboard_t orth_attackers = b.pt_bb[Them][queen] | b.pt_bb[Them][rook];
    bitboard_t diag_attackers = b.pt_bb[Them][queen] | b.pt_bb[Them][bishop];
    bitboard_t snipers = (get_rook_attacks(ksq, 0) & orth_attackers)
                       | (get_bishop_attacks(ksq, 0) & diag_attackers);
    if (!snipers) {
        return;
    }

    bitboard_t pieces = b.color_bb[Us] | b.color_bb[~Us];
    bitboard_t occupancy = (pieces ^ snipers);

    while (snipers) {
        square_t sniper_sq = pop_lsb(snipers);
        bitboard_t bb = b.between_bb[sniper_sq][ksq] & occupancy;
        bool const more_than_one = bb & (bb - 1);
        if (bb && !more_than_one) {
            b.blockers_bb[Us] |= bb & b.color_bb[Us];
            if (bb & b.color_bb[Us])
                b.pinners_bb[Them] |= 1ULL << sniper_sq;
        }
    }
}

template <Color c>
inline void init_attacks_bb(Board & b)
{
    bitboard_t const pieces = (b.color_bb[~c] | b.color_bb[c]) & ~b.pt_bb[~c][king];
    b.all_attacks_bb[c] = 0;

    { // pawns:
        bitboard_t pawn_attacks = 0;
        auto opponent_pawns = b.pt_bb[c][pawn];
        while (opponent_pawns) {
            const auto sq = pop_lsb(opponent_pawns);
            pawn_attacks |= pawn_attack_table[~c][sq];
        }
        b.all_attacks_bb[c] |= pawn_attacks;
    }

    { // knights:
        bitboard_t knight_attackers = 0;
        auto opponent_knights = b.pt_bb[c][knight];
        while (opponent_knights) {
            const auto sq = pop_lsb(opponent_knights);
            knight_attackers |= knight_attack_table[sq];
        }
        b.all_attacks_bb[c] |= knight_attackers;
    }

    { // bishops/queens:
        bitboard_t diag_attackers = b.pt_bb[c][queen] | b.pt_bb[c][bishop];
        bitboard_t diag_attacks = 0;
        while (diag_attackers) {
            auto sq = pop_lsb(diag_attackers);
            diag_attacks |= get_bishop_attacks(sq, pieces);

        }
        b.all_attacks_bb[c] |= diag_attacks;
    }

    { // rooks/queens:
        bitboard_t orth_attackers = b.pt_bb[c][queen] | b.pt_bb[c][rook];
        bitboard_t orth_attacks = 0;
        while (orth_attackers) {
            auto sq = pop_lsb(orth_attackers);
            orth_attacks |= get_rook_attacks(sq, pieces);
        }
        b.all_attacks_bb[c] |= orth_attacks;
    }


    { // king:
        bitboard_t king_attacks = king_attack_table[lsb(b.pt_bb[c][king])];
        b.all_attacks_bb[c] |= king_attacks;
    }
}

template <Color Us, bool UpdateZobrist>
inline bool apply_move_generic(Board & b, Move mv)
{
    const auto src = mv.src_sq();
    const auto dst = mv.dst_sq();
    const auto src_piece = mv.src_piece();
    const auto dst_piece = mv.dst_piece();
    constexpr auto Them = ~Us;

    if constexpr (Us == white) {
        switch (src_piece) {
            case rook: {
                if (src == a1) {
                    if (b.gamestate.can_castle(CastlingRights::white_ooo)) {
                        b.gamestate.set_castle(CastlingRights::white_ooo, false);
                        b.hash ^= b.zbrs.castling_[0];
                    }
                } else if (src == h1) {
                    if (b.gamestate.can_castle(CastlingRights::white_oo)) {
                        b.gamestate.set_castle(CastlingRights::white_oo, false);
                        b.hash ^= b.zbrs.castling_[1];
                    }
                }
                break;
            }
            case king: {
                if (b.gamestate.can_castle(CastlingRights::white_ooo)) {
                    b.gamestate.set_castle(CastlingRights::white_ooo, false);
                    b.hash ^= b.zbrs.castling_[0];
                }
                if (b.gamestate.can_castle(CastlingRights::white_oo)) {
                    b.gamestate.set_castle(CastlingRights::white_oo, false);
                    b.hash ^= b.zbrs.castling_[1];
                }
                break;
            }
            default: break;
        }
    } else { // black:
        switch (src_piece) {
            case rook: {
                if (src == a8) {
                    if (b.gamestate.can_castle(CastlingRights::black_ooo)) {
                        b.gamestate.set_castle(CastlingRights::black_ooo, false);
                        b.hash ^= b.zbrs.castling_[2];
                    }
                } else if (src == h8) {
                    if (b.gamestate.can_castle(CastlingRights::black_oo)) {
                        b.gamestate.set_castle(CastlingRights::black_oo, false);
                        b.hash ^= b.zbrs.castling_[3];
                    }
                }
                break;
            }
            case king: {
                if (b.gamestate.can_castle(CastlingRights::black_ooo)) {
                    b.gamestate.set_castle(CastlingRights::black_ooo, false);
                    b.hash ^= b.zbrs.castling_[2]; // Queenside black
                }
                if (b.gamestate.can_castle(CastlingRights::black_oo)) {
                    b.gamestate.set_castle(CastlingRights::black_oo, false);
                    b.hash ^= b.zbrs.castling_[3]; // Kingside black
                }
                break;
            }
            default: break;
        }

    } // black

    clear_captured_home_rook_right<Them, UpdateZobrist>(b, dst_piece, dst);

    clr_piece<Us, UpdateZobrist>(b, src_piece, src);
    if (dst_piece != no_piece_type)
        clr_piece<Them, UpdateZobrist>(b, dst_piece, dst);
    set_piece<Us, UpdateZobrist>(b, src_piece, dst);

    constexpr bitboard_t start_rank = Us == white ? rank_2 : rank_7;
    constexpr bitboard_t double_push_rank = Us == white ? rank_4 : rank_5;
    if (src_piece == pawn && frtab[src][1] == start_rank && frtab[dst][1] == double_push_rank) {
        const auto target = static_cast<square_t>(Us == white ? dst - 8 : dst + 8);
        if (has_legal_en_passant<Them>(b, target))
            b.gamestate.enpassant_square = target;
    }
    return true;
}


template<Color Us>
inline void restore_castling_rights(Board & b, Undo const & undo)
{
    if constexpr (Us == white) {
        if (b.gamestate.can_castle(CastlingRights::white_oo) != undo.gamestate.can_castle(CastlingRights::white_oo)) {
            b.gamestate.set_castle(CastlingRights::white_oo, undo.gamestate.can_castle(CastlingRights::white_oo));
            b.hash ^= b.zbrs.castling_[1];
        }
        if (b.gamestate.can_castle(CastlingRights::white_ooo) != undo.gamestate.can_castle(CastlingRights::white_ooo)) {
            b.gamestate.set_castle(CastlingRights::white_ooo, undo.gamestate.can_castle(CastlingRights::white_ooo));
            b.hash ^= b.zbrs.castling_[0];
        }
    } else {
        if (b.gamestate.can_castle(CastlingRights::black_oo) != undo.gamestate.can_castle(CastlingRights::black_oo)) {
            b.gamestate.set_castle(CastlingRights::black_oo, undo.gamestate.can_castle(CastlingRights::black_oo));
            b.hash ^= b.zbrs.castling_[3];
        }
        if (b.gamestate.can_castle(CastlingRights::black_ooo) != undo.gamestate.can_castle(CastlingRights::black_ooo)) {
            b.gamestate.set_castle(CastlingRights::black_ooo, undo.gamestate.can_castle(CastlingRights::black_ooo));
            b.hash ^= b.zbrs.castling_[2];
        }
    }
}

template<Color Us, bool UpdateZobrist>
inline void revert_move_generic(Board & b, Undo const & undo) {
    constexpr auto Them = ~Us;
    const auto src_piece = undo.move.src_piece();
    const auto dst_piece = undo.move.dst_piece();
    const auto src = undo.move.src_sq();
    const auto dst = undo.move.dst_sq();

    clr_piece<Us, UpdateZobrist>(b, src_piece, dst);
    if (dst_piece != no_piece_type)
        set_piece<Them, UpdateZobrist>(b, dst_piece, dst);
    set_piece<Us, UpdateZobrist>(b, src_piece, src);

    if (src_piece == king || src_piece == rook) {
        restore_castling_rights<Us>(b, undo);
    }
    // A rook captured on its home square cleared the opponent's castling right;
    // undo.gamestate has it.
    if (dst_piece == rook) {
        restore_castling_rights<Them>(b, undo);
    }
}

} // anonymous namespace

template<Color Us>
inline static bool is_check(const Board & b) {
    const bitboard_t km = b.pt_bb[Us][king];
    if (!km) BREAKPOINT(std::format("missing {} king", Us));
    const square_t ksq = lsb(km);
    return is_square_attacked<Us>(b, ksq);
}

// Both clocks: b.half_moves bounds is_repetition's lookback, and
// b.gamestate.half_moves is what FEN and Syzygy read. Undo holds both.
inline void reset_halfmove_clock(Board & b) {
    b.half_moves = 0;
    b.gamestate.half_moves = 0;
}

template <Color Us, bool UpdateZobrist = true, bool UpdateNNUE = false>
inline void apply_move(Board & b, Move move, [[maybe_unused]] nnue::Net * nnue = nullptr)
{
    const auto src_piece = move.src_piece();
    const auto dst_piece = move.dst_piece();
    assert((src_piece != PieceType::no_piece_type) && "error, source position not specified");

    if constexpr (UpdateNNUE) {
        assert(nnue && "apply_move: nnue is null");
        nnue->push(b);
    }

    auto & undo = b.history[b.histply++] = Undo{
        .move = move,
        .gamestate = b.gamestate,
        .half_moves = b.half_moves
    };
    if constexpr (UpdateZobrist) {
        if (b.gamestate.enpassant_square)
            b.hash ^= b.zbrs.enpassant_[b.gamestate.enpassant_square % 8];
    }
    b.gamestate.enpassant_square = 0;
    b.side = Us;

    switch (move.flags()) {
        case Move::Flags::castle: {
            if (move.dst_sq() < move.src_sq())
                apply_castle<Us, CastleSide::Kingside, UpdateZobrist>(b);
            else
                apply_castle<Us, CastleSide::Queenside, UpdateZobrist>(b);
            // Castling resets no clock; zeroing it here also cut is_repetition's lookback
            // short, so a repetition across a castle went unseen.
            b.half_moves++;
            break;
        }
        case Move::Flags::promote:
            apply_promotion<Us, UpdateZobrist>(b, move);
            reset_halfmove_clock(b);
            break;
        case Move::Flags::enpassant:
            apply_enpassant<Us, UpdateZobrist>(b, move, undo.gamestate.enpassant_square);
            reset_halfmove_clock(b);
            break;
        default:
            apply_move_generic<Us, UpdateZobrist>(b, move);
            if (dst_piece != no_piece_type) {
                reset_halfmove_clock(b);
            } else {
                if (src_piece == pawn)
                    reset_halfmove_clock(b);
                else
                    b.half_moves++;
            }
    }

    if constexpr (UpdateZobrist) {
        if (b.gamestate.enpassant_square)
            b.hash ^= b.zbrs.enpassant_[b.gamestate.enpassant_square % 8];
    }

    b.hash ^= b.zbrs.side_;
    undo.hash = b.hash;

    b.side = ~Us;
}

template <Color Us, bool UpdateZobrist = true, bool UpdateNNUE = false>
inline void revert_move(Board & b, [[maybe_unused]] nnue::Net * nnue = nullptr)
{
    b.side = ~Us;
    auto & undo = b.history[--b.histply];

    if constexpr (UpdateNNUE) {
        assert(nnue && "revert_move: nnue is null");
        nnue->pop();
    }

    if constexpr (Constexpr::constexpr_assert) {
        if (b.histply < 0 || undo.move.src_piece() == no_piece_type) {
            if (b.histply < 0) {
                std::print("[ERROR] {}<{}> can't undo due to negative ply: {}, fen: {}\n",
                __func__, Us, b.histply, b.fen());
                print_pgn(b);
                BREAKPOINT("nagative ply");
            } else {
                if (!undo.move) {
                    std::print("[ERROR] {}<Us> undo[{}] == nullmove, fen: {}\n",
                    __func__, b.histply, b.fen());
                    print_pgn(b);
                } else {
                    std::print("[ERROR] {}<Us> source piece not specified: undo[{}] move: {}, fen: {}\n",
                    __func__, b.histply, undo.move, b.fen());
                    print_pgn(b);
                }
                BREAKPOINT("no source piece");
            }
        }
    }

    if constexpr (UpdateZobrist) {
        if (b.gamestate.enpassant_square)
            b.hash ^= b.zbrs.enpassant_[b.gamestate.enpassant_square % 8];
        if (undo.gamestate.enpassant_square)
            b.hash ^= b.zbrs.enpassant_[undo.gamestate.enpassant_square % 8];
    }

    b.hash ^= b.zbrs.side_;

    switch (undo.move.flags()) {
        case Move::Flags::castle:
            if (undo.move.dst_sq() < undo.move.src_sq())
                revert_castle<Us, CastleSide::Kingside, UpdateZobrist>(b, undo);
            else
                revert_castle<Us, CastleSide::Queenside, UpdateZobrist>(b, undo);
            break;
        case Move::Flags::promote:
            revert_promotion<Us, UpdateZobrist>(b, undo);
            break;
        case Move::Flags::enpassant:
            revert_enpassant<Us, UpdateZobrist>(b, undo);
            break;
        default:
            revert_move_generic<Us, UpdateZobrist>(b, undo);
    }

    b.gamestate = undo.gamestate;
    b.half_moves = undo.half_moves;
    b.side = Us; // WTF!
}

template <Color Us>
inline void apply_null_move(Board &b)
{
    b.history[b.histply++] = Undo {
        .move = Move{},
        .gamestate = b.gamestate,
        .half_moves = b.half_moves
    };

    b.hash ^= b.zbrs.side_;

    if (b.gamestate.enpassant_square) {
        b.hash ^= b.zbrs.enpassant_[b.gamestate.enpassant_square % 8];
        b.gamestate.enpassant_square = 0;
    }

    b.side = ~Us;
}

template <Color Us>
inline void revert_null_move(Board & b)
{
    auto & undo = b.history[--b.histply];

    b.hash ^= b.zbrs.side_;

    if (undo.gamestate.enpassant_square) {
        b.hash ^= b.zbrs.enpassant_[undo.gamestate.enpassant_square % 8];
    }

    b.gamestate = undo.gamestate;
    b.side = Us;
}



//----[ pawn moves ]-----------------------------------------------------------
enum class MoveGeneration { all, tactical, quiet };

template <Color Us, MoveGeneration Generation>
bitboard_t generate_pawn_moves(Board & b, Movelist & moves)
{
    constexpr auto Them = ~Us;
    constexpr auto Up          = (Us == white ? north : south);
    constexpr auto UpRight     = (Us == white ? north_east : south_west);
    constexpr auto UpLeft      = (Us == white ? north_west : south_east);
    constexpr auto DownRight   = (Us == white ? south_east : north_west);
    constexpr auto DownLeft    = (Us == white ? south_west : north_east);
    constexpr auto promo_rank  = (Us == white ? rank_7 : rank_2);
    const bitboard_t back_pawns = pieces<Us, pawn>(b) & ~promo_rank;
    const bitboard_t empty_squares = ~(b.color_bb[Us] | b.color_bb[Them]);
    const bitboard_t enemies = Generation == MoveGeneration::quiet ? 0 : b.color_bb[Them];

    bitboard_t quiet_moves = 0;
    if constexpr (Generation != MoveGeneration::tactical) {
        constexpr bitboard_t double_step_rank = (Us == white ? rank_3 : rank_6);

        bitboard_t b1 = shift<Up>(back_pawns) & empty_squares;
        bitboard_t b2 = shift<Up>(b1 & double_step_rank) & empty_squares;
        quiet_moves = b1 | b2;

        while (b1) {
            square_t const dst = pop_lsb(b1);
            moves.emplace(Move{static_cast<square_t>(dst - Up), Us, pawn, dst});
        }
        while (b2) {
            square_t const dst = pop_lsb(b2);
            moves.emplace(Move{static_cast<square_t>(dst - Up - Up), Us, pawn, dst});
        }
    }

    bitboard_t regular_attacks = 0;
    { // normal attacks (left):
        bitboard_t b1 = shift<UpLeft>(back_pawns);
        b1 &= enemies;
        while (b1) {
            const auto dst = pop_lsb(b1);
            const auto dst_piece = get_piece_type<Them>(b, dst);
            regular_attacks |= 1ULL << dst;
            Move move{static_cast<square_t>(dst - UpLeft), Us, pawn, dst, dst_piece};
            moves.emplace(move);
        }
    }

    { // normal attacks (right):
        bitboard_t b1 = shift<UpRight>(back_pawns);
        b1 &= enemies;
        while (b1) {
            const auto dst = pop_lsb(b1);
            const auto dst_piece = get_piece_type<Them>(b, dst);
            regular_attacks |= 1ULL << dst;
            Move move{static_cast<square_t>(dst - UpRight), Us, pawn, dst, dst_piece};
            moves.emplace(move);
        }
    }

    bitboard_t enpassant_attacks = 0;
    { // en passant attack:
        if (Generation != MoveGeneration::quiet && b.gamestate.enpassant_square) {
            constexpr bitboard_t ep_attack_rank = (Us == white ? rank_5 : rank_4);
            const bitboard_t ep_mask = 1ULL << b.gamestate.enpassant_square;
            const bitboard_t pawns_on_ep_attack_rank = pieces<Us, pawn>(b) & ep_attack_rank;

            bitboard_t b1 = shift<DownLeft>(ep_mask) & pawns_on_ep_attack_rank;
            while (b1) {
                square_t const src = pop_lsb(b1);
                const auto dst = square_t(src - DownLeft);
                enpassant_attacks |= 1ULL << dst;
                Move move{src, Us, pawn, dst, pawn};
                move.set_flags(static_cast<Move::Flags>(Move::Flags::enpassant));
                moves.emplace(move);
            }

            bitboard_t b2 = shift<DownRight>(ep_mask) & pawns_on_ep_attack_rank;
            while (b2) {
                square_t const src = pop_lsb(b2);
                const auto dst = square_t(src - DownRight);
                enpassant_attacks |= 1ULL << dst;
                Move move{src, Us, pawn, dst, pawn};
                move.set_flags(static_cast<Move::Flags>(Move::Flags::enpassant));
                moves.emplace(move);
            }
        }
    }

    bitboard_t promotion_moves = 0;
    { // promotion
        const bitboard_t pawns_on_trank_7 = pieces<Us, pawn>(b) & promo_rank;
        const bitboard_t promo_left  = shift<UpLeft>(pawns_on_trank_7) & enemies;
        const bitboard_t promo_right = shift<UpRight>(pawns_on_trank_7) & enemies;
        const bitboard_t promo_push  = shift<Up>(pawns_on_trank_7) & empty_squares;
        promotion_moves |= promo_left | promo_right | promo_push;
        for (const auto promotion_piece : { knight, bishop, rook, queen }) {
            if (Generation == MoveGeneration::quiet && promotion_piece == queen)
                continue;
            bitboard_t b1 = promo_left;
            bitboard_t b2 = promo_right;
            bitboard_t b3 = promo_push;
            while (b1) { // attack promo left:
                const auto dst = pop_lsb(b1);
                const auto dst_piece = get_piece_type<Them>(b, dst);
                Move move{static_cast<square_t>(dst - UpLeft), Us, pawn, dst, dst_piece };
                move.set_flags(static_cast<Move::Flags>(Move::Flags::promote));
                move.set_promo_piece(promotion_piece);
                moves.emplace(move);
            }
            while (b2) { // attack promo right:
                const auto dst = pop_lsb(b2);
                const auto dst_piece = get_piece_type<Them>(b, dst);
                Move move{static_cast<square_t>(dst - UpRight), Us, pawn, dst, dst_piece };
                move.set_flags(static_cast<Move::Flags>(Move::Flags::promote));
                move.set_promo_piece(promotion_piece);
                moves.emplace(move);
            }

            while (b3) {
                const auto dst  = pop_lsb(b3);
                Move move{static_cast<square_t>(dst - Up), Us, pawn, dst };
                move.set_flags(static_cast<Move::Flags>(Move::Flags::promote));
                move.set_promo_piece(promotion_piece);
                moves.emplace(move);
           }
        }
    }

    return quiet_moves | regular_attacks | enpassant_attacks | promotion_moves;
}


// Fills a caller-owned list: the by-value overload below costs a ~1 KB copy
// per call on the search's hot path.
template <Color Us, bool UpdateZobrist = true, bool UpdateNNUE = true, MoveGeneration Generation = MoveGeneration::all,
          typename MoveList = Movelist>
void generate_legal_moves(Board & b, MoveList & legal_moves)
{
    constexpr Color Them = ~Us;

    init_pinner_blocker_bb<Us>(b);

    // Only the king's square, its destinations and the castling path are
    // asked about: checking them one by one is cheaper than the opponent's
    // whole attack map. The king is left out of the occupancy so that it does
    // not shield the squares behind it from a slider.
    square_t const king_sq = lsb(b.pt_bb[Us][king]);
    const bitboard_t occupied_without_king = (b.color_bb[white] | b.color_bb[black]) & ~b.pt_bb[Us][king];
    const auto attacked = [&](square_t sq) {
        return (attackers_to(b, sq, occupied_without_king) & b.color_bb[Them]) != 0;
    };
    const auto path_attacked = [&](bitboard_t path) {
        while (path)
            if (attacked(pop_lsb(path)))
                return true;
        return false;
    };
    const bool king_in_check = attacked(king_sq);
    const bitboard_t destinations = Generation == MoveGeneration::tactical ? b.color_bb[Them]
                                 : Generation == MoveGeneration::quiet ? ~(b.color_bb[Us] | b.color_bb[Them])
                                                                       : ~bitboard_t{0};
    bitboard_t evasion_targets = 0;
    if (king_in_check) {
        const bitboard_t enemies = b.color_bb[Them];
        const bitboard_t checkers = attackers_to(b, king_sq, b.color_bb[Us] | enemies) & enemies;
        if (std::has_single_bit(checkers))
            evasion_targets = b.between_bb[king_sq][lsb(checkers)] | checkers;
    }
    legal_moves.clear();

    { // pawn:
        Movelist moves;
        generate_pawn_moves<Us, Generation>(b, moves);

        if (!king_in_check) {
            for (auto mv : moves) {
                bitboard_t mm = 1ULL << mv.dst_sq();
                bitboard_t src_sq_mask = 1ULL << mv.src_sq();
                if (!(b.blockers_bb[Us] & src_sq_mask)) {
                    if (mv.dst_sq() != b.gamestate.enpassant_square) {
                        legal_moves.emplace(mv);
                    } else { // todo: enpass might result in discovered check
                        apply_move<Us>(b, mv);
                        if (!is_check<Us>(b))
                            legal_moves.emplace(mv);
                        revert_move<Us>(b);
                    }
                } else {
                    bitboard_t pinners = b.pinners_bb[Them];
                    while (pinners) {
                        square_t const pinner_sq = pop_lsb(pinners);
                        bitboard_t const pinner_sq_mask = 1ULL << pinner_sq;
                        bitboard_t const bb = b.between_bb[pinner_sq][king_sq] | pinner_sq_mask;
                        if (bb & src_sq_mask) { // this blocker is pinned by this pinner
                            if (mm & bb) {
                                legal_moves.emplace(mv);
                                break;
                            }
                        }
                    }
                }
            }
        } else { // only consider moves that get the king out of check
            for (auto mv : moves) {
                if (mv.flags() != Move::Flags::enpassant && !(evasion_targets & (1ULL << mv.dst_sq())))
                    continue;
                apply_move<Us>(b, mv);
                if (!is_check<Us>(b))
                    legal_moves.emplace(mv);
                revert_move<Us>(b);
            }
        }
    }

    { // knights:
        bitboard_t src_mask = b.pt_bb[Us][knight];
        while (src_mask) {
            square_t const src_sq = pop_lsb(src_mask);
            if (b.blockers_bb[Us] & (1ULL << src_sq)) {
                continue; // can't move in pin direction
            }
            bitboard_t dst_mask = knight_moves<Us>(b, src_sq) & destinations;
            if (king_in_check)
                dst_mask &= evasion_targets;
            while (dst_mask) {
                const auto dst_sq = pop_lsb(dst_mask);
                const auto dst_piece = get_piece_type<~Us>(b, dst_sq);
                Move mv{ src_sq, Us, knight, dst_sq, dst_piece };
                if (!king_in_check) {
                    legal_moves.emplace(mv);
                } else { // only consider moves that get the king out of check
                    apply_move<Us>(b, mv);
                    if (!is_check<Us>(b))
                        legal_moves.emplace(mv);
                    revert_move<Us>(b);
                }
            }
        }
    }

    { // bishops:
        if (!king_in_check) {
            bitboard_t src_mask = b.pt_bb[Us][bishop];
            while (src_mask) {
                square_t const src_sq = pop_lsb(src_mask);
                bitboard_t const src_sq_mask = 1ULL << src_sq;
                bitboard_t mm = bishop_moves<Us>(b, src_sq);
                if (!(b.blockers_bb[Us] & src_sq_mask)) { // not blocker:
                    mm &= destinations;
                    while (mm) {
                        square_t dst_sq = pop_lsb(mm);
                        const auto dst_piece = get_piece_type<~Us>(b, dst_sq);
                        Move mv{ src_sq, Us, bishop, dst_sq, dst_piece };
                        legal_moves.emplace(mv);
                    }
                } else { // allow movement in pin direction:
                    bitboard_t blocker_move_mask = 0;
                    bitboard_t pinners = b.pinners_bb[Them];
                    while (pinners) {
                        square_t const pinner_sq = pop_lsb(pinners);
                        bitboard_t const pinner_sq_mask = 1ULL << pinner_sq;
                        bitboard_t const bb = b.between_bb[pinner_sq][king_sq] | pinner_sq_mask;
                        if (bb & src_sq_mask) { // this blocker is pinned by this piece
                            if (mm & pinner_sq_mask) // can move in pin direction:
                                blocker_move_mask |= bb & ~src_sq_mask;
                        }
                    }
                    blocker_move_mask &= destinations;
                    while (blocker_move_mask) {
                        square_t dst_sq = pop_lsb(blocker_move_mask);
                        const auto dst_piece = get_piece_type<~Us>(b, dst_sq);
                        Move mv{ src_sq, Us, bishop, dst_sq, dst_piece };
                        legal_moves.emplace(mv);
                    }
                }
            }
        } else { // only consider moves that get the king out of check
            bitboard_t src_mask = b.pt_bb[Us][bishop];
            while (src_mask) {
                square_t const src_sq = pop_lsb(src_mask);
                bitboard_t mm = bishop_moves<Us>(b, src_sq) & destinations & evasion_targets;
                while (mm) {
                    const auto dst_sq = pop_lsb(mm);
                    const auto dst_piece = get_piece_type<~Us>(b, dst_sq);
                    Move mv{ src_sq, Us, bishop, dst_sq, dst_piece };
                    apply_move<Us>(b, mv);
                    if (!is_check<Us>(b))
                        legal_moves.emplace(mv);
                    revert_move<Us>(b);
                }
            }
        }
    }

    { // rooks:
        if (!king_in_check) {
            bitboard_t src_mask = b.pt_bb[Us][rook];
            while (src_mask) {
                square_t const src_sq = pop_lsb(src_mask);
                bitboard_t const src_sq_mask = 1ULL << src_sq;
                bitboard_t mm = rook_moves<Us>(b, src_sq);

                if (!(b.blockers_bb[Us] & src_sq_mask)) {
                    mm &= destinations;
                    while (mm) {
                        square_t dst_sq = pop_lsb(mm);
                        const auto dst_piece = get_piece_type<~Us>(b, dst_sq);
                        Move mv{ src_sq, Us, rook, dst_sq, dst_piece };
                        legal_moves.emplace(mv);
                    }
                } else { // blocker: allow movement in pin direction:
                    bitboard_t blocker_move_mask = 0;
                    bitboard_t pinners = b.pinners_bb[Them];
                    while (pinners) {
                        square_t const pinner_sq = pop_lsb(pinners);
                        bitboard_t const pinner_sq_mask = 1ULL << pinner_sq;
                        bitboard_t const between = b.between_bb[pinner_sq][king_sq] | pinner_sq_mask;
                        if (between & src_sq_mask) { // this blocker is pinned by this piece
                            if (mm & pinner_sq_mask) { // can move in pin direction:
                                blocker_move_mask |= between & ~src_sq_mask;
                            }
                        }
                    }
                    blocker_move_mask &= destinations;
                    while (blocker_move_mask) {
                        square_t dst_sq = pop_lsb(blocker_move_mask);
                        const auto dst_piece = get_piece_type<~Us>(b, dst_sq);
                        Move mv{ src_sq, Us, rook, dst_sq, dst_piece };
                        legal_moves.emplace(mv);
                    }
                }
            }
        } else { // only consider moves that get the king out of check
            bitboard_t src_mask = b.pt_bb[Us][rook];
            while (src_mask) {
                square_t const src_sq = pop_lsb(src_mask);
                bitboard_t mm = rook_moves<Us>(b, src_sq) & destinations & evasion_targets;
                while (mm) {
                    const auto dst_sq = pop_lsb(mm);
                    const auto dst_piece = get_piece_type<~Us>(b, dst_sq);
                    Move mv{ src_sq, Us, rook, dst_sq, dst_piece };

                    apply_move<Us>(b, mv);
                    if (!is_check<Us>(b))
                        legal_moves.emplace(mv);
                    revert_move<Us>(b);
                }
            }
        }
    }

    { // queens:
        if (!king_in_check) {
            bitboard_t src_mask = b.pt_bb[Us][queen];
            while (src_mask) {
                square_t const src_sq = pop_lsb(src_mask);
                bitboard_t const src_sq_mask = 1ULL << src_sq;
                bitboard_t mm = queen_moves<Us>(b, src_sq);

                if (!(b.blockers_bb[Us] & src_sq_mask)) {
                    mm &= destinations;
                    while (mm) {
                        square_t dst_sq = pop_lsb(mm);
                        const auto dst_piece = get_piece_type<~Us>(b, dst_sq);
                        Move mv{ src_sq, Us, queen, dst_sq, dst_piece };
                        legal_moves.emplace(mv);
                    }
                } else { // blocker: allow movement in pin direction:
                    bitboard_t blocker_move_mask = 0;
                    bitboard_t pinners = b.pinners_bb[Them];
                    while (pinners) {
                        square_t const pinner_sq = pop_lsb(pinners);
                        bitboard_t const pinner_sq_mask = 1ULL << pinner_sq;
                        bitboard_t const bb = b.between_bb[pinner_sq][king_sq] | pinner_sq_mask;
                        if (bb & src_sq_mask) { // this blocker is pinned by this pinner
                            if (mm & pinner_sq_mask) // can move in pin direction:
                                blocker_move_mask |= bb & ~src_sq_mask;
                        }
                    }
                    blocker_move_mask &= destinations;
                    while (blocker_move_mask) {
                        square_t dst_sq = pop_lsb(blocker_move_mask);
                        const auto dst_piece = get_piece_type<~Us>(b, dst_sq);
                        Move mv{ src_sq, Us, queen, dst_sq, dst_piece };
                        legal_moves.emplace(mv);
                    }
                }
            }
        } else { // only consider moves that get the king out of check
            bitboard_t src_mask = b.pt_bb[Us][queen];
            while (src_mask) {
                square_t const src_sq = pop_lsb(src_mask);
                bitboard_t mm = queen_moves<Us>(b, src_sq) & destinations & evasion_targets;
                while (mm) {
                    const auto dst_sq = pop_lsb(mm);
                    const auto dst_piece = get_piece_type<~Us>(b, dst_sq);
                    Move mv{ src_sq, Us, queen, dst_sq, dst_piece };
                    apply_move<Us>(b, mv);
                    if (!is_check<Us>(b))
                        legal_moves.emplace(mv);
                    revert_move<Us>(b);
                }
            }
        }
    }

    { // king:
        assert(king_sq != square_nb);

        constexpr bitboard_t kingside_castle_mask  = 0x0E0000000000000E & (Us == white ? rank_1 : rank_8);
        constexpr bitboard_t queenside_castle_mask = 0x3000000000000030 & (Us == white ? rank_1 : rank_8);
        constexpr square_t king_home = Us == white ? e1 : e8;

        bitboard_t king_mask = king_moves<Us, true>(b, king_sq) & destinations;
        while (king_mask) {
            const auto dst_sq = pop_lsb(king_mask);
            const auto dst_mask = 1ULL << dst_sq;
            if (attacked(dst_sq))
                continue;

            const auto dst_piece = get_piece_type<Them>(b, dst_sq);
            Move mv { king_sq, Us, king, dst_sq, dst_piece };
            if (king_sq != king_home) { // normal move
                legal_moves.emplace(mv);
            } else { // king@home
                if (dst_mask & file_g) { // kingside castle:
                    if (!king_in_check && !path_attacked(kingside_castle_mask)) {
                        mv.set_flags(Move::Flags::castle);
                        legal_moves.emplace(mv);
                    }
                } else if (dst_mask & file_c) { // queenside
                    if (!king_in_check && !path_attacked(queenside_castle_mask)) {
                        mv.set_flags(Move::Flags::castle);
                        legal_moves.emplace(mv);
                    }
                } else { // normal move from home square
                    legal_moves.emplace(mv);
                }
            }
        }
    }
    if (!b.pt_bb[white][king]) BREAKPOINT("missing white king");
    if (!b.pt_bb[black][king]) BREAKPOINT("missing black king");
}

template <Color Us, bool UpdateZobrist = true, bool UpdateNNUE = true>
void generate_legal_tactical_moves(Board & b, Movelist & legal_moves)
{
    generate_legal_moves<Us, UpdateZobrist, UpdateNNUE, MoveGeneration::tactical>(b, legal_moves);
}

template <Color Us, bool UpdateZobrist = true, bool UpdateNNUE = true>
void generate_legal_quiet_moves(Board & b, Movelist & legal_moves)
{
    generate_legal_moves<Us, UpdateZobrist, UpdateNNUE, MoveGeneration::quiet>(b, legal_moves);
}

template <Color Us, bool UpdateZobrist = true, bool UpdateNNUE = true>
Movelist generate_legal_moves(Board & b)
{
    Movelist legal_moves;
    generate_legal_moves<Us, UpdateZobrist, UpdateNNUE>(b, legal_moves);
    return legal_moves;
}
