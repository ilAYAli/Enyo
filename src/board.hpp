#pragma once
#include <format>
#include <print>

#include <cstdint>

#include "config.hpp"
#include "pgn.hpp"
#include "board.hpp"
#include "magic/magic.hpp"
#include "types.hpp"
#include "zobrist.hpp"
#include "fen.hpp"
#include "tt.hpp"
#include "util.hpp"
#include "nnue.hpp"



namespace enyo {

class Board {
public:
    explicit Board(std::string_view);
    Board() = default;

    Board(const Board& other) {
        copy_data(other);
    }

    Board& operator=(const Board& other) {
        if (this != &other) {
            Board temp(other);
            swap_data(temp);
        }
        return *this;
    }

    // member variables:
    PieceType pt_mb[square_nb] {};
    alignas(64) bitboard_t pt_bb[color_nb][piece_type_nb] {};
    bitboard_t color_bb[color_nb] { };
    bitboard_t checkers_bb[color_nb] { };
    bitboard_t between_bb[square_nb][square_nb] {};
    bitboard_t line_bb[square_nb][square_nb] {};
    bitboard_t blockers_bb[color_nb] {};
    bitboard_t pinners_bb[color_nb] {} ;
    bitboard_t attacks_bb[color_nb][square_nb] {} ;
    bitboard_t all_attacks_bb[color_nb]{} ;
    Undo history[MAX_HISTORY] {};
    Color side { white };
    int histply {};
    uint64_t hash {};
    zobrist::zbrs zbrs{};
    int half_moves {};
    Gamestate gamestate{};

    std::string str(uint64_t attack_mask = 0, unsigned indent = 0) const;
    void set(std::string_view s = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    std::string fen() const;

private:
    void swap_data(Board & other);
    void copy_data(const Board & other);
    void clear_data();
};


template <Color Us, bool UpdateZobrist>
static inline constexpr void set_piece(Board & b, PieceType pt, square_t sq)
{
    assert(pt != no_piece_type);
    assert(sq < square_nb);

    const auto sq_mask = 1ULL << sq;
    b.pt_bb[Us][pt] |= sq_mask;
    b.color_bb[Us] |= sq_mask;
    b.pt_mb[sq] = pt;

    if constexpr (UpdateZobrist)
        b.hash ^= b.zbrs.psq_[Us][pt][sq];
}

template <Color Us, bool UpdateZobrist>
static inline constexpr void clr_piece(Board & b, PieceType pt, square_t sq)
{
    assert(pt != no_piece_type);
    assert(sq < square_nb);

    if constexpr (UpdateZobrist)
        b.hash ^= b.zbrs.psq_[Us][pt][sq];

    const auto not_sq_mask = ~(1ULL << sq);
    b.pt_bb[Us][pt] &= not_sq_mask;
    b.color_bb[Us] &= not_sq_mask;
    b.pt_mb[sq] = no_piece_type;
}


template <enyo::Color c, PieceType pt>
static inline bitboard_t pieces(const Board & b)
{
    return b.pt_bb[c][pt];
}

//---[ helpers ]----------------------------------------------------------------
template <enyo::Color c>
static inline PieceType get_piece_type(Board const & b, square_t sq) {
    return b.pt_mb[sq];
}

} // enyo

namespace std {

template <>
struct formatter<enyo::Color> : formatter<const char *> {
    using formatter<const char *>::format;
    auto format(enyo::Color type, format_context & ctx) const {
        return std::format_to(ctx.out(), "{}", type == enyo::white ? "white" : "black");
    }
};

template <>
struct formatter<enyo::Board> : formatter<const char *> {
    using formatter<const char *>::format;
    auto format(const enyo::Board & b, format_context & ctx) const {
        return std::format_to(ctx.out(), "{}", b.str());
    }
};

} // std
