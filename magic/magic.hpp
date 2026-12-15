
#pragma once
#include <cstdint>
#include "magic_numbers.hpp"
#include "types.hpp"

// AMD runs PEXT in microcode before Zen 3: far slower than the multiplication.
#if defined(ENYO_NATIVE) && defined(__BMI2__) \
    && !defined(__bdver4__) && !defined(__znver1__) && !defined(__znver2__)
#define ENYO_PEXT
#include <immintrin.h>
#endif

namespace enyo {

#ifdef ENYO_PEXT
struct SliderLine {
    bitboard_t mask;
    const bitboard_t * attacks;

    bitboard_t attacks_from(bitboard_t occupancy) const { return attacks[_pext_u64(occupancy, mask)]; }
};
// Both lines share a cache line: most callers need the two together.
struct alignas(32) SliderSquare {
    SliderLine diagonal;
    SliderLine straight;
};
extern SliderSquare slider_squares[64];
#else
extern bitboard_t bishop_masks[64];
extern bitboard_t rook_masks[64];
extern bitboard_t bishop_attacks[64][512];
extern bitboard_t rook_attacks[64][4096];
#endif

void init_sliders_attacks(PieceType piece);

// rook relevant occupancy bits
static constexpr int rook_relevant_bits[64] = {
    12, 11, 11, 11, 11, 11, 11, 12,
    11, 10, 10, 10, 10, 10, 10, 11,
    11, 10, 10, 10, 10, 10, 10, 11,
    11, 10, 10, 10, 10, 10, 10, 11,
    11, 10, 10, 10, 10, 10, 10, 11,
    11, 10, 10, 10, 10, 10, 10, 11,
    11, 10, 10, 10, 10, 10, 10, 11,
    12, 11, 11, 11, 11, 11, 11, 12
};

// bishop relevant occupancy bits
static constexpr int bishop_rellevant_bits[64] = {
    6, 5, 5, 5, 5, 5, 5, 6,
    5, 5, 5, 5, 5, 5, 5, 5,
    5, 5, 7, 7, 7, 7, 5, 5,
    5, 5, 7, 9, 9, 7, 5, 5,
    5, 5, 7, 9, 9, 7, 5, 5,
    5, 5, 7, 7, 7, 7, 5, 5,
    5, 5, 5, 5, 5, 5, 5, 5,
    6, 5, 5, 5, 5, 5, 5, 6
};

#ifdef ENYO_PEXT
static inline uint64_t get_bishop_attacks(int square, uint64_t occupancy)
{
    return slider_squares[square].diagonal.attacks_from(occupancy);
}

static inline uint64_t get_rook_attacks(int square, uint64_t occupancy)
{
    return slider_squares[square].straight.attacks_from(occupancy);
}
#else
static inline uint64_t get_bishop_attacks(int square, uint64_t occupancy)
{
    occupancy &= bishop_masks[square];
    occupancy *= bishop_magics[square];
    occupancy >>= 64 - bishop_rellevant_bits[square];
    return bishop_attacks[square][occupancy];
}

static inline uint64_t get_rook_attacks(int square, uint64_t occupancy)
{
    occupancy &= rook_masks[square];
    occupancy *= rook_magics[square];
    occupancy >>= 64 - rook_relevant_bits[square];
    return rook_attacks[square][occupancy];
}
#endif

} // enyo
