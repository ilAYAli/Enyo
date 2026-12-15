// Regenerate magic_numbers.hpp (from this directory):
//   c++ -std=c++23 -I../src magic.cpp -DMAIN && ./a.out > magic_numbers.hpp
#include <cstring>
#include <format>
#include <print>

#include "magic.hpp"
#include "util.hpp"

namespace enyo {

#ifdef ENYO_PEXT
SliderSquare slider_squares[64];
// One set per occupancy of each square's mask, the squares packed one after
// another: the sums of 2^relevant_bits.
static bitboard_t bishop_sets[5248];
static bitboard_t rook_sets[102400];
#else
bitboard_t bishop_masks[64];
bitboard_t rook_masks[64];
bitboard_t bishop_attacks[64][512];
bitboard_t rook_attacks[64][4096];
#endif

uint64_t set_occupancy(int index, int bits_in_mask, uint64_t attack_mask)
{
    uint64_t occupancy = 0ULL;

    for (int count = 0; count < bits_in_mask; count++) {
        int square = lsb(attack_mask);

        pop_bit(attack_mask, square);

        if (index & (1 << count))
            occupancy |= (1ULL << square);
    }

    return occupancy;
}

// mask bishop attacks
uint64_t mask_bishop_attacks(int square)
{
    uint64_t attacks = 0ULL;

    // init target files & ranks
    int tr = square / 8;
    int tf = square % 8;

    // generate attacks
    int f = 0;
    int r = 0;
    for (r = tr + 1, f = tf + 1; r <= 6 && f <= 6; r++, f++) attacks |= (1ULL << (r * 8 + f));
    for (r = tr + 1, f = tf - 1; r <= 6 && f >= 1; r++, f--) attacks |= (1ULL << (r * 8 + f));
    for (r = tr - 1, f = tf + 1; r >= 1 && f <= 6; r--, f++) attacks |= (1ULL << (r * 8 + f));
    for (r = tr - 1, f = tf - 1; r >= 1 && f >= 1; r--, f--) attacks |= (1ULL << (r * 8 + f));

    return attacks;
}

uint64_t mask_rook_attacks(int square)
{
    uint64_t attacks = 0ULL;

    // init target files & ranks
    int tr = square / 8;
    int tf = square % 8;

    // generate attacks
    int f = 0;
    int r = 0;
    for (r = tr + 1; r <= 6; r++) attacks |= (1ULL << (r * 8 + tf));
    for (r = tr - 1; r >= 1; r--) attacks |= (1ULL << (r * 8 + tf));
    for (f = tf + 1; f <= 6; f++) attacks |= (1ULL << (tr * 8 + f));
    for (f = tf - 1; f >= 1; f--) attacks |= (1ULL << (tr * 8 + f));

    // return attack map for bishop on a given square
    return attacks;
}

// bishop attacks
uint64_t bishop_attacks_on_the_fly(int square, uint64_t block)
{
    uint64_t attacks = 0ULL;

    // init target files & ranks
    int tr = square / 8;
    int tf = square % 8;

    // generate attacks
    int f = 0;
    int r = 0;
    for (r = tr + 1, f = tf + 1; r <= 7 && f <= 7; r++, f++) {
        attacks |= (1ULL << (r * 8 + f));
        if (block & (1ULL << (r * 8 + f))) break;
    }

    for (r = tr + 1, f = tf - 1; r <= 7 && f >= 0; r++, f--) {
        attacks |= (1ULL << (r * 8 + f));
        if (block & (1ULL << (r * 8 + f))) break;
    }

    for (r = tr - 1, f = tf + 1; r >= 0 && f <= 7; r--, f++) {
        attacks |= (1ULL << (r * 8 + f));
        if (block & (1ULL << (r * 8 + f))) break;
    }

    for (r = tr - 1, f = tf - 1; r >= 0 && f >= 0; r--, f--) {
        attacks |= (1ULL << (r * 8 + f));
        if (block & (1ULL << (r * 8 + f))) break;
    }

    return attacks;
}

// rook attacks
uint64_t rook_attacks_on_the_fly(int square, uint64_t block)
{
    uint64_t attacks = 0ULL;

    int tr = square / 8;
    int tf = square % 8;

    int f = 0;
    int r = 0;
    for (r = tr + 1; r <= 7; r++) {
        attacks |= (1ULL << (r * 8 + tf));
        if (block & (1ULL << (r * 8 + tf))) break;
    }

    for (r = tr - 1; r >= 0; r--) {
        attacks |= (1ULL << (r * 8 + tf));
        if (block & (1ULL << (r * 8 + tf))) break;
    }

    for (f = tf + 1; f <= 7; f++) {
        attacks |= (1ULL << (tr * 8 + f));
        if (block & (1ULL << (tr * 8 + f))) break;
    }

    for (f = tf - 1; f >= 0; f--) {
        attacks |= (1ULL << (tr * 8 + f));
        if (block & (1ULL << (tr * 8 + f))) break;
    }

    return attacks;
}


// must be called prior to using the magics
#ifdef ENYO_PEXT
void init_sliders_attacks(PieceType piece)
{
    const bool diagonal = piece == bishop;
    bitboard_t * sets = diagonal ? bishop_sets : rook_sets;
    for (int square = 0; square < 64; square++) {
        SliderLine & line = diagonal ? slider_squares[square].diagonal : slider_squares[square].straight;
        line.mask = diagonal ? mask_bishop_attacks(square) : mask_rook_attacks(square);
        line.attacks = sets;
        const int bits = count_bits(line.mask);
        for (int index = 0; index < 1 << bits; index++) {
            const uint64_t occupancy = set_occupancy(index, bits, line.mask);
            *sets++ = diagonal ? bishop_attacks_on_the_fly(square, occupancy)
                               : rook_attacks_on_the_fly(square, occupancy);
        }
    }
}
#else
void init_sliders_attacks(PieceType piece)
{
    for (int square = 0; square < 64; square++) {
        bishop_masks[square] = mask_bishop_attacks(square);
        rook_masks[square] = mask_rook_attacks(square);

        uint64_t mask = piece == bishop
            ? mask_bishop_attacks(square)
            : mask_rook_attacks(square);

        int bit_count = count_bits(mask);

        int occupancy_variations = 1 << bit_count;

        for (int count = 0; count < occupancy_variations; count++) {
            if (piece == bishop) {
                uint64_t occupancy = set_occupancy(count, bit_count, mask);
                uint64_t magic_index = occupancy * bishop_magics[square] >> (64 - bishop_rellevant_bits[square]);
                bishop_attacks[square][magic_index] = bishop_attacks_on_the_fly(square, occupancy);
            } else { // rook
                uint64_t occupancy = set_occupancy(count, bit_count, mask);
                uint64_t magic_index = occupancy * rook_magics[square] >> (64 - rook_relevant_bits[square]);
                rook_attacks[square][magic_index] = rook_attacks_on_the_fly(square, occupancy);
            }
        }
    }
}

#endif

// only used when initially creating the magic tables
uint64_t find_magic(int square, int relevant_bits, int bishop) {
    uint64_t occupancies[4096];
    uint64_t attacks[4096];
    uint64_t used_attacks[4096];
    uint64_t mask_attack = bishop ? mask_bishop_attacks(square) : mask_rook_attacks(square);

    int occupancy_variations = 1 << relevant_bits;

    for (int count = 0; count < occupancy_variations; count++) {
        occupancies[count] = set_occupancy(count, relevant_bits, mask_attack);

        attacks[count] = bishop
            ? bishop_attacks_on_the_fly(square, occupancies[count])
            : rook_attacks_on_the_fly(square, occupancies[count]);
    }

    for (int random_count = 0; random_count < 100000000; random_count++) {
        uint64_t magic = random_fewbits();

        if (count_bits((mask_attack * magic) & 0xFF00000000000000ULL) < 6)
            continue;

        memset(used_attacks, 0ULL, sizeof(used_attacks));

        int fail = 0;
        for (int count = 0; !fail && count < occupancy_variations; count++) {
            int magic_index = (int)((occupancies[count] * magic) >> (64 - relevant_bits));

            if (used_attacks[magic_index] == 0ULL)
                used_attacks[magic_index] = attacks[count];
            else if(used_attacks[magic_index] != attacks[count])
                fail = 1;
        }

        if (!fail)
            return magic;
    }

    std::print("***Failed***\n");
    return 0ULL;
}

// only used when initially creating the magic tables
void init_magics()
{
    std::print("#pragma once\n\n");
    std::print("#include <cstdint>\n\n");
    std::print("static constexpr uint64_t rook_magics[64] = {{\n    ");
    for (int square = 0; square < 64; square++) {
        if (square && (square % 4 == 0))
            std::print("\n    ");
        std::print(" {:#018x},", find_magic(square, rook_relevant_bits[square], 0));
    }

    std::print("\n}};\n\n");
    std::print("static constexpr uint64_t bishop_magics[64] = {{\n    ");

    for (int square = 0; square < 64; square++) {
        if (square && (square % 4 == 0))
            std::print("\n    ");
        std::print(" {:#018x},", find_magic(square, bishop_rellevant_bits[square], 1));
    }

    std::print("\n}};\n\n");
}

}


#ifdef MAIN
int main()
{
    using namespace enyo;

    init_magics();
    return 0;
}
#endif

