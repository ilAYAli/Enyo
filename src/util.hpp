#pragma once
#include <format>

#include <random>
#include <cstdint>
#include "types.hpp"
#include "mvlookup.hpp"


namespace enyo {

//---[ bit manipulation ]-------------------------------------------------------
static inline __attribute__((always_inline)) int count_bits(const uint64_t b) {
    return __builtin_popcountll(b);
}

static inline __attribute__((always_inline)) uint8_t lsb(const uint64_t b) {
    return static_cast<uint8_t>(__builtin_ctzll(b));
}

static inline __attribute__((always_inline)) uint8_t pop_lsb(uint64_t & b)
{
    uint8_t const s = static_cast<uint8_t>(__builtin_ctzll(b));
    b &= b - 1;
    return s;
}

template <typename T>
static inline __attribute__((always_inline)) void pop_bit(uint64_t & b, T index) {
    b ^= (1ULL << index);
}

//---[ random ]-----------------------------------------------------------------
static std::mt19937_64 rng(std::random_device{}());

static inline __attribute__((always_inline)) uint64_t random_uint64_t() {
    return rng();
}

static inline __attribute__((always_inline)) uint64_t random_fewbits() {
    return random_uint64_t() & random_uint64_t() & random_uint64_t();
}

constexpr inline uint8_t str2sq(char const * str) {
    return static_cast<uint8_t>((7 - (str[0] - 'a')) + ((str[1] - '1') * 8));
}

inline __attribute__((always_inline)) const char * mv2str(Move m)
{
    return mvlookup[m.src_sq()][m.dst_sq()];
}

//---[ misc ]-------------------------------------------------------------------
inline __attribute__((always_inline)) void prefetch(const void *addr) {
#if defined(__INTEL_COMPILER) || defined(_MSC_VER)
    _mm_prefetch((char *)addr, _MM_HINT_T0);
#else
    __builtin_prefetch(addr);
#endif
}

static inline constexpr square_t flip_file(square_t sq)
{
    return static_cast<square_t>(sq ^ 7U);
}

static inline constexpr square_t sqconv(square_t sq)
{
    return flip_file(sq);
}

static inline constexpr uint64_t bbconv(uint64_t bb)
{
    bb = ((bb & 0x5555555555555555ULL) << 1)
       | ((bb >> 1) & 0x5555555555555555ULL);
    bb = ((bb & 0x3333333333333333ULL) << 2)
       | ((bb >> 2) & 0x3333333333333333ULL);
    bb = ((bb & 0x0F0F0F0F0F0F0F0FULL) << 4)
       | ((bb >> 4) & 0x0F0F0F0F0F0F0F0FULL);
    return bb;
}

constexpr inline const char * sq2str(square_t sq) {
    constexpr const char* sym[64] = {
        "h1", "g1", "f1", "e1", "d1", "c1", "b1", "a1",
        "h2", "g2", "f2", "e2", "d2", "c2", "b2", "a2",
        "h3", "g3", "f3", "e3", "d3", "c3", "b3", "a3",
        "h4", "g4", "f4", "e4", "d4", "c4", "b4", "a4",
        "h5", "g5", "f5", "e5", "d5", "c5", "b5", "a5",
        "h6", "g6", "f6", "e6", "d6", "c6", "b6", "a6",
        "h7", "g7", "f7", "e7", "d7", "c7", "b7", "a7",
        "h8", "g8", "f8", "e8", "d8", "c8", "b8", "a8"
    };
    return sym[static_cast<std::size_t>(sq) & 0x3f];
}

} // enyo ns
