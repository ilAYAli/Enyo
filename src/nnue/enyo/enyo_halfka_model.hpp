#pragma once
// Feature indexing and the king-bucket layout derive from Berserk (GPL-3.0),
// adapted to Enyo's square and piece conventions.
//
// Architecture 25: HalfKA input with 32 king buckets x 12 piece channels plus
// Stockfish FullThreats input (threat rows after the HalfKA rows, incremental
// threat updates), 1024 hidden (factoriser merged), L1 2048->16 int8, mixed
// relu/squared activation, integer dense L2 16->32 and output 32->1 with an
// L2-output skip, 8 material output buckets.
//
// FULL_THREATS_ENABLED is set by every architecture-25 load; the mock weights
// installed through SetWeights() run without threats.

#include "nnue/stockfish/full_threats.hpp"
#include "types.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#elif defined(__AVX512BW__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace enyo { class Board; }

namespace Network {

inline constexpr uint32_t ARCHITECTURE  = 25;
inline constexpr int N_KING_BUCKETS     = 32;
inline constexpr int N_PIECE_TYPES      = 12;               // 6 types x 2 colors
inline constexpr int N_SQUARES          = 64;
inline constexpr int N_BASE_FEATURES    = N_KING_BUCKETS * N_PIECE_TYPES * N_SQUARES;
inline constexpr int N_THREAT_FEATURES  = NNUE::Stockfish::FullThreats::dimensions;
inline constexpr int N_FEATURES         = N_BASE_FEATURES + N_THREAT_FEATURES;
inline constexpr int N_HIDDEN           = 1024;
inline constexpr int N_L1               = 2 * N_HIDDEN;     // 2048
inline constexpr int N_L2               = 16;
inline constexpr int N_L3               = 32;
inline constexpr int N_OUTPUT_BUCKETS   = 8;

// ---------------------------------------------------------------------
// King buckets. Do not reshuffle this; feature indexing and bucket-crossing
// refresh logic are calibrated against this exact layout.
// ---------------------------------------------------------------------
inline constexpr std::array<uint16_t, 64> KING_BUCKETS = {
    31, 30, 29, 28, 28, 29, 30, 31,
    27, 26, 25, 24, 24, 25, 26, 27,
    23, 22, 21, 20, 20, 21, 22, 23,
    19, 18, 17, 16, 16, 17, 18, 19,
    15, 14, 13, 12, 12, 13, 14, 15,
    11, 10,  9,  8,  8,  9, 10, 11,
     7,  6,  5,  4,  4,  5,  6,  7,
     3,  2,  1,  0,  0,  1,  2,  3,
};

// ---------------------------------------------------------------------
// h1-indexed Enyo square -> a8-indexed network square.
//
// Enyo:    h1 = 0, g1 = 1, ..., a1 = 7, h2 = 8, ... a8 = 63
// Network: a8 = 0, b8 = 1, ..., h8 = 7, a7 = 8, ... h1 = 63
//
// The relationship is simply `net_sq = 63 - enyo_sq` -- equivalent
// to `enyo_sq ^ 63`, which flips both rank AND file bits. Equivalent
// to a 180-degree board rotation.
// ---------------------------------------------------------------------
inline constexpr int to_net_sq(int enyo_sq) {
    return enyo_sq ^ 63;
}

inline int ThreatFeatureIdx(NNUE::Stockfish::FeatureIndex index) {
    return N_BASE_FEATURES + static_cast<int>(index);
}

inline constexpr int KingBucket(int oriented_net_sq) {
    return KING_BUCKETS[static_cast<size_t>(oriented_net_sq)];
}

// ---------------------------------------------------------------------
// Enyo-side wrapper: takes (piece_type, piece_color, sq, king_sq, view)
// in Enyo's native representation and converts to the network layout.
//
// - `view` is the perspective (white or black); feature indices are
//   always computed from the mover's side of the board.
// - The piece channel groups by piece-color-relative-to-view then by piece
//   type, so US-PAWN=0..US-KING=5, THEM-PAWN=6..THEM-KING=11 for any view.
// - The `7 * !(kingsq & 4)` term mirrors the board horizontally when
//   the king is on the king-side (files e-h of its own color's side),
//   collapsing the 8 files to 4 by symmetry.
// ---------------------------------------------------------------------
inline constexpr int FeatureIdxFormula(int pt,
                                       int piece_color,
                                       int enyo_sq,
                                       int enyo_kingsq,
                                       int view)
{
    if (pt == 0)
        return 0;

    const int sq      = to_net_sq(enyo_sq);
    const int kingsq  = to_net_sq(enyo_kingsq);
    const int piece   = ((pt - 1) << 1) | piece_color;
    const int channel = 6 * ((piece ^ view) & 0x1) + (piece >> 1);
    const int orient  = (7 * !(kingsq & 4)) ^ (56 * view);

    return KingBucket(orient ^ kingsq) * N_PIECE_TYPES * N_SQUARES
        + channel * N_SQUARES + (orient ^ sq);
}

inline constexpr size_t FEATURE_IDX_TABLE_SIZE =
    7 * 2 * N_SQUARES * N_SQUARES * 2;

inline constexpr size_t FeatureIdxTableOffset(int pt,
                                              int piece_color,
                                              int enyo_sq,
                                              int enyo_kingsq,
                                              int view)
{
    return (((static_cast<size_t>(pt) * 2 + static_cast<size_t>(piece_color))
        * N_SQUARES + static_cast<size_t>(enyo_sq))
        * N_SQUARES + static_cast<size_t>(enyo_kingsq))
        * 2 + static_cast<size_t>(view);
}

inline std::array<int, FEATURE_IDX_TABLE_SIZE> MakeFeatureIdxTable()
{
    std::array<int, FEATURE_IDX_TABLE_SIZE> table{};
    for (int pt = 0; pt <= 6; ++pt)
        for (int color = 0; color < 2; ++color)
            for (int sq = 0; sq < N_SQUARES; ++sq)
                for (int ksq = 0; ksq < N_SQUARES; ++ksq)
                    for (int view = 0; view < 2; ++view)
                        table[FeatureIdxTableOffset(pt, color, sq, ksq, view)] =
                            FeatureIdxFormula(pt, color, sq, ksq, view);
    return table;
}

inline const auto FEATURE_IDX_TABLE = MakeFeatureIdxTable();

inline int FeatureIdx(enyo::PieceType pt,
                      enyo::Color piece_color,
                      enyo::square_t enyo_sq,
                      enyo::square_t enyo_kingsq,
                      enyo::Color view)
{
    return FEATURE_IDX_TABLE[FeatureIdxTableOffset(
        static_cast<int>(pt),
        static_cast<int>(piece_color),
        static_cast<int>(enyo_sq),
        static_cast<int>(enyo_kingsq),
        static_cast<int>(view))];
}

// ---------------------------------------------------------------------
// A king move triggers a full accumulator refresh when either:
//   (a) the king crosses the center file (file bit 2 changes), OR
//   (b) the king moves to a different KING_BUCKETS value.
//
// Takes Enyo h1-indexed squares and transforms them into the requested
// network perspective.
// ---------------------------------------------------------------------
inline bool MoveRequiresRefresh(enyo::PieceType pt,
                                enyo::square_t enyo_from,
                                enyo::square_t enyo_to,
                                enyo::Color view)
{
    if (pt != enyo::king)
        return false;

    const int from = to_net_sq(enyo_from) ^ (56 * static_cast<int>(view));
    const int to   = to_net_sq(enyo_to) ^ (56 * static_cast<int>(view));

    // Bit 2 of the a1-indexed square is the center-file crossing.
    if ((from & 4) != (to & 4))
        return true;

    return KingBucket(from) != KingBucket(to);
}

// ---------------------------------------------------------------------
// `Accumulator` holds the live hidden-layer state for both perspectives
// plus enough metadata for lazy updates.
//
// `AccumulatorKingState` caches the accumulator for a given
// (perspective, file_half, king_bucket) tuple.
// ---------------------------------------------------------------------

using acc_t = int16_t;

// Trivially-constructible parallel to FeatureList<N> for use inside Accumulator.
// Same memory layout (values[] + size) but no default member initializers so that
// Accumulator stays trivially default constructible.
template<size_t Capacity>
struct TrivialFeatureList {
    NNUE::Stockfish::FeatureIndex values[Capacity];
    size_t size;
};
static_assert(std::is_trivially_default_constructible_v<TrivialFeatureList<128>>);

struct alignas(64) Accumulator {
    uint8_t  correct[2];          // [perspective] — set when `values[p]` is live
    uint8_t  eval_correct[2];
    uint8_t  lazy_correct[2];
    uint8_t  lazy_refresh[2];
    uint8_t  lazy_rem_count[2];
    uint8_t  lazy_add_count[2];
    uint8_t  threats_valid[2];    // set when threats[p] matches what's baked into values[p]
    uint16_t captured;            // piece captured by the move that produced this acc
    uint16_t lazy_rem[2][2];
    uint16_t lazy_add[2][2];
    uint32_t move;                // move that produced this accumulator
    int32_t  eval[2];
    alignas(64) acc_t values[2][N_HIDDEN]; // [perspective][hidden_idx]
    TrivialFeatureList<128> threats[2];
};

struct alignas(64) AccumulatorKingState {
    acc_t    values[N_HIDDEN];
    uint64_t pcs[12]; // per-piece bitboard snapshot (for diff-based refresh)
    NNUE::Stockfish::FullThreats::ActiveFeatures threats;
};

// ---------------------------------------------------------------------
// Weights. The loader (enyo_nn_loader.cpp) fills them; tests may point the
// input layer at mock weights through SetWeights().
//
//   INPUT_WEIGHTS[N_FEATURES * N_HIDDEN]  feature -> hidden, int16 (HalfKA
//                                         rows, then FullThreats rows)
//   INPUT_BIASES [N_HIDDEN]               int16
//   L1_WEIGHTS_SPARSE[N_L1 * N_L2]        int8, WeightIdxScrambled order
//   L1_BIASES    [N_L2]                   int32
//   INT_*                                 integer dense head
// ---------------------------------------------------------------------
extern const acc_t* INPUT_WEIGHTS;
extern const acc_t* INPUT_BIASES;
alignas(64) extern int8_t  L1_WEIGHTS_SPARSE[N_L1 * N_L2];
alignas(64) extern int32_t L1_BIASES[N_L2];
alignas(64) extern int8_t  INT_L2_WEIGHTS[N_L3 * N_L2];          // [output][input]
alignas(64) extern int8_t  INT_L2_SQUARED_WEIGHTS[N_L3 * N_L2];  // [output][input]
alignas(64) extern int32_t INT_L2_BIASES[N_L3];                  // linear + squared bias
alignas(64) extern int32_t INT_OUTPUT_WEIGHTS[N_OUTPUT_BUCKETS * N_L3];
alignas(64) extern int32_t INT_OUTPUT_BIASES[N_OUTPUT_BUCKETS];
alignas(64) extern int32_t INT_SKIP_WEIGHTS[N_OUTPUT_BUCKETS * N_L2];
extern int      INT_L1_SHIFT;
extern int      INT_L2_SHIFT;
extern bool     INPUT_LAYOUT_SCRAMBLED;
extern bool     FULL_THREATS_ENABLED;
extern uint64_t NETWORK_GENERATION;

// True while the native network is the active evaluator.
extern bool enabled;

// Test helper: point the input layer at externally-owned arrays. The caller
// keeps the storage alive for as long as accumulators use it.
void SetWeights(const acc_t* weights, const acc_t* biases);

// Accumulator registers held live per pass in ApplyDelta. Measured on Zen 5
// (cycles per 1024-wide ApplyDelta, by delta entries per side):
//   entries:      1     4    16    32
//   1 reg:      525  1315  4234 12422
//   8 regs:     305   856  3593  6938
// Must divide N_HIDDEN / (int16 lanes per register).
#ifndef ACC_TILE_REGS
inline constexpr size_t ACC_TILE_REGS = 8;
#endif

// ---------------------------------------------------------------------
// Delta: enough room for all piece features plus a full FullThreats diff.
//
// Only the counters are initialized; rem/add are filled in through r/a and are
// never read past them. Declare locals as `Delta d;` and not `Delta d{}` — the
// braced form value-initializes both arrays on every accumulator update.
// ---------------------------------------------------------------------
struct Delta {
    uint8_t r = 0;
    uint8_t a = 0;
    int rem[192];
    int add[192];
};

// ---------------------------------------------------------------------
// Applies `-INPUT_WEIGHTS[rem[i]*N_HIDDEN ..]` and
// `+INPUT_WEIGHTS[add[i]*N_HIDDEN ..]` to a 1024-wide accumulator row.
// `dest` and `src` may alias for in-place refresh.
//
// SIMD variants process 8 (NEON) / 16 (AVX2) / 32 (AVX-512) int16 lanes
// per iteration. Scalar fallback is the literal definition.
// ---------------------------------------------------------------------
inline void ApplyDelta(acc_t* dest, const acc_t* src, const Delta* delta) {
    if (delta->r == 0 && delta->a == 0) {
        if (dest != src)
            std::memcpy(dest, src, sizeof(acc_t) * N_HIDDEN);
        return;
    }
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    for (size_t i = 0; i < N_HIDDEN; i += 8) {
        auto v = vld1q_s16(&src[i]);
        for (size_t r = 0; r < delta->r; ++r) {
            const acc_t* w = &INPUT_WEIGHTS[static_cast<size_t>(delta->rem[r]) * N_HIDDEN + i];
            v = vsubq_s16(v, vld1q_s16(w));
        }
        for (size_t a = 0; a < delta->a; ++a) {
            const acc_t* w = &INPUT_WEIGHTS[static_cast<size_t>(delta->add[a]) * N_HIDDEN + i];
            v = vaddq_s16(v, vld1q_s16(w));
        }
        vst1q_s16(&dest[i], v);
    }
#elif defined(__AVX512BW__)
    // Hold ACC_TILE_REGS accumulator registers per pass. One register per pass
    // re-derives every row address for each of the 32 output blocks and streams
    // each weight row 32 times; a wider tile pays that cost once per pass and
    // gives the add/sub chains independent registers to work in.
    constexpr size_t lanes = sizeof(__m512i) / sizeof(acc_t);
    constexpr size_t step = lanes * ACC_TILE_REGS;
    static_assert(N_HIDDEN % step == 0,
        "accumulator width must divide evenly across the register tile");

    for (size_t i = 0; i < N_HIDDEN; i += step) {
        __m512i v[ACC_TILE_REGS];
        for (size_t k = 0; k < ACC_TILE_REGS; ++k)
            v[k] = _mm512_loadu_si512(
                reinterpret_cast<const __m512i*>(&src[i + k * lanes]));

        for (size_t r = 0; r < delta->r; ++r) {
            const acc_t* w = &INPUT_WEIGHTS[static_cast<size_t>(delta->rem[r]) * N_HIDDEN + i];
            for (size_t k = 0; k < ACC_TILE_REGS; ++k)
                v[k] = _mm512_sub_epi16(v[k], _mm512_loadu_si512(
                    reinterpret_cast<const __m512i*>(&w[k * lanes])));
        }
        for (size_t a = 0; a < delta->a; ++a) {
            const acc_t* w = &INPUT_WEIGHTS[static_cast<size_t>(delta->add[a]) * N_HIDDEN + i];
            for (size_t k = 0; k < ACC_TILE_REGS; ++k)
                v[k] = _mm512_add_epi16(v[k], _mm512_loadu_si512(
                    reinterpret_cast<const __m512i*>(&w[k * lanes])));
        }

        for (size_t k = 0; k < ACC_TILE_REGS; ++k)
            _mm512_storeu_si512(
                reinterpret_cast<__m512i*>(&dest[i + k * lanes]), v[k]);
    }
#elif defined(__AVX2__)
    for (size_t i = 0; i < N_HIDDEN; i += 16) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&src[i]));
        for (size_t r = 0; r < delta->r; ++r) {
            const acc_t* w = &INPUT_WEIGHTS[static_cast<size_t>(delta->rem[r]) * N_HIDDEN + i];
            __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w));
            v = _mm256_sub_epi16(v, wv);
        }
        for (size_t a = 0; a < delta->a; ++a) {
            const acc_t* w = &INPUT_WEIGHTS[static_cast<size_t>(delta->add[a]) * N_HIDDEN + i];
            __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w));
            v = _mm256_add_epi16(v, wv);
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(&dest[i]), v);
    }
#else
    for (size_t i = 0; i < N_HIDDEN; ++i) {
        int value = src[i];
        for (size_t r = 0; r < delta->r; ++r)
            value -= INPUT_WEIGHTS[static_cast<size_t>(delta->rem[r]) * N_HIDDEN + i];
        for (size_t a = 0; a < delta->a; ++a)
            value += INPUT_WEIGHTS[static_cast<size_t>(delta->add[a]) * N_HIDDEN + i];
        dest[i] = static_cast<acc_t>(value);
    }
#endif
}

// ApplySubAdd — remove feature f1, add feature f2. The hot path for
// quiet moves (piece from f1 to f2).
inline void ApplySubAdd(acc_t* dest, const acc_t* src, int f1, int f2) {
    const acc_t* w1 = &INPUT_WEIGHTS[static_cast<size_t>(f1) * N_HIDDEN];
    const acc_t* w2 = &INPUT_WEIGHTS[static_cast<size_t>(f2) * N_HIDDEN];
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    for (size_t i = 0; i < N_HIDDEN; i += 8) {
        auto v = vld1q_s16(&src[i]);
        v = vsubq_s16(v, vld1q_s16(&w1[i]));
        v = vaddq_s16(v, vld1q_s16(&w2[i]));
        vst1q_s16(&dest[i], v);
    }
#elif defined(__AVX512BW__)
    {
        constexpr size_t lanes = sizeof(__m512i) / sizeof(acc_t);
        constexpr size_t TILE = 4;
        constexpr size_t step = TILE * lanes;
        static_assert(N_HIDDEN % step == 0);
        for (size_t i = 0; i < N_HIDDEN; i += step) {
            __m512i v[TILE];
            for (size_t k = 0; k < TILE; ++k)
                v[k] = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(&src[i + k * lanes]));
            for (size_t k = 0; k < TILE; ++k)
                v[k] = _mm512_sub_epi16(v[k], _mm512_loadu_si512(reinterpret_cast<const __m512i*>(&w1[i + k * lanes])));
            for (size_t k = 0; k < TILE; ++k)
                v[k] = _mm512_add_epi16(v[k], _mm512_loadu_si512(reinterpret_cast<const __m512i*>(&w2[i + k * lanes])));
            for (size_t k = 0; k < TILE; ++k)
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(&dest[i + k * lanes]), v[k]);
        }
    }
#elif defined(__AVX2__)
    for (size_t i = 0; i < N_HIDDEN; i += 16) {
        auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&src[i]));
        v = _mm256_sub_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&w1[i])));
        v = _mm256_add_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&w2[i])));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(&dest[i]), v);
    }
#else
    for (size_t i = 0; i < N_HIDDEN; ++i)
        dest[i] = static_cast<acc_t>(src[i] - w1[i] + w2[i]);
#endif
}

// ApplySubSubAdd — captures. Remove attacker-from, remove captured-to,
// add attacker-to.
inline void ApplySubSubAdd(acc_t* dest, const acc_t* src,
                           int f1, int f2, int f3) {
    const acc_t* w1 = &INPUT_WEIGHTS[static_cast<size_t>(f1) * N_HIDDEN];
    const acc_t* w2 = &INPUT_WEIGHTS[static_cast<size_t>(f2) * N_HIDDEN];
    const acc_t* w3 = &INPUT_WEIGHTS[static_cast<size_t>(f3) * N_HIDDEN];
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    for (size_t i = 0; i < N_HIDDEN; i += 8) {
        auto v = vld1q_s16(&src[i]);
        v = vsubq_s16(v, vld1q_s16(&w1[i]));
        v = vsubq_s16(v, vld1q_s16(&w2[i]));
        v = vaddq_s16(v, vld1q_s16(&w3[i]));
        vst1q_s16(&dest[i], v);
    }
#elif defined(__AVX512BW__)
    {
        constexpr size_t lanes = sizeof(__m512i) / sizeof(acc_t);
        constexpr size_t TILE = 4;
        constexpr size_t step = TILE * lanes;
        static_assert(N_HIDDEN % step == 0);
        for (size_t i = 0; i < N_HIDDEN; i += step) {
            __m512i v[TILE];
            for (size_t k = 0; k < TILE; ++k)
                v[k] = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(&src[i + k * lanes]));
            for (size_t k = 0; k < TILE; ++k)
                v[k] = _mm512_sub_epi16(v[k], _mm512_loadu_si512(reinterpret_cast<const __m512i*>(&w1[i + k * lanes])));
            for (size_t k = 0; k < TILE; ++k)
                v[k] = _mm512_sub_epi16(v[k], _mm512_loadu_si512(reinterpret_cast<const __m512i*>(&w2[i + k * lanes])));
            for (size_t k = 0; k < TILE; ++k)
                v[k] = _mm512_add_epi16(v[k], _mm512_loadu_si512(reinterpret_cast<const __m512i*>(&w3[i + k * lanes])));
            for (size_t k = 0; k < TILE; ++k)
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(&dest[i + k * lanes]), v[k]);
        }
    }
#elif defined(__AVX2__)
    for (size_t i = 0; i < N_HIDDEN; i += 16) {
        auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&src[i]));
        v = _mm256_sub_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&w1[i])));
        v = _mm256_sub_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&w2[i])));
        v = _mm256_add_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&w3[i])));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(&dest[i]), v);
    }
#else
    for (size_t i = 0; i < N_HIDDEN; ++i)
        dest[i] = static_cast<acc_t>(src[i] - w1[i] - w2[i] + w3[i]);
#endif
}

// ApplySubSubAddAdd — castling. Remove king-from, remove rook-from,
// add king-to, add rook-to.
inline void ApplySubSubAddAdd(acc_t* dest, const acc_t* src,
                              int f1, int f2, int f3, int f4) {
    const acc_t* w1 = &INPUT_WEIGHTS[static_cast<size_t>(f1) * N_HIDDEN];
    const acc_t* w2 = &INPUT_WEIGHTS[static_cast<size_t>(f2) * N_HIDDEN];
    const acc_t* w3 = &INPUT_WEIGHTS[static_cast<size_t>(f3) * N_HIDDEN];
    const acc_t* w4 = &INPUT_WEIGHTS[static_cast<size_t>(f4) * N_HIDDEN];
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    for (size_t i = 0; i < N_HIDDEN; i += 8) {
        auto v = vld1q_s16(&src[i]);
        v = vsubq_s16(v, vld1q_s16(&w1[i]));
        v = vsubq_s16(v, vld1q_s16(&w2[i]));
        v = vaddq_s16(v, vld1q_s16(&w3[i]));
        v = vaddq_s16(v, vld1q_s16(&w4[i]));
        vst1q_s16(&dest[i], v);
    }
#elif defined(__AVX512BW__)
    {
        constexpr size_t lanes = sizeof(__m512i) / sizeof(acc_t);
        constexpr size_t TILE = 4;
        constexpr size_t step = TILE * lanes;
        static_assert(N_HIDDEN % step == 0);
        for (size_t i = 0; i < N_HIDDEN; i += step) {
            __m512i v[TILE];
            for (size_t k = 0; k < TILE; ++k)
                v[k] = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(&src[i + k * lanes]));
            for (size_t k = 0; k < TILE; ++k)
                v[k] = _mm512_sub_epi16(v[k], _mm512_loadu_si512(reinterpret_cast<const __m512i*>(&w1[i + k * lanes])));
            for (size_t k = 0; k < TILE; ++k)
                v[k] = _mm512_sub_epi16(v[k], _mm512_loadu_si512(reinterpret_cast<const __m512i*>(&w2[i + k * lanes])));
            for (size_t k = 0; k < TILE; ++k)
                v[k] = _mm512_add_epi16(v[k], _mm512_loadu_si512(reinterpret_cast<const __m512i*>(&w3[i + k * lanes])));
            for (size_t k = 0; k < TILE; ++k)
                v[k] = _mm512_add_epi16(v[k], _mm512_loadu_si512(reinterpret_cast<const __m512i*>(&w4[i + k * lanes])));
            for (size_t k = 0; k < TILE; ++k)
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(&dest[i + k * lanes]), v[k]);
        }
    }
#elif defined(__AVX2__)
    for (size_t i = 0; i < N_HIDDEN; i += 16) {
        auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&src[i]));
        v = _mm256_sub_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&w1[i])));
        v = _mm256_sub_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&w2[i])));
        v = _mm256_add_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&w3[i])));
        v = _mm256_add_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&w4[i])));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(&dest[i]), v);
    }
#else
    for (size_t i = 0; i < N_HIDDEN; ++i)
        dest[i] = static_cast<acc_t>(src[i] - w1[i] - w2[i] + w3[i] + w4[i]);
#endif
}

// ---------------------------------------------------------------------
// Reset a king-state refresh table to all-biases, no pieces.
// ---------------------------------------------------------------------
inline void ResetRefreshTable(AccumulatorKingState* refreshTable) {
    for (size_t b = 0; b < 2 * 2 * N_KING_BUCKETS; ++b) {
        AccumulatorKingState* state = refreshTable + b;
        std::memcpy(state->values, INPUT_BIASES, sizeof(acc_t) * N_HIDDEN);
        std::memset(state->pcs, 0, sizeof(state->pcs));
        state->threats.size = 0;
    }
}

// ---------------------------------------------------------------------
// Board "piece list" contract: the caller supplies occupied Enyo squares
// and packed 0..11 piece codes for FeatureIdx().
// ---------------------------------------------------------------------
struct PieceEntry {
    int piece_code;
    enyo::square_t sq;   // Enyo h1-indexed square
};

// Starts from bias, adds feature weights for every piece on the board.
// `king_enyo_sq` is the perspective's king square (h1-indexed).
inline void ResetAccumulator(Accumulator* dest, enyo::Color view,
                             enyo::square_t king_enyo_sq,
                             const PieceEntry* pieces, size_t npieces)
{
    const int v = static_cast<int>(view);
    acc_t* values = dest->values[v];
    std::memcpy(values, INPUT_BIASES, sizeof(acc_t) * N_HIDDEN);

    Delta delta;
    for (size_t i = 0; i < npieces; ++i) {
        const int piece = pieces[i].piece_code;
        const auto pt   = static_cast<enyo::PieceType>((piece >> 1) + 1);
        const auto pc   = static_cast<enyo::Color>(piece & 1);
        delta.add[delta.a++] = FeatureIdx(pt, pc, pieces[i].sq,
                                          king_enyo_sq, view);
    }
    ApplyDelta(values, values, &delta);
    dest->correct[v] = 1;
    dest->eval_correct[enyo::white] = 0;
    dest->eval_correct[enyo::black] = 0;
}

// Implemented in enyo_halfka_board.cpp, which is the only TU that needs
// board.hpp.
size_t enumerate_pieces(const enyo::Board& b, PieceEntry* out);

struct MaterialSummary {
    int phase = 0;
    int piece_count = 0;
};
MaterialSummary SummarizeMaterial(const enyo::Board& b);

inline constexpr int OutputBucket(int piece_count) {
    return std::clamp((piece_count - 2) / 4, 0, N_OUTPUT_BUCKETS - 1);
}

inline int ScaleEval(const MaterialSummary& summary, int score) {
    score = (128 + summary.phase) * score / 128;
    return std::clamp(score, -2045, 2045);
}

// Full board evaluate in centipawns (stm-relative) from fresh accumulators,
// without incremental updates or the refresh table.
int EvaluateFromScratch(const enyo::Board& b);

// ---------------------------------------------------------------------
// Forward pass.
//
//   l1_input = InputReLU(acc, stm)          int8,  N_L1
//   l1_sums  = L1AffineReLU(l1_input)       int32, N_L2
//   return PropagateIntegerDense(l1_sums)   centipawns before ScaleEval
//
// Quantization constant: QUANT1_BITS = 5. clipped ReLU clamps to [0,127<<5]
// then right-shifts by 5 to fit int8.
// ---------------------------------------------------------------------
inline constexpr int QUANT1_BITS = 5;
inline constexpr int SPARSE_CHUNK_SIZE = 4;

// Independent accumulators used to break the loop-carried dependency in the L1
// product. One accumulator chains a dot-product per chunk at full instruction
// latency; four cover that latency and leave the loop bound by load bandwidth
// instead. Measured on Zen 5 (cycles per L1 product, 2048->16):
//   branchy 1-way 2138 | dense 1-way 2056 | 2-way 1044 | 4-way 574 | 8-way 604
// Must divide N_L1 / SPARSE_CHUNK_SIZE.
#ifndef L1_ACC_WAYS
inline constexpr size_t L1_ACC_WAYS = 4;
#endif

inline constexpr size_t WeightIdxScrambled(size_t idx) {
    return ((idx / SPARSE_CHUNK_SIZE) % (N_L1 / SPARSE_CHUNK_SIZE) *
            N_L2 * SPARSE_CHUNK_SIZE) +
           (idx / N_L1 * SPARSE_CHUNK_SIZE) +
           (idx % SPARSE_CHUNK_SIZE);
}

// InputReLU — concat (us, them) accumulator rows, clipped to int8.
inline void InputReLU(int8_t* outputs, const Accumulator* acc, int stm) {
    const int views[2] = {stm, !stm};
    constexpr int maxv = 127 << QUANT1_BITS;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    const auto max_vec = vdupq_n_s16(maxv);
    for (int perspective = 0; perspective < 2; ++perspective) {
        const acc_t* in = acc->values[views[perspective]];
        int8_t* out = &outputs[N_HIDDEN * perspective];
        for (size_t i = 0; i < N_HIDDEN; i += 16) {
            auto lo = vld1q_s16(&in[i]);
            auto hi = vld1q_s16(&in[i + 8]);
            const auto lo8 = vqshrun_n_s16(vminq_s16(lo, max_vec), QUANT1_BITS);
            const auto hi8 = vqshrun_n_s16(vminq_s16(hi, max_vec), QUANT1_BITS);
            vst1q_s8(
                &out[i],
                vreinterpretq_s8_u8(vcombine_u8(lo8, hi8)));
        }
    }
#elif defined(__AVX512BW__)
    if (INPUT_LAYOUT_SCRAMBLED) {
        for (int perspective = 0; perspective < 2; ++perspective) {
            const acc_t* in = acc->values[views[perspective]];
            int8_t* out = &outputs[N_HIDDEN * perspective];
            for (size_t i = 0; i < N_HIDDEN / 64; i += 2) {
                const auto s0 = _mm512_srai_epi16(
                    _mm512_loadu_si512(reinterpret_cast<const __m512i*>(&in[64 * i + 0])), QUANT1_BITS);
                const auto s1 = _mm512_srai_epi16(
                    _mm512_loadu_si512(reinterpret_cast<const __m512i*>(&in[64 * i + 32])), QUANT1_BITS);
                const auto s2 = _mm512_srai_epi16(
                    _mm512_loadu_si512(reinterpret_cast<const __m512i*>(&in[64 * i + 64])), QUANT1_BITS);
                const auto s3 = _mm512_srai_epi16(
                    _mm512_loadu_si512(reinterpret_cast<const __m512i*>(&in[64 * i + 96])), QUANT1_BITS);
                const auto zero = _mm512_setzero_si512();
                _mm512_storeu_si512(
                    reinterpret_cast<__m512i*>(&out[64 * i]),
                    _mm512_max_epi8(_mm512_packs_epi16(s0, s1), zero));
                _mm512_storeu_si512(
                    reinterpret_cast<__m512i*>(&out[64 * i + 64]),
                    _mm512_max_epi8(_mm512_packs_epi16(s2, s3), zero));
            }
        }
        return;
    }
    const auto zero = _mm512_setzero_si512();
    const auto max_vec = _mm512_set1_epi16(maxv);
    for (int perspective = 0; perspective < 2; ++perspective) {
        const acc_t* in = acc->values[views[perspective]];
        int8_t* out = &outputs[N_HIDDEN * perspective];
        for (size_t i = 0; i < N_HIDDEN; i += 32) {
            auto x = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(&in[i]));
            x = _mm512_min_epi16(_mm512_max_epi16(x, zero), max_vec);
            x = _mm512_srli_epi16(x, QUANT1_BITS);
            const auto y = _mm512_cvtsepi16_epi8(x);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(&out[i]), y);
        }
    }
#elif defined(__AVX2__)
    if (INPUT_LAYOUT_SCRAMBLED) {
        for (int perspective = 0; perspective < 2; ++perspective) {
            const acc_t* in = acc->values[views[perspective]];
            int8_t* out = &outputs[N_HIDDEN * perspective];
            for (size_t i = 0; i < N_HIDDEN / 32; i += 2) {
                const auto s0 = _mm256_srai_epi16(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&in[32 * i + 0])), QUANT1_BITS);
                const auto s1 = _mm256_srai_epi16(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&in[32 * i + 16])), QUANT1_BITS);
                const auto s2 = _mm256_srai_epi16(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&in[32 * i + 32])), QUANT1_BITS);
                const auto s3 = _mm256_srai_epi16(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&in[32 * i + 48])), QUANT1_BITS);
                const auto zero = _mm256_setzero_si256();
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i*>(&out[32 * i]),
                    _mm256_max_epi8(_mm256_packs_epi16(s0, s1), zero));
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i*>(&out[32 * i + 32]),
                    _mm256_max_epi8(_mm256_packs_epi16(s2, s3), zero));
            }
        }
        return;
    }
    const auto zero = _mm256_setzero_si256();
    const auto max_vec = _mm256_set1_epi16(maxv);
    for (int perspective = 0; perspective < 2; ++perspective) {
        const acc_t* in = acc->values[views[perspective]];
        int8_t* out = &outputs[N_HIDDEN * perspective];
        for (size_t i = 0; i < N_HIDDEN; i += 32) {
            auto lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&in[i]));
            auto hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&in[i + 16]));
            lo = _mm256_min_epi16(_mm256_max_epi16(lo, zero), max_vec);
            hi = _mm256_min_epi16(_mm256_max_epi16(hi, zero), max_vec);
            lo = _mm256_srli_epi16(lo, QUANT1_BITS);
            hi = _mm256_srli_epi16(hi, QUANT1_BITS);
            auto packed = _mm256_packus_epi16(lo, hi);
            packed = _mm256_permute4x64_epi64(packed, 0xD8);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(&out[i]), packed);
        }
    }
#else
    for (int perspective = 0; perspective < 2; ++perspective) {
        const acc_t* in = acc->values[views[perspective]];
        int8_t* out = &outputs[N_HIDDEN * perspective];
        for (size_t i = 0; i < N_HIDDEN; ++i) {
            int x = in[i];
            if (x < 0) x = 0;
            if (x > maxv) x = maxv;
            out[i] = static_cast<int8_t>(x >> QUANT1_BITS);
        }
    }
#endif
}

inline constexpr std::array<std::array<uint16_t, 8>, 256> MakeLookupIndices()
{
    std::array<std::array<uint16_t, 8>, 256> table{};
    for (size_t i = 0; i < 256; ++i) {
        uint32_t bits = static_cast<uint32_t>(i);
        size_t k = 0;
        while (bits) {
            table[i][k++] = static_cast<uint16_t>(std::countr_zero(bits));
            bits &= bits - 1;
        }
    }
    return table;
}

alignas(16) inline constexpr auto LOOKUP_INDICES = MakeLookupIndices();

#if defined(__AVX2__)
inline uint32_t NNZ(__m256i chunk) {
    return static_cast<uint32_t>(
        _mm256_movemask_ps(
            _mm256_castsi256_ps(
                _mm256_cmpgt_epi32(chunk, _mm256_setzero_si256()))));
}

inline size_t FindNNZ(uint16_t* dest, const int32_t* inputs, size_t chunks) {
    constexpr size_t in_width = sizeof(__m256i) / sizeof(int32_t);
    constexpr size_t chunk_size = in_width;
    const size_t num_chunks = chunks / chunk_size;
    constexpr size_t in_per_chunk = chunk_size / in_width;
    constexpr size_t out_per_chunk = chunk_size / 8;

    const auto* in = reinterpret_cast<const __m256i*>(inputs);
    const __m128i increment = _mm_set1_epi16(8);
    __m128i base = _mm_setzero_si128();
    size_t count = 0;

    (void)chunks;
    for (size_t i = 0; i < num_chunks; ++i) {
        uint32_t nnz = 0;
        for (size_t j = 0; j < in_per_chunk; ++j) {
            const __m256i input_chunk = in[i * in_per_chunk + j];
            nnz |= NNZ(input_chunk) << (j * in_width);
        }

        for (size_t j = 0; j < out_per_chunk; ++j) {
            const uint16_t lookup = static_cast<uint16_t>((nnz >> (j * 8)) & 0xFF);
            const __m128i offsets = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(&LOOKUP_INDICES[lookup]));
            _mm_storeu_si128(
                reinterpret_cast<__m128i*>(dest + count),
                _mm_add_epi16(base, offsets));
            count += static_cast<size_t>(__builtin_popcount(lookup));
            base = _mm_add_epi16(base, increment);
        }
    }

    return count;
}
#endif

// L1AffineReLU — int8 matmul against the scrambled L1 weights + ReLU.
// dest: int32[N_L2], src: int8[N_L1].
inline void L1AffineReLU(int32_t* dest, const int8_t* src) {
#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && defined(__ARM_FEATURE_DOTPROD)
    int32x4_t a0 = vld1q_s32(&L1_BIASES[0]);
    int32x4_t a1 = vld1q_s32(&L1_BIASES[4]);
    int32x4_t a2 = vld1q_s32(&L1_BIASES[8]);
    int32x4_t a3 = vld1q_s32(&L1_BIASES[12]);
    int32x4_t b0 = vdupq_n_s32(0);
    int32x4_t b1 = vdupq_n_s32(0);
    int32x4_t b2 = vdupq_n_s32(0);
    int32x4_t b3 = vdupq_n_s32(0);

    const int32_t* in32 = reinterpret_cast<const int32_t*>(src);
    for (size_t i = 0; i < N_L1 / SPARSE_CHUNK_SIZE; i += 2) {
        const int8x16_t input0 = vreinterpretq_s8_s32(vdupq_n_s32(in32[i]));
        const int8_t* w0 = &L1_WEIGHTS_SPARSE[i * N_L2 * SPARSE_CHUNK_SIZE];
        a0 = vdotq_s32(a0, vld1q_s8(&w0[0]), input0);
        a1 = vdotq_s32(a1, vld1q_s8(&w0[16]), input0);
        a2 = vdotq_s32(a2, vld1q_s8(&w0[32]), input0);
        a3 = vdotq_s32(a3, vld1q_s8(&w0[48]), input0);

        const int8x16_t input1 = vreinterpretq_s8_s32(vdupq_n_s32(in32[i + 1]));
        const int8_t* w1 = &L1_WEIGHTS_SPARSE[(i + 1) * N_L2 * SPARSE_CHUNK_SIZE];
        b0 = vdotq_s32(b0, vld1q_s8(&w1[0]), input1);
        b1 = vdotq_s32(b1, vld1q_s8(&w1[16]), input1);
        b2 = vdotq_s32(b2, vld1q_s8(&w1[32]), input1);
        b3 = vdotq_s32(b3, vld1q_s8(&w1[48]), input1);
    }

    a0 = vaddq_s32(a0, b0);
    a1 = vaddq_s32(a1, b1);
    a2 = vaddq_s32(a2, b2);
    a3 = vaddq_s32(a3, b3);

    a0 = vmaxq_s32(a0, vdupq_n_s32(0));
    a1 = vmaxq_s32(a1, vdupq_n_s32(0));
    a2 = vmaxq_s32(a2, vdupq_n_s32(0));
    a3 = vmaxq_s32(a3, vdupq_n_s32(0));

    vst1q_s32(&dest[0], a0);
    vst1q_s32(&dest[4], a1);
    vst1q_s32(&dest[8], a2);
    vst1q_s32(&dest[12], a3);
#elif defined(__AVX512BW__)
    // Run this product dense. The activations are ~99.7% non-zero chunks in
    // practice, so a zero-skip branch never pays for itself: it costs a
    // test/branch per chunk and makes the compiler carry the accumulator
    // through a phi copy, which serializes the loop.
    //
    // Spread the products over L1_ACC_WAYS independent accumulators instead.
    // A single accumulator chains one vpdpbusd per iteration at full
    // instruction latency; independent chains let the two 512-bit FMA
    // pipes stay busy. Integer adds are associative, so regrouping the
    // partial sums is bit-exact.
    constexpr size_t chunks = N_L1 / SPARSE_CHUNK_SIZE;
    static_assert(chunks % L1_ACC_WAYS == 0,
        "L1 chunk count must divide evenly across the accumulator ways");

    const int32_t* in32 = reinterpret_cast<const int32_t*>(src);
#if !defined(__AVX512VNNI__)
    const __m512i ones = _mm512_set1_epi16(1);
#endif
    __m512i acc[L1_ACC_WAYS];
    acc[0] = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(L1_BIASES));
    for (size_t k = 1; k < L1_ACC_WAYS; ++k)
        acc[k] = _mm512_setzero_si512();

    for (size_t i = 0; i < chunks; i += L1_ACC_WAYS) {
        for (size_t k = 0; k < L1_ACC_WAYS; ++k) {
            const auto input = _mm512_set1_epi32(in32[i + k]);
            const auto weights = _mm512_loadu_si512(
                reinterpret_cast<const __m512i*>(
                    &L1_WEIGHTS_SPARSE[(i + k) * N_L2 * SPARSE_CHUNK_SIZE]));
#if defined(__AVX512VNNI__)
            acc[k] = _mm512_dpbusd_epi32(acc[k], input, weights);
#else
            auto product = _mm512_maddubs_epi16(input, weights);
            product = _mm512_madd_epi16(product, ones);
            acc[k] = _mm512_add_epi32(acc[k], product);
#endif
        }
    }

    for (size_t stride = L1_ACC_WAYS / 2; stride >= 1; stride /= 2)
        for (size_t k = 0; k < stride; ++k)
            acc[k] = _mm512_add_epi32(acc[k], acc[k + stride]);

    const __m512i total = _mm512_max_epi32(acc[0], _mm512_setzero_si512());
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(dest), total);
#elif defined(__AVX2__)
    __m256i acc0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&L1_BIASES[0]));
    __m256i acc1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&L1_BIASES[8]));
    const int32_t* in32 = reinterpret_cast<const int32_t*>(src);
    constexpr size_t num_chunks = N_L1 / SPARSE_CHUNK_SIZE;
    alignas(64) uint16_t nnz[num_chunks];
    const size_t count = FindNNZ(nnz, in32, num_chunks);
#if !defined(__AVXVNNI__)
    const __m256i ones = _mm256_set1_epi16(1);
#endif

    size_t i = 0;
    for (; i + 1 < count; i += 2) {
        const uint16_t i0 = nnz[i + 0];
        const uint16_t i1 = nnz[i + 1];
        const auto input0 = _mm256_set1_epi32(in32[i0]);
        const auto input1 = _mm256_set1_epi32(in32[i1]);
        const int8_t* weights0 = &L1_WEIGHTS_SPARSE[i0 * N_L2 * SPARSE_CHUNK_SIZE];
        const int8_t* weights1 = &L1_WEIGHTS_SPARSE[i1 * N_L2 * SPARSE_CHUNK_SIZE];
        const auto w00 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&weights0[0]));
        const auto w01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&weights0[32]));
        const auto w10 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&weights1[0]));
        const auto w11 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&weights1[32]));
#if defined(__AVXVNNI__)
        acc0 = _mm256_dpbusd_epi32(acc0, input0, w00);
        acc1 = _mm256_dpbusd_epi32(acc1, input0, w01);
        acc0 = _mm256_dpbusd_epi32(acc0, input1, w10);
        acc1 = _mm256_dpbusd_epi32(acc1, input1, w11);
#else
        auto p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(input0, w00), ones);
        auto p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(input1, w10), ones);
        acc0 = _mm256_add_epi32(_mm256_add_epi32(acc0, p0), p1);

        p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(input0, w01), ones);
        p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(input1, w11), ones);
        acc1 = _mm256_add_epi32(_mm256_add_epi32(acc1, p0), p1);
#endif
    }
    if (i < count) {
        const uint16_t idx = nnz[i];
        const auto input = _mm256_set1_epi32(in32[idx]);
        const int8_t* weights = &L1_WEIGHTS_SPARSE[idx * N_L2 * SPARSE_CHUNK_SIZE];
        const auto w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&weights[0]));
        const auto w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&weights[32]));
#if defined(__AVXVNNI__)
        acc0 = _mm256_dpbusd_epi32(acc0, input, w0);
        acc1 = _mm256_dpbusd_epi32(acc1, input, w1);
#else
        auto p0 = _mm256_maddubs_epi16(input, w0);
        auto p1 = _mm256_maddubs_epi16(input, w1);
        p0 = _mm256_madd_epi16(p0, ones);
        p1 = _mm256_madd_epi16(p1, ones);
        acc0 = _mm256_add_epi32(acc0, p0);
        acc1 = _mm256_add_epi32(acc1, p1);
#endif
    }

    acc0 = _mm256_max_epi32(acc0, _mm256_setzero_si256());
    acc1 = _mm256_max_epi32(acc1, _mm256_setzero_si256());
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(&dest[0]), acc0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(&dest[8]), acc1);
#else
    int32_t acc[N_L2];
    for (size_t i = 0; i < N_L2; ++i)
        acc[i] = L1_BIASES[i];

    const int32_t* in32 = reinterpret_cast<const int32_t*>(src);
    for (size_t i = 0; i < N_L1 / SPARSE_CHUNK_SIZE; ++i) {
        const int32_t packed = in32[i];
        if (packed == 0)
            continue;

        const auto* s = reinterpret_cast<const int8_t*>(&packed);
        const int8_t* w = &L1_WEIGHTS_SPARSE[i * N_L2 * SPARSE_CHUNK_SIZE];
        for (size_t j = 0; j < N_L2; ++j) {
            acc[j] += static_cast<int32_t>(static_cast<uint8_t>(s[0])) * static_cast<int32_t>(w[0])
                + static_cast<int32_t>(static_cast<uint8_t>(s[1])) * static_cast<int32_t>(w[1])
                + static_cast<int32_t>(static_cast<uint8_t>(s[2])) * static_cast<int32_t>(w[2])
                + static_cast<int32_t>(static_cast<uint8_t>(s[3])) * static_cast<int32_t>(w[3]);
            w += SPARSE_CHUNK_SIZE;
        }
    }

    for (size_t i = 0; i < N_L2; ++i)
        dest[i] = std::max(acc[i], 0);
#endif
}

#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && defined(__ARM_FEATURE_DOTPROD)
inline void L1AffineReLUFromAccumulator(int32_t* dest, const Accumulator* acc, int stm)
{

    int32x4_t a0 = vld1q_s32(&L1_BIASES[0]);
    int32x4_t a1 = vld1q_s32(&L1_BIASES[4]);
    int32x4_t a2 = vld1q_s32(&L1_BIASES[8]);
    int32x4_t a3 = vld1q_s32(&L1_BIASES[12]);
    const int32x4_t zero = vdupq_n_s32(0);
    int32x4_t b0 = zero;
    int32x4_t b1 = zero;
    int32x4_t b2 = zero;
    int32x4_t b3 = zero;

    const int views[2] = {stm, !stm};
    constexpr int maxv = 127 << QUANT1_BITS;
    const int16x8_t max_vec = vdupq_n_s16(maxv);
    constexpr size_t chunks_per_view = N_HIDDEN / SPARSE_CHUNK_SIZE;

    for (size_t v = 0; v < 2; ++v) {
        const acc_t* in = acc->values[views[v]];
        const size_t base = v * chunks_per_view;
        for (size_t i = 0; i < chunks_per_view; i += 2) {
            const uint8x8_t relu = vqshrun_n_s16(
                vminq_s16(vld1q_s16(&in[i * SPARSE_CHUNK_SIZE]), max_vec),
                QUANT1_BITS);
            const uint32x2_t packed = vreinterpret_u32_u8(relu);

            const int8x16_t input0 = vreinterpretq_s8_u32(
                vdupq_n_u32(vget_lane_u32(packed, 0)));
            const int8_t* w0 = &L1_WEIGHTS_SPARSE[
                (base + i) * N_L2 * SPARSE_CHUNK_SIZE];
            a0 = vdotq_s32(a0, vld1q_s8(&w0[0]), input0);
            a1 = vdotq_s32(a1, vld1q_s8(&w0[16]), input0);
            a2 = vdotq_s32(a2, vld1q_s8(&w0[32]), input0);
            a3 = vdotq_s32(a3, vld1q_s8(&w0[48]), input0);

            const int8x16_t input1 = vreinterpretq_s8_u32(
                vdupq_n_u32(vget_lane_u32(packed, 1)));
            const int8_t* w1 = &L1_WEIGHTS_SPARSE[
                (base + i + 1) * N_L2 * SPARSE_CHUNK_SIZE];
            b0 = vdotq_s32(b0, vld1q_s8(&w1[0]), input1);
            b1 = vdotq_s32(b1, vld1q_s8(&w1[16]), input1);
            b2 = vdotq_s32(b2, vld1q_s8(&w1[32]), input1);
            b3 = vdotq_s32(b3, vld1q_s8(&w1[48]), input1);
        }
    }

    a0 = vmaxq_s32(vaddq_s32(a0, b0), zero);
    a1 = vmaxq_s32(vaddq_s32(a1, b1), zero);
    a2 = vmaxq_s32(vaddq_s32(a2, b2), zero);
    a3 = vmaxq_s32(vaddq_s32(a3, b3), zero);

    vst1q_s32(&dest[0], a0);
    vst1q_s32(&dest[4], a1);
    vst1q_s32(&dest[8], a2);
    vst1q_s32(&dest[12], a3);
}
#endif

// Integer L2/L3 forward pass. l1_sums are the ReLU'd int32 L1 sums from
// L1AffineReLU*, so every SIMD path feeds the same values and the result is
// bit-identical on every CPU. Mirrors the
// trainer: a1 = clamp(sum >> shift, 0, 127), squared a1^2 >> 7, L2 on a 1/64
// grid with a2 = clamp(sum >> l2_shift, 0, 127), so a2 has 2^(6 - l2_shift)
// steps per trained unit. Output weights are in 1/16 of the eval*32 unit; the
// output bias and skip weights carry the extra 2^(6 - l2_shift) factor too.
inline int PropagateIntegerDense(const int32_t* l1_sums, int output_bucket)
{
    int32_t a1[N_L2];
    int32_t squared[N_L2];
    for (size_t j = 0; j < N_L2; ++j) {
        a1[j] = std::min(l1_sums[j] >> INT_L1_SHIFT, 127);
        squared[j] = (a1[j] * a1[j]) >> 7;
    }
    const size_t bucket = static_cast<size_t>(output_bucket);
    int64_t out = INT_OUTPUT_BIASES[bucket];
    for (size_t i = 0; i < N_L3; ++i) {
        int32_t s = INT_L2_BIASES[i];
        const int8_t* const w = &INT_L2_WEIGHTS[i * N_L2];
        const int8_t* const ws = &INT_L2_SQUARED_WEIGHTS[i * N_L2];
        for (size_t j = 0; j < N_L2; ++j)
            s += a1[j] * w[j] + squared[j] * ws[j];
        const int32_t a2 = std::clamp(s >> INT_L2_SHIFT, 0, 127);
        out += int64_t{a2} * INT_OUTPUT_WEIGHTS[bucket * N_L3 + i];
    }
    for (size_t j = 0; j < N_L2; ++j)
        out += int64_t{a1[j]} * INT_SKIP_WEIGHTS[bucket * N_L2 + j];
    return static_cast<int>(out / (int64_t{16 * 32} << (6 - INT_L2_SHIFT)));
}

// Full forward pass. Returns eval in centipawns (stm-relative) before
// ScaleEval.
inline int Propagate(const Accumulator* acc, int stm, int output_bucket)
{
    alignas(64) int32_t l1_sums[N_L2];
#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && defined(__ARM_FEATURE_DOTPROD)
    L1AffineReLUFromAccumulator(l1_sums, acc, stm);
#else
    alignas(64) int8_t l1_input[N_L1];
    InputReLU(l1_input, acc, stm);
    L1AffineReLU(l1_sums, l1_input);
#endif
    return PropagateIntegerDense(l1_sums, output_bucket);
}

} // namespace Network
