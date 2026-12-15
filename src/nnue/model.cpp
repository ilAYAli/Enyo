// Current Stockfish NNUE serialization and inference, adapted from e4a63548 (GPLv3).

#include "model.hpp"

#include "benchmark_positions.hpp"
#include "board.hpp"
#include "nnue/enyo/enyo_halfka.hpp"
#include "hugepages.hpp"
#include "nnue/binary_reader.hpp"
#include "util.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

#if defined(__AVX512BW__) || defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

namespace nnue {
namespace {

constexpr char leb128_magic[] = "COMPRESSED_LEB128";
constexpr size_t leb128_magic_size = sizeof(leb128_magic) - 1;

constexpr uint32_t rotate_left(uint32_t value) {
    return (value << 1) | (value >> 31);
}

constexpr uint32_t affine_hash(uint32_t previous, uint32_t outputs) {
    uint32_t hash = 0xCC03DAE4u + outputs;
    hash ^= previous >> 1;
    hash ^= previous << 31;
    return hash;
}

constexpr uint32_t activation_hash(uint32_t previous) {
    return 0x538D24C7u + previous;
}

template <typename T>
bool read_leb128(BinaryReader & reader, std::span<T> output, std::string & error) {
    static_assert(std::is_signed_v<T> && sizeof(T) <= 4);

    std::array<char, leb128_magic_size> magic{};
    if (!reader.read(magic.data(), magic.size(), "LEB128 magic")) {
        error = reader.error();
        return false;
    }
    if (!std::equal(magic.begin(), magic.end(), leb128_magic)) {
        error = "invalid LEB128 magic";
        return false;
    }

    uint32_t byte_count;
    if (!reader.read_little_endian(byte_count, "LEB128 byte count")) {
        error = reader.error();
        return false;
    }
    std::vector<uint8_t> encoded(byte_count);
    if (!reader.read(encoded.data(), encoded.size(), "LEB128 payload")) {
        error = reader.error();
        return false;
    }

    size_t cursor = 0;
    for (T & value : output) {
        uint64_t decoded = 0;
        unsigned shift = 0;
        uint8_t byte = 0;
        do {
            if (cursor == encoded.size() || shift >= 35) {
                error = "invalid LEB128 payload";
                return false;
            }
            byte = encoded[cursor++];
            decoded |= static_cast<uint64_t>(byte & 0x7f) << shift;
            shift += 7;
        } while (byte & 0x80);

        if ((byte & 0x40) && shift < 64)
            decoded |= (~uint64_t{0}) << shift;
        const int64_t signed_value = std::bit_cast<int64_t>(decoded);
        if (signed_value < std::numeric_limits<T>::min()
            || signed_value > std::numeric_limits<T>::max()) {
            error = "LEB128 value is out of range";
            return false;
        }
        value = static_cast<T>(signed_value);
    }

    if (cursor != encoded.size()) {
        error = "unused bytes in LEB128 payload";
        return false;
    }
    return true;
}

bool read_section_hash(BinaryReader & reader, uint32_t expected, const char * label, std::string & error) {
    const size_t offset = reader.position();
    uint32_t actual;
    if (!reader.read_little_endian(actual, label)) {
        error = reader.error();
        return false;
    }
    if (actual != expected) {
        char message[128];
        std::snprintf(
            message,
            sizeof(message),
            "%s mismatch at %zu: expected %08x, got %08x",
            label,
            offset,
            expected,
            actual);
        error = message;
        return false;
    }
    return true;
}

bool read_layer(BinaryReader & reader, LayerStack & layer, std::string & error)
{
    for (int32_t & bias : layer.fc0_biases)
        if (!reader.read_little_endian(bias, "fc0 bias")) {
            error = reader.error();
            return false;
        }
    std::array<int8_t, 32 * 1024> fc0_weights;
    if (!reader.read(fc0_weights.data(), fc0_weights.size(), "fc0 weights")) {
        error = reader.error();
        return false;
    }
    set_fc0_weights(layer, fc0_weights);

    for (int32_t & bias : layer.fc1_biases)
        if (!reader.read_little_endian(bias, "fc1 bias")) {
            error = reader.error();
            return false;
        }
    if (!reader.read(layer.fc1_weights.data(), layer.fc1_weights.size(), "fc1 weights")) {
        error = reader.error();
        return false;
    }

    if (!reader.read_little_endian(layer.fc2_bias, "fc2 bias")
        || !reader.read(layer.fc2_weights.data(), layer.fc2_weights.size(), "fc2 weights")) {
        error = reader.error();
        return false;
    }
    return true;
}

#if defined(__AVX2__)
// Eight int32 partial sums of input . weights. Inputs are at most 127, so
// maddubs's int16 pair sums cannot saturate.
template <size_t Inputs>
__m256i dot_lanes(const uint8_t * input, const int8_t * weights) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i sum = _mm256_setzero_si256();
    for (size_t in = 0; in < Inputs; in += 32) {
        const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(input + in));
        const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(weights + in));
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w), ones));
    }
    return sum;
}

int32_t horizontal_sum(__m256i v) {
    __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, 0b01001110));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, 0b10110001));
    return _mm_cvtsi128_si32(sum);
}
#endif

template <size_t Inputs, size_t Outputs>
std::array<int32_t, Outputs> affine(
    const std::array<uint8_t, Inputs> & input,
    const std::array<int8_t, Inputs * Outputs> & weights,
    const std::array<int32_t, Outputs> & biases)
{
    std::array<int32_t, Outputs> output = biases;
#if defined(__AVX2__)
    if constexpr (Inputs % 32 == 0 && Outputs % 4 == 0) {
        for (size_t out = 0; out < Outputs; out += 4) {
            const int8_t * rows = weights.data() + out * Inputs;
            const __m256i s01 = _mm256_hadd_epi32(
                dot_lanes<Inputs>(input.data(), rows), dot_lanes<Inputs>(input.data(), rows + Inputs));
            const __m256i s23 = _mm256_hadd_epi32(
                dot_lanes<Inputs>(input.data(), rows + 2 * Inputs),
                dot_lanes<Inputs>(input.data(), rows + 3 * Inputs));
            const __m256i s = _mm256_hadd_epi32(s01, s23);
            const __m128i sums = _mm_add_epi32(
                _mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
            const __m128i bias = _mm_loadu_si128(
                reinterpret_cast<const __m128i *>(output.data() + out));
            _mm_storeu_si128(
                reinterpret_cast<__m128i *>(output.data() + out), _mm_add_epi32(bias, sums));
        }
        return output;
    }
#endif
    for (size_t out = 0; out < Outputs; ++out)
        for (size_t in = 0; in < Inputs; ++in)
            output[out] += static_cast<int32_t>(weights[out * Inputs + in]) * input[in];
    return output;
}

#if !defined(__AVX2__) || defined(__AVX512BW__)
// Bit i set when 4-byte input chunk base+i is non-zero (64 chunks). Looping
// over set bits instead of testing each chunk avoids a hard-to-predict branch
// per chunk; the activations are sparse but their pattern is not.
uint64_t non_zero_chunks(const uint8_t * input, size_t base) {
    uint64_t mask = 0;
#if defined(__AVX512BW__)
    for (size_t q = 0; q < 64; q += 16) {
        const __m512i v = _mm512_loadu_si512(input + (base + q) * 4);
        mask |= uint64_t{_mm512_test_epi32_mask(v, v)} << q;
    }
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
    static constexpr uint32_t lane_bits[4] = {1, 2, 4, 8};
    const uint32x4_t bits = vld1q_u32(lane_bits);
    for (size_t q = 0; q < 64; q += 4) {
        const uint32x4_t v = vreinterpretq_u32_u8(vld1q_u8(input + (base + q) * 4));
        mask |= uint64_t{vaddvq_u32(vandq_u32(vtstq_u32(v, v), bits))} << q;
    }
#else
    for (size_t q = 0; q < 64; ++q) {
        uint32_t packed;
        std::memcpy(&packed, input + (base + q) * 4, sizeof(packed));
        mask |= uint64_t{packed != 0} << q;
    }
#endif
    return mask;
}
#endif

// One bit per 4-byte chunk of the Hidden transformed inputs: set when non-zero.
template <size_t Hidden>
using LiveChunks = std::array<uint64_t, Hidden / 256>;

// Consecutive live chunks go to alternate sets of sums: with 32 outputs in
// two AVX-512 registers, each chunk's dpbusd would wait for the previous
// one's (latency 4-5 cycles). Integer sums, so the result is exact. The
// AVX2 and NEON loops already have 4 and 8 independent sums; two sets there
// measured neutral on Intel and Zen 3.
template <size_t Hidden, typename Sums, typename AddChunk>
void add_live_chunks(
    const LiveChunks<Hidden> & live_chunks, Sums & first, Sums & second, const AddChunk & add_chunk)
{
    for (size_t base = 0; base < Hidden / 4; base += 64) {
        uint64_t live = live_chunks[base / 64];
        while (live) {
            add_chunk(first, base + static_cast<size_t>(std::countr_zero(live)));
            live &= live - 1;
            if (!live)
                break;
            add_chunk(second, base + static_cast<size_t>(std::countr_zero(live)));
            live &= live - 1;
        }
    }
}

template <size_t Fc0Out, size_t Hidden>
std::array<int32_t, Fc0Out> affine_fc0(
    const std::array<uint8_t, Hidden> & input,
    const LiveChunks<Hidden> & live_chunks,
    const BasicLayerStack<Fc0Out, Hidden> & layer)
{
    std::array<int32_t, Fc0Out> output = layer.fc0_biases;
    // A 4-input chunk's weights for every output, 4 bytes per output.
    constexpr size_t chunk_bytes = Fc0Out * 4;

#if defined(__AVX512BW__)
    constexpr size_t blocks = Fc0Out / 16;
    __m512i accumulators[2][blocks];
    for (size_t block = 0; block < blocks; ++block) {
        accumulators[0][block] = _mm512_loadu_si512(layer.fc0_biases.data() + block * 16);
        accumulators[1][block] = _mm512_setzero_si512();
    }
#if !defined(__AVX512VNNI__)
    const __m512i ones = _mm512_set1_epi16(1);
#endif
    const auto add_chunk = [&](__m512i (&sums)[blocks], size_t chunk) {
        uint32_t packed;
        std::memcpy(&packed, input.data() + chunk * 4, sizeof(packed));
        const __m512i inputs = _mm512_set1_epi32(static_cast<int32_t>(packed));
        const int8_t * weights = layer.fc0_weights_sparse.data() + chunk * chunk_bytes;
        for (size_t block = 0; block < blocks; ++block) {
            const __m512i row = _mm512_loadu_si512(weights + block * 64);
#if defined(__AVX512VNNI__)
            sums[block] = _mm512_dpbusd_epi32(sums[block], inputs, row);
#else
            const __m512i products = _mm512_maddubs_epi16(inputs, row);
            sums[block] = _mm512_add_epi32(sums[block], _mm512_madd_epi16(products, ones));
#endif
        }
    };
    add_live_chunks<Hidden>(live_chunks, accumulators[0], accumulators[1], add_chunk);
    for (size_t block = 0; block < blocks; ++block)
        _mm512_storeu_si512(
            output.data() + block * 16,
            _mm512_add_epi32(accumulators[0][block], accumulators[1][block]));
#elif defined(__AVX2__)
    constexpr size_t blocks = Fc0Out / 8;
    __m256i accumulators[blocks];
    for (size_t block = 0; block < blocks; ++block)
        accumulators[block] = _mm256_loadu_si256(
            reinterpret_cast<const __m256i *>(layer.fc0_biases.data() + block * 8));
#if !defined(__AVXVNNI__)
    const __m256i ones = _mm256_set1_epi16(1);
    const auto broadcast = [&](size_t chunk) {
        uint32_t packed;
        std::memcpy(&packed, input.data() + chunk * 4, sizeof(packed));
        return _mm256_set1_epi32(static_cast<int32_t>(packed));
    };
    for (size_t base = 0; base < Hidden / 4; base += 64) {
        const uint64_t live = live_chunks[base / 64];
        uint64_t pairable = live & layer.fc0_pairable[base / 64];
        uint64_t single = live & ~pairable;
        while (pairable) {
            const size_t first = static_cast<size_t>(std::countr_zero(pairable));
            pairable &= pairable - 1;
            if (!pairable) {
                single |= uint64_t{1} << first;
                break;
            }
            const size_t second = static_cast<size_t>(std::countr_zero(pairable));
            pairable &= pairable - 1;
            const __m256i first_inputs = broadcast(base + first);
            const __m256i second_inputs = broadcast(base + second);
            const int8_t * first_weights = layer.fc0_weights_sparse.data() + (base + first) * chunk_bytes;
            const int8_t * second_weights = layer.fc0_weights_sparse.data() + (base + second) * chunk_bytes;
            for (size_t block = 0; block < blocks; ++block) {
                const __m256i products = _mm256_add_epi16(
                    _mm256_maddubs_epi16(first_inputs, _mm256_loadu_si256(
                        reinterpret_cast<const __m256i *>(first_weights + block * 32))),
                    _mm256_maddubs_epi16(second_inputs, _mm256_loadu_si256(
                        reinterpret_cast<const __m256i *>(second_weights + block * 32))));
                accumulators[block] = _mm256_add_epi32(
                    accumulators[block], _mm256_madd_epi16(products, ones));
            }
        }
        for (; single; single &= single - 1) {
            const size_t chunk = base + static_cast<size_t>(std::countr_zero(single));
            const __m256i inputs = broadcast(chunk);
            const int8_t * weights = layer.fc0_weights_sparse.data() + chunk * chunk_bytes;
            for (size_t block = 0; block < blocks; ++block) {
                const __m256i products = _mm256_maddubs_epi16(inputs, _mm256_loadu_si256(
                    reinterpret_cast<const __m256i *>(weights + block * 32)));
                accumulators[block] = _mm256_add_epi32(
                    accumulators[block], _mm256_madd_epi16(products, ones));
            }
        }
    }
#else
    for (size_t base = 0; base < Hidden / 4; base += 64)
    for (uint64_t live = live_chunks[base / 64]; live; live &= live - 1) {
        const size_t chunk = base + static_cast<size_t>(std::countr_zero(live));
        uint32_t packed;
        std::memcpy(&packed, input.data() + chunk * 4, sizeof(packed));
        const __m256i inputs = _mm256_set1_epi32(static_cast<int32_t>(packed));
        const int8_t * weights = layer.fc0_weights_sparse.data() + chunk * chunk_bytes;
        for (size_t block = 0; block < blocks; ++block) {
            const __m256i row = _mm256_loadu_si256(
                reinterpret_cast<const __m256i *>(weights + block * 32));
            accumulators[block] = _mm256_dpbusd_avx_epi32(
                accumulators[block], inputs, row);
        }
    }
#endif
    for (size_t block = 0; block < blocks; ++block)
        _mm256_storeu_si256(
            reinterpret_cast<__m256i *>(output.data() + block * 8), accumulators[block]);
#elif (defined(__ARM_NEON) || defined(__ARM_NEON__)) && defined(__ARM_FEATURE_DOTPROD)
    constexpr size_t blocks = Fc0Out / 4;
    int32x4_t accumulators[blocks];
    for (size_t block = 0; block < blocks; ++block)
        accumulators[block] = vld1q_s32(layer.fc0_biases.data() + block * 4);
    for (size_t base = 0; base < Hidden / 4; base += 64)
    for (uint64_t live = live_chunks[base / 64]; live; live &= live - 1) {
        const size_t chunk = base + static_cast<size_t>(std::countr_zero(live));
        uint32_t packed;
        std::memcpy(&packed, input.data() + chunk * 4, sizeof(packed));
        const int8x16_t inputs = vreinterpretq_s8_u32(vdupq_n_u32(packed));
        const int8_t * weights = layer.fc0_weights_sparse.data() + chunk * chunk_bytes;
        for (size_t block = 0; block < blocks; ++block)
            accumulators[block] = vdotq_s32(
                accumulators[block], vld1q_s8(weights + block * 16), inputs);
    }
    for (size_t block = 0; block < blocks; ++block)
        vst1q_s32(output.data() + block * 4, accumulators[block]);
#else
    for (size_t chunk = 0; chunk < Hidden / 4; ++chunk) {
        const uint8_t * values = input.data() + chunk * 4;
        uint32_t packed;
        std::memcpy(&packed, values, sizeof(packed));
        if (packed == 0)
            continue;
        const int8_t * weights = layer.fc0_weights_sparse.data() + chunk * chunk_bytes;
        for (size_t out = 0; out < output.size(); ++out) {
            output[out] += static_cast<int32_t>(values[0]) * weights[out * 4]
                + static_cast<int32_t>(values[1]) * weights[out * 4 + 1]
                + static_cast<int32_t>(values[2]) * weights[out * 4 + 2]
                + static_cast<int32_t>(values[3]) * weights[out * 4 + 3];
        }
    }
#endif
    return output;
}

uint8_t clipped_relu(int32_t value, int shift) {
    return static_cast<uint8_t>(std::clamp(value >> shift, 0, 127));
}

// Any |value| >= 2^(shift + 7) saturates, so clamping there first keeps the
// square in 32 bits (and the loop vectorisable) without changing the result.
uint8_t squared_clipped_relu(int32_t value, int shift) {
    const uint32_t magnitude = std::min(
        value < 0 ? 0u - static_cast<uint32_t>(value) : static_cast<uint32_t>(value),
        uint32_t{1} << (shift + 7));
    return static_cast<uint8_t>(std::min(127u, (magnitude * magnitude) >> (2 * shift + 7)));
}

template <size_t Fc0Out, size_t Hidden>
int32_t propagate(
    const BasicLayerStack<Fc0Out, Hidden> & layer,
    const std::array<uint8_t, Hidden> & input,
    const LiveChunks<Hidden> & live_chunks)
{
    using Layer = BasicLayerStack<Fc0Out, Hidden>;
    const auto fc0 = affine_fc0(input, live_chunks, layer);
    std::array<uint8_t, Layer::fc1_in> fc1_input{};
    for (size_t i = 0; i < Fc0Out; ++i) {
        fc1_input[i] = squared_clipped_relu(fc0[i], 7);
        fc1_input[Fc0Out + i] = clipped_relu(fc0[i], 7);
    }

    const auto fc1 = affine<Layer::fc1_in, Layer::fc1_out>(
        fc1_input, layer.fc1_weights, layer.fc1_biases);
    std::array<uint8_t, Layer::fc2_in> fc2_input{};
    std::copy(fc1_input.begin(), fc1_input.end(), fc2_input.begin());
    for (size_t i = 0; i < Layer::fc1_out; ++i) {
        fc2_input[Layer::fc1_in + i] = squared_clipped_relu(fc1[i], 6);
        fc2_input[Layer::fc1_in + Layer::fc1_out + i] = clipped_relu(fc1[i], 6);
    }

    int32_t output = layer.fc2_bias;
#if defined(__AVX2__)
    static_assert(Layer::fc2_in % 32 == 0);
    output += horizontal_sum(dot_lanes<Layer::fc2_in>(fc2_input.data(), layer.fc2_weights.data()));
#else
    for (size_t i = 0; i < fc2_input.size(); ++i)
        output += static_cast<int32_t>(layer.fc2_weights[i]) * fc2_input[i];
#endif
    output += fc0[Fc0Out - 2] - fc0[Fc0Out - 1];
    return static_cast<int32_t>((static_cast<int64_t>(output) * 9600) / 16384);
}

void add_wrapped(int16_t & destination, int value) {
    uint16_t bits = std::bit_cast<uint16_t>(destination);
    bits = static_cast<uint16_t>(bits + value);
    destination = std::bit_cast<int16_t>(bits);
}

// Vectorised across features, the PSQT sums become gathers; clang takes them
// for long feature lists, and with a PGO profile for short ones too (PGO made
// the 3M-node search 9.6% slower on Intel). One vector add of the 8 buckets
// per feature is cheaper at every length.
#if defined(__clang__)
#define NO_FEATURE_VECTORIZE _Pragma("clang loop vectorize(disable)")
#define NO_ROW_UNROLL _Pragma("clang loop unroll(disable)")
#else
#define NO_FEATURE_VECTORIZE
#define NO_ROW_UNROLL
#endif

namespace simd {
#if defined(__AVX512BW__)
using Vec = __m512i;
constexpr size_t lanes = 32;
inline Vec load(const int16_t * p) { return _mm512_loadu_si512(p); }
inline Vec load_widen(const int8_t * p) {
    return _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p)));
}
inline Vec add(Vec a, Vec b) { return _mm512_add_epi16(a, b); }
inline Vec sub(Vec a, Vec b) { return _mm512_sub_epi16(a, b); }
inline void store(int16_t * p, Vec v) { _mm512_storeu_si512(p, v); }
#elif defined(__AVX2__)
using Vec = __m256i;
constexpr size_t lanes = 16;
inline Vec load(const int16_t * p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p)); }
inline Vec load_widen(const int8_t * p) {
    return _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p)));
}
inline Vec add(Vec a, Vec b) { return _mm256_add_epi16(a, b); }
inline Vec sub(Vec a, Vec b) { return _mm256_sub_epi16(a, b); }
inline void store(int16_t * p, Vec v) { _mm256_storeu_si256(reinterpret_cast<__m256i *>(p), v); }
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
using Vec = int16x8_t;
constexpr size_t lanes = 8;
inline Vec load(const int16_t * p) { return vld1q_s16(p); }
inline Vec load_widen(const int8_t * p) { return vmovl_s8(vld1_s8(p)); }
inline Vec add(Vec a, Vec b) { return vaddq_s16(a, b); }
inline Vec sub(Vec a, Vec b) { return vsubq_s16(a, b); }
inline void store(int16_t * p, Vec v) { vst1q_s16(p, v); }
#endif
#if defined(__AVX512BW__) || defined(__AVX2__) || defined(__ARM_NEON) || defined(__ARM_NEON__)
constexpr size_t tile_regs = 8;
constexpr size_t tile = lanes * tile_regs;
static_assert(hidden_size % tile == 0 && hidden_size_1280 % tile == 0);
#endif

#if defined(__AVX512BW__)
struct ThreatRows {
    Vec first;
    Vec second;
};

inline ThreatRows pair_threat_rows(const int8_t * first, const int8_t * second) {
    const Vec one = _mm512_set1_epi8(1);
    const Vec a = _mm512_loadu_si512(first);
    const Vec b = _mm512_loadu_si512(second);
    const Vec low = _mm512_maddubs_epi16(one, _mm512_unpacklo_epi8(a, b));
    const Vec high = _mm512_maddubs_epi16(one, _mm512_unpackhi_epi8(a, b));
    return {low, high};
}

inline ThreatRows single_threat_row(const int8_t * row) {
    const Vec first = load_widen(row);
    const Vec second = load_widen(row + 32);
    const Vec first_indices = _mm512_set_epi16(
        55, 54, 53, 52, 51, 50, 49, 48, 39, 38, 37, 36, 35, 34, 33, 32,
        23, 22, 21, 20, 19, 18, 17, 16, 7, 6, 5, 4, 3, 2, 1, 0);
    const Vec second_indices = _mm512_set_epi16(
        63, 62, 61, 60, 59, 58, 57, 56, 47, 46, 45, 44, 43, 42, 41, 40,
        31, 30, 29, 28, 27, 26, 25, 24, 15, 14, 13, 12, 11, 10, 9, 8);
    return {
        _mm512_permutex2var_epi16(first, first_indices, second),
        _mm512_permutex2var_epi16(first, second_indices, second),
    };
}
#elif defined(__AVX2__)
struct ThreatRows {
    Vec first;
    Vec second;
};

inline ThreatRows pair_threat_rows(const int8_t * first, const int8_t * second) {
    const Vec one = _mm256_set1_epi8(1);
    const Vec a = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(first));
    const Vec b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(second));
    const Vec low = _mm256_maddubs_epi16(one, _mm256_unpacklo_epi8(a, b));
    const Vec high = _mm256_maddubs_epi16(one, _mm256_unpackhi_epi8(a, b));
    return {low, high};
}

inline ThreatRows single_threat_row(const int8_t * row) {
    const Vec first = load_widen(row);
    const Vec second = load_widen(row + 16);
    return {
        _mm256_permute2x128_si256(first, second, 0x20),
        _mm256_permute2x128_si256(first, second, 0x31),
    };
}
#endif

#if defined(__AVX512BW__) || defined(__AVX2__)
template <int Sign>
inline void apply_threat_rows(
    Vec (&accumulators)[tile_regs],
    size_t offset,
    size_t hidden,
    const int8_t * weights,
    std::span<const FeatureIndex> indices)
{
    static_assert(Sign == 1 || Sign == -1);
    const auto apply = [&](size_t k, ThreatRows rows) {
        if constexpr (Sign > 0) {
            accumulators[k] = add(accumulators[k], rows.first);
            accumulators[k + 1] = add(accumulators[k + 1], rows.second);
        } else {
            accumulators[k] = sub(accumulators[k], rows.first);
            accumulators[k + 1] = sub(accumulators[k + 1], rows.second);
        }
    };

    size_t row = 0;
    NO_ROW_UNROLL
    for (; row + 1 < indices.size(); row += 2) {
        const int8_t * first = weights + size_t{indices[row]} * hidden + offset;
        const int8_t * second = weights + size_t{indices[row + 1]} * hidden + offset;
        for (size_t k = 0; k < tile_regs; k += 2)
            apply(k, pair_threat_rows(first + lanes * k, second + lanes * k));
    }
    if (row < indices.size()) {
        const int8_t * last = weights + size_t{indices[row]} * hidden + offset;
        for (size_t k = 0; k < tile_regs; k += 2)
            apply(k, single_threat_row(last + lanes * k));
    }
}
#endif
} // namespace simd

} // namespace

template <size_t Fc0Out, size_t Hidden>
void set_fc0_weights(
    BasicLayerStack<Fc0Out, Hidden> & layer, std::span<const int8_t, Fc0Out * Hidden> rows)
{
    for (size_t output = 0; output < Fc0Out; ++output)
        for (size_t input = 0; input < Hidden; ++input) {
            const size_t destination = (input / 4) * Fc0Out * 4 + output * 4 + input % 4;
            layer.fc0_weights_sparse[destination] = rows[output * Hidden + input];
        }
}

template void set_fc0_weights(LayerStack &, std::span<const int8_t, 32 * hidden_size>);
template void set_fc0_weights(WideLayerStack &, std::span<const int8_t, 64 * hidden_size>);
template void set_fc0_weights(LayerStack1280 &, std::span<const int8_t, 32 * hidden_size_1280>);
template void set_fc0_weights(WideLayerStack1280 &, std::span<const int8_t, 64 * hidden_size_1280>);

namespace {

// Input n of the new order reads input (n / pairs) * pairs + order[n % pairs]
// of the old one: both perspectives' halves move alike.
template <size_t Fc0Out, size_t Hidden>
void permute_fc0_inputs(BasicLayerStack<Fc0Out, Hidden> & layer, std::span<const size_t> order)
{
    const size_t pairs = Hidden / 2;
    const auto at = [](size_t input, size_t output) {
        return (input / 4) * Fc0Out * 4 + output * 4 + input % 4;
    };
    const std::vector<int8_t> old(layer.fc0_weights_sparse.begin(), layer.fc0_weights_sparse.end());
    for (size_t input = 0; input < Hidden; ++input) {
        const size_t source = input / pairs * pairs + order[input % pairs];
        for (size_t output = 0; output < Fc0Out; ++output)
            layer.fc0_weights_sparse[at(input, output)] = old[at(source, output)];
    }
}

} // namespace

size_t layer_stack_bucket(BucketScheme scheme, const enyo::Board & board) {
    using enyo::white, enyo::black;
    if (scheme == BucketScheme::phase) {
        const auto both = [&board](enyo::PieceType pt) {
            return enyo::count_bits(board.pt_bb[white][pt] | board.pt_bb[black][pt]);
        };
        const int phase = std::min(24, both(enyo::knight) + both(enyo::bishop)
            + 2 * both(enyo::rook) + 4 * both(enyo::queen));
        return static_cast<size_t>(std::min(output_buckets - 1, phase * 8 / 25));
    }
    const int pieces = enyo::count_bits(board.color_bb[white] | board.color_bb[black]);
    return static_cast<size_t>(std::clamp((pieces - 1) / 4, 0, output_buckets - 1));
}

uint32_t feature_transformer_hash() {
    uint32_t hash = rotate_left(full_threats::hash_value) ^ halfka_v2_hm::hash_value;
    return hash ^ (hidden_size * 2);
}

uint32_t legacy_feature_transformer_hash() {
    uint32_t hash = rotate_left(legacy_full_threats::hash_value) ^ halfka_v2_hm::hash_value;
    return hash ^ (hidden_size * 2);
}

uint32_t architecture_hash() {
    uint32_t hash = 0xEC42E90Du ^ (hidden_size * 2);
    hash = affine_hash(hash, 32);
    hash = activation_hash(hash);
    hash = affine_hash(hash, 32);
    hash = activation_hash(hash);
    return affine_hash(hash, 1);
}

uint32_t network_hash() {
    return feature_transformer_hash() ^ architecture_hash();
}

uint32_t legacy_network_hash() {
    return legacy_feature_transformer_hash() ^ architecture_hash();
}

uint32_t pawn_pair_feature_transformer_hash() {
    auto rotate_left = [](uint32_t value) {
        return (value << 1) | (value >> 31);
    };
    uint32_t hash = 0;
    hash = rotate_left(hash) ^ full_threats::hash_value;
    hash = rotate_left(hash) ^ pawn_pairs::hash_value;
    hash = rotate_left(hash) ^ halfka_v2_hm::hash_value;
    return hash ^ (hidden_size * 2);
}

uint32_t pawn_pair_network_hash() {
    return pawn_pair_feature_transformer_hash() ^ architecture_hash();
}

// affine_fc0 skips the 4-byte chunks of transformed values that are all
// zero. Neuron pairs sorted by how often they are active pack the live ones
// together: on 29.3.1 about 15% fewer non-zero chunks, the same within a
// point whether 24 or 60000 positions pick the order. The evaluation is
// unchanged; only the order of the accumulator columns and fc0 inputs moves.
void Model::reorder_neurons() {
    const size_t pairs = hidden_ / 2;
    std::vector<int> active(pairs);
    std::vector<int32_t> values(hidden_);
    std::array<ThreatFeatures, 2> threats;
    for (const std::string_view fen : enyo::benchmark_fens) {
        const enyo::Board board{fen};
        get_threat_features(board, threats);
        for (const enyo::Color color : {enyo::white, enyo::black}) {
            std::copy_n(biases_.begin(), hidden_, values.begin());
            const auto add_rows = [&](const auto * weights, const auto & features) {
                for (size_t f = 0; f < features.size; ++f) {
                    const auto * row = weights + size_t{features.values[f]} * hidden_;
                    for (size_t i = 0; i < hidden_; ++i)
                        values[i] += row[i];
                }
            };
            add_rows(halfka_weights_.data(), king_inputs_ == KingInputs::halfkav2_hm
                ? halfka_v2_hm::get_active_features(board, color)
                : enyo_halfka::get_active_features(board, color));
            add_rows(threat_weights_.data(), threats[color]);
            for (size_t i = 0; i < pairs; ++i)
                active[i] += std::clamp(values[i], 0, 255) * std::clamp(values[i + pairs], 0, 255) >= 512;
        }
    }
    std::vector<size_t> order(pairs);
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(),
        [&](size_t a, size_t b) { return active[a] > active[b]; });

    const auto permute_rows = [&](auto * weights, size_t size) {
        using T = std::remove_reference_t<decltype(*weights)>;
        std::vector<T> row(hidden_);
        for (size_t base = 0; base < size; base += hidden_) {
            std::copy_n(weights + base, hidden_, row.begin());
            for (size_t i = 0; i < pairs; ++i) {
                weights[base + i] = row[order[i]];
                weights[base + i + pairs] = row[order[i] + pairs];
            }
        }
    };
    permute_rows(biases_.data(), hidden_);
    permute_rows(halfka_weights_.data(), halfka_weights_.size());
    permute_rows(threat_weights_.data(), threat_weights_.size());
    if (hidden_ == hidden_size) {
        for (LayerStack & layer : layers_)
            permute_fc0_inputs(layer, order);
        for (WideLayerStack & layer : wide_layers_)
            permute_fc0_inputs(layer, order);
    } else {
        for (LayerStack1280 & layer : layers_1280_)
            permute_fc0_inputs(layer, order);
        for (WideLayerStack1280 & layer : wide_layers_1280_)
            permute_fc0_inputs(layer, order);
    }
}

void Model::prepare_threat_weights() {
#if defined(__AVX512BW__)
    assert(hidden_ % 64 == 0);
    assert(threat_weights_.size() % hidden_ == 0);
    std::array<int8_t, 64> row{};
    constexpr std::array<size_t, 8> order{0, 4, 1, 5, 2, 6, 3, 7};
    for (size_t base = 0; base < threat_weights_.size(); base += hidden_) {
        int8_t * weights = threat_weights_.data() + base;
        for (size_t i = 0; i < hidden_; i += row.size()) {
            std::copy_n(weights + i, row.size(), row.begin());
            for (size_t block = 0; block < order.size(); ++block)
                std::copy_n(row.begin() + order[block] * 8, 8, weights + i + block * 8);
        }
    }
#elif defined(__AVX2__)
    assert(hidden_ % 32 == 0);
    assert(threat_weights_.size() % hidden_ == 0);
    std::array<int8_t, 32> row{};
    // AVX2 unpack is lane-local; this order makes each pair produce adjacent lanes.
    for (size_t base = 0; base < threat_weights_.size(); base += hidden_) {
        int8_t * weights = threat_weights_.data() + base;
        for (size_t i = 0; i < hidden_; i += row.size()) {
            std::copy_n(weights + i, 32, row.begin());
            std::copy_n(row.begin(), 8, weights + i);
            std::copy_n(row.begin() + 16, 8, weights + i + 8);
            std::copy_n(row.begin() + 8, 8, weights + i + 16);
            std::copy_n(row.begin() + 24, 8, weights + i + 24);
        }
    }
#endif
}

// maddubs sums each output's inputs in pairs: |x0 w0 + x1 w1| <= 127 (|w0| +
// |w1|), as the transform's outputs are at most 127. When that is at most 129
// for every pair of two chunks, adding their maddubs results in int16 cannot
// overflow (2 * 127 * 129 = 32766), so it is exact and one madd serves both.
void Model::prepare_fc0_weights() {
    const auto mark = [](auto & layer) {
        constexpr size_t chunk_bytes = std::remove_reference_t<decltype(layer)>::fc0_out * 4;
        layer.fc0_pairable = {};
        for (size_t chunk = 0; chunk < layer.fc0_weights_sparse.size() / chunk_bytes; ++chunk) {
            const int8_t * weights = layer.fc0_weights_sparse.data() + chunk * chunk_bytes;
            int bound = 0;
            for (size_t i = 0; i < chunk_bytes; i += 2)
                bound = std::max(bound, std::abs(int{weights[i]}) + std::abs(int{weights[i + 1]}));
            if (bound <= 129)
                layer.fc0_pairable[chunk / 64] |= uint64_t{1} << (chunk % 64);
        }
    };
    for (LayerStack & layer : layers_)
        mark(layer);
    for (WideLayerStack & layer : wide_layers_)
        mark(layer);
    for (LayerStack1280 & layer : layers_1280_)
        mark(layer);
    for (WideLayerStack1280 & layer : wide_layers_1280_)
        mark(layer);
}

void Model::list_threat_features(
    const enyo::Board & board, enyo::Color perspective, ThreatFeatures & features) const
{
    features.size = 0;
    if (feature_variant_ != FeatureVariant::current && feature_variant_ != FeatureVariant::current_with_pairs) {
        std::array<ThreatFeatures, 2> both;
        get_threat_features(board, both);
        features = both[perspective];
        return;
    }
    full_threats::list_features(board, perspective, features);
    if (feature_variant_ == FeatureVariant::current_with_pairs)
        pawn_pairs::list_features(board, perspective, features);
}

void Model::get_threat_features(
    const enyo::Board & board,
    std::array<ThreatFeatures, 2> & features) const
{
    if (feature_variant_ == FeatureVariant::current) {
        const auto current = full_threats::get_active_features(board);
        for (size_t perspective = 0; perspective < features.size(); ++perspective) {
            features[perspective].size = current[perspective].size;
            std::copy(
                current[perspective].values.begin(),
                current[perspective].values.begin()
                    + static_cast<std::ptrdiff_t>(current[perspective].size),
                features[perspective].values.begin());
        }
        return;
    }

    if (feature_variant_ == FeatureVariant::current_with_pairs) {
        const auto current = full_threats::get_active_features(board);
        const auto pairs = pawn_pairs::get_active_features(board);
        for (size_t perspective = 0; perspective < features.size(); ++perspective) {
            features[perspective].size = current[perspective].size;
            std::copy(
                current[perspective].values.begin(),
                current[perspective].values.begin()
                    + static_cast<std::ptrdiff_t>(current[perspective].size),
                features[perspective].values.begin());
            for (size_t i = 0; i < pairs[perspective].size; ++i)
                features[perspective].push(pairs[perspective].values[i]);
            features[perspective].sort();
        }
        return;
    }

    const auto legacy = legacy_full_threats::get_active_features(board);
    for (size_t perspective = 0; perspective < features.size(); ++perspective) {
        features[perspective].size = legacy[perspective].size;
        std::copy(
            legacy[perspective].values.begin(),
            legacy[perspective].values.begin()
                + static_cast<std::ptrdiff_t>(legacy[perspective].size),
            features[perspective].values.begin());
    }
}

bool Model::update_threat_features(
    const enyo::Board & board,
    enyo::Move move,
    enyo::PieceType captured_piece,
    enyo::square_t captured_square,
    const std::array<FeatureDeltaList *, 2> deltas) const
{
    switch (feature_variant_) {
    case FeatureVariant::current:
        full_threats::update_active_features_incrementally(
            board, move, captured_piece, captured_square, deltas);
        return true;
    case FeatureVariant::legacy:
        legacy_full_threats::update_active_features_incrementally(
            board, move, captured_piece, captured_square, deltas);
        return true;
    case FeatureVariant::current_with_pairs:
        full_threats::update_active_features_incrementally(
            board, move, captured_piece, captured_square, deltas);
        pawn_pairs::append_incremental_deltas(board, move, captured_piece, captured_square, deltas);
        return true;
    }
    return false;
}

bool Model::uses_pawn_pairs() const {
    return feature_variant_ == FeatureVariant::current_with_pairs;
}

void Model::share_weights() {
    const auto bytes = [](const auto & weights) { return weights.size() * sizeof(weights[0]); };
    const std::array<const std::byte *, 4> sources = {
        reinterpret_cast<const std::byte *>(halfka_weights_.data()),
        reinterpret_cast<const std::byte *>(threat_weights_.data()),
        reinterpret_cast<const std::byte *>(halfka_psqt_weights_.data()),
        reinterpret_cast<const std::byte *>(threat_psqt_weights_.data()),
    };
    const std::array<size_t, 4> sizes = {
        bytes(halfka_weights_), bytes(threat_weights_),
        bytes(halfka_psqt_weights_), bytes(threat_psqt_weights_)};
    // Each array starts on a cache line, as the accumulator rows assume.
    std::array<size_t, 4> offsets{};
    size_t total = 0;
    for (size_t i = 0; i < sizes.size(); ++i) {
        offsets[i] = total;
        total += (sizes[i] + 63) & ~size_t{63};
    }
    if (total == 0)
        return;

    // Named by content, so only processes with the same net (and the same
    // layout of it) meet.
    uint64_t key = 0xcbf29ce484222325ULL;
    const auto mix = [&](uint64_t word) { key = (key ^ word) * 0x100000001b3ULL; };
    for (size_t i = 0; i < sizes.size(); ++i) {
        mix(sizes[i]);
        size_t at = 0;
        for (; at + sizeof(uint64_t) <= sizes[i]; at += sizeof(uint64_t)) {
            uint64_t word;
            std::memcpy(&word, sources[i] + at, sizeof word);
            mix(word);
        }
        for (; at < sizes[i]; ++at)
            mix(static_cast<uint64_t>(sources[i][at]));
    }

    const std::byte * shared = shared_weights_.attach(
        key, total,
        [&](std::byte * destination) {
            for (size_t i = 0; i < sizes.size(); ++i)
                std::memcpy(destination + offsets[i], sources[i], sizes[i]);
        },
        [&](const std::byte * region) {
            for (size_t i = 0; i < sizes.size(); ++i)
                if (std::memcmp(region + offsets[i], sources[i], sizes[i]) != 0)
                    return false;
            return true;
        });
    if (!shared)
        return;
    halfka_weights_.attach(reinterpret_cast<const int16_t *>(shared + offsets[0]));
    threat_weights_.attach(reinterpret_cast<const int8_t *>(shared + offsets[1]));
    halfka_psqt_weights_.attach(reinterpret_cast<const int32_t *>(shared + offsets[2]));
    threat_psqt_weights_.attach(reinterpret_cast<const int32_t *>(shared + offsets[3]));
    shared_ = true;
}

LoadResult Model::load(const char * path) {
    BinaryReader reader(path);
    if (!reader)
        return {LoadStatus::invalid, reader.error()};

    uint32_t version;
    uint32_t stored_hash;
    uint32_t description_size;
    if (!reader.read_little_endian(version, ".nnue version"))
        return {LoadStatus::not_recognized, reader.error()};
    if (version != format_version)
        return {LoadStatus::not_recognized, {}};
    if (!reader.read_little_endian(stored_hash, ".nnue network hash")
        || !reader.read_little_endian(description_size, ".nnue description size"))
        return {LoadStatus::invalid, reader.error()};
    if (stored_hash == network_hash())
        feature_variant_ = FeatureVariant::current;
    else if (stored_hash == legacy_network_hash())
        feature_variant_ = FeatureVariant::legacy;
    else if (stored_hash == pawn_pair_network_hash())
        feature_variant_ = FeatureVariant::current_with_pairs;
    else
        return {LoadStatus::invalid, "unsupported .nnue architecture hash"};
    if (description_size > 1 << 20)
        return {LoadStatus::invalid, ".nnue description is too large"};

    std::string description(description_size, '\0');  // read and discarded
    if (!reader.read(description.data(), description.size(), ".nnue description"))
        return {LoadStatus::invalid, reader.error()};

    std::string error;
    const uint32_t feature_hash = feature_variant_ == FeatureVariant::current
        ? feature_transformer_hash()
        : feature_variant_ == FeatureVariant::legacy
            ? legacy_feature_transformer_hash() : pawn_pair_feature_transformer_hash();
    const size_t threat_dimensions = feature_variant_ == FeatureVariant::current
        ? full_threats::dimensions
        : feature_variant_ == FeatureVariant::legacy
            ? legacy_full_threats::dimensions
            : full_threats::dimensions + pawn_pairs::dimensions;
    if (!read_section_hash(reader, feature_hash, "feature transformer hash", error))
        return {LoadStatus::invalid, error};

    const size_t halfka_weight_count = static_cast<size_t>(halfka_v2_hm::dimensions) * hidden_size;
    halfka_weights_.reserve(halfka_weight_count);
    enyo::request_huge_pages(
        halfka_weights_.data(), halfka_weight_count * sizeof(halfka_weights_[0]));
    halfka_weights_.resize(halfka_weight_count);
    const size_t threat_weight_count = threat_dimensions * hidden_size;
    threat_weights_.reserve(threat_weight_count);
    enyo::request_huge_pages(
        threat_weights_.data(), threat_weight_count * sizeof(threat_weights_[0]));
    threat_weights_.resize(threat_weight_count);
    halfka_psqt_weights_.resize(static_cast<size_t>(halfka_v2_hm::dimensions) * output_buckets);
    threat_psqt_weights_.resize(threat_dimensions * output_buckets);

    if (!read_leb128<int16_t>(reader, std::span{biases_}.first<hidden_size>(), error))
        return {LoadStatus::invalid, error};

    if (feature_variant_ == FeatureVariant::current_with_pairs) {
        const size_t threat_size = full_threats::dimensions * hidden_size;
        const size_t pair_size = pawn_pairs::dimensions * hidden_size;
        if (!reader.read(threat_weights_.data(), threat_size, "threat weights"))
            return {LoadStatus::invalid, reader.error()};
        if (!read_leb128<int32_t>(
                reader,
                std::span<int32_t>{
                    threat_psqt_weights_.data(), full_threats::dimensions * output_buckets},
                error))
            return {LoadStatus::invalid, "threat PSQT weights: " + error};
        if (!reader.read(threat_weights_.data() + threat_size, pair_size, "pawn-pair weights"))
            return {LoadStatus::invalid, reader.error()};
        if (!read_leb128<int32_t>(
                reader,
                std::span<int32_t>{
                    threat_psqt_weights_.data() + full_threats::dimensions * output_buckets,
                    pawn_pairs::dimensions * output_buckets},
                error))
            return {LoadStatus::invalid, "pawn-pair PSQT weights: " + error};
        if (!read_leb128<int16_t>(reader, halfka_weights_, error))
            return {LoadStatus::invalid, "halfka weights: " + error};
        if (!read_leb128<int32_t>(reader, halfka_psqt_weights_, error))
            return {LoadStatus::invalid, "halfka PSQT weights: " + error};
    } else if (!reader.read(threat_weights_.data(), threat_weights_.size(), "threat weights")
               || !read_leb128<int32_t>(reader, threat_psqt_weights_, error)
               || !read_leb128<int16_t>(reader, halfka_weights_, error)
               || !read_leb128<int32_t>(reader, halfka_psqt_weights_, error))
        return {LoadStatus::invalid, error.empty() ? reader.error() : error};

    constexpr size_t layer_bytes = 35208;
    if (reader.size() - reader.position() != layer_bytes * output_buckets)
        return {LoadStatus::invalid, "unsupported .nnue layer-stack layout"};

    for (LayerStack & layer : layers_) {
        if (!read_section_hash(reader, architecture_hash(), "network architecture hash", error)
            || !read_layer(reader, layer, error))
            return {LoadStatus::invalid, error};
    }
    if (!reader.at_end())
        return {LoadStatus::invalid, "trailing bytes after the .nnue payload"};
    reorder_neurons();
    prepare_threat_weights();
    prepare_fc0_weights();
    return {LoadStatus::loaded, {}};
}

template <size_t Hidden>
void Model::reset(Accumulator<Hidden> & accumulator) const {
    std::copy_n(biases_.begin(), Hidden, accumulator.values.begin());
    accumulator.psqt.fill(0);
}

template <size_t Hidden>
void Model::update_half_ka(
    Accumulator<Hidden> & accumulator, FeatureIndex index, int sign) const
{
    const size_t base = static_cast<size_t>(index) * Hidden;
    size_t i = 0;
#if defined(__AVX512BW__)
    for (; i + 32 <= accumulator.values.size(); i += 32) {
        const __m512i current = _mm512_loadu_si512(accumulator.values.data() + i);
        const __m512i weights = _mm512_loadu_si512(halfka_weights_.data() + base + i);
        _mm512_storeu_si512(
            accumulator.values.data() + i,
            sign > 0
                ? _mm512_add_epi16(current, weights)
                : _mm512_sub_epi16(current, weights));
    }
#elif defined(__AVX2__)
    for (; i + 16 <= accumulator.values.size(); i += 16) {
        const __m256i current = _mm256_loadu_si256(
            reinterpret_cast<const __m256i *>(accumulator.values.data() + i));
        const __m256i weights = _mm256_loadu_si256(
            reinterpret_cast<const __m256i *>(halfka_weights_.data() + base + i));
        _mm256_storeu_si256(
            reinterpret_cast<__m256i *>(accumulator.values.data() + i),
            sign > 0
                ? _mm256_add_epi16(current, weights)
                : _mm256_sub_epi16(current, weights));
    }
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
    for (; i + 8 <= accumulator.values.size(); i += 8) {
        const int16x8_t current = vld1q_s16(accumulator.values.data() + i);
        const int16x8_t weights = vld1q_s16(halfka_weights_.data() + base + i);
        vst1q_s16(
            accumulator.values.data() + i,
            sign > 0 ? vaddq_s16(current, weights) : vsubq_s16(current, weights));
    }
#endif
    for (; i < accumulator.values.size(); ++i)
        add_wrapped(accumulator.values[i], sign * halfka_weights_[base + i]);
    const size_t psqt_base = static_cast<size_t>(index) * output_buckets;
    for (size_t bucket = 0; bucket < accumulator.psqt.size(); ++bucket)
        accumulator.psqt[bucket] += sign * halfka_psqt_weights_[psqt_base + bucket];
}

template <size_t Hidden>
void Model::update_threat(
    Accumulator<Hidden> & accumulator, FeatureIndex index, int sign) const
{
    const size_t base = static_cast<size_t>(index) * Hidden;
    size_t i = 0;
#if defined(__AVX512BW__)
    for (; i + 64 <= accumulator.values.size(); i += 64) {
        const simd::ThreatRows weights =
            simd::single_threat_row(threat_weights_.data() + base + i);
        const simd::Vec first = simd::load(accumulator.values.data() + i);
        const simd::Vec second = simd::load(accumulator.values.data() + i + 32);
        simd::store(
            accumulator.values.data() + i,
            sign > 0 ? simd::add(first, weights.first) : simd::sub(first, weights.first));
        simd::store(
            accumulator.values.data() + i + 32,
            sign > 0 ? simd::add(second, weights.second) : simd::sub(second, weights.second));
    }
#elif defined(__AVX2__)
    for (; i + 32 <= accumulator.values.size(); i += 32) {
        const simd::ThreatRows weights =
            simd::single_threat_row(threat_weights_.data() + base + i);
        const simd::Vec first = simd::load(accumulator.values.data() + i);
        const simd::Vec second = simd::load(accumulator.values.data() + i + 16);
        simd::store(
            accumulator.values.data() + i,
            sign > 0 ? simd::add(first, weights.first) : simd::sub(first, weights.first));
        simd::store(
            accumulator.values.data() + i + 16,
            sign > 0 ? simd::add(second, weights.second) : simd::sub(second, weights.second));
    }
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
    for (; i + 8 <= accumulator.values.size(); i += 8) {
        const int16x8_t current = vld1q_s16(accumulator.values.data() + i);
        const int16x8_t weights = vmovl_s8(vld1_s8(threat_weights_.data() + base + i));
        vst1q_s16(
            accumulator.values.data() + i,
            sign > 0 ? vaddq_s16(current, weights) : vsubq_s16(current, weights));
    }
#endif
    for (; i < accumulator.values.size(); ++i)
        add_wrapped(accumulator.values[i], sign * threat_weights_[base + i]);
    const size_t psqt_base = static_cast<size_t>(index) * output_buckets;
    for (size_t bucket = 0; bucket < accumulator.psqt.size(); ++bucket)
        accumulator.psqt[bucket] += sign * threat_psqt_weights_[psqt_base + bucket];
}

template <size_t Hidden>
void Model::apply_deltas(
    const Accumulator<Hidden> * parent,
    Accumulator<Hidden> & result,
    const DeltaView & halfka,
    const DeltaView & threats) const
{
#if defined(__AVX512BW__) || defined(__AVX2__) || defined(__ARM_NEON) || defined(__ARM_NEON__)
    // One pass per register tile: the tile stays in registers while every
    // changed row is folded in, instead of a read-modify-write of the whole
    // accumulator per row.
    const int16_t * source = parent ? parent->values.data() : biases_.data();
    // Locals, not the views and members: the stores to `result` may alias
    // them as far as the compiler knows, so it would reload them every tile.
    int16_t * const destination = result.values.data();
    const int8_t * const threat_rows = threat_weights_.data();
    const FeatureIndex * const threats_added = threats.added.data();
    const FeatureIndex * const threats_removed = threats.removed.data();
    const size_t threats_added_size = threats.added.size();
    const size_t threats_removed_size = threats.removed.size();
    const auto apply_tiles = [&](const auto & apply_halfka) {
        for (size_t i = 0; i < Hidden; i += simd::tile) {
            simd::Vec v[simd::tile_regs];
            for (size_t k = 0; k < simd::tile_regs; ++k)
                v[k] = simd::load(source + i + simd::lanes * k);
            apply_halfka(v, i);
#if defined(__AVX512BW__) || defined(__AVX2__)
            simd::apply_threat_rows<1>(
                v, i, Hidden, threat_rows,
                std::span{threats_added, threats_added_size});
            simd::apply_threat_rows<-1>(
                v, i, Hidden, threat_rows,
                std::span{threats_removed, threats_removed_size});
#else
            NO_ROW_UNROLL
            for (size_t r = 0; r < threats_added_size; ++r) {
                const int8_t * row = threat_rows + size_t{threats_added[r]} * Hidden + i;
                for (size_t k = 0; k < simd::tile_regs; ++k)
                    v[k] = simd::add(v[k], simd::load_widen(row + simd::lanes * k));
            }
            NO_ROW_UNROLL
            for (size_t r = 0; r < threats_removed_size; ++r) {
                const int8_t * row = threat_rows + size_t{threats_removed[r]} * Hidden + i;
                for (size_t k = 0; k < simd::tile_regs; ++k)
                    v[k] = simd::sub(v[k], simd::load_widen(row + simd::lanes * k));
            }
#endif
            for (size_t k = 0; k < simd::tile_regs; ++k)
                simd::store(destination + i + simd::lanes * k, v[k]);
        }
    };
    const auto apply_fixed = [&]<size_t Added, size_t Removed>() {
        const int16_t * added0 =
            halfka_weights_.data() + size_t{halfka.added[0]} * Hidden;
        const int16_t * removed0 =
            halfka_weights_.data() + size_t{halfka.removed[0]} * Hidden;
        const int16_t * added1 = nullptr;
        const int16_t * removed1 = nullptr;
        if constexpr (Added == 2)
            added1 = halfka_weights_.data() + size_t{halfka.added[1]} * Hidden;
        if constexpr (Removed == 2)
            removed1 = halfka_weights_.data() + size_t{halfka.removed[1]} * Hidden;

        apply_tiles([&](auto & v, size_t i) {
            for (size_t k = 0; k < simd::tile_regs; ++k) {
                v[k] = simd::add(v[k], simd::load(added0 + i + simd::lanes * k));
                if constexpr (Added == 2)
                    v[k] = simd::add(v[k], simd::load(added1 + i + simd::lanes * k));
                v[k] = simd::sub(v[k], simd::load(removed0 + i + simd::lanes * k));
                if constexpr (Removed == 2)
                    v[k] = simd::sub(v[k], simd::load(removed1 + i + simd::lanes * k));
            }
        });
    };
    const auto apply_dynamic = [&]() {
        apply_tiles([&](auto & v, size_t i) {
            NO_ROW_UNROLL
            for (const FeatureIndex index : halfka.added) {
                const int16_t * row =
                    halfka_weights_.data() + size_t{index} * Hidden + i;
                for (size_t k = 0; k < simd::tile_regs; ++k)
                    v[k] = simd::add(v[k], simd::load(row + simd::lanes * k));
            }
            NO_ROW_UNROLL
            for (const FeatureIndex index : halfka.removed) {
                const int16_t * row =
                    halfka_weights_.data() + size_t{index} * Hidden + i;
                for (size_t k = 0; k < simd::tile_regs; ++k)
                    v[k] = simd::sub(v[k], simd::load(row + simd::lanes * k));
            }
        });
    };
    if (halfka.added.size() == 1 && halfka.removed.size() == 1)
        apply_fixed.template operator()<1, 1>();
    else if (halfka.added.size() == 1 && halfka.removed.size() == 2)
        apply_fixed.template operator()<1, 2>();
    else if (halfka.added.size() == 2 && halfka.removed.size() == 1)
        apply_fixed.template operator()<2, 1>();
    else if (halfka.added.size() == 2 && halfka.removed.size() == 2)
        apply_fixed.template operator()<2, 2>();
    else
        apply_dynamic();

    std::array<int32_t, output_buckets> psqt{};
    if (parent)
        psqt = parent->psqt;
    const auto apply_psqt = [&](const WeightArray<int32_t> & weights, DeltaView deltas) {
        NO_FEATURE_VECTORIZE
        for (const FeatureIndex index : deltas.added) {
            const int32_t * row = weights.data() + size_t{index} * output_buckets;
            for (size_t b = 0; b < output_buckets; ++b)
                psqt[b] += row[b];
        }
        NO_FEATURE_VECTORIZE
        for (const FeatureIndex index : deltas.removed) {
            const int32_t * row = weights.data() + size_t{index} * output_buckets;
            for (size_t b = 0; b < output_buckets; ++b)
                psqt[b] -= row[b];
        }
    };
    apply_psqt(halfka_psqt_weights_, halfka);
    apply_psqt(threat_psqt_weights_, threats);
    result.psqt = psqt;
#else
    if (parent) {
        if (&result != parent)
            result = *parent;
    } else {
        reset(result);
    }
    for (const FeatureIndex index : halfka.added)
        update_half_ka(result, index, 1);
    for (const FeatureIndex index : halfka.removed)
        update_half_ka(result, index, -1);
    for (const FeatureIndex index : threats.added)
        update_threat(result, index, 1);
    for (const FeatureIndex index : threats.removed)
        update_threat(result, index, -1);
#endif
}

template <size_t Hidden>
void Model::apply_cached_king(
    const Accumulator<Hidden> * parent,
    Accumulator<Hidden> & result,
    Accumulator<Hidden> * from,
    DeltaView from_halfka,
    Accumulator<Hidden> & to,
    DeltaView to_halfka,
    DeltaView threats) const
{
    assert((parent == nullptr) == (from == nullptr));
#if defined(__AVX512BW__) || defined(__AVX2__) || defined(__ARM_NEON) || defined(__ARM_NEON__)
    const auto fold_halfka = [&](simd::Vec (&v)[simd::tile_regs], DeltaView deltas, size_t i) {
        NO_ROW_UNROLL
        for (const FeatureIndex index : deltas.added) {
            const int16_t * row = halfka_weights_.data() + size_t{index} * Hidden + i;
            for (size_t k = 0; k < simd::tile_regs; ++k)
                v[k] = simd::add(v[k], simd::load(row + simd::lanes * k));
        }
        NO_ROW_UNROLL
        for (const FeatureIndex index : deltas.removed) {
            const int16_t * row = halfka_weights_.data() + size_t{index} * Hidden + i;
            for (size_t k = 0; k < simd::tile_regs; ++k)
                v[k] = simd::sub(v[k], simd::load(row + simd::lanes * k));
        }
    };
    for (size_t i = 0; i < Hidden; i += simd::tile) {
        simd::Vec v[simd::tile_regs];
        int16_t * to_tile = to.values.data() + i;
        for (size_t k = 0; k < simd::tile_regs; ++k)
            v[k] = simd::load(to_tile + simd::lanes * k);
        fold_halfka(v, to_halfka, i);
        for (size_t k = 0; k < simd::tile_regs; ++k)
            simd::store(to_tile + simd::lanes * k, v[k]);

        if (from) {
            int16_t * from_tile = from->values.data() + i;
            for (size_t k = 0; k < simd::tile_regs; ++k)
                v[k] = simd::load(from_tile + simd::lanes * k);
            fold_halfka(v, from_halfka, i);
            const int16_t * parent_tile = parent->values.data() + i;
            for (size_t k = 0; k < simd::tile_regs; ++k) {
                simd::store(from_tile + simd::lanes * k, v[k]);
                v[k] = simd::add(
                    simd::sub(simd::load(parent_tile + simd::lanes * k), v[k]),
                    simd::load(to_tile + simd::lanes * k));
            }
        }

#if defined(__AVX512BW__) || defined(__AVX2__)
        simd::apply_threat_rows<1>(
            v, i, Hidden, threat_weights_.data(), threats.added);
        simd::apply_threat_rows<-1>(
            v, i, Hidden, threat_weights_.data(), threats.removed);
#else
        NO_ROW_UNROLL
        for (const FeatureIndex index : threats.added) {
            const int8_t * row = threat_weights_.data() + size_t{index} * Hidden + i;
            for (size_t k = 0; k < simd::tile_regs; ++k)
                v[k] = simd::add(v[k], simd::load_widen(row + simd::lanes * k));
        }
        NO_ROW_UNROLL
        for (const FeatureIndex index : threats.removed) {
            const int8_t * row = threat_weights_.data() + size_t{index} * Hidden + i;
            for (size_t k = 0; k < simd::tile_regs; ++k)
                v[k] = simd::sub(v[k], simd::load_widen(row + simd::lanes * k));
        }
#endif
        for (size_t k = 0; k < simd::tile_regs; ++k)
            simd::store(result.values.data() + i + simd::lanes * k, v[k]);
    }
#else
    // Values only: the PSQT terms follow below for every build.
    const auto fold_rows = [&](int16_t * values, const auto & weights, DeltaView deltas) {
        for (const FeatureIndex index : deltas.added)
            for (size_t i = 0; i < Hidden; ++i)
                add_wrapped(values[i], weights[size_t{index} * Hidden + i]);
        for (const FeatureIndex index : deltas.removed)
            for (size_t i = 0; i < Hidden; ++i)
                add_wrapped(values[i], -weights[size_t{index} * Hidden + i]);
    };
    fold_rows(to.values.data(), halfka_weights_, to_halfka);
    if (from) {
        fold_rows(from->values.data(), halfka_weights_, from_halfka);
        for (size_t i = 0; i < Hidden; ++i) {
            result.values[i] = parent->values[i];
            add_wrapped(result.values[i], to.values[i] - from->values[i]);
        }
    } else {
        result.values = to.values;
    }
    fold_rows(result.values.data(), threat_weights_, threats);
#endif

    const auto apply_psqt = [&](std::array<int32_t, output_buckets> & psqt,
                                const WeightArray<int32_t> & weights, DeltaView deltas) {
        NO_FEATURE_VECTORIZE
        for (const FeatureIndex index : deltas.added) {
            const int32_t * row = weights.data() + size_t{index} * output_buckets;
            for (size_t b = 0; b < output_buckets; ++b)
                psqt[b] += row[b];
        }
        NO_FEATURE_VECTORIZE
        for (const FeatureIndex index : deltas.removed) {
            const int32_t * row = weights.data() + size_t{index} * output_buckets;
            for (size_t b = 0; b < output_buckets; ++b)
                psqt[b] -= row[b];
        }
    };
    apply_psqt(to.psqt, halfka_psqt_weights_, to_halfka);
    std::array<int32_t, output_buckets> psqt = to.psqt;
    if (from) {
        apply_psqt(from->psqt, halfka_psqt_weights_, from_halfka);
        for (size_t b = 0; b < output_buckets; ++b)
            psqt[b] += parent->psqt[b] - from->psqt[b];
    }
    apply_psqt(psqt, threat_psqt_weights_, threats);
    result.psqt = psqt;
}

template <size_t Hidden>
NetworkOutput Model::evaluate(
    const std::array<Accumulator<Hidden>, 2> & accumulators,
    const enyo::Board & board) const
{
    const enyo::Color side = board.side;
    alignas(64) std::array<uint8_t, Hidden> transformed;   // fully written below
    LiveChunks<Hidden> live_chunks;
    const enyo::Color perspectives[2] = {side, ~side};
    for (size_t perspective = 0; perspective < 2; ++perspective) {
        const size_t color = static_cast<size_t>(perspectives[perspective]);
        const auto & values = accumulators[color].values;
        const size_t offset = perspective * Hidden / 2;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
        const int16x8_t zero = vdupq_n_s16(0);
        const int16x8_t clip = vdupq_n_s16(255);
        for (size_t i = 0; i < Hidden / 2; i += 8) {
            const int16x8_t first = vminq_s16(
                vmaxq_s16(vld1q_s16(values.data() + i), zero), clip);
            const int16x8_t second = vminq_s16(
                vmaxq_s16(vld1q_s16(values.data() + i + Hidden / 2), zero), clip);
            // products are at most 255*255, which fits u16
            const uint16x8_t product = vmulq_u16(
                vreinterpretq_u16_s16(first), vreinterpretq_u16_s16(second));
            vst1_u8(transformed.data() + offset + i,
                    vmovn_u16(vshrq_n_u16(product, 9)));
        }
#elif defined(__AVX2__) && !defined(__AVX512BW__)
        const __m256i zero = _mm256_setzero_si256();
        const __m256i clip = _mm256_set1_epi16(255);
        const auto clipped = [&](size_t i) {
            return _mm256_min_epi16(_mm256_max_epi16(
                _mm256_load_si256(reinterpret_cast<const __m256i *>(values.data() + i)), zero), clip);
        };
        const auto products = [&](size_t i) {
            // At most 255 * 255, which fits the unsigned low half.
            return _mm256_srli_epi16(_mm256_mullo_epi16(clipped(i), clipped(i + Hidden / 2)), 9);
        };
        for (size_t i = 0; i < Hidden / 2; i += 32) {
            const __m256i bytes = _mm256_permute4x64_epi64(
                _mm256_packus_epi16(products(i), products(i + 16)), 0b11011000);
            _mm256_store_si256(reinterpret_cast<__m256i *>(transformed.data() + offset + i), bytes);
            // The live chunks are marked here, while the bytes are in a
            // register: a second pass over them cost about 5 instructions
            // per 32 bytes. Bytes are at most 127, so a non-zero chunk is a
            // positive int32.
            const auto live = static_cast<uint8_t>(_mm256_movemask_ps(
                _mm256_castsi256_ps(_mm256_cmpgt_epi32(bytes, zero))));
            std::memcpy(reinterpret_cast<std::byte *>(live_chunks.data()) + (offset + i) / 32, &live, 1);
        }
#else
        for (size_t i = 0; i < Hidden / 2; ++i) {
            const int first = std::clamp<int>(values[i], 0, 255);
            const int second = std::clamp<int>(values[i + Hidden / 2], 0, 255);
            transformed[offset + i] = static_cast<uint8_t>((first * second) / 512);
        }
#endif
    }

#if !defined(__AVX2__) || defined(__AVX512BW__)
    for (size_t base = 0; base < Hidden / 4; base += 64)
        live_chunks[base / 64] = non_zero_chunks(transformed.data(), base);
#endif

    const size_t bucket = layer_stack_bucket(bucket_scheme_, board);
    const size_t us = static_cast<size_t>(side);
    const size_t them = static_cast<size_t>(~side);
    const int psqt = (
        accumulators[us].psqt[bucket] - accumulators[them].psqt[bucket]) / 2;
    int32_t positional;
    if constexpr (Hidden == hidden_size)
        positional = wide_layers_.empty()
            ? propagate(layers_[bucket], transformed, live_chunks)
            : propagate(wide_layers_[bucket], transformed, live_chunks);
    else
        positional = wide_layers_1280_.empty()
            ? propagate(layers_1280_[bucket], transformed, live_chunks)
            : propagate(wide_layers_1280_[bucket], transformed, live_chunks);
    return {psqt / 16, positional / 16};
}

template void Model::reset(Accumulator<hidden_size> &) const;
template void Model::reset(Accumulator<hidden_size_1280> &) const;
template void Model::update_half_ka(Accumulator<hidden_size> &, FeatureIndex, int) const;
template void Model::update_half_ka(Accumulator<hidden_size_1280> &, FeatureIndex, int) const;
template void Model::update_threat(Accumulator<hidden_size> &, FeatureIndex, int) const;
template void Model::update_threat(Accumulator<hidden_size_1280> &, FeatureIndex, int) const;
template void Model::apply_deltas(
    const Accumulator<hidden_size> *, Accumulator<hidden_size> &,
    const DeltaView &, const DeltaView &) const;
template void Model::apply_deltas(
    const Accumulator<hidden_size_1280> *, Accumulator<hidden_size_1280> &,
    const DeltaView &, const DeltaView &) const;
template void Model::apply_cached_king(
    const Accumulator<hidden_size> *, Accumulator<hidden_size> &,
    Accumulator<hidden_size> *, DeltaView, Accumulator<hidden_size> &, DeltaView, DeltaView) const;
template void Model::apply_cached_king(
    const Accumulator<hidden_size_1280> *, Accumulator<hidden_size_1280> &,
    Accumulator<hidden_size_1280> *, DeltaView, Accumulator<hidden_size_1280> &, DeltaView,
    DeltaView) const;
template NetworkOutput Model::evaluate(
    const std::array<Accumulator<hidden_size>, 2> &, const enyo::Board &) const;
template NetworkOutput Model::evaluate(
    const std::array<Accumulator<hidden_size_1280>, 2> &, const enyo::Board &) const;

} // namespace nnue
