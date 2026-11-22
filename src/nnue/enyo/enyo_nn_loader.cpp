// Format-1 net container, architecture 25 (all little-endian):
//
//   0   char[8] "ENYONNUE"
//   8   u32 format_version = 1
//   12  u32 architecture   = 25
//   16  u32 metadata_size
//   20  u32 payload_size
//   24  u64 FNV-1a-64 of the payload over 8-byte little-endian words, then
//           any tail bytes one at a time
//   32  u8 int_l1_shift, u8 int_l2_shift, u8[6] zero
//   40  metadata: "key=value\n" lines (name, trained; unknown keys ignored)
//   ..  payload, nothing after it:
//         u32 leb_size
//         input weights  i16[N_BASE_FEATURES][N_HIDDEN] as signed LEB128,
//                        one varint per value, leb_size bytes
//         threat weights i8[N_THREAT_FEATURES][N_HIDDEN] (FullThreats index)
//         input biases   i16[N_HIDDEN]
//         L1 weights     i8[N_L2][N_L1]
//         L1 biases      i32[N_L2]
//         L2 weights     i8[N_L3][N_L2]
//         L2 sq. weights i8[N_L3][N_L2]
//         L2 biases      i32[N_L3]   (linear + squared)
//         output weights i32[N_OUTPUT_BUCKETS][N_L3]
//         output biases  i32[N_OUTPUT_BUCKETS]
//         skip weights   i32[N_OUTPUT_BUCKETS][N_L2]

#include "enyo_nn_loader.hpp"

#include "enyo_halfka_model.hpp"
#include "hugepages.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <format>
#include <fstream>
#include <string_view>
#include <vector>

namespace Network {
namespace {

static_assert(std::endian::native == std::endian::little,
    "the net payload is copied as little-endian");

alignas(64) acc_t input_weights[N_FEATURES * N_HIDDEN];
alignas(64) acc_t input_biases[N_HIDDEN];
NetMetadata loaded_metadata;

constexpr size_t INPUT_WEIGHT_COUNT = size_t{N_BASE_FEATURES} * N_HIDDEN;
constexpr size_t THREAT_WEIGHT_BYTES = sizeof(int8_t) * N_THREAT_FEATURES * N_HIDDEN;
constexpr size_t INPUT_BIAS_BYTES = sizeof(acc_t) * N_HIDDEN;
constexpr size_t L1_WEIGHT_BYTES = sizeof(int8_t) * N_L1 * N_L2;
constexpr size_t L1_BIAS_BYTES = sizeof(int32_t) * N_L2;
constexpr size_t L2_WEIGHT_BYTES = sizeof(INT_L2_WEIGHTS);
constexpr size_t L2_SQUARED_WEIGHT_BYTES = sizeof(INT_L2_SQUARED_WEIGHTS);
constexpr size_t L2_BIAS_BYTES = sizeof(INT_L2_BIASES);
constexpr size_t OUTPUT_WEIGHT_BYTES = sizeof(INT_OUTPUT_WEIGHTS);
constexpr size_t OUTPUT_BIAS_BYTES = sizeof(INT_OUTPUT_BIASES);
constexpr size_t SKIP_WEIGHT_BYTES = sizeof(INT_SKIP_WEIGHTS);
constexpr size_t LEB_SIZE_BYTES = sizeof(uint32_t);
constexpr size_t FIXED_BYTES = THREAT_WEIGHT_BYTES + INPUT_BIAS_BYTES
    + L1_WEIGHT_BYTES + L1_BIAS_BYTES + L2_WEIGHT_BYTES + L2_SQUARED_WEIGHT_BYTES
    + L2_BIAS_BYTES + OUTPUT_WEIGHT_BYTES + OUTPUT_BIAS_BYTES + SKIP_WEIGHT_BYTES;
static_assert(FIXED_BYTES == 61'280'992);
// An int16 needs at most three signed-LEB128 bytes.
constexpr size_t MIN_LEB_BYTES = INPUT_WEIGHT_COUNT;
constexpr size_t MAX_LEB_BYTES = 3 * INPUT_WEIGHT_COUNT;

template<typename T>
T ReadLE(const unsigned char * p) {
    T value;
    std::memcpy(&value, p, sizeof(value));
    return value;
}

bool HasMagic(const unsigned char * data, size_t size) {
    return size >= sizeof(NET_MAGIC)
        && std::memcmp(data, NET_MAGIC, sizeof(NET_MAGIC)) == 0;
}

NNUE::LoadResult NotRecognized(const unsigned char * data, size_t size) {
    // Pre-format-1 Enyo containers start with "ENYONN" followed by a version.
    constexpr std::string_view legacy = "ENYONN";
    if (size >= legacy.size() && std::memcmp(data, legacy.data(), legacy.size()) == 0)
        return {NNUE::LoadStatus::not_recognized,
                "old Enyo net container; convert it to format 1"};
    return {NNUE::LoadStatus::not_recognized, {}};
}

NetMetadata ParseMetadata(std::string_view text) {
    NetMetadata metadata;
    while (!text.empty()) {
        const auto end = text.find('\n');
        auto line = text.substr(0, end);
        text = end == std::string_view::npos ? std::string_view{} : text.substr(end + 1);
        if (line.ends_with('\r'))
            line.remove_suffix(1);
        const auto eq = line.find('=');
        if (eq == std::string_view::npos)
            continue;
        const auto key = line.substr(0, eq);
        const auto value = line.substr(eq + 1);
        if (key == "name")
            metadata.name = value;
        else if (key == "trained")
            metadata.trained = value;
    }
    return metadata;
}

// Reorders int16 lanes so InputReLU's packs instructions emit hidden units in
// order. The input biases get the same treatment.
void ShuffleInputLayout(size_t feature_rows) {
#if defined(__AVX512BW__)
    constexpr size_t width = sizeof(__m512i) / sizeof(int16_t);
    const auto shuffle = [](__m512i * chunks, size_t count) {
        for (size_t i = 0; i < count; i += 2) {
            auto w0 = _mm512_loadu_si512(&chunks[i]);
            auto w1 = _mm512_loadu_si512(&chunks[i + 1]);
            const auto a1 = _mm512_extracti32x4_epi32(w0, 1);
            const auto a2 = _mm512_extracti32x4_epi32(w0, 2);
            const auto a3 = _mm512_extracti32x4_epi32(w0, 3);
            const auto b0 = _mm512_extracti32x4_epi32(w1, 0);
            const auto b1 = _mm512_extracti32x4_epi32(w1, 1);
            const auto b2 = _mm512_extracti32x4_epi32(w1, 2);

            w0 = _mm512_inserti32x4(w0, a2, 1);
            w0 = _mm512_inserti32x4(w0, b0, 2);
            w0 = _mm512_inserti32x4(w0, b2, 3);
            w1 = _mm512_inserti32x4(w1, a1, 0);
            w1 = _mm512_inserti32x4(w1, a3, 1);
            w1 = _mm512_inserti32x4(w1, b1, 2);
            _mm512_storeu_si512(&chunks[i], w0);
            _mm512_storeu_si512(&chunks[i + 1], w1);
        }
    };
    shuffle(reinterpret_cast<__m512i*>(input_weights), feature_rows * N_HIDDEN / width);
    shuffle(reinterpret_cast<__m512i*>(input_biases), N_HIDDEN / width);
#elif defined(__AVX2__)
    constexpr size_t width = sizeof(__m256i) / sizeof(int16_t);
    const auto shuffle = [](__m256i * chunks, size_t count) {
        for (size_t i = 0; i < count; i += 2) {
            auto w0 = _mm256_loadu_si256(&chunks[i]);
            auto w1 = _mm256_loadu_si256(&chunks[i + 1]);
            const auto a1 = _mm256_extracti128_si256(w0, 1);
            const auto b0 = _mm256_extracti128_si256(w1, 0);
            w0 = _mm256_inserti128_si256(w0, b0, 1);
            w1 = _mm256_inserti128_si256(w1, a1, 0);
            _mm256_storeu_si256(&chunks[i], w0);
            _mm256_storeu_si256(&chunks[i + 1], w1);
        }
    };
    shuffle(reinterpret_cast<__m256i*>(input_weights), feature_rows * N_HIDDEN / width);
    shuffle(reinterpret_cast<__m256i*>(input_biases), N_HIDDEN / width);
#else
    (void)feature_rows;
#endif
}

// Strict signed LEB128: at most three bytes per value, the value must fit an
// int16 and the stream must end exactly after the last value. Store = false
// validates without touching the active weights.
template<bool Store>
bool DecodeInputWeights(const unsigned char * p, const unsigned char * end, acc_t * out) {
    for (size_t i = 0; i < INPUT_WEIGHT_COUNT; ++i) {
        int32_t value = 0;
        int shift = 0;
        unsigned byte = 0;
        do {
            if (p == end || shift == 21)
                return false;
            byte = *p++;
            value |= static_cast<int32_t>(byte & 0x7f) << shift;
            shift += 7;
        } while (byte & 0x80);
        if (byte & 0x40)
            value -= int32_t{1} << shift;
        if (value < INT16_MIN || value > INT16_MAX)
            return false;
        if constexpr (Store)
            out[i] = static_cast<acc_t>(value);
    }
    return p == end;
}

void Activate(const unsigned char * payload, size_t leb_size, int l1_shift, int l2_shift) {
    // Ahead of the copy, because that is what first faults these pages in and
    // MADV_HUGEPAGE only steers the allocation of pages not yet present.
    enyo::request_huge_pages(input_weights);

    const unsigned char * p = payload;
    const auto take = [&p](void * dest, size_t bytes) {
        std::memcpy(dest, p, bytes);
        p += bytes;
    };
    p += LEB_SIZE_BYTES;
    DecodeInputWeights<true>(p, p + leb_size, input_weights);
    p += leb_size;
    acc_t * threat_rows = input_weights + INPUT_WEIGHT_COUNT;
    for (size_t i = 0; i < THREAT_WEIGHT_BYTES; ++i)
        threat_rows[i] = static_cast<int8_t>(p[i]);
    p += THREAT_WEIGHT_BYTES;
    take(input_biases, INPUT_BIAS_BYTES);
    std::array<int8_t, N_L1 * N_L2> l1_weights;
    take(l1_weights.data(), L1_WEIGHT_BYTES);
    take(L1_BIASES, L1_BIAS_BYTES);
    take(INT_L2_WEIGHTS, L2_WEIGHT_BYTES);
    take(INT_L2_SQUARED_WEIGHTS, L2_SQUARED_WEIGHT_BYTES);
    take(INT_L2_BIASES, L2_BIAS_BYTES);
    take(INT_OUTPUT_WEIGHTS, OUTPUT_WEIGHT_BYTES);
    take(INT_OUTPUT_BIASES, OUTPUT_BIAS_BYTES);
    take(INT_SKIP_WEIGHTS, SKIP_WEIGHT_BYTES);

    for (size_t i = 0; i < l1_weights.size(); ++i)
        L1_WEIGHTS_SPARSE[WeightIdxScrambled(i)] = l1_weights[i];

    ShuffleInputLayout(N_FEATURES);
    INT_L1_SHIFT = l1_shift;
    INT_L2_SHIFT = l2_shift;
    INPUT_WEIGHTS = input_weights;
    INPUT_BIASES = input_biases;
    ++NETWORK_GENERATION;
}

} // namespace

uint64_t NetChecksum(const unsigned char * data, size_t size) {
    constexpr uint64_t prime = 0x100000001b3ULL;
    uint64_t h = 0xcbf29ce484222325ULL;
    size_t i = 0;
    for (; i + 8 <= size; i += 8)
        h = (h ^ ReadLE<uint64_t>(data + i)) * prime;
    for (; i < size; ++i)
        h = (h ^ data[i]) * prime;
    return h;
}

NNUE::LoadResult LoadEnyoNetwork(const unsigned char * data, size_t size) {
    using NNUE::LoadStatus;
    if (data == nullptr || !HasMagic(data, size))
        return NotRecognized(data, data ? size : 0);
    if (size < NET_HEADER_SIZE)
        return {LoadStatus::invalid, std::format(
            "net is truncated: {} bytes, the header alone is {}", size, NET_HEADER_SIZE)};

    const auto version = ReadLE<uint32_t>(data + 8);
    const auto architecture = ReadLE<uint32_t>(data + 12);
    const auto metadata_size = ReadLE<uint32_t>(data + 16);
    const auto payload_size = ReadLE<uint32_t>(data + 20);
    const auto checksum = ReadLE<uint64_t>(data + 24);
    const int l1_shift = data[32];
    const int l2_shift = data[33];

    if (version != NET_FORMAT_VERSION)
        return {LoadStatus::invalid, std::format("unsupported net format version {}", version)};
    if (architecture < ARCHITECTURE)
        return {LoadStatus::invalid, std::format(
            "net architecture {} is too old (this build supports {})", architecture, ARCHITECTURE)};
    if (architecture > ARCHITECTURE)
        return {LoadStatus::invalid, std::format(
            "net architecture {} is newer than this build (supports {})", architecture, ARCHITECTURE)};
    if (payload_size < LEB_SIZE_BYTES + MIN_LEB_BYTES + FIXED_BYTES
        || payload_size > LEB_SIZE_BYTES + MAX_LEB_BYTES + FIXED_BYTES)
        return {LoadStatus::invalid, std::format(
            "net payload is {} bytes, architecture {} needs {} to {}", payload_size, ARCHITECTURE,
            LEB_SIZE_BYTES + MIN_LEB_BYTES + FIXED_BYTES,
            LEB_SIZE_BYTES + MAX_LEB_BYTES + FIXED_BYTES)};
    const uint64_t expected_size = uint64_t{NET_HEADER_SIZE} + metadata_size + payload_size;
    if (expected_size != size)
        return {LoadStatus::invalid, std::format(
            "net size mismatch: header declares {} bytes, file has {}", expected_size, size)};

    const unsigned char * payload = data + NET_HEADER_SIZE + metadata_size;
    if (NetChecksum(payload, payload_size) != checksum)
        return {LoadStatus::invalid, "net checksum mismatch"};
    for (size_t i = 34; i < NET_HEADER_SIZE; ++i)
        if (data[i] != 0)
            return {LoadStatus::invalid, "net header reserved bytes are not zero"};
    if (l1_shift > 12 || l2_shift > 6)
        return {LoadStatus::invalid, std::format(
            "net integer shifts out of range (L1 {}, L2 {})", l1_shift, l2_shift)};
    const auto leb_size = ReadLE<uint32_t>(payload);
    if (uint64_t{LEB_SIZE_BYTES} + leb_size + FIXED_BYTES != payload_size)
        return {LoadStatus::invalid, std::format(
            "net LEB128 size {} does not match the payload size {}", leb_size, payload_size)};
    const unsigned char * leb = payload + LEB_SIZE_BYTES;
    if (!DecodeInputWeights<false>(leb, leb + leb_size, nullptr))
        return {LoadStatus::invalid, "invalid LEB128 input weights"};

    loaded_metadata = ParseMetadata({reinterpret_cast<const char *>(data + NET_HEADER_SIZE),
                                     metadata_size});
    Activate(payload, leb_size, l1_shift, l2_shift);
    return {LoadStatus::loaded, {}};
}

NNUE::LoadResult LoadEnyoNetwork(const char * path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        return {NNUE::LoadStatus::invalid, "cannot open file"};

    std::array<unsigned char, sizeof(NET_MAGIC)> magic{};
    in.read(reinterpret_cast<char *>(magic.data()), magic.size());
    const auto got = static_cast<size_t>(in.gcount());
    if (!HasMagic(magic.data(), got))
        return NotRecognized(magic.data(), got);

    in.clear();
    in.seekg(0, std::ios::end);
    const auto end = in.tellg();
    if (end < 0)
        return {NNUE::LoadStatus::invalid, "cannot determine file size"};
    std::vector<unsigned char> bytes(static_cast<size_t>(end));
    in.seekg(0, std::ios::beg);
    in.read(reinterpret_cast<char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (in.gcount() != static_cast<std::streamsize>(bytes.size()))
        return {NNUE::LoadStatus::invalid, "short read"};
    return LoadEnyoNetwork(bytes.data(), bytes.size());
}

std::optional<NetMetadata> PeekNetMetadata(const unsigned char * data, size_t size) {
    if (data == nullptr || size < NET_HEADER_SIZE || !HasMagic(data, size))
        return std::nullopt;
    const auto metadata_size = ReadLE<uint32_t>(data + 16);
    if (metadata_size > size - NET_HEADER_SIZE)
        return std::nullopt;
    return ParseMetadata({reinterpret_cast<const char *>(data + NET_HEADER_SIZE), metadata_size});
}

std::optional<NetMetadata> PeekNetMetadata(const char * path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        return std::nullopt;
    std::array<unsigned char, 4096> head{};
    in.read(reinterpret_cast<char *>(head.data()), head.size());
    return PeekNetMetadata(head.data(), static_cast<size_t>(in.gcount()));
}

const NetMetadata & LoadedNetMetadata() {
    return loaded_metadata;
}

} // namespace Network
