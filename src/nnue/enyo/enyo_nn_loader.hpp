#pragma once

#include "nnue/load_result.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

namespace Network {

inline constexpr char     NET_MAGIC[8] = {'E', 'N', 'Y', 'O', 'N', 'N', 'U', 'E'};
inline constexpr uint32_t NET_FORMAT_VERSION = 1;
inline constexpr uint32_t ARCHITECTURE = 31;
// Architectures 26 to 31 share this container; nets exported before the
// header carried the lineage's number say 26.
inline constexpr uint32_t OLDEST_ARCHITECTURE = 26;
inline constexpr size_t   NET_HEADER_SIZE = 40;

// The block that opens an architecture-26 payload and says which network the
// weights after it belong to. A layout loads when it is DEFAULT_LAYOUT with
// any combination of input_set (INPUT_SET_*), hidden (HIDDEN_*), fc0_out
// (FC0_OUT_*) and bucket_scheme (BUCKET_SCHEME_*); the other values are
// reserved so a new variant is a contained change.
struct NetLayout {
    uint32_t input_set;      // 0 HalfKAv2_hm as in .nnue nets; 1 Enyo HalfKA 32 king buckets x 12 planes
    uint32_t threats;        // 1 FullThreats as in .nnue nets
    uint32_t hidden;         // accumulator width per perspective: 1024 or 1280
    uint32_t psqt_buckets;
    uint32_t stacks;
    uint32_t fc0_out;        // 32 or 64, including the two passthrough outputs
    uint32_t fc1_out;
    uint32_t bucket_scheme;  // layer stack and PSQT bucket: 0 (pieces - 1) / 4; 1 game phase

    bool operator==(const NetLayout &) const = default;
};

inline constexpr size_t    NET_LAYOUT_SIZE = 8 * sizeof(uint32_t);
inline constexpr NetLayout DEFAULT_LAYOUT{0, 1, 1024, 8, 8, 32, 32, 0};
inline constexpr uint32_t  INPUT_SET_HALFKAV2_HM = 0;
// Definition in nnue/enyo/enyo_halfka.hpp.
inline constexpr uint32_t  INPUT_SET_ENYO_HALFKA = 1;
inline constexpr uint32_t  HIDDEN_1024 = 1024;
inline constexpr uint32_t  HIDDEN_1280 = 1280;
inline constexpr uint32_t  FC0_OUT_32 = 32;
inline constexpr uint32_t  FC0_OUT_64 = 64;
// (pieces - 1) / 4, as in .nnue nets.
inline constexpr uint32_t  BUCKET_SCHEME_PIECE_COUNT = 0;
// min(7, phase * 8 / 25) with phase = N + B + 2 R + 4 Q of both sides, at
// most 24 (NNUE::Stockfish::BucketScheme::phase).
inline constexpr uint32_t  BUCKET_SCHEME_PHASE = 1;

struct NetMetadata {
    std::string name;
    std::string trained;
    uint32_t architecture = 0;
};

// Loads a format-1 container and makes it the active evaluator. Returns
// not_recognized when the file does not carry the Enyo magic, invalid (with a
// reason) for any other problem. A failed load leaves the active network
// untouched.
NNUE::LoadResult LoadEnyoNetwork(const char * path);
NNUE::LoadResult LoadEnyoNetwork(const unsigned char * data, size_t size);

// Metadata of the most recently loaded native network.
const NetMetadata & LoadedNetMetadata();

// Reads only the header and metadata of a format-1 net, without loading or
// validating the weights. Empty when the bytes are not an Enyo net.
std::optional<NetMetadata> PeekNetMetadata(const unsigned char * data, size_t size);
std::optional<NetMetadata> PeekNetMetadata(const char * path);

uint64_t NetChecksum(const unsigned char * data, size_t size);

} // namespace Network
