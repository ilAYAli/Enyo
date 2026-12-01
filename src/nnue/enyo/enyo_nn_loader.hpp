#pragma once

#include "nnue/load_result.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

namespace nnue {

inline constexpr char     NET_MAGIC[8] = {'E', 'N', 'Y', 'O', 'N', 'N', 'U', 'E'};
inline constexpr uint32_t NET_FORMAT_VERSION = 3;
inline constexpr size_t   NET_HEADER_SIZE = 40;
inline constexpr size_t   NET_LAYOUT_SIZE = 32;

// The network a net describes in the layout block at the start of its
// payload, as the trainer's architecture.json defined it.
struct NetLayout {
    uint32_t input_set;      // 0 HalfKAv2_hm as in .nnue nets; 1 Enyo HalfKA 32 king buckets x 12 planes
    uint32_t threats;        // 1 FullThreats as in .nnue nets
    uint32_t hidden;         // accumulator width per perspective: 1024 or 1280
    uint32_t psqt_buckets;
    uint32_t stacks;
    uint32_t fc0_out;        // 32 or 64, including the two passthrough outputs
    uint32_t fc1_out;
    uint32_t bucket_scheme;  // layer stack and PSQT bucket: 0 (pieces - 1) / 4; 1 game phase
};

inline constexpr uint32_t INPUT_SET_HALFKAV2_HM = 0;
// Definition in nnue/enyo/enyo_halfka.hpp.
inline constexpr uint32_t INPUT_SET_ENYO_HALFKA = 1;
// (pieces - 1) / 4, as in .nnue nets.
inline constexpr uint32_t BUCKET_SCHEME_PIECE_COUNT = 0;
// min(7, phase * 8 / 25) with phase = N + B + 2 R + 4 Q of both sides, at
// most 24 (nnue::BucketScheme::phase).
inline constexpr uint32_t BUCKET_SCHEME_PHASE = 1;

struct NetMetadata {
    std::string name;
    std::string trained;
    uint32_t architecture = 0;
};

// Loads a format-3 container and makes it the active evaluator. Returns
// not_recognized when the file does not carry the Enyo magic, invalid (with a
// reason) for any other problem. A failed load leaves the active network
// untouched.
nnue::LoadResult load_enyo_network(const char * path);
nnue::LoadResult load_enyo_network(const unsigned char * data, size_t size);

// Metadata of the most recently loaded native network.
const NetMetadata & loaded_net_metadata();

// Reads only the header and metadata of a format-3 net, without loading or
// validating the weights. Empty when the bytes are not an Enyo net.
std::optional<NetMetadata> peek_net_metadata(const unsigned char * data, size_t size);
std::optional<NetMetadata> peek_net_metadata(const char * path);

uint64_t net_checksum(const unsigned char * data, size_t size);

} // namespace nnue
