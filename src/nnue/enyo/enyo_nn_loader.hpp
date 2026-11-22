#pragma once

#include "nnue/load_result.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

namespace Network {

inline constexpr char     NET_MAGIC[8] = {'E', 'N', 'Y', 'O', 'N', 'N', 'U', 'E'};
inline constexpr uint32_t NET_FORMAT_VERSION = 1;
inline constexpr size_t   NET_HEADER_SIZE = 40;

struct NetMetadata {
    std::string name;
    std::string trained;
};

// Loads a format-1 container. Returns not_recognized when the file does not
// carry the Enyo magic, invalid (with a reason) for any other problem. A
// failed load leaves the active network untouched.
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
