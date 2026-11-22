#pragma once

#include "nnue/load_result.hpp"

#include <cstddef>
#include <cstdint>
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

uint64_t NetChecksum(const unsigned char * data, size_t size);

} // namespace Network
