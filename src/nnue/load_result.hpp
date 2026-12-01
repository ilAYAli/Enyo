#pragma once

#include <string>

namespace nnue {

enum class LoadStatus {
    not_recognized,
    loaded,
    invalid,
};

struct LoadResult {
    LoadStatus status = LoadStatus::not_recognized;
    std::string error;
};

} // namespace nnue
