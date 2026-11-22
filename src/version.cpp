#include "version.hpp"
#include "version_info.hpp"
#include <format>

#include <string_view>

// Release builds are the norm, so only other build types are named.
const std::string g_version = std::format(
    "Enyo {}v.{}{} built {}",
        std::string_view{BUILD_TYPE} == "Release" ? "" : std::format("{} ", BUILD_TYPE),
        BUILD_HASH,
        (BUILD_DIRTY ? " (dirty)" : ""),
        BUILD_DATE
);
