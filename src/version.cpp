#include "version.hpp"
#include "version_info.hpp"
#include <format>

#include <string_view>

// Rating lists show id name, so a numbered release reports only its number;
// its tag names the commit. Release builds are the norm, so only other build
// types are named.
const std::string g_version = !std::string_view{BUILD_VERSION}.empty()
    ? std::format("Enyo {}", BUILD_VERSION)
    : std::format("Enyo {}v.{}{}",
        std::string_view{BUILD_TYPE} == "Release" ? "" : std::format("{} ", BUILD_TYPE),
        BUILD_HASH,
        BUILD_DIRTY ? " (dirty)" : "");
