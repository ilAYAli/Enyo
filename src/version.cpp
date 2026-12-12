#include "version.hpp"
#include "version_info.hpp"
#include <format>

#include <string_view>

// Release builds are the norm, so only other build types are named.
static const std::string dev_version = std::format(
    "Enyo {}v.{}{} built {}",
        std::string_view{BUILD_TYPE} == "Release" ? "" : std::format("{} ", BUILD_TYPE),
        BUILD_HASH,
        (BUILD_DIRTY ? " (dirty)" : ""),
        BUILD_DATE
);

static constexpr bool numbered = !std::string_view{BUILD_VERSION}.empty();

// Rating lists show id name, so a numbered release reports only its number;
// the startup line still names the commit it was built from.
const std::string g_version = numbered
    ? std::format("Enyo {}", BUILD_VERSION) : dev_version;
const std::string g_build_info = numbered
    ? std::format("Enyo {} v.{} built {}", BUILD_VERSION, BUILD_HASH, BUILD_DATE)
    : dev_version;
