// Without this a build made for a newer CPU answers "uci" and then dies on the
// first search, with no message. A constructor, because the static
// initializers that run before main may already use the new instructions.
#include "best_build.hpp"

#include <cstdio>
#include <cstdlib>

[[gnu::constructor(101)]] static void require_supported_cpu() {
    if (runs_x86_build(ENYO_BUILD_ARCH))
        return;
    const char * best = best_x86_build();
    std::printf("info string ERROR: the %s build does not run on this CPU; ", ENYO_BUILD_ARCH);
    if (best)
        std::printf("download the %s build: https://github.com/ilAYAli/Enyo/releases\n", best);
    else
        std::printf("it needs at least x86-64-v2 (SSE4.2)\n");
    std::fflush(stdout);
    std::_Exit(EXIT_FAILURE);
}
