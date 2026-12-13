// enyo of the universal Linux packages: becomes the engine for this CPU, from
// its own folder. It keeps the process id, so a GUI sees only one program.
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <string>

#if defined(__x86_64__)
#include "best_build.hpp"
#else
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

static const char * best_build() {
#if defined(__x86_64__)
    return best_x86_build();
#else
    return getauxval(AT_HWCAP) & HWCAP_ASIMDDP ? "armv8-dotprod" : "armv8";
#endif
}

int main(int, char ** argv) {
    const char * build = best_build();
    if (!build) {
        std::printf("info string ERROR: Enyo needs a CPU with at least x86-64-v2 (SSE4.2)\n");
        return 1;
    }
    // Not argv[0]: GUIs and symlinks do not give the real path there.
    char self[4096];
    const ssize_t length = readlink("/proc/self/exe", self, sizeof self);
    std::string engine(self, length > 0 ? static_cast<size_t>(length) : 0);
    engine.erase(engine.rfind('/') + 1);
    engine += std::string("enyo-") + build;
    execv(engine.c_str(), argv);
    std::printf("info string ERROR: cannot start %s (%s); "
        "keep all files of the download in one folder\n", engine.c_str(), std::strerror(errno));
    return 1;
}
