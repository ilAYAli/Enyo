// enyo.exe of the universal Windows package: loads the engine DLL for this CPU
// from its own folder. In one process, so killing the engine or setting its
// priority works as a GUI expects.
#include "best_build.hpp"

#include <windows.h>

#include <cstdio>
#include <cwchar>

int main(int argc, char ** argv) {
    const char * build = best_x86_build();
    if (!build) {
        std::printf("info string ERROR: Enyo needs a CPU with at least x86-64-v2 (SSE4.2)\n");
        return 1;
    }

    static wchar_t path[32768];
    const DWORD length = GetModuleFileNameW(nullptr, path, 32768 - 64);
    wchar_t * name = path + length;
    while (name > path && name[-1] != L'\\')
        --name;
    std::swprintf(name, 64, L"enyo-%hs.dll", build);

    const HMODULE engine = LoadLibraryW(path);
    if (!engine) {
        std::printf("info string ERROR: cannot load enyo-%s.dll (error %lu); "
            "keep all files of the download in one folder\n", build, GetLastError());
        return 1;
    }
    using EngineMain = int (*)(int, char **);
    const auto engine_main = reinterpret_cast<EngineMain>(
        reinterpret_cast<void *>(GetProcAddress(engine, "enyo_main")));
    if (!engine_main)
        return 1;

    const int result = engine_main(argc, argv);
    std::fflush(nullptr);
    // A normal exit runs the DLL's destructors under the loader lock, where
    // joining a search thread would hang.
    TerminateProcess(GetCurrentProcess(), static_cast<UINT>(result));
}
