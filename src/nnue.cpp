#include "nnue.hpp"
#include "board.hpp"

#if ENYO_DLL
#include <windows.h>

#include <filesystem>
#else
#define INCBIN_STYLE INCBIN_STYLE_CAMEL
#include "incbin/incbin.h"
INCBIN(EVAL, EVAL_FILE);
#endif

namespace nnue {

void Net::refresh() {
    state.clear();
}

int32_t Net::evaluate(const enyo::Board & board, int optimism) {
    return scale(state.evaluate_terms(board, ply), board, optimism);
}

#if ENYO_DLL
namespace {

struct NetFile {
    const unsigned char * data = nullptr;
    size_t size = 0;
};

// The engine DLLs of the universal package share one net, enyo.nn beside the
// exe. Mapped rather than read, so several engines share its memory.
NetFile map_net_beside_exe() {
    static wchar_t exe[32768];
    GetModuleFileNameW(nullptr, exe, 32768);
    const auto path = std::filesystem::path(exe).parent_path() / L"enyo.nn";
    const HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE)
        return {};
    LARGE_INTEGER size{};
    GetFileSizeEx(file, &size);
    const HANDLE mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    CloseHandle(file);
    if (!mapping)
        return {};
    const void * view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(mapping);
    if (!view)
        return {};
    return {static_cast<const unsigned char *>(view), static_cast<size_t>(size.QuadPart)};
}

const NetFile & net_file() {
    static const NetFile file = map_net_beside_exe();
    return file;
}

} // namespace

const unsigned char * embedded_network_data() {
    return net_file().data;
}

size_t embedded_network_size() {
    return net_file().size;
}
#else
const unsigned char * embedded_network_data() {
    return gEVALData;
}

size_t embedded_network_size() {
    return gEVALSize;
}
#endif

} // namespace nnue
