#include "nnue.hpp"
#include "board.hpp"

#if ENYO_NET_BESIDE_EXE
#include <filesystem>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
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

#if ENYO_NET_BESIDE_EXE
namespace {

struct NetFile {
    const unsigned char * data = nullptr;
    size_t size = 0;
};

// The engines of a universal package share one net, enyo.nn beside the exe.
// Mapped rather than read, so several engines share its memory.
#ifdef _WIN32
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
#else
NetFile map_net_beside_exe() {
    std::error_code error;
    const auto exe = std::filesystem::read_symlink("/proc/self/exe", error);
    const int file = open((exe.parent_path() / "enyo.nn").c_str(), O_RDONLY);
    if (file < 0)
        return {};
    struct stat info{};
    void * view = fstat(file, &info) == 0 && info.st_size > 0
        ? mmap(nullptr, static_cast<size_t>(info.st_size), PROT_READ, MAP_SHARED, file, 0)
        : MAP_FAILED;
    close(file);
    if (view == MAP_FAILED)
        return {};
    return {static_cast<const unsigned char *>(view), static_cast<size_t>(info.st_size)};
}
#endif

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
