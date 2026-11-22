#include <string>
#include <filesystem>
#include <system_error>

#if defined(_WIN32)
    #include <windows.h>
#elif defined(__linux__)
    #include <unistd.h>
    #include <limits.h>
#elif defined(__APPLE__)
    #include <mach-o/dyld.h>
#endif


std::string get_exe_path() {
    char path[4096]{};

#if defined(_WIN32)
    GetModuleFileNameA(nullptr, path, MAX_PATH);
#elif defined(__linux__)
    ssize_t len = readlink("/proc/self/exe", path, sizeof(path) - 1);
    if (len != -1) path[len] = '\0';
#elif defined(__APPLE__)
    uint32_t size = sizeof(path);
    if (_NSGetExecutablePath(path, &size) != 0) path[0] = '\0';
#endif

    return std::string(path);
}

std::string get_resolved_exe_name()
{
    const std::filesystem::path executable{get_exe_path()};
    if (executable.empty())
        return "unknown";

    std::error_code error;
    const auto resolved = std::filesystem::canonical(executable, error);
    return (error ? executable : resolved).filename().string();
}
