# Cross-compiles Windows x86-64 executables from Linux (WSL included):
#   cmake -B build-win -DCMAKE_TOOLCHAIN_FILE=cmake/mingw-w64.cmake -DENYO_ARCH=avx2
# Needs llvm-mingw (github.com/mstorsjo/llvm-mingw) on PATH, in ~/opt/llvm-mingw
# or at ENYO_MINGW_ROOT: the distributions' MinGW GCC (13 on Ubuntu 26.04)
# has no <print>. Use a release on LLVM 21 (20251216): clang 22 miscompiled
# the NNUE accumulator refresh.
set(CMAKE_SYSTEM_NAME Windows)
set(CMAKE_SYSTEM_PROCESSOR x86_64)

if(NOT ENYO_MINGW_ROOT)
    set(ENYO_MINGW_ROOT "$ENV{ENYO_MINGW_ROOT}")
endif()
find_program(ENYO_MINGW_CXX x86_64-w64-mingw32-clang++
    HINTS "${ENYO_MINGW_ROOT}/bin" "$ENV{HOME}/opt/llvm-mingw/bin" REQUIRED)
get_filename_component(ENYO_MINGW_BIN "${ENYO_MINGW_CXX}" DIRECTORY)

set(CMAKE_C_COMPILER   "${ENYO_MINGW_BIN}/x86_64-w64-mingw32-clang")
set(CMAKE_CXX_COMPILER "${ENYO_MINGW_CXX}")
set(CMAKE_RC_COMPILER  "${ENYO_MINGW_BIN}/x86_64-w64-mingw32-windres")

set(CMAKE_FIND_ROOT_PATH "${ENYO_MINGW_BIN}/../x86_64-w64-mingw32")
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
