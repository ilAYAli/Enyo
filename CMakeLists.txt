cmake_minimum_required(VERSION 3.16)

# Default to clang on Linux: measured 7.1% faster than GCC on the bench suite
# for identical node counts (see the note below). Must be decided
# before project(), and only when the caller has not chosen a compiler, so
# CXX=g++ and -DCMAKE_CXX_COMPILER= keep working.
if(CMAKE_HOST_SYSTEM_NAME STREQUAL "Linux" AND NOT CMAKE_TOOLCHAIN_FILE
   AND NOT DEFINED CMAKE_CXX_COMPILER AND NOT DEFINED ENV{CXX})
    find_program(ENYO_CLANGXX clang++)
    find_program(ENYO_CLANGC  clang)
    if(ENYO_CLANGXX AND ENYO_CLANGC)
        set(CMAKE_CXX_COMPILER "${ENYO_CLANGXX}")
        set(CMAKE_C_COMPILER   "${ENYO_CLANGC}")
    endif()
endif()

project(enyo LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(ENYO_USE_SYZYGY "Enable Syzygy tablebase probing via Pyrrhic" ON)
option(ENYO_TUNE "Search parameters as UCI options for SPSA instead of constants" OFF)
add_compile_definitions(ENYO_TUNE=$<BOOL:${ENYO_TUNE}>)

#---[ git versioning/output ]--------------------------------------------------
string(ASCII 27 Esc)
set(COLOR_RESET  "${Esc}[0m")
set(COLOR_CYAN   "${Esc}[36m")
set(COLOR_YELLOW "${Esc}[33m")

#---[ binary tagging ]---------------------------------------------------------
# Allow explicit version override via cache variables:
# cmake -DENYO_GIT_HASH=abc123 -DENYO_GIT_DIRTY=0 ..

if(NOT DEFINED ENYO_GIT_HASH)
    execute_process(
        COMMAND git log -1 --format=%h
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        OUTPUT_VARIABLE ENYO_GIT_HASH
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(NOT ENYO_GIT_HASH)
        set(ENYO_GIT_HASH "unknown")
    endif()
endif()

if(NOT DEFINED ENYO_GIT_DIRTY)
    execute_process(
        COMMAND git diff --quiet --ignore-submodules HEAD
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        RESULT_VARIABLE GIT_DIFF_RESULT
        ERROR_QUIET
    )
    if(GIT_DIFF_RESULT EQUAL 0)
        set(ENYO_GIT_DIRTY 0)
    else()
        set(ENYO_GIT_DIRTY 1)
    endif()
endif()

message(STATUS "Git hash: ${ENYO_GIT_HASH} dirty: ${ENYO_GIT_DIRTY}")

# build timestamp
string(TIMESTAMP BUILD_DATE "%d/%m-%y")

# A numbered release (e.g. 1.0) is what testers and GUI users run: it names
# itself "Enyo 1.0" and lists only the options they need. Development builds
# keep the hash name, every option and the defaults Forge and the bot expect.
set(ENYO_VERSION "" CACHE STRING "Release version such as 1.0; empty for a development build")
add_compile_definitions(ENYO_RELEASE=$<BOOL:${ENYO_VERSION}>)

#---[ build version ]----------------------------------------------------------
# Append, never replace: CMAKE_CXX_FLAGS may carry flags the user passed on the
# command line. This stays a normal (directory-scope) variable so it does not
# write back into the cache and re-accumulate on the next configure.
# -Wno-sign-conversion: clang's -Wconversion implies -Wsign-conversion (GCC's
# does not), which flags every container index taken from an enum or int.
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -Wconversion -Wno-sign-conversion -Wfatal-errors")

# Set the default build type to Release
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# LTO spelling differs by compiler: -flto=auto is GCC-only (parallel full LTO),
# and clang rejects it. ThinLTO is clang's scalable default; override with
# -DENYO_LTO_FLAG=-flto=full to compare against GCC's full LTO.
if(NOT DEFINED ENYO_LTO_FLAG)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        set(ENYO_LTO_FLAG "-flto=auto")
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        set(ENYO_LTO_FLAG "-flto=thin")
    else()
        set(ENYO_LTO_FLAG "-flto")
    endif()
endif()

# ENYO_ARCH picks the instruction set. native suits a build for this machine;
# the named levels are for binaries handed to others, one per SIMD path the
# NNUE code has (AVX-512 BW, AVX2, each with or without VNNI, and the plain
# fallback; NEON with or without dot product). BMI2 needs no level of its
# own: no code uses PEXT.
set(ENYO_ARCH "native" CACHE STRING
    "Target CPU: native, x86-64-v2, avx2, avx2-vnni, avx512, avx512-vnni, armv8, armv8-dotprod, apple-m1")
set_property(CACHE ENYO_ARCH PROPERTY STRINGS
    native x86-64-v2 avx2 avx2-vnni avx512 avx512-vnni armv8 armv8-dotprod apple-m1)
if(ENYO_ARCH STREQUAL "native")
    set(ENYO_ARCH_FLAGS "-march=native -mtune=native")
elseif(ENYO_ARCH STREQUAL "x86-64-v2")
    set(ENYO_ARCH_FLAGS "-march=x86-64-v2 -mtune=generic")
elseif(ENYO_ARCH STREQUAL "avx2")
    set(ENYO_ARCH_FLAGS "-march=x86-64-v3 -mtune=generic")
elseif(ENYO_ARCH STREQUAL "avx2-vnni")
    set(ENYO_ARCH_FLAGS "-march=x86-64-v3 -mavxvnni -mtune=generic")
elseif(ENYO_ARCH STREQUAL "avx512")
    set(ENYO_ARCH_FLAGS "-march=x86-64-v4 -mtune=generic")
elseif(ENYO_ARCH STREQUAL "avx512-vnni")
    set(ENYO_ARCH_FLAGS "-march=x86-64-v4 -mavx512vnni -mtune=generic")
elseif(ENYO_ARCH STREQUAL "armv8")
    set(ENYO_ARCH_FLAGS "-march=armv8-a")
elseif(ENYO_ARCH STREQUAL "armv8-dotprod")
    set(ENYO_ARCH_FLAGS "-march=armv8.2-a+dotprod")
elseif(ENYO_ARCH STREQUAL "apple-m1")
    set(ENYO_ARCH_FLAGS "-mcpu=apple-m1")
else()
    message(FATAL_ERROR "unknown ENYO_ARCH '${ENYO_ARCH}'")
endif()
message(STATUS "Arch: ${ENYO_ARCH} (${ENYO_ARCH_FLAGS})")

# A static Linux binary runs on any distribution, whatever its glibc.
option(ENYO_STATIC "Link the Linux executables statically" OFF)

# Release builds keep IEEE float semantics. -ffast-math lets clang reassociate
# the float NNUE eval differently from GCC, which shifts eval enough to diverge
# the search: bench node counts stop matching from depth 16. Identical node
# counts across compilers are what verify a build, and that is worth more than
# the ~1.1% the flag is measured to buy on GCC.
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set(CMAKE_CXX_FLAGS_RELEASE "-DNDEBUG" CACHE STRING "Release flags" FORCE)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 ${ENYO_ARCH_FLAGS} ${ENYO_LTO_FLAG} -fno-pie")
        set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -no-pie")
        if(ENYO_STATIC)
            set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -static -s")
        endif()
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Windows")
        # Static, so the exe runs without the MinGW runtime DLLs beside it.
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 ${ENYO_ARCH_FLAGS} ${ENYO_LTO_FLAG}")
        set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -static -s")
    else()
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -g ${ENYO_ARCH_FLAGS} ${ENYO_LTO_FLAG}")
    endif()
    if(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mdynamic-no-pic")
    endif()
endif()

# Profile-guided optimization. See scripts/deploy.sh for the automated workflow.
set(ENYO_PGO "off" CACHE STRING "PGO stage: off, generate, use")
set_property(CACHE ENYO_PGO PROPERTY STRINGS off generate use)
set(ENYO_PGO_DATA_DIR "${CMAKE_BINARY_DIR}/pgo-data" CACHE PATH "Directory holding PGO profile data")

if(NOT ENYO_PGO STREQUAL "off")
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        message(FATAL_ERROR "ENYO_PGO requires GCC or Clang, got ${CMAKE_CXX_COMPILER_ID}")
    endif()

    if(ENYO_PGO STREQUAL "generate")
        # prefer-atomic keeps counters sane when the training run is multi-threaded.
        set(ENYO_PGO_FLAGS "-fprofile-generate=${ENYO_PGO_DATA_DIR}")
        if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            set(ENYO_PGO_FLAGS "${ENYO_PGO_FLAGS} -fprofile-update=prefer-atomic")
        endif()
    elseif(ENYO_PGO STREQUAL "use")
        if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            # partial-training stops never-executed code from being optimized for
            # size, which otherwise penalizes paths the bench suite misses.
            set(ENYO_PGO_FLAGS
                "-fprofile-use=${ENYO_PGO_DATA_DIR} -fprofile-correction -fprofile-partial-training -Wno-missing-profile")
        else()
            # Clang: hash mismatches on template functions are a known limitation of
            # instrumentation PGO — the optimizer runs different passes in generate vs
            # use phases, changing the IR hash. Non-template code still benefits fully.
            set(ENYO_PGO_FLAGS "-fprofile-use=${ENYO_PGO_DATA_DIR}/enyo.profdata -Wno-profile-instr-out-of-date -Wno-backend-plugin")
        endif()
    else()
        message(FATAL_ERROR "ENYO_PGO must be one of: off, generate, use (got '${ENYO_PGO}')")
    endif()

    message(STATUS "PGO: ${ENYO_PGO} (${ENYO_PGO_DATA_DIR})")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${ENYO_PGO_FLAGS}")
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${ENYO_PGO_FLAGS}")
endif()

# Debug:
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g -fno-omit-frame-pointer")
    add_compile_definitions(CONSTEXPR_ASSERT=1)
endif()

# Profile:
# pprof --text ./build/enyo gmon.out
if(CMAKE_BUILD_TYPE STREQUAL "Profile")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g")
    find_library(GPERFTOOLS_PROFILER_LIBRARY profiler HINTS /opt/homebrew/lib)
    find_path(GPERFTOOLS_INCLUDE_DIR gperftools/profiler.h HINTS /opt/homebrew/include)
    if(GPERFTOOLS_PROFILER_LIBRARY AND GPERFTOOLS_INCLUDE_DIR)
        message(STATUS "Profiler library found at: ${GPERFTOOLS_PROFILER_LIBRARY}")
        set(PROFILER_LIBRARY ${GPERFTOOLS_PROFILER_LIBRARY})
        include_directories(${GPERFTOOLS_INCLUDE_DIR})
    else()
        message(FATAL_ERROR "gperftools profiler library not found. Make sure it's installed.")
    endif()
endif()

# CMAKE_CXX_FLAGS is deliberately left as a directory-scope variable. Writing it
# back into the cache here would make every reconfigure re-append the flags
# above, so the previous cache write forced the reset that silently dropped any
# user-supplied -DCMAKE_CXX_FLAGS. Subdirectories added below (FetchContent
# included) inherit this value as-is.

#---[ NNUE network ]-----------------------------------------------------------
# The embedded default is the strongest Enyo net, which every host links as
# ~/assets/nets/reference.nn. It must be a format-3 Enyo net ("ENYONNUE"
# magic); catch anything else here rather than at engine startup.
set(ENYO_EVAL_NET "$ENV{HOME}/assets/nets/reference.nn" CACHE FILEPATH "Net embedded as the default")
# Without a local net, the published one is fetched into the build dir.
set(ENYO_NET_URL "https://github.com/ilAYAli/Enyo/releases/download/net-29.3.1/enyo-29.3.1.nn")
set(ENYO_NET_SHA256 "59dd028a6d5aac93f4b0a4fe5ec9c8ec5cfe9679c1bbe481470ed34dfff00ecd")
if(NOT EXISTS "${ENYO_EVAL_NET}")
    get_filename_component(ENYO_NET_NAME "${ENYO_NET_URL}" NAME)
    set(ENYO_EVAL_NET "${CMAKE_BINARY_DIR}/${ENYO_NET_NAME}")
    if(NOT EXISTS "${ENYO_EVAL_NET}")
        message(STATUS "Downloading the default net from ${ENYO_NET_URL}")
        file(DOWNLOAD "${ENYO_NET_URL}" "${ENYO_EVAL_NET}"
             EXPECTED_HASH SHA256=${ENYO_NET_SHA256} STATUS ENYO_NET_STATUS)
        list(GET ENYO_NET_STATUS 0 ENYO_NET_CODE)
        if(NOT ENYO_NET_CODE EQUAL 0)
            file(REMOVE "${ENYO_EVAL_NET}")
            message(FATAL_ERROR "net download failed: ${ENYO_NET_STATUS} (or set ENYO_EVAL_NET)")
        endif()
    endif()
endif()
get_filename_component(ENYO_EVAL_FILE "${ENYO_EVAL_NET}" REALPATH)
file(READ "${ENYO_EVAL_FILE}" ENYO_EVAL_MAGIC LIMIT 8 HEX)
if(NOT ENYO_EVAL_MAGIC STREQUAL "454e594f4e4e5545")
    message(FATAL_ERROR "${ENYO_EVAL_FILE} is not an Enyo net (magic ${ENYO_EVAL_MAGIC})")
endif()
file(READ "${ENYO_EVAL_FILE}" ENYO_EVAL_VERSION OFFSET 8 LIMIT 4 HEX)
if(NOT ENYO_EVAL_VERSION STREQUAL "03000000")
    message(FATAL_ERROR "${ENYO_EVAL_FILE} is not a format-3 Enyo net (version bytes ${ENYO_EVAL_VERSION})")
endif()
message(STATUS "Default net: ${ENYO_EVAL_FILE}")
# Repointing the link re-runs configure, which embeds the new target.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${ENYO_EVAL_NET}")
set_source_files_properties(src/nnue.cpp PROPERTIES OBJECT_DEPENDS "${ENYO_EVAL_FILE}")
add_compile_definitions(EVAL_FILE="${ENYO_EVAL_FILE}")

#---[ dependencies ]-----------------------------------------------------------
include(FetchContent)

if(WIN32 AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    if(CMAKE_CXX_COMPILER_AR)
        set(CMAKE_AR "${CMAKE_CXX_COMPILER_AR}" CACHE FILEPATH "Archiver" FORCE)
    endif()
    if(CMAKE_CXX_COMPILER_RANLIB)
        set(CMAKE_RANLIB "${CMAKE_CXX_COMPILER_RANLIB}" CACHE FILEPATH "Ranlib" FORCE)
    endif()
endif()

find_package(nlohmann_json CONFIG QUIET)
if(NOT nlohmann_json_FOUND)
    message(STATUS "nlohmann_json package not found; fetching nlohmann_json")
    FetchContent_Declare(
        nlohmann_json
        GIT_REPOSITORY https://github.com/nlohmann/json.git
        GIT_TAG v3.11.3
        GIT_SHALLOW TRUE
    )
    set(JSON_BuildTests OFF CACHE INTERNAL "")
    FetchContent_MakeAvailable(nlohmann_json)
endif()

set(ENYO_CHESS_SOURCES
    src/fen.cpp
    src/board.cpp
    magic/magic.cpp
    src/pgn.cpp
    src/zobrist.cpp
)

set(ENYO_NNUE_MODEL_SOURCES
    src/nnue/enyo/enyo_halfka.cpp
    src/nnue/enyo/enyo_nn_loader.cpp
    src/nnue/halfka_v2_hm.cpp
    src/nnue/full_threats.cpp
    src/nnue/legacy_full_threats.cpp
    src/nnue/pawn_pairs.cpp
    src/nnue/model.cpp
    src/nnue/shared_weights.cpp
    src/nnue/evaluator.cpp
)

set(ENYO_ENGINE_SOURCES
    src/main.cpp
    src/benchmark.cpp
    src/exepath.cpp
    src/thread.cpp
    src/uci.cpp
    src/nnue.cpp
    ${ENYO_NNUE_MODEL_SOURCES}
    src/search.cpp
    src/negamax.cpp
    src/probe.cpp
)

if(ENYO_USE_SYZYGY)
    if(EXISTS "${CMAKE_SOURCE_DIR}/3rdparty/Pyrrhic/tbprobe.c" AND EXISTS "${CMAKE_SOURCE_DIR}/3rdparty/Pyrrhic/tbprobe.h")
        add_library(pyrrhic_lib STATIC 3rdparty/Pyrrhic/tbprobe.c)
        target_include_directories(pyrrhic_lib PUBLIC 3rdparty/Pyrrhic)
    else()
        message(WARNING "ENYO_USE_SYZYGY is ON, but 3rdparty/Pyrrhic sources were not found. Building without Syzygy support.")
        set(ENYO_USE_SYZYGY OFF)
    endif()
endif()

#---[ targets ]----------------------------------------------------------------
add_custom_target(update_version_info
    COMMAND ${CMAKE_COMMAND}
        -DSOURCE_DIR=${CMAKE_SOURCE_DIR}
        -DINPUT_FILE=${CMAKE_SOURCE_DIR}/src/version_info.hpp.in
        -DOUTPUT_FILE=${CMAKE_BINARY_DIR}/src/version_info.hpp
        -DBUILD_DATE_VALUE=${BUILD_DATE}
        -DBUILD_TYPE_VALUE=${CMAKE_BUILD_TYPE}
        -DENYO_GIT_HASH=${ENYO_GIT_HASH}
        -DENYO_GIT_DIRTY=${ENYO_GIT_DIRTY}
        -DENYO_VERSION=${ENYO_VERSION}
        -P ${CMAKE_SOURCE_DIR}/cmake/update_version_info.cmake
    BYPRODUCTS ${CMAKE_BINARY_DIR}/src/version_info.hpp
    DEPENDS ${CMAKE_SOURCE_DIR}/src/version_info.hpp.in
            ${CMAKE_SOURCE_DIR}/cmake/update_version_info.cmake
    COMMENT "Generating version_info.hpp"
)

add_library(version_lib OBJECT src/version.cpp)
add_dependencies(version_lib update_version_info)
target_include_directories(version_lib PRIVATE ${CMAKE_BINARY_DIR}/src)

add_library(enyo_chess STATIC
    ${ENYO_CHESS_SOURCES}
)

target_include_directories(enyo_chess PUBLIC
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}
)

target_link_libraries(enyo_chess PUBLIC
    nlohmann_json::nlohmann_json
)

add_executable(enyo
    ${ENYO_ENGINE_SOURCES}
)

target_compile_definitions(enyo PRIVATE ENYO_USE_SYZYGY=$<BOOL:${ENYO_USE_SYZYGY}>)
target_link_libraries(enyo PRIVATE enyo_chess version_lib)

if(WIN32)
    target_link_libraries(enyo PRIVATE ws2_32)
    target_link_options(enyo PRIVATE -Wl,--stack,67108864)
endif()

# Named builds say which build to take instead of dying on an illegal
# instruction; this file must run on any x86-64.
if(ENYO_ARCH MATCHES "^(x86-64|avx)")
    target_sources(enyo PRIVATE src/cpu/check.cpp)
    set_source_files_properties(src/cpu/check.cpp PROPERTIES
        COMPILE_DEFINITIONS ENYO_BUILD_ARCH="${ENYO_ARCH}"
        COMPILE_OPTIONS "-march=x86-64;-fno-lto")
endif()

# The universal Windows package: one enyo-<arch>.dll per level, the launcher
# enyo.exe that loads the right one, and the net as enyo.nn beside them.
if(WIN32)
    add_library(enyo_dll SHARED EXCLUDE_FROM_ALL ${ENYO_ENGINE_SOURCES})
    set_target_properties(enyo_dll PROPERTIES PREFIX "" OUTPUT_NAME "enyo-${ENYO_ARCH}")
    target_compile_definitions(enyo_dll PRIVATE
        ENYO_DLL=1 ENYO_NET_BESIDE_EXE=1 ENYO_USE_SYZYGY=$<BOOL:${ENYO_USE_SYZYGY}>)
    target_include_directories(enyo_dll PRIVATE ${CMAKE_BINARY_DIR} 3rdparty/Pyrrhic)
    target_link_libraries(enyo_dll PRIVATE enyo_chess version_lib ws2_32)
    if(ENYO_USE_SYZYGY)
        target_link_libraries(enyo_dll PRIVATE pyrrhic_lib)
    endif()
    target_link_options(enyo_dll PRIVATE -static -s)

    add_executable(enyo_launcher EXCLUDE_FROM_ALL src/cpu/launcher.cpp)
    set_target_properties(enyo_launcher PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/launcher OUTPUT_NAME enyo)
    target_compile_options(enyo_launcher PRIVATE -march=x86-64 -fno-lto)
    # Search threads take their stack size from the exe, not the DLL.
    target_link_options(enyo_launcher PRIVATE -Wl,--stack,67108864)
endif()

# The same for Linux, one package for x86-64 and one for ARM64. Here the
# launcher replaces itself with the engine, so the engines are executables.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(enyo_shared_net EXCLUDE_FROM_ALL ${ENYO_ENGINE_SOURCES})
    set_target_properties(enyo_shared_net PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/universal OUTPUT_NAME "enyo-${ENYO_ARCH}")
    target_compile_definitions(enyo_shared_net PRIVATE
        ENYO_NET_BESIDE_EXE=1 ENYO_USE_SYZYGY=$<BOOL:${ENYO_USE_SYZYGY}>)
    target_include_directories(enyo_shared_net PRIVATE ${CMAKE_BINARY_DIR} 3rdparty/Pyrrhic)
    target_link_libraries(enyo_shared_net PRIVATE enyo_chess version_lib)
    if(ENYO_USE_SYZYGY)
        target_link_libraries(enyo_shared_net PRIVATE pyrrhic_lib)
    endif()

    add_executable(enyo_launcher EXCLUDE_FROM_ALL src/cpu/launcher_linux.cpp)
    set_target_properties(enyo_launcher PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/launcher OUTPUT_NAME enyo)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
        target_compile_options(enyo_launcher PRIVATE -march=x86-64 -fno-lto)
    else()
        target_compile_options(enyo_launcher PRIVATE -march=armv8-a -fno-lto)
    endif()
endif()

if(ENYO_USE_SYZYGY)
    target_link_libraries(enyo PRIVATE pyrrhic_lib)
endif()

if(CMAKE_BUILD_TYPE STREQUAL "Profile")
    target_link_libraries(enyo PRIVATE ${PROFILER_LIBRARY})
endif()

target_include_directories(enyo PRIVATE
    ${CMAKE_BINARY_DIR}
    3rdparty/Pyrrhic)

option(BUILD_TESTS "Build the gtest target" ON)
if(BUILD_TESTS)
    find_package(GTest CONFIG QUIET)
    if(NOT GTest_FOUND)
        message(STATUS "GTest package not found; fetching googletest")
        FetchContent_Declare(
            googletest
            GIT_REPOSITORY https://github.com/google/googletest.git
            GIT_TAG v1.14.0
            GIT_SHALLOW TRUE
        )
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        FetchContent_MakeAvailable(googletest)
        if(NOT TARGET GTest::gtest AND TARGET gtest)
            add_library(GTest::gtest ALIAS gtest)
        endif()
    endif()

    set(ENYO_TEST_SOURCES
        test/tests.cpp
        src/exepath.cpp
        src/thread.cpp
        src/uci.cpp
        src/nnue.cpp
        ${ENYO_NNUE_MODEL_SOURCES}
            src/search.cpp
            src/negamax.cpp
        src/probe.cpp
    )

    add_executable(test
        ${ENYO_TEST_SOURCES}
    )
    target_compile_definitions(test PRIVATE ENYO_USE_SYZYGY=$<BOOL:${ENYO_USE_SYZYGY}>)
    target_include_directories(test PRIVATE ${CMAKE_BINARY_DIR})
    target_link_libraries(test PRIVATE enyo_chess version_lib GTest::gtest)

    if(WIN32)
        target_link_libraries(test PRIVATE ws2_32)
        target_link_options(test PRIVATE -Wl,--stack,67108864)
    endif()

    if(ENYO_USE_SYZYGY)
        target_link_libraries(test PRIVATE pyrrhic_lib)
    endif()
endif()

#---[ install targets ]--------------------------------------------------------
add_custom_command(
    TARGET ${PROJECT_NAME} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy
            ${CMAKE_BINARY_DIR}/compile_commands.json
            ${CMAKE_SOURCE_DIR}
)

install(TARGETS enyo DESTINATION $ENV{HOME}/local/bin)
