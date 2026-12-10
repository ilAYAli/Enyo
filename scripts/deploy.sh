#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." > /dev/null && pwd)"
ENGINES_DIR="$HOME/assets/engines"
JOBS="$(nproc 2>/dev/null || sysctl -n hw.logicalcpu)"

cd "$REPO_ROOT"

# Homebrew LLVM 22.1.8 miscompiles the NNUE accumulator updates at -O2 and
# above (wrong search trees on every net), so never pick up the unversioned
# Homebrew llvm. Prefer llvm@21, which is correct and about 2% faster than
# Apple clang with PGO; fall back to Apple clang. verify_nodes below checks
# whichever compiler is used.
CMAKE_COMPILER_ARGS=()
if [[ "$(uname)" == "Darwin" ]]; then
    for prefix in /opt/homebrew/opt/llvm@21 /usr/local/opt/llvm@21; do
        if [[ -x "$prefix/bin/clang++" ]]; then
            CMAKE_COMPILER_ARGS=(
                -DCMAKE_C_COMPILER="$prefix/bin/clang"
                -DCMAKE_CXX_COMPILER="$prefix/bin/clang++"
                -DCMAKE_AR="$prefix/bin/llvm-ar"
                -DCMAKE_RANLIB="$prefix/bin/llvm-ranlib"
            )
            LLVM_PROFDATA="${LLVM_PROFDATA:-$prefix/bin/llvm-profdata}"
            echo "==> compiler: $("$prefix/bin/clang++" --version | head -1)"
            break
        fi
    done
    if [[ ${#CMAKE_COMPILER_ARGS[@]} -eq 0 ]]; then
        CMAKE_COMPILER_ARGS=(
            -DCMAKE_C_COMPILER=/usr/bin/clang
            -DCMAKE_CXX_COMPILER=/usr/bin/clang++
        )
        LLVM_PROFDATA="${LLVM_PROFDATA:-xcrun llvm-profdata}"
        echo "==> compiler: $(/usr/bin/clang++ --version | head -1)"
    fi
fi

usage() { echo "Usage: $0 [--candidate] [--reference]"; }

MODES=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --candidate) MODES+=("candidate") ;;
        --reference) MODES+=("reference") ;;
        *) usage; exit 1 ;;
    esac
    shift
done

[[ ${#MODES[@]} -eq 0 ]] && MODES+=("candidate")

if ! git diff --quiet || ! git diff --cached --quiet; then
    echo "error: working directory is dirty" >&2; exit 1
fi

HASH=$(git rev-parse --short HEAD)
echo "==> $HASH"

bench_nodes() {
    "$@" bench | awk '/^Nodes searched:/ { print $3 }'
}

build_pgo() {
    build_pgo_phase_1() {
        cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DENYO_PGO=generate "${CMAKE_COMPILER_ARGS[@]}"
        cmake --build build -j "$JOBS" --target enyo
    }

    build_pgo_phase_2() {
        TRAIN_NODES=$(LLVM_PROFILE_FILE="build/pgo-data/enyo-%p.profraw" bench_nodes ./build/enyo)
        if ls build/pgo-data/*.profraw &>/dev/null; then
            local cmd
            if   [[ -n "${LLVM_PROFDATA:-}" ]];                                          then cmd="$LLVM_PROFDATA"
            elif command -v llvm-profdata &>/dev/null;                                    then cmd="llvm-profdata"
            elif command -v xcrun &>/dev/null && xcrun -f llvm-profdata &>/dev/null 2>&1; then cmd="xcrun llvm-profdata"
            else echo "error: llvm-profdata not found" >&2; exit 1
            fi
            $cmd merge -output=build/pgo-data/enyo.profdata build/pgo-data/*.profraw
        fi
    }

    build_pgo_phase_3() {
        cmake -S . -B build -DENYO_PGO=use
        cmake --build build -j "$JOBS" --target enyo
        cmake -S . -B build -DENYO_PGO=off > /dev/null
    }

    rm -rf build
    build_pgo_phase_1
    build_pgo_phase_2
    build_pgo_phase_3
}

# A miscompile shows up as a different bench search tree. Compare the PGO
# training binary, the final binary and an -O1 build, which no optimizer bug
# seen so far has affected, and refuse to install on any mismatch.
# The -O1 build uses -march=native like the release build, so both compile
# the same SIMD code: without it the reference ran the scalar fallback,
# whose float dense layers round differently from the AVX2/NEON ones, and a
# harmless +-1 cp difference failed the check (4d5ccf0).
verify_nodes() {
    rm -rf build-verify
    cmake -S . -B build-verify -DCMAKE_BUILD_TYPE=None -DCMAKE_CXX_FLAGS="-O1 -march=native -DNDEBUG" \
        "${CMAKE_COMPILER_ARGS[@]}" > /dev/null
    cmake --build build-verify -j "$JOBS" --target enyo > /dev/null
    local final verify
    final=$(bench_nodes ./build/enyo)
    verify=$(bench_nodes ./build-verify/enyo)
    echo "==> bench nodes: train=$TRAIN_NODES final=$final -O1=$verify"
    if [[ -z "$final" || "$TRAIN_NODES" != "$final" || "$final" != "$verify" ]]; then
        echo "error: bench node counts differ; miscompiled build, not deploying" >&2
        exit 1
    fi
}

# PGO trains on bench, which does not represent game searches well enough on
# Linux: there the plain build was 5-15% faster on 5 of 6 hosts (2026-11-28),
# while on macOS PGO still gained 2-9%.
build_plain() {
    rm -rf build
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DENYO_PGO=off "${CMAKE_COMPILER_ARGS[@]}"
    cmake --build build -j "$JOBS" --target enyo
    TRAIN_NODES=$(bench_nodes ./build/enyo)
}

if [[ "$(uname)" == "Darwin" ]]; then
    build_pgo
else
    build_plain
fi
verify_nodes

# SPSA needs the search parameters as UCI options, which release builds
# compile as constants; enyo_<hash>_tune is that build, same search tree.
build_tune() {
    rm -rf build-tune
    cmake -S . -B build-tune -DCMAKE_BUILD_TYPE=Release -DENYO_PGO=off -DENYO_TUNE=ON \
        "${CMAKE_COMPILER_ARGS[@]}" > /dev/null
    cmake --build build-tune -j "$JOBS" --target enyo > /dev/null
    local tune
    tune=$(bench_nodes ./build-tune/enyo)
    if [[ "$tune" != "$TRAIN_NODES" ]]; then
        echo "error: tune build bench $tune differs from $TRAIN_NODES; not deploying" >&2
        exit 1
    fi
}
build_tune

mkdir -p "$ENGINES_DIR"
cp build/enyo "$ENGINES_DIR/enyo_$HASH"
cp build-tune/enyo "$ENGINES_DIR/enyo_${HASH}_tune"
for MODE in "${MODES[@]}"; do
    ln -sfn "$ENGINES_DIR/enyo_$HASH" "$ENGINES_DIR/$MODE"
    ls -l "$ENGINES_DIR/$MODE"
done
