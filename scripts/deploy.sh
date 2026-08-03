#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." > /dev/null && pwd)"
ENGINES_DIR="$HOME/assets/engines"
JOBS="$(nproc 2>/dev/null || sysctl -n hw.logicalcpu)"

cd "$REPO_ROOT"

# Prefer Homebrew LLVM on macOS: newer than AppleClang and avoids PGO hash mismatches
CMAKE_COMPILER_ARGS=()
if [[ "$(uname)" == "Darwin" ]]; then
    for prefix in /opt/homebrew/opt/llvm /usr/local/opt/llvm; do
        if [[ -x "$prefix/bin/clang++" ]]; then
            CMAKE_COMPILER_ARGS=(
                -DCMAKE_C_COMPILER="$prefix/bin/clang"
                -DCMAKE_CXX_COMPILER="$prefix/bin/clang++"
                -DCMAKE_AR="$prefix/bin/llvm-ar"
                -DCMAKE_RANLIB="$prefix/bin/llvm-ranlib"
            )
            LLVM_PROFDATA="${LLVM_PROFDATA:-$prefix/bin/llvm-profdata}"
            echo "==> compiler: $prefix/bin/clang++"
            break
        fi
    done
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

build_pgo() {
    build_pgo_phase_1() {
        cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DENYO_PGO=generate "${CMAKE_COMPILER_ARGS[@]}"
        cmake --build build -j "$JOBS" --target enyo
    }

    build_pgo_phase_2() {
        LLVM_PROFILE_FILE="build/pgo-data/enyo-%p.profraw" ./build/enyo bench > /dev/null
        if ls build/pgo-data/*.profraw &>/dev/null; then
            local cmd
            if   [[ -n "${LLVM_PROFDATA:-}" ]];                                          then cmd="$LLVM_PROFDATA"
            elif command -v llvm-profdata &>/dev/null;                                    then cmd="llvm-profdata"
            elif command -v xcrun &>/dev/null && xcrun -f llvm-profdata &>/dev/null 2>&1; then cmd="xcrun llvm-profdata"
            else echo "error: llvm-profdata not found" >&2; exit 1
            fi
            $cmd merge -output=build/pgo-data/enyo.profdata build/pgo-data/*.profraw
            # CS-PGO: second pass instruments post-optimization IR so profile hashes
            # match the final build. Only runs on Clang (profraw implies Clang).
            cmake -S . -B build -DENYO_PGO=cs-generate
            cmake --build build -j "$JOBS" --target enyo
            LLVM_PROFILE_FILE="build/pgo-data/cs-%p.profraw" ./build/enyo bench > /dev/null
            if ls build/pgo-data/cs-*.profraw &>/dev/null; then
                $cmd merge -output=build/pgo-data/enyo.profdata \
                    build/pgo-data/enyo.profdata build/pgo-data/cs-*.profraw
            elif ls build/pgo-data/cs/*.profraw &>/dev/null; then
                $cmd merge -output=build/pgo-data/enyo.profdata \
                    build/pgo-data/enyo.profdata build/pgo-data/cs/*.profraw
            fi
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

build_pgo

mkdir -p "$ENGINES_DIR"
cp build/enyo "$ENGINES_DIR/enyo_$HASH"
for MODE in "${MODES[@]}"; do
    ln -sfn "$ENGINES_DIR/enyo_$HASH" "$ENGINES_DIR/$MODE"
    ls -l "$ENGINES_DIR/$MODE"
done
