#!/usr/bin/env bash
# Prints the notes of release net-<version>.
#   scripts/release_notes.sh <version> <bench>
set -euo pipefail
version=$1
bench=$2
cat <<EOF
Enyo with net $version (bench $bench). The build downloads enyo-$version.nn
from here when no net is present; every binary has it embedded.

Pick the fastest build your CPU runs:

- Windows and Linux x86-64: avx512-vnni (AMD Zen 4 and 5, Intel with
  AVX-512 such as Ice Lake, Rocket Lake, Sapphire Rapids), avx512,
  avx2-vnni (Intel 12th generation and later desktops and laptops),
  avx2 (Intel Haswell and later, AMD Zen 1 to 3), x86-64-v2 (older CPUs).
- Linux ARM64: armv8-dotprod (most ARM servers, Raspberry Pi 5),
  armv8 (older, such as Raspberry Pi 4).
- macOS: apple-m1 (every Apple Silicon Mac, macOS 14 or later). The
  binary is not notarized: run \`xattr -d com.apple.quarantine\` on it
  once before starting it.

The binaries are attached a few minutes after the release is published.
EOF
