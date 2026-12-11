#!/usr/bin/env bash
# Creates the engine release of main, named by its commit hash as the engine
# names itself; publishing it runs the workflow that builds, checks and
# attaches the binaries. Run from a clean main on a host where gh is logged in.
#
#   scripts/release_engine.sh [--dry-run]
set -euo pipefail

repo=ilAYAli/Enyo

die() { echo "error: $*" >&2; exit 1; }

dry=0
[[ ${1:-} == --dry-run ]] && dry=1

src=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
cd "$src"

[[ $(git rev-parse --abbrev-ref HEAD) == main ]] || die "not on main"
git diff --quiet HEAD || die "uncommitted changes to tracked files"
git fetch -q origin
[[ $(git rev-parse HEAD) == $(git rev-parse origin/main) ]] || die "main is not origin/main"
[[ $(git ls-remote public refs/heads/main | cut -f1) == $(git rev-parse HEAD) ]] \
    || die "public main is not origin/main"
gh auth status >/dev/null 2>&1 || die "gh is not logged in"

hash=$(git rev-parse --short=7 HEAD)
! gh release view "$hash" -R "$repo" >/dev/null 2>&1 || die "release $hash exists"
net=$(sed -nE 's|^set\(ENYO_NET_URL ".*/(enyo-[0-9.]+)\.nn"\)|\1|p' CMakeLists.txt)
[[ -n $net ]] || die "no default net in CMakeLists.txt"
bench=$(git log -1 -E --grep='bench [0-9]+$' --format=%s | grep -oE '[0-9]+$')

notes=$(cat <<EOF
Enyo $hash with net ${net#enyo-} embedded (bench $bench).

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
)

if (( dry )); then
    echo "dry run: would create release $hash, \"Enyo $hash\":"
    echo
    echo "$notes"
    exit 0
fi

gh release create "$hash" -R "$repo" --target "$(git rev-parse HEAD)" --latest \
    --title "Enyo $hash" --notes "$notes"
sleep 10
gh run list -R "$repo" -w release -L 1 --json url -q '.[0].url'
