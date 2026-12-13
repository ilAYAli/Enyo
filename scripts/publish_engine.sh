#!/usr/bin/env bash
# Creates the engine release of main: named by its commit hash as the engine
# names itself, or with a version (tag v1.0, engine "Enyo 1.0" with only the
# public options) for releases meant for rating lists and GUI users.
# Publishing it runs the workflow that builds, checks and attaches the
# binaries. When they are attached, the Homebrew tap is pointed at the macOS
# one. Run from a clean main on a host where gh is logged in.
#
#   scripts/publish_engine.sh [--dry-run] [version]
set -euo pipefail

repo=ilAYAli/Enyo

die() { echo "error: $*" >&2; exit 1; }

dry=0
[[ ${1:-} == --dry-run ]] && { dry=1; shift; }
version=${1:-}
[[ -z $version || $version =~ ^[0-9]+(\.[0-9]+)*$ ]] || die "version must look like 1.0"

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
if [[ -n $version ]]; then
    tag=v$version name=$version
else
    tag=$hash name=$hash
fi
! gh release view "$tag" -R "$repo" >/dev/null 2>&1 || die "release $tag exists"
net=$(sed -nE 's|^set\(ENYO_NET_URL ".*/(enyo-[0-9.]+)\.nn"\)|\1|p' CMakeLists.txt)
[[ -n $net ]] || die "no default net in CMakeLists.txt"
bench=$(git log -1 -E --grep='bench [0-9]+$' --format=%s | grep -oE '[0-9]+$')

notes=$(cat <<EOF
Enyo $name${version:+ (commit $hash)} with net ${net#enyo-} embedded (bench $bench).

Windows and Linux: pick the fastest build your CPU runs.

| Build | CPUs |
|---|---|
| \`avx512-vnni\` | AMD Zen 4 and 5; Intel with AVX-512 (Ice Lake, Rocket Lake, Sapphire Rapids) |
| \`avx512\` | Intel Skylake-X and other AVX-512 CPUs without VNNI |
| \`avx2-vnni\` | Intel 12th generation and later desktops and laptops |
| \`avx2\` | Intel Haswell and later, AMD Zen 1 to 3 |
| \`x86-64-v2\` | older x86-64 CPUs |
| \`armv8-dotprod\` | Linux ARM64 with dot product (most ARM servers, Raspberry Pi 5) |
| \`armv8\` | older Linux ARM64, such as Raspberry Pi 4 |

A build the CPU cannot run exits at once with an illegal-instruction error.

macOS (Apple Silicon, macOS 14 or later):

\`\`\`sh
brew install ilAYAli/enyo/enyo
\`\`\`

The \`apple-m1\` download here is not notarized, so macOS blocks it; to use it anyway, run \`xattr -d com.apple.quarantine\` on it before its first start.

The binaries are attached a few minutes after the release is published.
EOF
)

if (( dry )); then
    echo "dry run: would create release $tag, \"Enyo $name\":"
    echo
    echo "$notes"
    exit 0
fi

gh release create "$tag" -R "$repo" --target "$(git rev-parse HEAD)" --latest \
    --title "Enyo $name" --notes "$notes"
sleep 10
run=$(gh run list -R "$repo" -w release -e release -L 1 --json databaseId -q '.[0].databaseId')
echo "binaries: https://github.com/$repo/actions/runs/$run"
gh run watch "$run" -R "$repo" --exit-status >/dev/null || die "the release build failed"
"$src/scripts/update_tap.sh" "$tag"
