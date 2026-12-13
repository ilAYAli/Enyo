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

**Windows and Linux: not sure which one? Take \`avx2\`.** It runs on almost every PC from the last ten years. If it crashes when a search starts, take \`x86-64-v2\`.

A build made for your CPU is faster. To find the name of your CPU:

- Windows: press Ctrl+Shift+Esc, then Performance > CPU. The name is at the top right.
- Linux: run \`lscpu | grep "Model name"\`.

| Your CPU | Build |
|---|---|
| Intel Core 12th generation and later, Core Ultra | \`avx2-vnni\` |
| Intel Core 11th generation | \`avx512-vnni\` |
| Intel Core 4th to 10th generation | \`avx2\` |
| Intel Core X 7000 and 9000 series | \`avx512\` |
| Intel Xeon Scalable, 2nd generation and later | \`avx512-vnni\` |
| Intel Xeon Scalable, 1st generation | \`avx512\` |
| AMD Ryzen 7000 and later | \`avx512-vnni\` |
| AMD Ryzen 1000 to 6000 | \`avx2\` |
| Older PCs | \`x86-64-v2\` |
| Raspberry Pi 5, most ARM servers (Linux) | \`armv8-dotprod\` |
| Raspberry Pi 4, other 64-bit ARM (Linux) | \`armv8\` |

Example: "11th Gen Intel(R) Core(TM) i9-11900" is 11th generation, so \`avx512-vnni\`. If the name does not say the generation, it is the first one or two digits of the model number: i7-**9**700 is 9th, i5-**13**600 is 13th.

A few Ryzen 7000 laptop chips are older designs: if \`avx512-vnni\` crashes when a search starts, take \`avx2\`.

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
