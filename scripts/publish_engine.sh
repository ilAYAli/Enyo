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

files=https://github.com/$repo/releases/download/$tag/enyo-$name

# Rows "CPU | build" with a download link: x86_rows <os> <extension>
x86_rows() {
    local cpu build
    while IFS='|' read -r cpu build; do
        echo "| $cpu | [$build]($files-$1-$build.$2) |"
    done <<EOF
Intel Core 12th generation and later, Core Ultra|avx2-vnni
Intel Core 11th generation|avx512-vnni
Intel Core 4th to 10th generation|avx2
Intel Core X 7000 and 9000 series|avx512
Intel Xeon Scalable, 2nd generation and later|avx512-vnni
Intel Xeon Scalable, 1st generation|avx512
AMD Ryzen 7000 and later|avx512-vnni
AMD Ryzen 1000 to 6000|avx2
Older PCs|x86-64-v2
EOF
}

# GitHub lists all files in one flat list, so the notes link to them: the
# choice most people need first, the separate builds folded away.
notes=$(cat <<EOF
Enyo $name${version:+ (commit $hash)} with net ${net#enyo-} embedded (bench $bench).

## Windows

**[Download the installer]($files-windows-installer.exe)**

It works on every 64-bit PC and selects the fastest engine for your CPU automatically. Then add the installed \`enyo.exe\` to your chess GUI; the installer shows its path.

Without installing: unzip [enyo-$name-windows.zip]($files-windows.zip), keep the files together, and add its \`enyo.exe\` instead.

<details>
<summary>Separate Windows builds, one file for one kind of CPU</summary>

| Your CPU | Build |
|---|---|
$(x86_rows windows zip)

Some Ryzen 7000 laptop CPUs use an older design without AVX-512 and need \`avx2\`.

</details>

## macOS

Apple Silicon, macOS 14 or later:

\`\`\`sh
brew install ilAYAli/enyo/enyo
\`\`\`

The \`apple-m1\` download here is not notarized, so macOS blocks it; to use it anyway, run \`xattr -d com.apple.quarantine\` on it before its first start.

## Linux

**[Download for x86-64]($files-linux-x86-64.tar.gz)** (most PCs) or **[for ARM64]($files-linux-arm64.tar.gz)** (Raspberry Pi 4 and 5, ARM servers)

Each selects the fastest engine for your CPU automatically. Unpack it, keep the files together, and add its \`enyo\` to your chess GUI.

<details>
<summary>Separate Linux builds, one file for one kind of CPU</summary>

To find the name of your CPU, run \`lscpu | grep "Model name"\`.

| Your CPU | Build |
|---|---|
$(x86_rows linux tar.gz)
| Raspberry Pi 5, most ARM servers | [armv8-dotprod]($files-linux-armv8-dotprod.tar.gz) |
| Raspberry Pi 4, other 64-bit ARM | [armv8]($files-linux-armv8.tar.gz) |

Some Ryzen 7000 laptop CPUs use an older design without AVX-512 and need \`avx2\`.

</details>

The files are attached a few minutes after the release is published.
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
