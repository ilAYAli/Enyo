#!/usr/bin/env bash
# Publishes main as engine release <version>: tag v0.1, engine "Enyo 0.1".
# A published tag never moves, so the release workflow builds and checks first,
# and the tag and release are created from those files when it has passed. A
# failed build costs no version number. Last, the Homebrew tap is pointed at
# the macOS file. Run from a clean main on a host where gh is logged in.
#
#   scripts/publish_engine.sh [--dry-run|--build-only] <version>
#
# --build-only stops before anything is published; publishing the same commit
# and version afterwards uses that build.
set -euo pipefail

repo=ilAYAli/Enyo

die() { echo "error: $*" >&2; exit 1; }

dry=0 build_only=0
case ${1:-} in
    --dry-run) dry=1; shift ;;
    --build-only) build_only=1; shift ;;
esac
[[ $# -eq 1 ]] || die "usage: $0 [--dry-run|--build-only] <version>"
version=$1
number='(0|[1-9][0-9]*)'
[[ $version =~ ^$number\.$number(\.[1-9][0-9]*)?$ ]] || die "version must look like 0.1 or 0.1.1"
tag=v$version

src=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
cd "$src"

[[ $(git rev-parse --abbrev-ref HEAD) == main ]] || die "not on main"
git diff --quiet HEAD || die "uncommitted changes to tracked files"
git fetch -q origin
[[ $(git rev-parse HEAD) == $(git rev-parse origin/main) ]] || die "main is not origin/main"
[[ $(git ls-remote public refs/heads/main | cut -f1) == $(git rev-parse HEAD) ]] \
    || die "public main is not origin/main"
gh auth status >/dev/null 2>&1 || die "gh is not logged in"

commit=$(git rev-parse HEAD)
tags=$(git ls-remote --tags --refs origin 'v*' && git ls-remote --tags --refs public 'v*') \
    || die "could not list the tags"
newest=$(sed -nE 's|.*refs/tags/v([0-9.]+)$|\1|p' <<<"$tags" | sort -V | tail -1)
[[ $version != "$newest" ]] || die "version $version is already tagged"
[[ $(printf '%s\n' "$newest" "$version" | sort -V | tail -1) == "$version" ]] \
    || die "version $version is not higher than $newest"
! gh release view "$tag" -R "$repo" >/dev/null 2>&1 || die "release $tag exists"
net=$(sed -nE 's|^set\(ENYO_NET_URL ".*/(enyo-[0-9.]+)\.nn"\)|\1|p' CMakeLists.txt)
[[ -n $net ]] || die "no default net in CMakeLists.txt"
bench=$(git log -1 -E --grep='bench [0-9]+$' --format=%s | grep -oE '[0-9]+$')

files=https://github.com/$repo/releases/download/$tag/enyo-$version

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
Enyo $version with net ${net#enyo-} embedded (bench $bench).

Enyo is a UCI engine: load it in a chess GUI such as Cute Chess, En Croissant or Arena.

The generic downloads are 64-bit compatible and select the fastest engine for your CPU automatically. Keep the files of an archive together.

## Windows

- **[Download generic x86-64 installer]($files-windows-installer.exe)**
- [Download generic x86-64 archive]($files-windows.zip), to use without installing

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

- **[Download generic x86-64 archive]($files-linux-x86-64.tar.gz)**
- **[Download generic ARM64 archive]($files-linux-arm64.tar.gz)**, for Raspberry Pi 4 and 5 and ARM servers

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
EOF
)

if (( dry )); then
    echo "dry run: would create release $tag, \"Enyo $version\":"
    echo
    echo "$notes"
    exit 0
fi

# The newest run of this commit and version: runs [jq filter]
newest_run() {
    gh run list -R "$repo" -w release -c "$commit" -L 50 --json databaseId,displayTitle,conclusion \
        -q "[.[] | select(.displayTitle == \"Enyo $version\") $*][0].databaseId // empty"
}

run=$(newest_run '| select(.conclusion == "success")')
if [[ -z $run ]]; then
    before=$(newest_run)
    gh workflow run release -R "$repo" --ref main -f version="$version" >/dev/null
    for _ in $(seq 30); do
        sleep 2
        run=$(newest_run)
        [[ $run == "$before" ]] || break
    done
    [[ -n $run && $run != "$before" ]] || die "the release workflow did not start on $commit"
    echo "building: https://github.com/$repo/actions/runs/$run"
    gh run watch "$run" -R "$repo" --exit-status >/dev/null \
        || die "the release build failed; nothing is published"
fi
echo "built: https://github.com/$repo/actions/runs/$run"
(( ! build_only )) || exit 0

dist=$(mktemp -d)
trap 'rm -rf "$dist"' EXIT
gh run download "$run" -R "$repo" -n release-files -D "$dist"
[[ $(ls "$dist"/enyo-"$version"-* | wc -l) -eq 17 ]] || die "the build does not have 17 files"

gh release create "$tag" -R "$repo" --target "$commit" --latest \
    --title "Enyo $version" --notes "$notes" "$dist"/*
echo "release: https://github.com/$repo/releases/tag/$tag"
git fetch -q public "refs/tags/$tag:refs/tags/$tag"
[[ $(git rev-parse "$tag^{commit}") == "$commit" ]] || die "$tag is not $commit"
git push -q origin "refs/tags/$tag"
"$src/scripts/update_tap.sh" "$version"
