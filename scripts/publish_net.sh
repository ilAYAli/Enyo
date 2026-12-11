#!/usr/bin/env bash
# Publishes a promoted net: makes it the net the build downloads and creates
# release net-<version> holding it; publishing that release runs the
# workflow that attaches the binaries. Run from a clean main on a host where
# gh is logged in, after the net became reference.nn on pwa-llm.
#
#   scripts/publish_net.sh [--dry-run] <enyo-A.P.I | path to the .nn>
set -euo pipefail

repo=ilAYAli/Enyo
coordinator=pwa-llm

die() { echo "error: $*" >&2; exit 1; }

dry=0
[[ ${1:-} == --dry-run ]] && { dry=1; shift; }
[[ $# -eq 1 ]] || die "usage: $0 [--dry-run] <enyo-A.P.I | net path>"

net=$1
[[ -f $net ]] || net=$HOME/assets/nets/$(basename "$net" .nn).nn
[[ -f $net ]] || die "no net $1"
net=$(realpath "$net")
name=$(basename "$net" .nn)
[[ $name =~ ^enyo-[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "$name is not named enyo-A.P.I"
version=${name#enyo-}

src=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
cd "$src"

echo "==> checks"
[[ $(head -c 12 "$net" | xxd -p) == 454e594f4e4e554503000000 ]] \
    || die "$net is not a format-3 Enyo net"
sha=$(shasum -a 256 "$net" | cut -d' ' -f1)
ref_sha=$(ssh "$coordinator" 'sha256sum "$(readlink -f ~/assets/nets/reference.nn)"' | cut -d' ' -f1)
[[ $sha == "$ref_sha" ]] || die "$name is not reference.nn on $coordinator"

[[ $(git rev-parse --abbrev-ref HEAD) == main ]] || die "not on main"
git diff --quiet HEAD || die "uncommitted changes to tracked files"
git fetch -q origin
[[ $(git rev-parse HEAD) == $(git rev-parse origin/main) ]] || die "main is not origin/main"
[[ $(git ls-remote public refs/heads/main | cut -f1) == $(git rev-parse HEAD) ]] \
    || die "public main is not origin/main"

gh auth status >/dev/null 2>&1 || die "gh is not logged in"
! gh release view "net-$version" -R "$repo" >/dev/null 2>&1 || die "release net-$version exists"

echo "==> bench with $name"
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF \
    -DENYO_EVAL_NET="$net" >/dev/null
cmake --build "$build" -j"$(sysctl -n hw.logicalcpu 2>/dev/null || nproc)" --target enyo >/dev/null
bench=$("$build/enyo" bench | awk '/^Nodes searched:/ { print $3 }')
[[ -n $bench ]] || die "bench failed"
echo "bench $bench"

if (( dry )); then
    echo "dry run: would commit the build default, push main to origin and"
    echo "public, and create release net-$version"
    exit 0
fi

echo "==> build default"
url=https://github.com/$repo/releases/download/net-$version/$name.nn
perl -pi -e "s|^set\(ENYO_NET_URL \".*\"\)|set(ENYO_NET_URL \"$url\")|;
             s|^set\(ENYO_NET_SHA256 \".*\"\)|set(ENYO_NET_SHA256 \"$sha\")|" CMakeLists.txt
if ! git diff --quiet CMakeLists.txt; then
    git commit -q -F - CMakeLists.txt <<EOF
net: $name is the default net, bench $bench

Published as release net-$version, sha256 ${sha:0:16}.
EOF
fi
git push -q origin HEAD:refs/heads/main
git push -q public HEAD:refs/heads/main

echo "==> release net-$version"
gh release create "net-$version" "$net" -R "$repo" --target "$(git rev-parse HEAD)" --latest \
    --title "Enyo $version" --notes "$("$(dirname "$0")/release_notes.sh" "$version" "$bench")"
[[ $(curl -sfL "$url" | shasum -a 256 | cut -d' ' -f1) == "$sha" ]] \
    || die "the uploaded net does not match $net"
sleep 10
gh run list -R "$repo" -w release -L 1 --json url -q '.[0].url'
