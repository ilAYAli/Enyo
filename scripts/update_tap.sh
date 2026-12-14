#!/usr/bin/env bash
# Points the Homebrew tap (ilAYAli/homebrew-enyo) at the macOS binary of an
# engine release. Homebrew does not quarantine what it installs, so the
# unsigned binary runs; a browser download is quarantined and never starts.
#
#   scripts/update_tap.sh <version>
set -euo pipefail

repo=ilAYAli/Enyo
tap=ilAYAli/homebrew-enyo

die() { echo "error: $*" >&2; exit 1; }

[[ $# -eq 1 ]] || die "usage: $0 <version>"
release=${1#v}
tag=v$release
asset=enyo-$release-macos-apple-m1
url=https://github.com/$repo/releases/download/$tag/$asset.tar.gz

sha=$(curl -sfL "$url" | shasum -a 256 | cut -d' ' -f1)
[[ $sha != e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 ]] \
    || die "no $asset.tar.gz in release $tag"
# The formula's version is the release time, as it was when releases were
# named by commit: brew upgrade would take 0.1 for older than those.
published=$(gh release view "$tag" -R "$repo" --json publishedAt -q .publishedAt)
version=$(echo "$published" | sed -E 's/^([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{2}):([0-9]{2}).*/\1.\2.\3.\4\5/')

formula=$(cat <<EOF
# Enyo $release. Written by scripts/update_tap.sh in $repo.
class Enyo < Formula
  desc "UCI chess engine with NNUE evaluation"
  homepage "https://github.com/$repo"
  url "$url"
  version "$version"
  sha256 "$sha"
  license "GPL-3.0-only"

  depends_on arch: :arm64
  depends_on macos: :sonoma

  def install
    bin.install "$asset" => "enyo"
  end

  test do
    assert_match "Nodes searched", shell_output("#{bin}/enyo bench")
  end
end
EOF
)

old=$(gh api "repos/$tap/contents/Formula/enyo.rb" -q .sha 2>/dev/null || true)
gh api -X PUT "repos/$tap/contents/Formula/enyo.rb" \
    -f message="enyo $release ($version)" \
    -f content="$(printf '%s\n' "$formula" | base64)" \
    ${old:+-f sha="$old"} -q .commit.sha >/dev/null
echo "tap: enyo $release ($version)"
