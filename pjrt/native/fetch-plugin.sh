#!/usr/bin/env bash
# Downloads the PJRT CPU plugin for this platform, as listed in plugins.txt, checks it against
# its checksum, and prints its path:
#
#   export TENSORALG_PJRT_PLUGIN="$(pjrt/native/fetch-plugin.sh)"
#
# Plugins are cached in ${XDG_CACHE_HOME:-~/.cache}/tensor-algebra/pjrt/<sha256>/, so a plugin
# is downloaded once. Uses the GitHub CLI (gh) when it's installed, otherwise curl.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="bmaso/tensor-algebra"

case "$(uname -s)-$(uname -m)" in
  Linux-x86_64)  platform=linux-x86_64 ;;
  Darwin-arm64)  platform=darwin-arm64 ;;
  *) echo "fetch-plugin.sh: no plugin for $(uname -s) $(uname -m)" >&2; exit 1 ;;
esac

entry="$(grep -v '^[[:space:]]*#' "$here/plugins.txt" | awk -v p="$platform" '$1 == p { print $2, $3, $4 }')"
[[ -n "$entry" ]] || { echo "fetch-plugin.sh: plugins.txt lists no plugin for $platform" >&2; exit 1; }
read -r tag asset sha <<< "$entry"

checksum() {
  if command -v sha256sum > /dev/null; then sha256sum "$1" | cut -d' ' -f1
  else shasum -a 256 "$1" | cut -d' ' -f1
  fi
}

dir="${XDG_CACHE_HOME:-$HOME/.cache}/tensor-algebra/pjrt/$sha"
plugin="$dir/$asset"

if [[ ! -f "$plugin" || "$(checksum "$plugin")" != "$sha" ]]; then
  mkdir -p "$dir"
  rm -f "$plugin.part"
  echo "fetch-plugin.sh: downloading $asset from release $tag" >&2
  if command -v gh > /dev/null; then
    gh release download "$tag" --repo "$repo" --pattern "$asset" --output "$plugin.part" --clobber >&2
  else
    curl -fL --progress-bar -o "$plugin.part" "https://github.com/$repo/releases/download/$tag/$asset" >&2
  fi
  got="$(checksum "$plugin.part")"
  if [[ "$got" != "$sha" ]]; then
    rm -f "$plugin.part"
    echo "fetch-plugin.sh: $asset has checksum $got, but plugins.txt expects $sha" >&2
    exit 1
  fi
  mv "$plugin.part" "$plugin"
fi

echo "$plugin"
