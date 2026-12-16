#!/usr/bin/env bash
# Checks the CUDA plugins without a GPU, for CI: that every package in the CUDA lock files is
# pinned with hashes, and that each CUDA plugin wheel listed in plugins.txt downloads from PyPI
# with its checksum and holds a plugin library exporting GetPjrtApi.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

checksum() {
  if command -v sha256sum > /dev/null; then sha256sum "$1" | cut -d' ' -f1
  else shasum -a 256 "$1" | cut -d' ' -f1
  fi
}

# every requirement is pinned with == and followed by at least one hash
for lock in "$here"/cuda*-requirements.txt; do
  python3 -I - "$lock" <<'PY'
import re, sys
text = open(sys.argv[1]).read()
blocks = re.split(r"\n(?=[A-Za-z0-9])", "\n" + re.sub(r"(?m)^#.*\n", "", text))
packages = [b for b in blocks if b.strip()]
bad = [b.split()[0] for b in packages if "==" not in b.split()[0] or "--hash=sha256:" not in b]
if bad:
    sys.exit(f"{sys.argv[1]}: not pinned with hashes: {', '.join(bad)}")
print(f"{sys.argv[1]}: {len(packages)} packages, all pinned with hashes")
PY
done

# each CUDA plugin wheel: download, checksum, and the plugin inside it
grep -v '^[[:space:]]*#' "$here/plugins.txt" | awk '$1 ~ /-cuda[0-9]+$/ { print $1, $2, $3, $4 }' |
  while read -r platform release asset sha; do
    requirement="${release#pypi:}"
    project="${requirement%%==*}"
    version="${requirement##*==}"
    url="$(curl -fsSL "https://pypi.org/pypi/$project/$version/json" |
      python3 -I -c "import json, sys; print(next(f['url'] for f in json.load(sys.stdin)['urls'] if f['filename'] == sys.argv[1]))" "$asset")"
    curl -fsSL -o "$work/$asset" "$url"
    got="$(checksum "$work/$asset")"
    [[ "$got" == "$sha" ]] || { echo "$platform: $asset has checksum $got, but plugins.txt expects $sha" >&2; exit 1; }
    grep -q "$sha" "$here/${platform##*-}-requirements.txt" ||
      { echo "$platform: ${platform##*-}-requirements.txt doesn't pin $asset's hash" >&2; exit 1; }
    python3 -I -c "
import sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
names = [n for n in z.namelist() if n.endswith('/xla_cuda_plugin.so')]
if not names: sys.exit(sys.argv[1] + ': no xla_cuda_plugin.so inside')
z.extract(names[0], sys.argv[2])
print(names[0])" "$work/$asset" "$work/x" > "$work/inside"
    symbols="$(nm -D --defined-only "$work/x/$(cat "$work/inside")")"
    [[ "$symbols" == *" GetPjrtApi"* ]] || { echo "$platform: the plugin doesn't export GetPjrtApi" >&2; exit 1; }
    echo "$platform: $asset checks out, and $(cat "$work/inside") exports GetPjrtApi"
    rm -rf "$work/x" "$work/$asset"
  done
