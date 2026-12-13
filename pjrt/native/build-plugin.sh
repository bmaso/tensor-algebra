#!/usr/bin/env bash
# Builds the XLA CPU PJRT plugin at the commit in xla-commit.txt, for this platform.
#
#   pjrt/native/build-plugin.sh <output-dir>
#
# Writes <output-dir>/pjrt_c_api_cpu_plugin-<platform>.so and its .sha256, where <platform> is
# linux-x86_64 or darwin-arm64. Needs git, Python 3, clang (which XLA's configure.py picks) and Bazelisk
# (as `bazel` or `bazelisk`). Set BAZEL_DISK_CACHE to a directory to let an interrupted build
# resume, and XLA_SOURCE to an existing XLA checkout to build there instead of cloning.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
out="${1:?usage: build-plugin.sh <output-dir>}"
commit="$(tr -d '[:space:]' < "$here/xla-commit.txt")"

case "$(uname -s)-$(uname -m)" in
  Linux-x86_64)  platform=linux-x86_64;  flags=(--local_ram_resources='HOST_RAM*.67') ;;
  Darwin-arm64)  platform=darwin-arm64;  flags=(--config=macos --features=-layering_check --host_features=-layering_check) ;;
  *) echo "build-plugin.sh: unsupported platform $(uname -s) $(uname -m)" >&2; exit 1 ;;
esac

bazel="$(command -v bazelisk || command -v bazel || true)"
[[ -n "$bazel" ]] || { echo "build-plugin.sh: Bazelisk is needed (as bazelisk or bazel)" >&2; exit 1; }
if [[ -n "${BAZEL_DISK_CACHE:-}" ]]; then flags+=(--disk_cache="$BAZEL_DISK_CACHE"); fi

mkdir -p "$out"
out="$(cd "$out" && pwd)"

src="${XLA_SOURCE:-$out/xla}"
if [[ ! -d "$src/.git" ]]; then
  echo "== cloning openxla/xla into $src"
  git clone --filter=blob:none https://github.com/openxla/xla.git "$src"
fi
echo "== checking out XLA $commit"
git -C "$src" fetch --quiet origin "$commit" || true
git -C "$src" checkout --quiet "$commit"

cd "$src"
echo "== configuring for CPU"
python3 configure.py --backend=CPU

echo "== building the plugin for $platform"
"$bazel" build "${flags[@]}" //xla/pjrt/c:pjrt_c_api_cpu_plugin.so

plugin="$out/pjrt_c_api_cpu_plugin-$platform.so"
cp -f bazel-bin/xla/pjrt/c/pjrt_c_api_cpu_plugin.so "$plugin"
chmod 644 "$plugin"

echo "== checking the result"
file "$plugin"
# The symbol list is read in full before searching it: `nm … | grep -q` would let grep exit at
# the first match, nm would die of SIGPIPE, and with pipefail the check would fail anyway.
if [[ "$platform" == darwin-* ]]; then
  symbols="$(nm -gU "$plugin")"
  [[ "$symbols" == *" _GetPjrtApi"* ]] || { echo "no GetPjrtApi in $plugin" >&2; exit 1; }
  sum="$(shasum -a 256 "$plugin" | cut -d' ' -f1)"
else
  symbols="$(nm -D --defined-only "$plugin")"
  [[ "$symbols" == *" GetPjrtApi"* ]] || { echo "no GetPjrtApi in $plugin" >&2; exit 1; }
  sum="$(sha256sum "$plugin" | cut -d' ' -f1)"
fi
echo "   exports $(grep -c . <<< "$symbols") symbols, GetPjrtApi among them"
major="$(sed -n 's/^#define PJRT_API_MAJOR \([0-9]*\).*/\1/p' xla/pjrt/c/pjrt_c_api.h)"
minor="$(sed -n 's/^#define PJRT_API_MINOR \([0-9]*\).*/\1/p' xla/pjrt/c/pjrt_c_api.h)"
echo "$sum  $(basename "$plugin")" > "$plugin.sha256"

echo "== built $plugin"
echo "   XLA $commit, PJRT C API $major.$minor, $(du -h "$plugin" | cut -f1)"
echo "   sha256 $sum"
