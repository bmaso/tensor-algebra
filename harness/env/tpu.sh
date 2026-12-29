#!/usr/bin/env bash
# The harness on a Google Cloud TPU VM, through Google's libtpu PJRT plugin (see
# docs/harness.md). Checks for a TPU; downloads the libtpu wheel pinned in pjrt/plugins.txt,
# checks it, and takes the plugin out of it, once; finds or installs a JDK; then runs
# bin/harness with the plugin.
#
#   env/tpu.sh [--quick] [--no-suites] [--entries life,wave,reaction,lenia] [--name NAME] [--out DIR]
#   env/tpu.sh --precision-check DIR
#
# --precision-check runs Lenia's step briefly with XLA dumping the HLO it compiles into DIR/hlo,
# and writes to DIR/precision.txt the convolutions XLA kept, each with its operand precision:
# crossCorrelate asks for the highest, and a TPU that honours it shows
# operand_precision={highest,highest}.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=common.sh
source "$root/env/common.sh"

[[ "$(uname -s)-$(uname -m)" == Linux-x86_64 ]] || { echo "tpu.sh is for Linux x86-64, not $(uname -s) $(uname -m)" >&2; exit 1; }

# --- the TPU -------------------------------------------------------------------------------
# v5e and later chips appear as VFIO devices, older ones as /dev/accel*
shopt -s nullglob
devices=(/dev/accel* /dev/vfio/[0-9]*)
shopt -u nullglob
if (( ${#devices[@]} == 0 )); then
  echo "no TPU devices (/dev/accel* or /dev/vfio/*): tpu.sh runs on a Cloud TPU VM (see docs/harness.md)" >&2
  exit 1
fi
# the TPU type, such as v5litepod-1, from the VM's metadata server
type="$(curl -fsS -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/attributes/accelerator-type 2> /dev/null || true)"
echo "TPU: ${type:-type unknown}, ${#devices[@]} device(s)" >&2

# --- the JDK -------------------------------------------------------------------------------
ensure_java

# --- the plugin: libtpu.so, from the pinned wheel ------------------------------------------
read -r release asset sha <<< "$(grep -v '^[[:space:]]*#' "$root/pjrt/plugins.txt" | awk '$1 == "linux-x86_64-tpu" { print $2, $3, $4 }')"
[[ -n "${sha:-}" ]] || { echo "pjrt/plugins.txt lists no linux-x86_64-tpu plugin" >&2; exit 1; }
dir="${XDG_CACHE_HOME:-$HOME/.cache}/tensor-algebra/tpu/$sha"
plugin="$dir/libtpu.so"
if [[ ! -f "$plugin" ]]; then
  requirement="${release#pypi:}"
  echo "downloading $asset ($requirement) from PyPI" >&2
  mkdir -p "$dir"
  url="$(curl -fsSL "https://pypi.org/pypi/${requirement%%==*}/${requirement##*==}/json" |
    python3 -I -c "import json, sys; print(next(f['url'] for f in json.load(sys.stdin)['urls'] if f['filename'] == sys.argv[1]))" "$asset")"
  curl -fL --progress-bar -o "$dir/$asset" "$url"
  got="$(checksum "$dir/$asset")"
  if [[ "$got" != "$sha" ]]; then
    rm -rf "$dir"
    echo "$asset has checksum $got, but plugins.txt expects $sha" >&2
    exit 1
  fi
  python3 -I -c "
import shutil, sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as z, z.open('libtpu/libtpu.so') as src, open(sys.argv[2] + '.part', 'wb') as dst:
    shutil.copyfileobj(src, dst)" "$dir/$asset" "$plugin"
  mv "$plugin.part" "$plugin"
  rm -f "$dir/$asset"
fi

export TENSORALG_PJRT_PLUGIN="$plugin"

if [[ "${1:-}" == --precision-check ]]; then
  out="${2:?--precision-check needs a directory}"
  mkdir -p "$out/hlo"
  XLA_FLAGS="--xla_dump_to=$out/hlo --xla_dump_hlo_as_text" \
    java --enable-native-access=ALL-UNNAMED -cp "$root/lib/*" bmaso.tensoralg.examples.lenia.LeniaBench \
    --scenario orbium-rule --size 256 --executor pjrt --warmup 1 --steps 2 > "$out/run.log" 2>&1
  {
    echo "Convolutions in the optimized HLO of Lenia's step, Orbium's rule at 256 x 256, on ${type:-a TPU}:"
    grep -h -o ' convolution(.*' "$out"/hlo/*after_optimizations.txt | grep -o 'operand_precision={[^}]*}' | sort | uniq -c || true
    if grep -q -h ' convolution(' "$out"/hlo/*after_optimizations.txt; then
      if grep -h ' convolution(' "$out"/hlo/*after_optimizations.txt | grep -v -q 'operand_precision={highest,highest}'; then
        echo "PROBLEM: a convolution without operand_precision={highest,highest}"
      else
        echo "every convolution at the highest precision"
      fi
    else
      echo "no convolution found: XLA may have rewritten it; see $out/hlo"
    fi
  } | tee "$out/precision.txt"
  exit 0
fi

# recorded in the results
export TENSORALG_TPU_TYPE="${type:-unknown}"
exec "$root/bin/harness" --name "tpu-${type:-unknown}" "$@"
