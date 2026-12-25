#!/usr/bin/env bash
# The harness on Linux x86-64 with an NVIDIA GPU, through JAX's CUDA PJRT plugin (see
# docs/harness.md). Checks the GPU and its driver; installs the plugin and NVIDIA's libraries,
# pinned by hash, into a private Python environment, once; finds or installs a JDK; then runs
# bin/harness with the plugin and its libraries where the JVM will find them.
#
#   env/nvidia.sh [--quick] [--no-suites] [--entries life,wave,reaction,lenia] [--name NAME] [--out DIR]
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=common.sh
source "$root/env/common.sh"

[[ "$(uname -s)-$(uname -m)" == Linux-x86_64 ]] || { echo "nvidia.sh is for Linux x86-64, not $(uname -s) $(uname -m)" >&2; exit 1; }

# --- the GPU and its driver ---------------------------------------------------------------
if ! command -v nvidia-smi > /dev/null || ! nvidia-smi > /dev/null 2>&1; then
  echo "nvidia-smi can't reach a GPU: this needs an NVIDIA GPU and its driver (see docs/harness.md)" >&2
  exit 1
fi
gpu="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1)"
# the newest CUDA version the driver supports, from nvidia-smi's banner: "CUDA Version: 12.8"
# on older drivers, "CUDA UMD Version: 13.3" on newer ones
cuda="$(nvidia-smi | grep -oE 'CUDA (UMD )?Version: *[0-9][0-9.]*' | head -1 | grep -oE '[0-9][0-9.]*$' || true)"
major="${cuda%%.*}"
if [[ -z "$cuda" ]]; then
  echo "couldn't read the CUDA version the driver supports from nvidia-smi" >&2
  exit 1
elif (( major >= 13 )); then libraries=cuda13
elif (( major == 12 )); then libraries=cuda12
else
  echo "the driver supports CUDA $cuda, but the plugin needs CUDA 12 or 13: install a newer NVIDIA driver" >&2
  exit 1
fi
echo "GPU: $gpu; the driver supports CUDA $cuda: using the $libraries plugin and libraries" >&2

# --- the JDK -------------------------------------------------------------------------------
ensure_java

# --- the plugin and NVIDIA's libraries, in a Python environment of their own ---------------
if ! python3 -m venv --help > /dev/null 2>&1; then
  echo "python3's venv module isn't installed: run 'sudo apt-get install -y python3-venv', then try again" >&2
  exit 1
fi
requirements="$root/pjrt/$libraries-requirements.txt"
venv="${XDG_CACHE_HOME:-$HOME/.cache}/tensor-algebra/cuda/$(checksum "$requirements")"
if [[ ! -f "$venv/.installed" ]]; then
  echo "installing the $libraries plugin and libraries into $venv (several GB, once)" >&2
  rm -rf "$venv"
  python3 -m venv "$venv"
  "$venv/bin/pip" install --quiet --disable-pip-version-check --no-deps --require-hashes -r "$requirements"
  touch "$venv/.installed"
fi
site="$("$venv/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
plugin="$(find "$site/jax_plugins" -name xla_cuda_plugin.so -type f | head -1)"
[[ -n "$plugin" ]] || { echo "the CUDA plugin isn't in $site/jax_plugins" >&2; exit 1; }
libs="$(find "$site/nvidia" -maxdepth 3 -type d -name lib | sort | paste -sd: -)"
ptxas_dir="$(find "$site/nvidia" -maxdepth 4 -type f -name ptxas -printf '%h\n' | head -1)"

export TENSORALG_PJRT_PLUGIN="$plugin"
export LD_LIBRARY_PATH="$libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ -n "$ptxas_dir" ]]; then export PATH="$ptxas_dir:$PATH"; fi
# don't reserve most of the GPU's memory up front: each test makes a client of its own
export TENSORALG_PJRT_CREATE_OPTIONS="${TENSORALG_PJRT_CREATE_OPTIONS:-preallocate=false}"
# recorded in the results
export TENSORALG_CUDA_LIBRARIES="$libraries"

name="$(echo "$gpu" | cut -d, -f1 | tr '[:upper:]' '[:lower:]' | tr -cs 'a-z0-9' '-' | sed 's/^-//; s/-$//')"
[[ "$name" == nvidia* ]] || name="nvidia-$name"
exec "$root/bin/harness" --name "$name" "$@"
