#!/usr/bin/env bash
# The harness on Linux x86-64, with the PJRT CPU plugin (see docs/harness.md): installs a JDK
# if there isn't one, fetches and checks the plugin, then runs bin/harness.
#
#   env/linux-cpu.sh [--quick] [--no-suites] [--entries life,wave,reaction,lenia] [--name NAME] [--out DIR]
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=common.sh
source "$root/env/common.sh"

[[ "$(uname -s)-$(uname -m)" == Linux-x86_64 ]] || { echo "linux-cpu.sh is for Linux x86-64, not $(uname -s) $(uname -m)" >&2; exit 1; }

ensure_java
ensure_plugin "$root"
check_glibc "$TENSORALG_PJRT_PLUGIN"
exec "$root/bin/harness" --name linux-cpu "$@"
