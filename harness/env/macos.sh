#!/usr/bin/env bash
# The harness on macOS on Apple silicon, with the PJRT CPU plugin (see docs/harness.md): finds
# or installs a JDK, fetches and checks the plugin, then runs bin/harness.
#
#   env/macos.sh [--quick] [--no-suites] [--entries life,wave,reaction,lenia] [--name NAME] [--out DIR]
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=common.sh
source "$root/env/common.sh"

[[ "$(uname -s)-$(uname -m)" == Darwin-arm64 ]] || { echo "macos.sh is for macOS on Apple silicon, not $(uname -s) $(uname -m)" >&2; exit 1; }

ensure_java
ensure_plugin "$root"
exec "$root/bin/harness" --name macos "$@"
