# Shared by the env/ scripts: finding or installing a JDK, and checking the plugin.
# Sourced, not run.

# XLA's informational logs, which fill the suites' log, are left out; warnings and errors stay.
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-1}"

# The major version of the java at $1: 25 for "25.0.1", 1 for "1.8.0".
java_major() {
  "$1" -version 2>&1 | awk -F'"' '/version/ { split($2, v, "."); print v[1]; exit }'
}

checksum() {
  if command -v sha256sum > /dev/null; then sha256sum "$1" | cut -d' ' -f1
  else shasum -a 256 "$1" | cut -d' ' -f1
  fi
}

# Puts a JDK 25 or later on the PATH: the one already there, $JAVA_HOME's, or Temurin 25,
# downloaded once into ~/.cache/tensor-algebra/jdk/ and checked against its published SHA-256.
ensure_java() {
  if command -v java > /dev/null && [[ "$(java_major java)" -ge 25 ]]; then return; fi
  if [[ -n "${JAVA_HOME:-}" && -x "$JAVA_HOME/bin/java" && "$(java_major "$JAVA_HOME/bin/java")" -ge 25 ]]; then
    export PATH="$JAVA_HOME/bin:$PATH"
    return
  fi
  local os arch
  case "$(uname -s)" in Linux) os=linux ;; Darwin) os=mac ;; *) echo "no Temurin JDK for $(uname -s)" >&2; exit 1 ;; esac
  case "$(uname -m)" in x86_64) arch=x64 ;; arm64|aarch64) arch=aarch64 ;; *) echo "no Temurin JDK for $(uname -m)" >&2; exit 1 ;; esac
  local dir="${XDG_CACHE_HOME:-$HOME/.cache}/tensor-algebra/jdk/temurin-25-$os-$arch"
  local java
  java="$(find "$dir" -path '*/bin/java' -type f 2> /dev/null | head -1 || true)"
  if [[ -z "$java" ]]; then
    local api="https://api.adoptium.net/v3/binary/latest/25/ga/$os/$arch/jdk/hotspot/normal/eclipse"
    local url
    url="$(curl -fsS -o /dev/null -w '%{redirect_url}' "$api")"
    [[ -n "$url" ]] || { echo "couldn't find Temurin 25's download from $api" >&2; exit 1; }
    echo "downloading $url" >&2
    mkdir -p "$dir"
    curl -fL --progress-bar -o "$dir/jdk.tar.gz" "$url"
    local want got
    want="$(curl -fsSL "$url.sha256.txt" | awk '{ print $1 }')"
    got="$(checksum "$dir/jdk.tar.gz")"
    if [[ -z "$want" || "$want" != "$got" ]]; then
      rm -rf "$dir"
      echo "the JDK download has checksum $got, but its published checksum is ${want:-missing}" >&2
      exit 1
    fi
    tar xzf "$dir/jdk.tar.gz" -C "$dir"
    rm -f "$dir/jdk.tar.gz"
    java="$(find "$dir" -path '*/bin/java' -type f | head -1)"
  fi
  export PATH="$(dirname "$java"):$PATH"
  echo "using $(java -version 2>&1 | head -1)" >&2
}

# Fetches this platform's plugin with the bundle's fetch-plugin.sh, and exports its path.
ensure_plugin() {
  TENSORALG_PJRT_PLUGIN="$("$1/pjrt/fetch-plugin.sh")"
  export TENSORALG_PJRT_PLUGIN
}

# Stops if the plugin at $1 needs a newer glibc than this system's, when objdump can tell.
check_glibc() {
  if ! command -v objdump > /dev/null; then
    echo "objdump isn't installed: skipping the check of the plugin's glibc version" >&2
    return
  fi
  local need have
  need="$(objdump -T "$1" | grep -o 'GLIBC_[0-9][0-9.]*' | sed 's/GLIBC_//' | sort -V | tail -1 || true)"
  have="$(ldd --version 2>&1 | head -1 | grep -o '[0-9][0-9]*\.[0-9][0-9]*$' || true)"
  if [[ -z "$need" || -z "$have" ]]; then
    echo "couldn't work out the glibc versions: skipping the check" >&2
  elif [[ "$(printf '%s\n%s\n' "$need" "$have" | sort -V | head -1)" != "$need" ]]; then
    echo "the PJRT plugin needs glibc $need, but this system has $have: use Ubuntu 24.04 or later" >&2
    exit 1
  else
    echo "glibc: the plugin needs $need, this system has $have" >&2
  fi
}
