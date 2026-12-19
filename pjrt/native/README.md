# PJRT C API header and layouts

This page is for working on the bindings and the plugins themselves. To use the PJRT
executor on a platform, see [Platforms](../../docs/platforms.md).

- `pjrt_c_api.h`: the PJRT C API header (Apache License 2.0, from OpenXLA), PJRT C API 0.120.
- `xla-commit.txt`: the XLA commit the header, and the macOS plugin, come from.
- `gen_layout.c`: prints the struct sizes, field offsets and enum values the bindings use, as
  `pjrt/src/main/scala/bmaso/tensoralg/pjrt/Layout.scala`.

The bindings never compute a layout by hand. After updating the header, regenerate them from the
repository root:

```
cc -I pjrt/native pjrt/native/gen_layout.c -o /tmp/gen_layout
/tmp/gen_layout > pjrt/src/main/scala/bmaso/tensoralg/pjrt/Layout.scala
```

One generated file serves macOS on Apple Silicon and 64-bit Linux, which lay out these structs
the same way (LP64).

## Plugins

Plugins are not part of the repository. The tests use the plugin named by the
`TENSORALG_PJRT_PLUGIN` environment variable, the path of the library itself, and are skipped
when it isn't set:

```
TENSORALG_PJRT_PLUGIN=/path/to/pjrt_c_api_cpu_plugin.so sbt test
```

### Fetching a plugin

`plugins.txt` lists the published plugin for each platform: its release, its file, and its
SHA-256 checksum. `fetch-plugin.sh` downloads the one for this machine (Linux x86-64 or macOS
on Apple Silicon), checks it, caches it in `~/.cache/tensor-algebra/pjrt/`, and prints its
path:

```
export TENSORALG_PJRT_PLUGIN="$(pjrt/native/fetch-plugin.sh)"
sbt test
```

### In CI

CI (`.github/workflows/ci.yml`) fetches the Linux plugin, caching it between runs, and runs
`sbt test` with `TENSORALG_REQUIRE_PLUGIN=1`, which makes the PJRT suites fail rather than skip
if no plugin is configured: a broken download turns CI red instead of quietly running only the
CPU executor's tests.

### Building a plugin

`build-plugin.sh` builds the XLA CPU plugin at the commit in `xla-commit.txt`, on Linux x86-64
or macOS on Apple Silicon:

```
pjrt/native/build-plugin.sh out/
```

It clones XLA, configures it for the CPU, builds `//xla/pjrt/c:pjrt_c_api_cpu_plugin.so` with
Bazelisk, and writes `out/pjrt_c_api_cpu_plugin-<platform>.so` with its `.sha256`, where
`<platform>` is `linux-x86_64` or `darwin-arm64`. A first build takes an hour or more. Setting
`BAZEL_DISK_CACHE` to a directory lets an interrupted build resume; on macOS the Command Line
Tools' clang needs the layering check off, which the script does.

The file name ends in `.so`, as Bazel names it, also on macOS, where it is a dynamic library.

### Publishing

The Linux plugin is built by GitHub Actions: the **PJRT plugin** workflow
(`.github/workflows/pjrt-plugin.yml`), started by hand from the Actions tab or with

```
gh workflow run pjrt-plugin.yml
```

It runs `build-plugin.sh` on Ubuntu 24.04 and attaches the plugin and its checksum to the
release `pjrt-plugin-<first 7 characters of the commit>`. The macOS plugin, built locally, is
attached to the same release with `gh release upload`.

### Moving to a new XLA commit

1. Update `xla-commit.txt`, and copy that commit's `xla/pjrt/c/pjrt_c_api.h` here.
2. Regenerate `Layout.scala` (above), and fix anything the new header changed.
3. Run the **PJRT plugin** workflow; on a Mac, run `build-plugin.sh out/` and upload the result:
   `gh release upload pjrt-plugin-<commit> out/pjrt_c_api_cpu_plugin-darwin-arm64.so{,.sha256}`.
4. Update `plugins.txt` with the new tag and both checksums.

The Linux plugin is built against Ubuntu 24.04's C library, so it needs glibc 2.39 or newer
(Ubuntu 24.04 or later).

### The CUDA plugins

The CUDA plugins aren't built here: they are JAX's, published on PyPI as `jax-cuda13-pjrt`
and `jax-cuda12-pjrt`, built from XLA commit `97b8433` (PJRT C API 0.118). The bindings accept
any plugin with the same major version that has every function they call; between 0.118 and
the 0.120 of `pjrt_c_api.h` here, only an enum value at the end of `PJRT_Buffer_Type` and a
field of a call the bindings don't make were added.

A CUDA plugin needs NVIDIA's libraries beside it. `cuda13-requirements.txt` and
`cuda12-requirements.txt` pin the plugin and those libraries, the ones JAX's
`jax-cuda13-plugin[with-cuda]` (or `cuda12`) asks for, each with its hashes; `cuda13.in` and
`cuda12.in` are what they were generated from. `harness/env/nvidia.sh` installs one of them,
chosen by the CUDA version the GPU's driver supports, into a Python environment of its own
with `pip install --require-hashes`, then points `TENSORALG_PJRT_PLUGIN` at the plugin and
`LD_LIBRARY_PATH` at the libraries (see [Platforms](../../docs/platforms.md#nvidia-gpus-on-linux)).

To move to a newer JAX release: change the version in `cuda13.in` and `cuda12.in`, regenerate
the lock files as their headers say, update the two `-cuda` lines of `plugins.txt` (the wheel's
file name and SHA-256, from PyPI), and check the release's PJRT C API version: its XLA commit
is in JAX's `MODULE.bazel`. `check-plugin-wheels.sh`, which CI runs, checks the lock files and that each
wheel in `plugins.txt` downloads with its checksum and holds a plugin.

### The TPU plugin

The TPU plugin is Google's `libtpu`, published on PyPI as `libtpu`: the plugin is
`libtpu/libtpu.so` inside the wheel. Release 0.0.55 implements PJRT C API 0.120, the version of
`pjrt_c_api.h` here, and needs nothing beyond the C library. `plugins.txt` pins one of its
wheels (the plugin inside them is the same whatever the Python version in the wheel's name),
and `harness/env/tpu.sh` downloads it, checks it, and takes the plugin out (see
[Platforms](../../docs/platforms.md#google-cloud-tpus)).

To move to a newer release: update the `linux-x86_64-tpu` line of `plugins.txt` with the new
wheel's file name and SHA-256, from PyPI, and check its PJRT C API version, which the plugin
reports when it is loaded.

### Client options

A plugin can be given options when a client is created, such as the CUDA plugin's
`preallocate`. They come from `TENSORALG_PJRT_CREATE_OPTIONS`, as comma-separated `name=value`
pairs, typed by how they look (`true`/`false`, a whole number, a decimal, or a string):

```
TENSORALG_PJRT_CREATE_OPTIONS=preallocate=false,memory_fraction=0.5
```

With the variable unset, clients are created with no options, as the CPU plugin expects.
`env/nvidia.sh` sets `preallocate=false`, so that each client doesn't reserve most of the GPU's
memory.
