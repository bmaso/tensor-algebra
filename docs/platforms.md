# Platforms

The CPU executor runs wherever a JDK does. The PJRT executor needs a *plugin* as well: a shared
library, from the OpenXLA project or a vendor, that compiles and runs StableHLO on one kind of
hardware. The executor is pointed at it with the `TENSORALG_PJRT_PLUGIN` environment variable,
the library's path, or given its path directly (see the guide's
[PJRT executor](guide.md#the-pjrt-executor)).

Every plugin the project uses is pinned in [`pjrt/native/plugins.txt`](../pjrt/native/plugins.txt)
with its SHA-256, and checked against it when it is fetched.

| Platform | Plugin | From | PJRT C API | Tested |
|---|---|---|---|---|
| macOS on Apple silicon | XLA's CPU plugin | built from XLA `24504bf`, a release asset of this repository | 0.120 | by hand, every slice |
| Linux on x86-64 | XLA's CPU plugin | the same, built on Ubuntu 24.04 | 0.120 | in CI, every push; EC2 (Intel and AMD) |
| NVIDIA GPUs on Linux | JAX's CUDA plugin, `jax-cuda13-pjrt` or `jax-cuda12-pjrt` 0.12.1 | PyPI, with NVIDIA's libraries | 0.118 | by hand, an L4 on Google Cloud and an RTX 5070 Ti under WSL2 |
| Google Cloud TPUs | Google's `libtpu` 0.0.55 | PyPI | 0.120 | by hand, a TPU v5e |

Results are the same on all of them, with the exceptions in the guide's
[Differences between platforms](guide.md#differences-between-platforms). Each platform's
timings are in [Measurements](measurements.md), and what the executor writes for each in
[Lowering for the device](#lowering-for-the-device).

To run the whole test suite and the Life measurements on a new machine, use the
[harness](harness.md): its scripts do everything below for you. This page is for using the
executor in your own programs, and for when something goes wrong.

Contents: [macOS](#macos-on-apple-silicon) · [Linux](#linux-on-x86-64) ·
[NVIDIA GPUs](#nvidia-gpus-on-linux) · [Google Cloud TPUs](#google-cloud-tpus) ·
[Lowering for the device](#lowering-for-the-device) · [Troubleshooting](#troubleshooting)

## macOS on Apple silicon

No prebuilt plugin exists for macOS, so this project builds XLA's CPU plugin itself (see
[`pjrt/native/README.md`](../pjrt/native/README.md)) and publishes it as an asset of the
release `pjrt-plugin-24504bf`. From a checkout of the repository:

```
export TENSORALG_PJRT_PLUGIN="$(pjrt/native/fetch-plugin.sh)"
```

`fetch-plugin.sh` downloads the plugin for this machine, checks its SHA-256 against
`plugins.txt`, caches it in `~/.cache/tensor-algebra/pjrt/`, and prints its path. It needs
`curl` and `shasum`, both part of macOS. The executor needs JDK 22 or later, for the Foreign
Function & Memory API.

## Linux on x86-64

The same command fetches the Linux build of the same plugin:

```
export TENSORALG_PJRT_PLUGIN="$(pjrt/native/fetch-plugin.sh)"
```

It is built on Ubuntu 24.04, so it needs **glibc 2.39 or newer**: Ubuntu 24.04 or later, or
another distribution as recent. Amazon Linux 2023 is too old. `ldd --version` prints a
system's glibc. CI runs the whole test suite on this plugin on every push.

## NVIDIA GPUs on Linux

The CUDA plugin is JAX's, from PyPI, and it needs NVIDIA's CUDA libraries (cuBLAS, cuDNN,
NCCL and the rest, several GB) beside it, also from PyPI. The machine needs only NVIDIA's
driver; the CUDA toolkit isn't needed.

**Which libraries:** the driver decides. `nvidia-smi` prints the newest CUDA version it
supports, as "CUDA Version: 12.8" on older drivers and "CUDA UMD Version: 13.0" on newer ones.
CUDA 13 (driver 580 or newer) uses `pjrt/native/cuda13-requirements.txt`; CUDA 12 uses
`cuda12-requirements.txt`. Each pins the plugin and every library it needs, with their hashes.

**Installing them**, into a Python environment of their own, with Python 3 and its `venv`
module (`sudo apt-get install -y python3-venv` on Ubuntu):

```
python3 -m venv ~/.cache/tensor-algebra/cuda13
~/.cache/tensor-algebra/cuda13/bin/pip install --no-deps --require-hashes \
  -r pjrt/native/cuda13-requirements.txt
```

**Pointing the executor at them:**

```
site="$(~/.cache/tensor-algebra/cuda13/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
export TENSORALG_PJRT_PLUGIN="$(find "$site/jax_plugins" -name xla_cuda_plugin.so | head -1)"
export LD_LIBRARY_PATH="$(find "$site/nvidia" -maxdepth 3 -type d -name lib | paste -sd: -)"
export PATH="$(dirname "$(find "$site/nvidia" -name ptxas | head -1)"):$PATH"
export TENSORALG_PJRT_CREATE_OPTIONS=preallocate=false
```

XLA calls CUDA's `ptxas`, hence the `PATH`. `preallocate=false` stops each client from
reserving most of the GPU's memory when it is created, which matters as soon as a program,
or the test suite, creates more than one. The harness's `env/nvidia.sh` does all of this.

**Machines:**

- **Google Cloud:** a `g2-standard-4` (one L4, 4 vCPUs, 16 GB) with Google's Deep Learning VM
  image, such as the family `common-cu129-ubuntu-2404-nvidia-580` from the project
  `deeplearning-platform-release`, which comes with the driver. The
  [harness page](harness.md#on-a-gpu-machine) has a whole session.
- **EC2:** a `g6.xlarge` (one L4) with the Deep Learning Base OSS Nvidia Driver GPU AMI
  (Ubuntu 24.04). Not yet tried: the account's GPU quota wasn't granted.
- **Windows with an NVIDIA GPU:** through WSL2, with Ubuntu 24.04 inside it and the Windows
  driver, which WSL2 shares with Linux; never install a Linux NVIDIA driver inside WSL2. The
  RTX 5070 Ti measurements were taken this way, and WSL2 cost nothing measurable.

GPUs on both clouds need quota first, which a new account usually doesn't have; see
[Troubleshooting](#troubleshooting).

The CUDA plugins implement PJRT C API 0.118, where the bindings' header is 0.120. The bindings
accept any plugin with the same major version that has every function they call, and the
differences between the two versions don't affect them.

## Google Cloud TPUs

The TPU plugin is Google's `libtpu`: the file `libtpu/libtpu.so` inside its wheel on PyPI. It
needs nothing but the C library. `plugins.txt` pins version 0.0.55, and its wheel's SHA-256.
By hand, on a TPU VM:

```
pip download --no-deps --dest /tmp/libtpu libtpu==0.0.55
sha256sum /tmp/libtpu/*.whl          # compare with the linux-x86_64-tpu line of plugins.txt
python3 -m zipfile -e /tmp/libtpu/*.whl /tmp/libtpu/wheel
export TENSORALG_PJRT_PLUGIN=/tmp/libtpu/wheel/libtpu/libtpu.so
```

The harness's `env/tpu.sh` does the same, into `~/.cache/tensor-algebra/tpu/`. Use a TPU VM
with Google's TPU image for its generation, such as `v2-alpha-tpuv5-lite` for a v5e; the
[harness page](harness.md#on-a-google-cloud-tpu-vm) has a whole session.

Two things differ on a TPU:

- **`F64` is emulated**, with less range and precision than IEEE 754 doubles: see
  [Differences between platforms](guide.md#differences-between-platforms).
- **Compiling is slow:** a second or more per program, against milliseconds on a CPU or GPU.
  The test suite, which compiles hundreds of small programs, takes about half an hour on a
  v5e. A TPU pays off for programs compiled once and run many times.

## Lowering for the device

XLA, behind each plugin, optimizes the StableHLO it's given for its hardware, but some choices
in the StableHLO itself it can't undo, and the best of them differs between platforms. The PJRT
executor makes them by a `Lowering`, its platform's unless another is given (see the guide's
[Choosing the device, and the lowering](guide.md#choosing-the-device-and-the-lowering)), and
`explain` names it, as in `compiled step, on PJRT (cuda, NVIDIA L4, lowering gpu)`.

| Choice | `cpu` | `gpu` | `tpu` |
|---|---|---|---|
| A wrapped border behind an `optimization_barrier` | yes | no | yes |
| A floating-point `crossCorrelate` | a `convolution` | a `convolution` | a `convolution` |
| The convolution's precision | highest | highest | highest |

`Lowering.forPlatform` gives `gpu` for the CUDA and ROCm plugins, `tpu` for `libtpu`, and `cpu`
for XLA's CPU plugin and anything else.

- **The barrier** keeps XLA's CPU plugin from rebuilding a wrapped border, from
  [`wrapped`](operations.md#wrapped) or a `crossCorrelate` that wraps around, inside every
  reader: with it, 3b's diffusion on a torus went from 3.6 times the cost of filling beyond
  the edges to 1.2 times. On a GPU it stops XLA fusing the border into the `map`s that read it:
  reaction–diffusion's step took 43% to 46% longer with it, on an L4 and an RTX 5070 Ti
  ([Measurements](measurements/reaction.md#again-in-3c)).
- **The convolution** is the fastest way to compute Lenia's 25 × 25 kernel on the CPUs and
  close on the GPUs, but on a TPU v5e it is fifty times slower than the same sums written out
  ([Measurements](measurements/lenia.md#lenia-across-the-machines)). For now every platform
  keeps the convolution.

## Troubleshooting

**`IllegalStateException`: `TENSORALG_PJRT_PLUGIN` is not set.** `PjrtExecutor.fromEnvironment`
needs it; set it as above, or pass the plugin's path to `PjrtExecutor.resource`. The PJRT test
suites are skipped without it, unless `TENSORALG_REQUIRE_PLUGIN` is set.

**The Linux plugin won't load, naming `GLIBC_2.38` or similar.** The system's glibc is older
than 2.39: use Ubuntu 24.04 or later.

**`nvidia-smi` isn't found, or can't communicate with the driver.** The driver isn't
installed, or isn't loaded yet: on a cloud VM's first boot it may still be installing, so
wait a minute. Inside WSL2, update the Windows driver, then run `wsl --shutdown` in
PowerShell and open Ubuntu again.

**`env/nvidia.sh` can't read the CUDA version.** Newer drivers print "CUDA UMD Version:"
where older ones print "CUDA Version:", and bundles built before commit `fc6eb48` only read the
second: build a newer bundle.

**`apt install python3-venv` fails with 404 Not Found.** The machine's package list is out of
date, as it often is on a fresh cloud image: run `sudo apt update` first.

**A GPU or TPU VM can't be created: `ZONE_RESOURCE_POOL_EXHAUSTED`.** The zone has none free
right now. Its error lists other zones of the region that have them, under `zonesAvailable`,
when there are any. Try other zones and regions, or later; Google Cloud quotas are per region,
so check the new region's quota too. Spot VMs draw on separate capacity, and separate quota.

**A GPU quota is 0, or a request to raise it is refused.** New accounts usually start with no
GPU quota on either cloud. On EC2 the quota, "Running On-Demand G and VT instances", is counted
in vCPUs: one small GPU instance needs 4. On Google Cloud a GPU needs two quotas, the model's
in its region (such as `NVIDIA_L4_GPUS`) and `GPUS_ALL_REGIONS`. Ask for the least that one
instance needs, say what it's for, and reply to a refused request rather than filing a new
one: billing history helps.

**On a TPU, the test suite seems stuck.** It is probably compiling: `PjrtDifferentialSpec`
compiles a new program for nearly every case, and takes up to 20 minutes on a v5e. The
harness's `suites.log` grows a line at a time while it works.
