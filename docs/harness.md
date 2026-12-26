# The environment harness

The harness runs the whole test suite and the examples' *entries* on a machine, with nothing
but a JDK there, and writes a results file. Each entry is one example's runs, its check of
what must agree, and its tables: Life's comparison, from phase 2, and the waves'. It is how
the measurements in [Measurements](measurements.md) are taken on machines other than the one
the code is written on: Linux on EC2, an NVIDIA GPU and a TPU on Google Cloud. What each platform's plugin needs,
outside the harness, is in [Platforms](platforms.md).

## The bundle

`sbt stage` builds `target/harness/tensor-algebra-harness-<commit>.tar.gz`:

```
tensor-algebra-harness-<commit>/
  lib/          every jar the library, its tests and the examples need
  suites.txt    the test suites, by class name
  commit.txt    the commit it was built from, with "-dirty" if the working tree had changes
  bin/harness   runs the suites and the entries
  env/          one script per kind of machine, which sets it up and runs bin/harness
  pjrt/         fetch-plugin.sh, plugins.txt and the CUDA lock files, to fetch and check the
                PJRT plugins
```

Build it from a clean commit, so that the results name the code they measured.

## Running it

Unpack the bundle and run the script for the machine:

```
tar xzf tensor-algebra-harness-<commit>.tar.gz
cd tensor-algebra-harness-<commit>
env/linux-cpu.sh --out ~/results       # Linux x86-64
env/macos.sh --out ~/results           # macOS on Apple silicon
env/nvidia.sh --out ~/results          # Linux x86-64 with an NVIDIA GPU (see below)
env/tpu.sh --out ~/results             # a Google Cloud TPU VM (see below)
```

Each `env/` script:

1. uses the `java` on the `PATH` if it is version 25 or later, or `$JAVA_HOME`'s, and
   otherwise downloads Temurin 25 once into `~/.cache/tensor-algebra/jdk/`, checked against
   its published SHA-256;
2. fetches this platform's PJRT plugin from the repository's release, checked against
   `plugins.txt`, once into `~/.cache/tensor-algebra/pjrt/`;
3. on Linux, checks that the system's glibc is new enough for the plugin, when `objdump` is
   installed;
4. runs `bin/harness`, which:
   - records the machine: CPU model and vector features, cores, memory, OS, kernel, glibc,
     JDK, and the plugin's checksum;
   - runs every test suite in a JVM of its own, with `TENSORALG_REQUIRE_PLUGIN=1`, so the
     PJRT suites fail rather than skip if the plugin doesn't load;
   - collects the suites' floating-point measurements: each function's worst case in ulps,
     and which operations handle subnormal values;
   - runs each entry's runs, each in its own JVM, and its check (below).

Options, for every script: `--quick` makes every entry's runs short, to check the harness
itself in a few minutes; `--no-suites` skips the test suites, which the results then record
as skipped, so that a quick run of the entries alone can come before the full run on a
machine where the suites take long, such as a TPU VM's half an hour; `--entries life,wave,reaction,lenia` runs only the entries named, all of them by
default, so that a session on a rented machine can skip what it doesn't need;
`--name NAME` names the results; `--out DIR` is where they go (`./results` by default). The
exit code is 1 if a suite or a run failed, or an entry's check found a problem.

XLA's informational logs are turned off with `TF_CPP_MIN_LOG_LEVEL=1`, which the `env/`
scripts set unless it is already set; warnings and errors still reach the logs.

## The entries

**Life** runs the four runs of [Measurements](measurements/life.md), with `LifeMain`: both
programs on the PJRT executor (10,000 × 10,000, 10 generations of warm-up and 100 timed),
then on the CPU executor (2 and 20). Its check: within each executor both programs end with
the same grid, and it is the grid the macOS runs ended with. Quick mode uses a 1,000 × 1,000
grid, with no comparison with macOS.

**Waves** runs `WaveBench`, which compiles a loop, runs its warm-up, then times its steps
with the state kept on the device, copying it to the host once, at the end:

| Runs | PJRT | CPU executor |
|---|---|---|
| the double slit's whole step | 8192 × 8192, 50 steps of warm-up, 1,000 timed | 8192 × 8192, 5 and 50 |
| the stencil, three ways | 8192 × 8192, 50 and 1,000 each | 4096 × 4096, 2 and 20 each |
| the check: every scenario | 1024 × 1024, 100 and 400 each | the same |

The stencil is the step without damping or sources, written the three ways of
`Stencils`: one `map` with a 3 × 3 block, ten operands, and windows reduced before a `map`.
Each run ends with the statistics of the final state: the energy, the sum of the heights and
the largest height. The check:

- the check's statistics agree between the executors, scenario by scenario;
- on each executor, the other two stencils' statistics agree with the block's;
- every run's statistics agree with the same run's on macOS, recorded in `WaveEntry` from
  the runs in [Measurements](measurements/waves.md#macos-apple-m3-max).

They agree within 1e-3 of the larger for the energy and the peak, and 1e-2 for the sum,
which is a small remainder of large waves up and down. The scheme is linear and stable, so
small differences in rounding or in `sin` don't grow; a platform outside these bounds
computes the physics differently. Quick mode uses 2048 × 2048 with a tenth of the steps (the
CPU executor's stencils at 1024 × 1024), and the check is the same, compared with macOS's
too.

**Reaction–diffusion** runs `ReactionBench`, which times its loop the same way, from each
scenario's seeded start:

| Runs | PJRT | CPU executor |
|---|---|---|
| each scenario's step: coral, Pearson's map, spirals | 8192 × 8192, 50 steps of warm-up, 1,000 timed | – |
| coral's step taken apart, six ways | 8192 × 8192, 50 and 1,000 each | 2048 × 2048, 2 and 20 each |
| coral's full step, lowered as for each platform | 8192 × 8192, 50 and 1,000 each | – |
| the check: every scenario | 512 × 512, 100 and 400 each | the same |

The six ways are `ReactionVariants`: the full step; each field's `map` alone, with the other
field passed through; diffusion alone, with windows that wrap around and with 0 beyond the
edges; and the full step as one `map` with two results, by `map2` (added in 3c.2). Beside the
full step, they show what its two `map`s cost, what wrapping costs, and what one pass saves.
The full step is also lowered as each platform would lower it, `cpu`, `gpu` and `tpu`
([Lowering for the device](platforms.md#lowering-for-the-device)), whatever the device, so that
one run shows what each lowering gains or loses on it, against the device's own.
They run from the uniform state `u = 1`, `v = 0`, since with one field held fixed coral's
patches would grow without bound, and a step's cost doesn't depend on the values.
Each run ends with eight statistics of its final state, each field's mean, variance, minimum
and maximum, and records the start's too. The check:

- every run stays physical: its statistics finite, Gray–Scott's concentrations within
  [−0.01, 1.01] and predator–prey's populations within [−0.01, 3];
- each field's `map` alone leaves the other field's statistics exactly as they started;
- the check's statistics agree between the executors, scenario by scenario;
- the check's statistics agree with the same run's on macOS, recorded in `ReactionEntry`
  from its check runs.

They agree within 1e-6 of the larger, or of 1 if both are smaller, for the means, and 1e-5
for the variances and the extremes: about ten times the largest differences between the
executors of macOS and of an x86-64 Linux machine. Unlike the waves, pattern formation amplifies rounding,
so only the check, short enough that the patterns haven't diverged, is compared; the timed
runs are only checked for staying physical. Quick mode uses 2048 × 2048 on PJRT and
512 × 512 on the CPU executor, with a tenth of the steps, and the check is the same.

**Lenia** runs `LeniaBench`, which times its loop the same way. Lenia's kernels are large,
625 weights a cell for Orbium's rule and about 22,000 for M limus's 15 kernels, so its grids
are smaller than the other entries', and each run also reports kernel weights applied a
second: cells times the kernels' weights a cell, over the time per step.

| Runs | PJRT | CPU executor |
|---|---|---|
| Orbium's rule, from a swarm as dense as the video's | 4096 × 4096, 5 steps of warm-up, 50 timed | 512 × 512, 1 and 5 |
| M limus | 2048 × 2048, 3 and 20 | 256 × 256, 1 and 5 |
| the kernel three ways | 1024 × 1024, 3 and 20 each | 256 × 256, 1 and 3 each |
| wrapping three ways | 4096 × 4096, 3 and 20 each | 512 × 512, 1 and 3 each |
| M limus's channels by one `map` or one each | 2048 × 2048, 3 and 20 each | 128 × 128, 1 and 3 each |
| Orbium's real step, lowered as for each platform | 4096 × 4096, 3 and 20 each | – |
| the check: Orbium, the swarm, M limus | 256 × 256, 512 × 512, 256 × 256, 10 and 40 each | the same |

The variants are `LeniaVariants`, each measured against the real step it changes one thing
of: the kernel by `crossCorrelate`'s composite, by its expansion (a translation of the field
for every kernel weight) and by windows and a block's `dot`; wrapping by `wrapped`'s border,
not at all (0 beyond the edges), and by the same border built from slices and joins without
the barrier; and M limus's three channels written by one `map` or by one each. As for the
reaction, Orbium's real step is also lowered as each platform would lower it. The expanded
kernel needs about 3 GB at 1024 × 1024, so it may fail on a machine with less memory; the
tables report it as skipped, and it isn't counted as a problem. Each run ends with the
statistics of the channels' sum, its mass, mean, minimum and maximum and the sums from which
the centre of mass on the torus comes, then each channel's mass, and records the start's too.
The check:

- every run stays physical: its statistics finite, and its values within [0, 1] in each
  channel;
- the check's statistics agree between the executors, scenario by scenario;
- the check's statistics agree with the same run's on macOS, recorded in `LeniaEntry` from
  its check runs.

They agree within 1e-4 of the larger, or of 1 if both are smaller: the executors agree to
about 1e-5 after 50 steps, where the swarm's collisions and M limus's steep growth functions
have begun to amplify rounding. Quick mode makes every grid a quarter as wide, with a tenth
of the steps, and the check is the same.

On a TPU, `env/tpu.sh --precision-check DIR` runs Lenia's step briefly with XLA dumping its
HLO, and writes to `DIR/precision.txt` each convolution's operand precision:
`crossCorrelate` asks for the highest, and a TPU that honours it shows
`operand_precision={highest,highest}`. The TPU session's script runs it after the harness.

## The results

In the `--out` directory:

- `results-<name>-<host>-<date>.json`: the machine, the suites' counts, the floating-point
  measurements, each entry's runs and their numbers, and any problems;
- `results.md`: a line describing the machine, then each entry's tables in the format of
  [Measurements](measurements.md), the floating-point lines and any problems;
- `suites.log` and `<entry>-<executor>-<program>.log`, such as `life-pjrt-loop.log` and
  `wave-cpu-double-slit.log`: everything each JVM printed;
- `runs/`: each run's JSON file, named the same way. A PJRT run's records its executor's
  description, such as `PJRT executor (cuda, NVIDIA L4, lowering gpu)`, and from it the
  device's kind and the lowering, as `device_kind` and `lowering`;
- `snapshots/`: the runs' first and last grids, as PBM images, about 12 MB each at full
  size. They needn't be copied back.

## Every Linux machine

Before the first run on a Linux machine, install three packages:

```
sudo apt update && sudo apt install -y python3-venv tmux ffmpeg
```

`python3-venv` is for the env scripts that install plugins from PyPI, `tmux` keeps a run going
if the connection drops, and `ffmpeg` is for the suites' video tests, which are skipped
without it (they show as ignored in the suites' counts).

## On EC2

An x86-64 instance with enough memory for the 10,000 × 10,000 runs, a few GB, and a
recent glibc: the plugin is built on Ubuntu 24.04, so use the **Ubuntu Server 24.04 LTS
(x86-64)** AMI. Amazon Linux 2023's glibc is older than the plugin needs.

The Linux measurements use a `c7i.4xlarge` (Intel) and a `c7a.4xlarge` (AMD), each with 16
vCPUs and 32 GB. Life's runs take about 15 to 20 minutes; the waves' add to that.

1. Build the bundle on your own machine, from a clean commit: `sbt stage`.
2. Launch the instance in the EC2 console: the Ubuntu 24.04 AMI, the instance type, your SSH
   key pair, a security group allowing SSH from your address, and a 30 GB disk.
3. Copy the bundle across, run the harness, and copy the results back:

   ```
   scp target/harness/tensor-algebra-harness-<commit>.tar.gz ubuntu@<host>:
   ssh ubuntu@<host> 'sudo apt update && sudo apt install -y python3-venv tmux ffmpeg'
   ssh ubuntu@<host> 'tar xzf tensor-algebra-harness-*.tar.gz && tensor-algebra-harness-*/env/linux-cpu.sh --out ~/results'
   scp ubuntu@<host>:'results/*.json' ubuntu@<host>:'results/*.md' ./results-<type>/
   ```

4. Terminate the instance.

The run can take a while, and an SSH connection that drops stops it. To keep it running
whatever happens to the connection, start it with `nohup … > harness.out 2>&1 &` and check on
`harness.out`, or run it inside `tmux`.

## On a GPU machine

`env/nvidia.sh` runs the harness with JAX's CUDA PJRT plugin, so the entries' PJRT runs are
on the GPU; the CPU executor's runs are still on the host's CPU. It:

1. checks that `nvidia-smi` can reach a GPU, and reads the newest CUDA version its driver
   supports, from "CUDA Version" or, on newer drivers, "CUDA UMD Version": 13 or later uses
   the CUDA 13 plugin and libraries, 12 the CUDA 12 ones;
2. finds or installs a JDK, as the other scripts do;
3. installs the plugin and NVIDIA's libraries (cuBLAS, cuDNN, NCCL and the rest, several GB)
   into a Python environment of its own, once, from `pjrt/cuda13-requirements.txt` or
   `pjrt/cuda12-requirements.txt`, every file checked against its hash; it needs `python3`
   with its `venv` module;
4. points `TENSORALG_PJRT_PLUGIN` at the plugin, `LD_LIBRARY_PATH` at the libraries and `PATH`
   at CUDA's `ptxas`, sets `TENSORALG_PJRT_CREATE_OPTIONS=preallocate=false`, and runs
   `bin/harness`, named after the GPU, such as `nvidia-l4`.

[Platforms](platforms.md#nvidia-gpus-on-linux) describes the same steps by hand.

The GPU measurements use a Google Cloud **`g2-standard-4`**: an NVIDIA L4 with 24 GB, 4 vCPUs
and 16 GB of host memory, with Google's Deep Learning VM image, which comes with the driver.
A full run takes about 15 minutes, most of it the CPU executor's runs. GPUs need quota first,
which a new account usually doesn't have (see [Platforms](platforms.md#troubleshooting)): on
Google Cloud, `GPUS_ALL_REGIONS` and the region's `NVIDIA_L4_GPUS`, at least 1 each.

### A Google Cloud session

From your own machine, with the bundle built (`sbt stage`) and `gcloud` set up as for a TPU
([below](#setting-up-google-cloud-once)):

```
ZONE=us-central1-a
gcloud compute instances create tensoralg-gpu --zone=$ZONE \
  --machine-type=g2-standard-4 --maintenance-policy=TERMINATE \
  --image-family=common-cu129-ubuntu-2404-nvidia-580 \
  --image-project=deeplearning-platform-release \
  --boot-disk-size=100GB --metadata=install-nvidia-driver=True
gcloud compute scp target/harness/tensor-algebra-harness-<commit>.tar.gz tensoralg-gpu:~ --zone=$ZONE
gcloud compute ssh tensoralg-gpu --zone=$ZONE
```

L4s are often all taken in a zone (`ZONE_RESOURCE_POOL_EXHAUSTED`): try each zone that has
them, which `gcloud compute accelerator-types list --filter="name=nvidia-l4"` lists, in
regions where you have quota. The measurements' VM came from `asia-east1-b`.

On the VM, inside `tmux`:

```
nvidia-smi                       # the L4, once the driver has finished installing
sudo apt update && sudo apt install -y python3-venv tmux ffmpeg
tar xzf tensor-algebra-harness-<commit>.tar.gz
tensor-algebra-harness-<commit>/env/nvidia.sh --quick --out ~/results-quick
tensor-algebra-harness-<commit>/env/nvidia.sh --out ~/results
```

Back on your own machine, copy the results back and delete the VM, which is charged for as
long as it runs:

```
gcloud compute scp --recurse tensoralg-gpu:~/results ~/tensor-algebra-results/gpu --zone=$ZONE
gcloud compute instances delete tensoralg-gpu --zone=$ZONE
```

### On Windows, through WSL2

A Windows PC with an NVIDIA GPU runs the harness inside WSL2, with Ubuntu 24.04:

1. In Windows, update the NVIDIA driver (580 or newer, for CUDA 13); `nvidia-smi` in
   PowerShell lists the GPU.
2. In PowerShell, `wsl --install -d Ubuntu-24.04` (or `wsl --update` if WSL is installed),
   then open Ubuntu from the Start menu. Never install a Linux NVIDIA driver inside it.
3. In Ubuntu: `nvidia-smi`, then `sudo apt update && sudo apt install -y python3-venv tmux ffmpeg`.
4. Copy the bundle into Ubuntu's own disk, which is much faster than the Windows drive under
   `/mnt/c`, and run it as on any other machine:

   ```
   cp /mnt/c/Users/<user>/Downloads/tensor-algebra-harness-<commit>.tar.gz ~
   tar xzf tensor-algebra-harness-<commit>.tar.gz
   tensor-algebra-harness-<commit>/env/nvidia.sh --out ~/results
   ```

Keep Windows from sleeping during the run. Afterwards, `wsl --shutdown` in PowerShell frees
WSL2's memory. The RTX 5070 Ti measurements were taken this way.

### On EC2

A **`g6.xlarge`** (one L4, 4 vCPUs, 16 GB) with the **Deep Learning Base OSS Nvidia Driver
GPU AMI (Ubuntu 24.04)** and a 60 GB disk, run as in [On EC2](#on-ec2) with `env/nvidia.sh`;
not yet tried, since the account's GPU quota wasn't granted.
Its quota, "Running On-Demand G and VT instances", is counted in vCPUs: ask for at least 4.
Between two sessions, **stop** the instance rather than terminating it: a stopped instance
costs only its disk, and the next session finds the JDK, the plugin and the libraries already
installed.

## On a Google Cloud TPU VM

`env/tpu.sh` runs the harness with Google's `libtpu` PJRT plugin, so the entries' PJRT
runs are on the TPU; the CPU executor's runs are on the VM's CPU. It:

1. checks for TPU devices (`/dev/vfio/*` on v5e and later, `/dev/accel*` on older TPUs), and
   reads the TPU type, such as `v5litepod-1`, from the VM's metadata server;
2. finds or installs a JDK, as the other scripts do;
3. downloads the `libtpu` wheel pinned in `pjrt/plugins.txt` from PyPI, once, checks it against
   its SHA-256, and takes the plugin, `libtpu.so`, out of it; `libtpu` needs nothing else (see
   [Platforms](platforms.md#google-cloud-tpus));
4. points `TENSORALG_PJRT_PLUGIN` at the plugin and runs `bin/harness`, named after the TPU,
   such as `tpu-v5litepod-1`.

The TPU measurements use a single-chip **v5e** TPU VM, `v5litepod-1`, with the v5e TPU VM
image, `v2-alpha-tpuv5-lite`.

### Setting up Google Cloud, once

1. A Google Cloud account with billing set up, and a project, such as `tensor-algebra`.
2. In the project, enable the **Cloud TPU API** and the **Compute Engine API** (APIs &
   Services → Library).
3. The `gcloud` command-line tool on your own machine (`brew install --cask google-cloud-sdk`
   on macOS), signed in and set to the project with `gcloud init`.
4. TPU quota in the zone you'll use: under IAM & Admin → Quotas, "TPU v5 lite pod cores per
   project per zone" must allow at least 1. Choose a zone that offers v5e, such as
   `us-west1-c` or `us-central1-a`.

### A session

From your own machine, with the bundle built (`sbt stage`):

```
ZONE=us-west1-c
gcloud compute tpus tpu-vm create tensor-algebra-tpu --zone=$ZONE \
  --accelerator-type=v5litepod-1 --version=v2-alpha-tpuv5-lite
gcloud compute tpus tpu-vm scp target/harness/tensor-algebra-harness-<commit>.tar.gz tensor-algebra-tpu: --zone=$ZONE
gcloud compute tpus tpu-vm ssh tensor-algebra-tpu --zone=$ZONE
```

On the TPU VM, inside `tmux`:

```
sudo apt update && sudo apt install -y python3-venv tmux ffmpeg
tar xzf tensor-algebra-harness-<commit>.tar.gz
tensor-algebra-harness-<commit>/env/tpu.sh --quick --out ~/results-quick
tensor-algebra-harness-<commit>/env/tpu.sh --out ~/results
```

Back on your own machine, copy the results back, then **delete** the TPU VM; a TPU VM is
charged for as long as it exists, and isn't stopped and restarted like an EC2 instance:

```
mkdir -p ~/tensor-algebra-results/tpu
gcloud compute tpus tpu-vm scp --recurse tensor-algebra-tpu:results ~/tensor-algebra-results/tpu --zone=$ZONE
gcloud compute tpus tpu-vm delete tensor-algebra-tpu --zone=$ZONE
```

Creating a TPU VM fails at once if the zone has no capacity for it at the time: try again
later, or another zone that offers v5e.

## In CI

The `harness` job in `.github/workflows/ci.yml` builds the bundle on every push and runs
`env/linux-cpu.sh --quick`, so that a broken bundle, script or results file shows up before
a GPU or TPU session finds it. Its results are uploaded as the `harness-results` artifact.

CI has no GPU or TPU. The same job runs `pjrt/native/check-plugin-wheels.sh`, which checks what
it can without them: that the CUDA lock files pin every package with hashes, and that each
plugin wheel from PyPI, the CUDA plugins and `libtpu`, downloads with its checksum and holds a
plugin exporting `GetPjrtApi`.

## Adding an environment

A new kind of machine gets a script in `harness/env/` that sets up what that machine needs,
such as a GPU plugin and its drivers, and then calls `bin/harness` with its own `--name`.
