# Measurements

Three examples, each measured on every machine with the [harness](harness.md):

- **Life**, phase 2's comparison, from here to [Running the harness](#running-the-harness);
- **the wave example**, from 3a.7, in [The wave example](#the-wave-example);
- **the reaction–diffusion example**, from 3b.4, in
  [The reaction–diffusion example](#the-reactiondiffusion-example).

Game of Life on a random 10,000 × 10,000 grid (100 million cells, seed 1, density 0.3), in
both versions, on both executors:

- **classic** is phase 1's `Life.program`, the walkthrough in [Life](examples/life.md): eight
  translations and the grid joined and summed into a code per cell, then an 18-entry rule
  table looked up with `gather`. `LifeMain` runs it once per generation.
- **loop** is `LifeLoop.loop`: a 3 × 3 `reduceWindow` sum, two comparisons and two
  `select`s, run as a `Loop`. On the PJRT executor, all the generations between two
  snapshots are one device execution, with the grid staying on the device.

Both versions give the same generations: within each executor, both runs end with the same
final-grid hash, and every machine ends with the same hashes as every other.

The macOS runs were taken by hand with `LifeMain`; the Linux, TPU and GPU runs with the
[harness](harness.md), which runs the same four commands after the whole test suite.

## Summary

The loop version's steady time per generation, on the PJRT executor, on each machine:

| Machine | PJRT plugin | Loop, per generation | Classic, per generation |
|---|---|---|---|
| NVIDIA GeForce RTX 5070 Ti, Windows (WSL2) | JAX's CUDA plugin | **1.1 ms** | 14.5 ms |
| Google Cloud TPU v5e | `libtpu` | 1.8 ms | 18.0 ms |
| NVIDIA L4 GPU, Google Cloud | JAX's CUDA plugin | 3.5 ms | 58.8 ms |
| EC2 c7i.4xlarge, Intel | XLA's CPU plugin | 7.5 ms | 152.8 ms |
| EC2 c7a.4xlarge, AMD | XLA's CPU plugin | 10.3 ms | 194.6 ms |
| Apple M3 Max, macOS | XLA's CPU plugin | 13.6 ms | 24.5 ms |

- **The results are the same everywhere:** every machine, on both executors and both
  versions, ends with the same grids, and the whole test suite passes on each.
- **On the PJRT executor, the loop version is the faster on every machine,** and by most
  where the device has memory of its own: on the GPU and the TPU it keeps the grid there, where the classic
  version copies it from the host and back every generation, and is 10 to 17 times faster
  for it.
- **Compiling is what a TPU costs:** seconds per program, against milliseconds on a CPU or
  GPU. It is paid once per program and size.
- **Life is byte arithmetic,** not the matrix arithmetic GPUs and TPUs are built for: these
  numbers compare the platforms on this program, not in general.

The CPU executor, on one thread, takes 1.1 to 4.0 seconds per generation for either version,
depending on the machine's single core.

## macOS, Apple M3 Max

Recorded 2026-12-14. JDK 27.0.1 (Oracle). The PJRT plugin is XLA's CPU plugin, built from XLA
commit `24504bf`.

| Executor | Program | Compile | Warm-up, per generation | Steady, per generation | Final grid |
|---|---|---|---|---|---|
| PJRT (CPU plugin) | classic | 68.5 ms | 30.8 ms (10 generations) | 24.5 ms (100 generations) | `b20e1765cadb8f4c` |
| PJRT (CPU plugin) | loop | 47.0 ms | 16.4 ms (10 generations) | 13.6 ms (100 generations) | `b20e1765cadb8f4c` |
| CPU executor | classic | 7.8 ms | 1,205 ms (2 generations) | 1,108 ms (20 generations) | `bf4fc3e7ec3c8f94` |
| CPU executor | loop | 30.0 ms | 1,747 ms (2 generations) | 1,411 ms (20 generations) | `bf4fc3e7ec3c8f94` |

The two executors' hashes differ only because their runs have different lengths: 110
generations on PJRT, 22 on the CPU executor, warm-up included.

- **Compile** is `compile` or `compileLoop`, including XLA's compilation on PJRT.
- **Warm-up** runs generations untimed before the timed run, on the same compiled program or
  loop, from the same starting grid; it pays for one-time start-up, such as XLA's first
  execution and the JVM's compiling of the kernels.
- **Steady** is the timed run's total time divided by its generations. A classic run times
  each generation; a loop run times each interval between snapshots, here one interval of
  all the generations, including copying the last grid to the host. Writing snapshot files
  isn't included in either.

### On the PJRT executor: the loop version takes about 44% less time

XLA's CPU backend fuses each version's module into a few loops over the grid, and the
loop version's is the simpler: nine shifted copies summed, two comparisons and two selects,
against the classic version's seventeen copies summed and a `gather` with a bounds check on
64-bit indices. Running the generations as one `while` per chunk saves a little more: at this
size, the rule run once per generation as a program is about 3% slower than the same rule
inside the `while`.

How `reduceWindow` is translated matters more than either. Written as one
`stablehlo.reduce_window`, the loop version took 36.5 ms per generation, about 49% slower
than the classic version: XLA's CPU backend computes `reduce_window` far more slowly than the
same sum written as shifted copies. So the translator writes windows of up to 32 positions as
shifted copies (`pad`s), stacked and reduced, and only larger windows as `reduce_window`.

### On the CPU executor: the loop version is about 27% slower

The CPU executor computes every node with its own tensor in a separate pass over memory, with
no fusion. The classic version makes two passes per generation, the 17-way sum and the
`gather`, with 190.7 MiB of intermediate tensors. The loop version makes five: the 9-way
window sum, two comparisons and two selects, with 476.8 MiB of intermediates. Its window sum
reads fewer views than the classic version's sum, but the three extra passes cost more than
that saves. Fusing element-wise operations, which would make the two versions' work about
equal, is a planner's job (see [Life](examples/life.md#the-big-run)).

Before the CPU executor's `compare` and `select` kernels were given loops specialized by
element type, they read every element through boxed values, and the loop version took
6,576 ms per generation, about six times the classic version's.

### Comparing the executors on macOS

XLA's CPU backend vectorizes and spreads its loops over several cores; the CPU executor runs
on one thread, and is the simple reference that other executors are checked against. The gap
between them, about 45 times for the classic version and 100 times for the loop version, says
how much a compiler like XLA gains, not how fast the library's design can be on one core.

### The macOS commands

```
export TENSORALG_PJRT_PLUGIN="$(pjrt/native/fetch-plugin.sh)"
sbt "examples/runMain bmaso.tensoralg.examples.life.LifeMain --size 10000 --program classic --executor pjrt --warmup 10 --generations 100 --every 100 --hash --out /tmp/life-a"
sbt "examples/runMain bmaso.tensoralg.examples.life.LifeMain --size 10000 --program loop --executor pjrt --warmup 10 --generations 100 --every 100 --hash --out /tmp/life-b"
sbt "examples/runMain bmaso.tensoralg.examples.life.LifeMain --size 10000 --program classic --executor cpu --warmup 2 --generations 20 --every 20 --hash --out /tmp/life-c"
sbt "examples/runMain bmaso.tensoralg.examples.life.LifeMain --size 10000 --program loop --executor cpu --warmup 2 --generations 20 --every 20 --hash --out /tmp/life-d"
```

## Linux x86-64, EC2

Recorded 2026-12-16 with the harness, from commit `4497f2a`, on two EC2 instances with 16
vCPUs and 32 GB each, Ubuntu 24.04.5 LTS (kernel 7.0.0-1021-aws, glibc 2.39) and Temurin JDK
25.0.5. The PJRT plugin is the Linux build of the same XLA commit, `24504bf`. On both, all
889 tests of the suite passed, none skipped.

### c7i.4xlarge: Intel Xeon Platinum 8488C (Sapphire Rapids)

8 physical cores, 2 threads each; AVX-512 and AMX.

| Executor | Program | Compile | Warm-up, per generation | Steady, per generation | Final grid |
|---|---|---|---|---|---|
| PJRT (CPU plugin) | classic | 90.0 ms | 155.7 ms (10 generations) | 152.8 ms (100 generations) | `b20e1765cadb8f4c` |
| PJRT (CPU plugin) | loop | 95.5 ms | 20.2 ms (10 generations) | 7.5 ms (100 generations) | `b20e1765cadb8f4c` |
| CPU executor | classic | 13.0 ms | 2,076 ms (2 generations) | 1,923 ms (20 generations) | `bf4fc3e7ec3c8f94` |
| CPU executor | loop | 53.3 ms | 3,057 ms (2 generations) | 2,512 ms (20 generations) | `bf4fc3e7ec3c8f94` |

### c7a.4xlarge: AMD EPYC 9R14 (Genoa)

16 physical cores, one thread each; AVX-512, no AMX.

| Executor | Program | Compile | Warm-up, per generation | Steady, per generation | Final grid |
|---|---|---|---|---|---|
| PJRT (CPU plugin) | classic | 93.8 ms | 199.4 ms (10 generations) | 194.6 ms (100 generations) | `b20e1765cadb8f4c` |
| PJRT (CPU plugin) | loop | 97.0 ms | 22.8 ms (10 generations) | 10.3 ms (100 generations) | `b20e1765cadb8f4c` |
| CPU executor | classic | 11.7 ms | 2,449 ms (2 generations) | 2,248 ms (20 generations) | `bf4fc3e7ec3c8f94` |
| CPU executor | loop | 42.2 ms | 3,051 ms (2 generations) | 2,597 ms (20 generations) | `bf4fc3e7ec3c8f94` |

## Google Cloud TPU v5e

Recorded 2026-12-18 with the harness, from commit `b63761f`, on a single-chip TPU v5e VM
(`v5litepod-1`) in `us-central1-a`, with the v5e TPU VM image: Ubuntu 22.04.5 LTS (kernel
6.8.0-1077-gcp, glibc 2.35), an AMD EPYC 7B13 host with 24 vCPUs and 47 GiB, and Temurin JDK
25.0.5. The PJRT plugin is Google's `libtpu` 0.0.55 (PJRT C API 0.120). All 903 tests of the
suite passed, none skipped, with the allowances for the TPU's emulated `F64` described in the
guide's "Differences between platforms".

| Executor | Program | Compile | Warm-up, per generation | Steady, per generation | Final grid |
|---|---|---|---|---|---|
| PJRT (TPU plugin) | classic | 3,411 ms | 21.7 ms (10 generations) | 18.0 ms (100 generations) | `b20e1765cadb8f4c` |
| PJRT (TPU plugin) | loop | 2,028 ms | 8.7 ms (10 generations) | 1.8 ms (100 generations) | `b20e1765cadb8f4c` |
| CPU executor | classic | 16.1 ms | 3,309 ms (2 generations) | 3,058 ms (20 generations) | `bf4fc3e7ec3c8f94` |
| CPU executor | loop | 62.3 ms | 3,647 ms (2 generations) | 3,133 ms (20 generations) | `bf4fc3e7ec3c8f94` |

The final grids are the same as on every other machine: the TPU computes exactly the same
generations as Apple silicon, Intel and AMD CPUs.

### The loop version keeps the grid on the TPU, and is ten times faster for it

At 1.8 ms per generation, the loop version on the TPU was the fastest run when it was
recorded, second now only to the RTX 5070 Ti's 1.1 ms: about seven and a half times the M3 Max's PJRT run and four times the c7i's. The classic version takes ten
times as long on the same TPU, 18.0 ms per generation, because it is run as phase 1 runs it:
each generation copies the 100 MB grid from the host to the TPU and the result back. The loop
version copies the grid once at the start and once at the end, and runs the 100 generations
between as one execution of a `while` on the TPU. On a machine whose device has memory of its
own, that is the whole difference.

The classic version isn't slow here the way it is on the Linux machines' CPU plugin, where
the likeliest cause is its `gather`: that points again to how XLA compiles it for x86, not to
the program itself.

### Compiling for a TPU is slow; running is fast

Compiling takes seconds on the TPU, against tens of milliseconds on a CPU: 3.4 s for the
classic program, 2.0 s for the loop. It is paid once per program and size. It matters for the
test suite, which compiles hundreds of small programs and runs each once: the suite took 29
minutes on the TPU, against under a minute on the M3 Max, and `PjrtDifferentialSpec`, which
compiles a new random program for nearly every case, took 19 of them. A TPU pays off for
programs compiled once and run many times on a lot of data, as the loop version is.

### The cells are bytes

Life's cells are `U8`, and TPUs are built around 32-bit and 16-bit (`bfloat16`) floating
point. XLA handles bytes correctly on a TPU, and fast enough here, but this isn't the work a
TPU is designed for; these numbers don't say how a TPU does on matrix arithmetic.

### The CPU executor on the TPU VM's host

The CPU executor runs on one thread of the host's CPU, an AMD EPYC 7B13 (Zen 3), the oldest
of the CPUs measured: the two versions take 2.2 (loop) to 2.8 (classic) times as long as on
the M3 Max, and 20 to 60% longer than on the EC2 instances.

## NVIDIA L4 GPU, Google Cloud

Recorded 2026-12-18 with the harness, from commit `e18d840` with the two fixes committed with
this section (below), on a `g2-standard-4` VM in `asia-east1-b`, the first zone with an L4
free that morning. The VM has one NVIDIA L4 (24 GB, driver 580.196.07) and an Intel Xeon host
at 2.20 GHz with 4 vCPUs and 16 GiB, on Google's Deep Learning VM image: Ubuntu 24.04.5 LTS
(kernel 7.0.0-1021-gcp, glibc 2.39), with Temurin JDK 25.0.5.1. The PJRT plugin is JAX's
`jax-cuda13-pjrt` 0.12.1 with NVIDIA's CUDA 13 libraries, from the lock file. All 903 tests of
the suite passed, none skipped, and with no allowances: the GPU's `F64` is IEEE 754 doubles,
exactly as on a CPU.

| Executor | Program | Compile | Warm-up, per generation | Steady, per generation | Final grid |
|---|---|---|---|---|---|
| PJRT (CUDA plugin) | classic | 153.0 ms | 68.9 ms (10 generations) | 58.8 ms (100 generations) | `b20e1765cadb8f4c` |
| PJRT (CUDA plugin) | loop | 181.9 ms | 24.3 ms (10 generations) | 3.5 ms (100 generations) | `b20e1765cadb8f4c` |
| CPU executor | classic | 23.1 ms | 4,110 ms (2 generations) | 3,697 ms (20 generations) | `bf4fc3e7ec3c8f94` |
| CPU executor | loop | 82.3 ms | 4,884 ms (2 generations) | 4,031 ms (20 generations) | `bf4fc3e7ec3c8f94` |

The final grids are the same as on every other machine.

### The loop version is 17 times faster than the classic version

On the GPU, the loop version takes 3.5 ms per generation, the third-fastest run after the
RTX 5070 Ti's 1.1 ms and the TPU's 1.8 ms: about twice the c7i's PJRT speed and four times the M3 Max's. The classic
version takes 58.8 ms, 17 times as long. As on the TPU, the classic version copies the 100 MB
grid to the device and the result back for every generation, while the loop version keeps
the grid on the GPU for all 100. Those copies are likely most of the classic version's time
here, though that hasn't been measured separately: at 1,000 × 1,000, in the quick run, with a
hundredth of the data to copy, the gap narrows to 4.3 ms against 0.8 ms, five times rather
than seventeen.

### Compiling is quick

Compiling takes 150 to 180 ms: a tenth (loop) to a twentieth (classic) of the TPU's time,
against tens of milliseconds on a CPU.
The whole test suite took 106 seconds, against 29 minutes on the TPU:
`PjrtDifferentialSpec`, the slowest suite, took 36 seconds.

### What the GPU found

The first run found one test failing, a case that the CPUs and the TPU had passed: `Min` of
0.0 and -0.0 in a `reduce` gave 0.0 instead of -0.0. The PJRT executor writes `Max` and `Min`
out with comparisons and selects, so that NaN wins and -0.0 is smaller than 0.0, and it broke
the tie between the two zeros with arithmetic (+0 + -0 is +0). XLA's GPU compiler doesn't keep
signed zeros through that arithmetic. The executor now reads the tie from the sign bit, through
a `bitcast_convert` to the integer of the same width, and the run above is from that version.

The other fix is to the harness's `env/nvidia.sh`. Newer NVIDIA drivers print "CUDA UMD
Version" in `nvidia-smi`'s banner where older ones print "CUDA Version", and the script now
reads either.

### The CPU executor on the GPU VM's host

The CPU executor runs on one thread of the host's Xeon, the slowest single core measured: the
two versions take 2.9 (loop) to 3.3 (classic) times as long as on the M3 Max, and 60 to 90%
longer than on the c7i.

## NVIDIA GeForce RTX 5070 Ti, Windows through WSL2

Recorded 2026-12-18 with the harness, from commit `86ff0f9`, on a desktop PC running Windows,
inside WSL2: Ubuntu 24.04.5 LTS (kernel 6.18.58.1-microsoft-standard-WSL2, glibc 2.39), with
Temurin JDK 25.0.5.1. The GPU is an NVIDIA GeForce RTX 5070 Ti (Blackwell, 16 GB), with the
Windows driver 610.88, which WSL2 shares with Linux; the host is an AMD Ryzen 9 9900X (Zen 5,
12 cores, 24 threads), with 31 GiB given to WSL2. The PJRT plugin is JAX's `jax-cuda13-pjrt`
0.12.1 with NVIDIA's CUDA 13 libraries, as on the L4. All 913 tests of the suite passed, none
skipped, with no allowances.

| Executor | Program | Compile | Warm-up, per generation | Steady, per generation | Final grid |
|---|---|---|---|---|---|
| PJRT (CUDA plugin) | classic | 71.4 ms | 28.3 ms (10 generations) | 14.5 ms (100 generations) | `b20e1765cadb8f4c` |
| PJRT (CUDA plugin) | loop | 76.0 ms | 10.6 ms (10 generations) | 1.1 ms (100 generations) | `b20e1765cadb8f4c` |
| CPU executor | classic | 12.7 ms | 1,472 ms (2 generations) | 1,354 ms (20 generations) | `bf4fc3e7ec3c8f94` |
| CPU executor | loop | 42.7 ms | 1,929 ms (2 generations) | 1,641 ms (20 generations) | `bf4fc3e7ec3c8f94` |

The final grids are the same as on every other machine.

### The fastest run of all

At 1.1 ms per generation, about 90 billion cell updates a second, the loop version on the
5070 Ti is the fastest run measured: 1.6 times the TPU v5e's speed, 3.2 times the L4's, and 12
times the M3 Max's CPU plugin. The classic version takes 14.5 ms, 13 times as long, for the
same reason as on the L4 and the TPU: it copies the 100 MB grid to the GPU and back every
generation. Even so, it is faster here than on any other machine, the TPU included; the
copies cost a quarter of what they did on the L4 VM, as a desktop's GPU has a faster
connection to its host than a cloud VM's.

The L4 is a data-centre GPU built for low power, and the 5070 Ti a desktop one with several
times its memory bandwidth, which is what Life's byte arithmetic needs; the gap says more
about that than about either GPU's arithmetic. Compiling takes 70 to 80 ms, half the L4 VM's
time, and the whole test suite 64 seconds.

### WSL2 costs nothing measurable

The run is inside WSL2, Windows' Linux virtual machine, with the GPU reached through
Windows' driver. Nothing in the numbers shows a cost for that: the GPU runs are the fastest
measured, and the CPU executor's are close to the M3 Max's.

### The CPU executor on a Zen 5 core

The CPU executor runs on one thread of the Ryzen 9 9900X, the second-fastest core measured
after the M3 Max's: both versions take 16% (loop) to 22% (classic) longer than on the M3 Max,
and 30 to 35% less time than on the c7i.

## Across the machines

Steady time per generation:

| Executor | Program | macOS, M3 Max | c7i (Intel) | c7a (AMD) | TPU v5e | NVIDIA L4 | RTX 5070 Ti |
|---|---|---|---|---|---|---|---|
| PJRT | classic | 24.5 ms | 152.8 ms | 194.6 ms | 18.0 ms | 58.8 ms | 14.5 ms |
| PJRT | loop | 13.6 ms | 7.5 ms | 10.3 ms | 1.8 ms | 3.5 ms | **1.1 ms** |
| CPU executor | classic | 1,108 ms | 1,923 ms | 2,248 ms | 3,058 ms | 3,697 ms | 1,354 ms |
| CPU executor | loop | 1,411 ms | 2,512 ms | 2,597 ms | 3,133 ms | 4,031 ms | 1,641 ms |

PJRT runs on the CPU plugin on the first three machines, on the TPU through `libtpu`, and on
the two GPUs through JAX's CUDA plugin. The CPU executor runs on one thread of each machine's
CPU; on the TPU and GPU machines, that is their hosts'.

### On x86, the classic version is very slow on the PJRT executor

On both Linux instances the loop version takes about 95% less time than the classic version:
about 20 times faster, against 1.8 times on the M3 Max. The loop version is the fastest of
any run on the Linux machines, while the classic version is six to eight times slower there
than on the Mac. Its times are steady from generation to generation (144 to 160 ms on the
c7i, 186 to 201 ms on the c7a), and CI's quick run, on another Intel Xeon, shows the same
pattern at 1,000 × 1,000: 3.1 ms per generation against 0.6 ms.

Since it happens on both Intel and AMD, the cause is in how XLA compiles the classic module
for x86, not in either processor. The likeliest part is its `gather`, which looks up 64-bit
indices in the 18-entry rule table, where the loop version has only comparisons and
selects; that hasn't been confirmed.

### The c7a is a little slower than the c7i

The c7a is slower in all four runs, despite having 16 physical cores to the c7i's 8. On the
CPU executor, which runs on one thread, its core is 3% (loop) to 17% (classic) slower for
these kernels; on the PJRT executor, the extra cores don't make up for that.

### The CPU executor

The loop version is slower than the classic version on every machine: by 27% on the M3 Max,
31% on the c7i and 16% on the c7a, for the reasons given above. The M3 Max's single core is
the fastest of the three: both versions take 40 to 45% less time on it than on the c7i.

### Running the harness

The Linux rows come from the harness's `results.md`, unchanged (see [harness](harness.md)):

```
sbt stage
# on the instance, after copying the bundle across:
tensor-algebra-harness-<commit>/env/linux-cpu.sh --name c7i.4xlarge --out ~/results
```

## The wave example

The wave example's leapfrog step (see `WaveModel`), timed by the harness's wave entry with
`WaveBench`, which keeps the state on the device and copies it to the host once, at the end:

- **the double slit's whole step:** damping, walls, the absorbing border and the plane-wave
  source, all from positions, in one `map` of a 3 × 3 block; 8192 × 8192 (67 million
  cells), 50 steps of warm-up and 1,000 timed on PJRT, 5 and 50 on the CPU executor;
- **the stencil, three ways:** the step without damping or sources, written as one `map`
  with a 3 × 3 block, as ten operands (a window sum, four translations and coordinate
  grids), and as windows multiplied by the weights and reduced before a `map`; 8192 × 8192
  on PJRT, 4096 × 4096 on the CPU executor;
- **the check:** every scenario at 1024 × 1024, 500 steps from rest, on both executors.

**Cells a second** is the grid's cells divided by the time per step. **Nominal bandwidth**
counts 12 bytes a cell a step, for reading the heights and the previous heights and writing
the next ones: a rough guide to how close a run comes to the memory's speed, since what it
really reads depends on how well the window's reads hit the caches.

Every run ends with statistics of the final state: the energy, the sum of the heights and the
largest height. Within each machine, the two executors' checks agree, and the stencils agree
with each other; every machine's runs agree with the macOS runs below, within 1e-3 for the
energy and the peak and 1e-2 for the sum (see [harness](harness.md#the-entries)).

### macOS, Apple M3 Max

Recorded 2026-12-21 with the harness, from commit `b7e7422`: 16 cores, 48 GiB, macOS 26.3.1,
Oracle JDK 27.0.1, XLA's CPU plugin. All 1,343 tests of the suite passed.

| Executor | Run | Size | Compile | Warm-up, per step | Steady, per step | Cells a second | Nominal bandwidth |
|---|---|---|---|---|---|---|---|
| PJRT (CPU plugin) | double-slit | 8192 × 8192 | 607.3 ms | 19.5 ms (50 steps) | 17.3 ms (1000 steps) | 3,870 M | 46.44 GB/s |
| PJRT (CPU plugin) | stencil: one map with a block | 8192 × 8192 | 31.8 ms | 18.0 ms (50 steps) | 15.8 ms (1000 steps) | 4,238 M | 50.86 GB/s |
| PJRT (CPU plugin) | stencil: ten operands | 8192 × 8192 | 68.1 ms | 22.3 ms (50 steps) | 21.0 ms (1000 steps) | 3,190 M | 38.28 GB/s |
| PJRT (CPU plugin) | stencil: windows reduced, then a map | 8192 × 8192 | 49.9 ms | 71.2 ms (50 steps) | 69.5 ms (1000 steps) | 966 M | 11.59 GB/s |
| CPU executor | double-slit | 8192 × 8192 | 21.5 ms | 1,284 ms (5 steps) | 1,398 ms (50 steps) | 48.0 M | 0.58 GB/s |
| CPU executor | stencil: one map with a block | 4096 × 4096 | 20.1 ms | 116.0 ms (2 steps) | 73.5 ms (20 steps) | 228 M | 2.74 GB/s |
| CPU executor | stencil: ten operands | 4096 × 4096 | 21.9 ms | 247.1 ms (2 steps) | 168.8 ms (20 steps) | 99.4 M | 1.19 GB/s |
| CPU executor | stencil: windows reduced, then a map | 4096 × 4096 | 18.2 ms | 408.7 ms (2 steps) | 284.6 ms (20 steps) | 58.9 M | 0.71 GB/s |

| Check, 1024 × 1024, 500 steps | Executor | Energy | Sum | Peak |
|---|---|---|---|---|
| raindrops | PJRT (CPU plugin) | 2.927431e+01 | +1.222061e+03 | 0.593800 |
| two-sources | PJRT (CPU plugin) | 1.112324e+02 | +8.610011e+02 | 0.768843 |
| double-slit | PJRT (CPU plugin) | 5.718720e+02 | -2.115336e+03 | 0.619741 |
| raindrops | CPU executor | 2.927430e+01 | +1.222305e+03 | 0.593800 |
| two-sources | CPU executor | 1.112324e+02 | +8.610221e+02 | 0.768843 |
| double-slit | CPU executor | 5.718718e+02 | -2.115108e+03 | 0.619740 |

**The block is the fastest way to write the stencil.** On PJRT, ten operands take 1.3 times
as long and reduced windows 4.4 times; on the CPU executor, 2.3 and 3.9 times. Timed as
programs that copy the grids to the device and back each step (`MapTiming stencil`), the
three took 166, 172 and 222 ms on this Mac: the copies hid most of the difference.

**The rest of the step is nearly free.** The double slit's whole step, with damping, walls,
the absorbing border and a source computed from positions, takes 17.3 ms on PJRT against the
bare stencil's 15.8: about 10% more for everything the scenario adds, since it's all in the
same pass over memory.

**PJRT is about 80 times faster than the CPU executor** on the whole step: 17.3 ms against
1,398 ms. The CPU executor is the reference, not the fast path.

**The executors agree:** in the check, their energies and peaks are within 2e-6 of each
other, and their sums within 3e-4. The same runs on Linux x86-64, in the development
container, give the same statistics to every printed digit.

**Floating point.** The ulp suite's worst cases are as the guide gives them: at most 1 ulp in
`F32` (for `pow`) and 2 in `F64` (for `tanh`). The subnormal suite finds that every operation
handles subnormal values except `pow`, which flushes some, as the CPU plugin's rules say.

### NVIDIA L4 on Google Cloud

Recorded 2026-12-21 with the harness's wave entry, from commit `67df473` (the wave code is the
same as `b7e7422`'s): a `g2-standard-4` (4 vCPUs of an Intel Xeon at 2.2 GHz, 16 GiB) with an
NVIDIA L4 (23 GiB, driver 580.196.07), Ubuntu 24.04, JAX's CUDA 13 plugin. The suites passed,
1,335 tests, with the 9 video tests skipped for want of ffmpeg.

| Executor | Run | Size | Compile | Warm-up, per step | Steady, per step | Cells a second | Nominal bandwidth |
|---|---|---|---|---|---|---|---|
| PJRT (CUDA plugin) | double-slit | 8192 × 8192 | 1,675 ms | 19.0 ms (50 steps) | 8.55 ms (1000 steps) | 7,849 M | 94.19 GB/s |
| PJRT (CUDA plugin) | stencil: one map with a block | 8192 × 8192 | 167.6 ms | 19.0 ms (50 steps) | 8.57 ms (1000 steps) | 7,834 M | 94.01 GB/s |
| PJRT (CUDA plugin) | stencil: ten operands | 8192 × 8192 | 352.1 ms | 19.0 ms (50 steps) | 8.58 ms (1000 steps) | 7,826 M | 93.91 GB/s |
| PJRT (CUDA plugin) | stencil: windows reduced, then a map | 8192 × 8192 | 187.1 ms | 19.0 ms (50 steps) | 8.55 ms (1000 steps) | 7,849 M | 94.19 GB/s |
| CPU executor | double-slit | 8192 × 8192 | 59.8 ms | 3,775 ms (5 steps) | 3,916 ms (50 steps) | 17.1 M | 0.21 GB/s |
| CPU executor | stencil: one map with a block | 4096 × 4096 | 74.5 ms | 567.9 ms (2 steps) | 347.2 ms (20 steps) | 48.3 M | 0.58 GB/s |
| CPU executor | stencil: ten operands | 4096 × 4096 | 59.9 ms | 1,006 ms (2 steps) | 679.4 ms (20 steps) | 24.7 M | 0.30 GB/s |
| CPU executor | stencil: windows reduced, then a map | 4096 × 4096 | 59.9 ms | 2,241 ms (2 steps) | 1,641 ms (20 steps) | 10.2 M | 0.12 GB/s |

**On the GPU, how the stencil is written doesn't matter.** All three ways, and the whole
double-slit step, take 8.55 to 8.58 ms: XLA makes each of them one pass over memory, and the
L4 runs out of memory speed long before arithmetic. That is twice as fast as the CPU plugin on
the M3 Max, and about 460 times the CPU executor on the VM's host.

**The check agrees** with the CPU executor's, and with macOS's, within 3e-7 in the energy and
2e-4 in the sum. **Floating point:** every `F32` function within 0 ulps, every `F64` one within
1; `pow` is the only operation that mishandles subnormal values, as on the CPU plugin, which
narrowed the CUDA rules from every operation to `pow` alone.

### TPU v5e on Google Cloud

Recorded 2026-12-22 with the harness's wave entry, from commit `db8b9c8`: a `v5litepod-1` TPU
VM (24 cores of an AMD EPYC 7B13, 47 GiB), Ubuntu 22.04, Google's `libtpu`. All 1,352 tests of
the suite passed, under the TPU's measured floating-point rules (below).

| Executor | Run | Size | Compile | Warm-up, per step | Steady, per step | Cells a second | Nominal bandwidth |
|---|---|---|---|---|---|---|---|
| PJRT (TPU plugin) | double-slit | 8192 × 8192 | 1,763 ms | 8.10 ms (50 steps) | 6.05 ms (1000 steps) | 11,083 M | 133.00 GB/s |
| PJRT (TPU plugin) | stencil: one map with a block | 8192 × 8192 | 505.8 ms | 8.12 ms (50 steps) | 6.06 ms (1000 steps) | 11,070 M | 132.84 GB/s |
| PJRT (TPU plugin) | stencil: ten operands | 8192 × 8192 | 634.3 ms | 8.08 ms (50 steps) | 6.08 ms (1000 steps) | 11,042 M | 132.51 GB/s |
| PJRT (TPU plugin) | stencil: windows reduced, then a map | 8192 × 8192 | 604.1 ms | 23.5 ms (50 steps) | 21.4 ms (1000 steps) | 3,131 M | 37.57 GB/s |
| CPU executor | double-slit | 8192 × 8192 | 44.6 ms | 2,423 ms (5 steps) | 2,637 ms (50 steps) | 25.4 M | 0.31 GB/s |
| CPU executor | stencil: one map with a block | 4096 × 4096 | 42.6 ms | 235.2 ms (2 steps) | 136.7 ms (20 steps) | 123 M | 1.47 GB/s |
| CPU executor | stencil: ten operands | 4096 × 4096 | 45.6 ms | 537.7 ms (2 steps) | 529.2 ms (20 steps) | 31.7 M | 0.38 GB/s |
| CPU executor | stencil: windows reduced, then a map | 4096 × 4096 | 41.3 ms | 995.6 ms (2 steps) | 763.1 ms (20 steps) | 22.0 M | 0.26 GB/s |

**The fastest of the machines so far:** 6.05 ms for the double slit's whole step, 11 billion
cells a second, against the L4's 8.55 ms and the M3 Max's 17.3 ms. As on the L4, the block and
ten operands take the same time; unlike it, reducing windows first takes 3.5 times as long.

**The check agrees** with the CPU executor's, and with macOS's, within 4e-6 in the energy and
the peak and 3e-4 in the sum.

**Floating point.** The suites measure, and the TPU's rules in `PlatformRules` now say:

- **`F32` functions are exact** over every sweep, within 0 ulps of the correctly rounded
  results, and `pow` is the only `F32` operation that mishandles subnormal values.
- **`F64` is emulated with pairs of `F32`s,** and keeps `F32`'s range. `abs` of 10³⁹ is
  infinite; 10⁻⁴⁰ comes back as 9.99995 × 10⁻⁴¹, with only `F32`'s subnormal precision; and
  10⁻¹⁰⁰ comes back as 0. `exp(100.0)` is infinite.
- **`F64` functions are within 8 or 9 ulps** (`log`, `sin`, `cos`, `tanh`, `pow`): about 48
  bits of precision rather than 53. `exp` is too, except near the bottom of the range, where
  the pair's lower half underflows and precision drops to `F32`'s (worst at `exp(-87.25)`,
  about 1.3 × 10⁻³⁸). The tests check `F64` results within 10⁻¹² of their size.

The first TPU session, from commit `67df473`, failed 18 tests, all of them new since phase 2 and
none of them a bug in the library: 16 were the `F64` range, then undescribed, and two compiled
so many programs that they ran past munit's 30-second limit.

### NVIDIA GeForce RTX 5070 Ti, Windows through WSL2

Recorded 2026-12-21 with the harness, from commit `db8b9c8`, on the same desktop PC as phase
2's run (an AMD Ryzen 9 9900X, 31 GiB given to WSL2, Ubuntu 24.04.5, Windows driver 610.88,
JAX's CUDA 13 plugin). All 1,352 tests of the suite passed, none skipped, in 2 minutes 19
seconds. The run included Life, whose final grids are again the same as every machine's.

| Executor | Run | Size | Compile | Warm-up, per step | Steady, per step | Cells a second | Nominal bandwidth |
|---|---|---|---|---|---|---|---|
| PJRT (CUDA plugin) | double-slit | 8192 × 8192 | 647.1 ms | 11.6 ms (50 steps) | 3.01 ms (1000 steps) | 22,315 M | 267.78 GB/s |
| PJRT (CUDA plugin) | stencil: one map with a block | 8192 × 8192 | 60.7 ms | 8.89 ms (50 steps) | 2.88 ms (1000 steps) | 23,293 M | 279.52 GB/s |
| PJRT (CUDA plugin) | stencil: ten operands | 8192 × 8192 | 113.0 ms | 8.94 ms (50 steps) | 3.00 ms (1000 steps) | 22,383 M | 268.60 GB/s |
| PJRT (CUDA plugin) | stencil: windows reduced, then a map | 8192 × 8192 | 81.8 ms | 9.55 ms (50 steps) | 3.13 ms (1000 steps) | 21,459 M | 257.50 GB/s |
| CPU executor | double-slit | 8192 × 8192 | 31.0 ms | 1,192 ms (5 steps) | 1,168 ms (50 steps) | 57.4 M | 0.69 GB/s |
| CPU executor | stencil: one map with a block | 4096 × 4096 | 24.3 ms | 185.5 ms (2 steps) | 142.7 ms (20 steps) | 118 M | 1.41 GB/s |
| CPU executor | stencil: ten operands | 4096 × 4096 | 29.8 ms | 350.1 ms (2 steps) | 256.9 ms (20 steps) | 65.3 M | 0.78 GB/s |
| CPU executor | stencil: windows reduced, then a map | 4096 × 4096 | 22.3 ms | 737.1 ms (2 steps) | 595.9 ms (20 steps) | 28.2 M | 0.34 GB/s |

**The fastest machine again:** 3.01 ms for the double slit's whole step, 22 billion cells a
second: twice the TPU v5e's speed, 2.8 times the L4's and 5.7 times the M3 Max's CPU plugin,
and about 390 times the CPU executor on the same PC. Its nominal bandwidth, 268 GB/s, is 2.8
times the L4's, close to the 3.2 times of Life's loop version.

**The formulations nearly tie, with the block ahead:** 2.88 ms, against 3.00 for ten operands
and 3.13 for reduced windows, 4% and 9% slower. As on the L4, the GPU's memory sets the pace.

**The check agrees** with macOS's, its statistics the same as the L4's to every printed digit:
the same CUDA plugin computes the same results on two GPUs. **Floating point,** also as on the
L4: every `F32` function within 0 ulps, every `F64` one within 1, `pow` the only operation that
mishandles subnormal values, and `F64` with its full range, from 10⁻³¹⁰ to 10³⁰⁰.

### EC2 c7a.4xlarge, AMD

Recorded 2026-12-22 with the harness's wave entry, from commit `db8b9c8`, on a c7a.4xlarge in
us-west-2: 16 vCPUs of an AMD EPYC 9R14 (Genoa, one thread per core), 31 GiB, Ubuntu 24.04.5,
Temurin JDK 25.0.5.1, XLA's CPU plugin. All 1,352 tests of the suite passed, none skipped.

| Executor | Run | Size | Compile | Warm-up, per step | Steady, per step | Cells a second | Nominal bandwidth |
|---|---|---|---|---|---|---|---|
| PJRT (CPU plugin) | double-slit | 8192 × 8192 | 1,075 ms | 34.9 ms (50 steps) | 27.3 ms (1000 steps) | 2,457 M | 29.49 GB/s |
| PJRT (CPU plugin) | stencil: one map with a block | 8192 × 8192 | 57.5 ms | 33.4 ms (50 steps) | 23.9 ms (1000 steps) | 2,810 M | 33.72 GB/s |
| PJRT (CPU plugin) | stencil: ten operands | 8192 × 8192 | 97.9 ms | 40.7 ms (50 steps) | 34.6 ms (1000 steps) | 1,939 M | 23.27 GB/s |
| PJRT (CPU plugin) | stencil: windows reduced, then a map | 8192 × 8192 | 113.6 ms | 147.3 ms (50 steps) | 136.0 ms (1000 steps) | 493 M | 5.92 GB/s |
| CPU executor | double-slit | 8192 × 8192 | 36.0 ms | 2,006 ms (5 steps) | 2,060 ms (50 steps) | 32.6 M | 0.39 GB/s |
| CPU executor | stencil: one map with a block | 4096 × 4096 | 30.3 ms | 294.1 ms (2 steps) | 206.7 ms (20 steps) | 81.2 M | 0.97 GB/s |
| CPU executor | stencil: ten operands | 4096 × 4096 | 32.5 ms | 547.4 ms (2 steps) | 423.2 ms (20 steps) | 39.6 M | 0.48 GB/s |
| CPU executor | stencil: windows reduced, then a map | 4096 × 4096 | 30.5 ms | 1,135 ms (2 steps) | 964.7 ms (20 steps) | 17.4 M | 0.21 GB/s |

**On a CPU, how the stencil is written matters most.** On PJRT, ten operands take 1.45 times
as long as the block and reduced windows 5.7 times, the largest gap for reduced windows on any
machine; the M3 Max's were 1.3 and 4.4 times. The whole double-slit step takes 27.3 ms, 1.6 times the M3 Max's, and
75 times faster than the CPU executor on the same machine.

**The check's statistics are the M3 Max's,** on both executors, to every printed digit: XLA's
CPU plugin computes the same results on AMD x86-64 as on Apple's ARM. **Floating point:**
`F32` functions within 0 ulps and `F64` ones within 1, as on the Linux CPU plugin before, and
`pow` the only operation that mishandles subnormal values.

### EC2 c7i.4xlarge, Intel

Recorded 2026-12-22 with the harness's wave entry, from commit `db8b9c8`, on a c7i.4xlarge in
us-west-2: 16 vCPUs (8 cores, two threads each) of an Intel Xeon Platinum 8488C (Sapphire
Rapids), 31 GiB, Ubuntu 24.04.5, Temurin JDK 25.0.5.1, XLA's CPU plugin. All 1,352 tests of the
suite passed, none skipped.

| Executor | Run | Size | Compile | Warm-up, per step | Steady, per step | Cells a second | Nominal bandwidth |
|---|---|---|---|---|---|---|---|
| PJRT (CPU plugin) | double-slit | 8192 × 8192 | 938.9 ms | 35.6 ms (50 steps) | 29.0 ms (1000 steps) | 2,313 M | 27.75 GB/s |
| PJRT (CPU plugin) | stencil: one map with a block | 8192 × 8192 | 62.7 ms | 37.1 ms (50 steps) | 31.0 ms (1000 steps) | 2,162 M | 25.94 GB/s |
| PJRT (CPU plugin) | stencil: ten operands | 8192 × 8192 | 139.1 ms | 57.1 ms (50 steps) | 49.8 ms (1000 steps) | 1,347 M | 16.17 GB/s |
| PJRT (CPU plugin) | stencil: windows reduced, then a map | 8192 × 8192 | 110.7 ms | 152.8 ms (50 steps) | 144.1 ms (1000 steps) | 466 M | 5.59 GB/s |
| CPU executor | double-slit | 8192 × 8192 | 37.5 ms | 1,908 ms (5 steps) | 1,964 ms (50 steps) | 34.2 M | 0.41 GB/s |
| CPU executor | stencil: one map with a block | 4096 × 4096 | 34.3 ms | 287.1 ms (2 steps) | 197.5 ms (20 steps) | 84.9 M | 1.02 GB/s |
| CPU executor | stencil: ten operands | 4096 × 4096 | 38.8 ms | 526.1 ms (2 steps) | 376.3 ms (20 steps) | 44.6 M | 0.54 GB/s |
| CPU executor | stencil: windows reduced, then a map | 4096 × 4096 | 40.5 ms | 1,163 ms (2 steps) | 991.8 ms (20 steps) | 16.9 M | 0.20 GB/s |

**Ten operands cost the most here:** 1.6 times the block's time, the largest gap for ten
operands on any machine, and reduced windows 4.6 times. **The whole double-slit step is
faster than the bare stencil,** 29.0 ms against 31.0, the only machine where it is: the two
loops are different programs, and XLA compiles the double slit's a little better for this
processor. It is 1.7 times the M3 Max's time, a little behind the c7a's 27.3 ms, and 68 times
the CPU executor's 1.96 s.

**The check's statistics are again the M3 Max's to every printed digit,** on both executors,
and floating point is as on the c7a: `F32` functions within 0 ulps, `F64` ones within 1, and
`pow` the only operation that mishandles subnormal values.

### The waves across the machines

The double slit's whole step and the three stencils on PJRT, 8192 × 8192, per step, with the
state on the device:

| Machine | Plugin | Double slit | Stencil: block | Ten operands | Reduced windows |
|---|---|---|---|---|---|
| Apple M3 Max | CPU | 17.3 ms | 15.8 ms | 21.0 ms | 69.5 ms |
| NVIDIA L4 | CUDA | 8.55 ms | 8.57 ms | 8.58 ms | 8.55 ms |
| TPU v5e | TPU | 6.05 ms | 6.06 ms | 6.08 ms | 21.4 ms |
| RTX 5070 Ti | CUDA | 3.01 ms | 2.88 ms | 3.00 ms | 3.13 ms |
| EC2 c7a.4xlarge (AMD) | CPU | 27.3 ms | 23.9 ms | 34.6 ms | 136.0 ms |
| EC2 c7i.4xlarge (Intel) | CPU | 29.0 ms | 31.0 ms | 49.8 ms | 144.1 ms |

**One map with a block is never slower** than the alternatives on any machine. On CPUs it is
much faster: ten operands take 1.3 to 1.6 times as long, and reduced windows 4.4 to 5.7 times.
On GPUs, whose memory sets the pace, the three nearly tie; on the TPU, reduced windows take
3.5 times as long.

**The rest of the step is nearly free.** The double slit's whole step, with its walls,
borders, damping and source, costs at most 14% more than the bare stencil (on the c7a), and on
the c7i it is even a little faster.

**Every machine's statistics agree** with macOS's within the check's tolerances, the energies
within 4e-6. The CPU plugin's are the same to every printed digit on ARM, Intel and AMD, and
the CUDA plugin's the same on both GPUs.

## The reaction–diffusion example

The reaction–diffusion example's step (see `ReactionModel`): forward Euler on two fields,
each diffusing by the 9-point Laplacian on a torus, as two `map`s, one per field. The
harness's reaction entry times it with `ReactionBench`, which keeps the state on the device
and copies it to the host once, at the end:

- **each scenario's step:** coral (Gray–Scott with constant rates), Pearson's map (its rates
  formulas of position) and spirals (predator–prey, with a division); 8192 × 8192 (67 million
  cells), 50 steps of warm-up and 1,000 timed, on PJRT;
- **coral's step taken apart, five ways** (`ReactionVariants`): the full step, each field's
  `map` alone, and diffusion alone with windows that wrap around and with 0 beyond the edges;
  8192 × 8192 on PJRT, 2048 × 2048 with 2 and 20 steps on the CPU executor. The variants run
  from the uniform state, since with one field held fixed coral's patches grow without bound;
- **the check:** every scenario at 512 × 512, 500 steps from its seeded start, on both
  executors.

**Cells a second** is the grid's cells divided by the time per step. **Nominal bandwidth**
counts 16 bytes a cell a step, both fields read and written, or 12 for a variant that updates
one field.

Every run ends with eight statistics of its final state, each field's mean, variance, minimum
and maximum, and every run must stay physical. The check's statistics must agree between the
executors and with macOS's below, within 1e-6 of the larger (or of 1) for the means and 1e-5
for the rest (see [harness](harness.md#the-entries)). The timed runs aren't compared: after
a thousand steps, pattern formation has amplified rounding into different details.

### macOS, Apple M3 Max

Recorded 2026-12-24 with the harness's reaction entry, built from the 3b.4 work before its
first commit, which holds the same code: 16 cores, 48 GiB, macOS 26.3.1, Oracle JDK 27.0.1,
XLA's CPU plugin. All 1,443 tests of the suite passed, and the entry found no problems.

| Executor | Run | Size | Compile | Warm-up, per step | Steady, per step | Cells a second | Nominal bandwidth |
|---|---|---|---|---|---|---|---|
| PJRT (CPU plugin) | coral | 8192 × 8192 | 43.5 ms | 49.7 ms (50 steps) | 46.1 ms (1000 steps) | 1,456 M | 23.30 GB/s |
| PJRT (CPU plugin) | pearson-map | 8192 × 8192 | 45.3 ms | 48.8 ms (50 steps) | 46.7 ms (1000 steps) | 1,436 M | 22.97 GB/s |
| PJRT (CPU plugin) | spirals | 8192 × 8192 | 43.8 ms | 52.9 ms (50 steps) | 51.5 ms (1000 steps) | 1,304 M | 20.87 GB/s |

| Executor | Coral's step | Size | Steady, per step | Of the full step | Cells a second |
|---|---|---|---|---|---|
| PJRT (CPU plugin) | the full step, both maps | 8192 × 8192 | 52.5 ms (1000 steps) | 100% | 1,278 M |
| PJRT (CPU plugin) | u's map alone | 8192 × 8192 | 27.9 ms (1000 steps) | 53% | 2,403 M |
| PJRT (CPU plugin) | v's map alone | 8192 × 8192 | 28.6 ms (1000 steps) | 54% | 2,347 M |
| PJRT (CPU plugin) | diffusion alone, wrapping around | 8192 × 8192 | 45.4 ms (1000 steps) | 86% | 1,479 M |
| PJRT (CPU plugin) | diffusion alone, 0 beyond the edges | 8192 × 8192 | 20.0 ms (1000 steps) | 38% | 3,357 M |
| CPU executor | the full step, both maps | 2048 × 2048 | 40.5 ms (20 steps) | 100% | 104 M |
| CPU executor | u's map alone | 2048 × 2048 | 22.1 ms (20 steps) | 55% | 190 M |
| CPU executor | v's map alone | 2048 × 2048 | 21.2 ms (20 steps) | 52% | 198 M |
| CPU executor | diffusion alone, wrapping around | 2048 × 2048 | 30.5 ms (20 steps) | 75% | 137 M |
| CPU executor | diffusion alone, 0 beyond the edges | 2048 × 2048 | 29.7 ms (20 steps) | 73% | 141 M |

| Check, 512 × 512, 500 steps | Executor | u mean | u variance | v mean | v variance | v max |
|---|---|---|---|---|---|---|
| coral | PJRT (CPU plugin) | 0.97522035 | 1.190585e-02 | 0.01172635 | 3.309876e-03 | 0.421377 |
| pearson-map | PJRT (CPU plugin) | 0.82397863 | 7.527370e-02 | 0.07649283 | 1.799338e-02 | 0.548272 |
| spirals | PJRT (CPU plugin) | 0.45712610 | 1.206259e-01 | 0.36566106 | 6.631131e-02 | 1.136108 |
| coral | CPU executor | 0.97522036 | 1.190585e-02 | 0.01172635 | 3.309875e-03 | 0.421377 |
| pearson-map | CPU executor | 0.82397864 | 7.527371e-02 | 0.07649283 | 1.799338e-02 | 0.548273 |
| spirals | CPU executor | 0.45712610 | 1.206259e-01 | 0.36566103 | 6.631131e-02 | 1.136108 |

**The scenarios cost about the same.** Pearson's map, whose feed and kill rates are formulas
of each cell's position, takes 1% longer than coral, with its constant rates; the spirals'
predator–prey reaction, with a division, 12% longer.

**The two `map`s cost the sum of their parts.** Each field's `map` alone takes 52 to 55% of
the full step, on both executors: XLA runs them as two passes over memory, sharing nothing,
just as the CPU executor does. A `map` with several outputs, reading each neighbourhood once,
could save up to half the step.

**Wrapping around is nearly free on the CPU executor, and costly on PJRT.** Diffusion alone
on the torus takes 3% longer than with 0 beyond the edges on the CPU executor, where each
wrapped window element is a view; on PJRT it takes 2.3 times as long. Each wrapped window
element is a join of two slices of the grid, and XLA's CPU plugin doesn't fuse the nine
joins into the stencil's pass as it fuses the filled windows' translations. Building a
wrapped border around the grid once, and taking ordinary windows inside it, would cost one
join per step instead of nine; that's for a later phase.

**The variants vary from run to run.** An earlier run of the same entry, the day before, took
45.7 ms for the full step (against 52.5 ms here) and 25.0 and 23.6 ms for each field's `map`
alone, while its scenario runs took within 1% of these. The shares of the full step agree
within 2 points between the runs.

**PJRT is about 14 times faster than the CPU executor,** per cell: 1,456 million cells a
second for coral's step, against 104 million.

**The executors agree:** in the check, their means are within 3e-8 of each other, and the
rest within 2.4e-7. The CPU executor's statistics are the same to every printed digit in
the development container, on x86-64 Linux.

### NVIDIA L4 on Google Cloud

Recorded 2026-12-24 with the harness's reaction entry, from commit `0231eb9`: a
`g2-standard-4` in asia-east1-b (4 vCPUs of an Intel Xeon at 2.2 GHz, 16 GiB) with an NVIDIA
L4 (23 GiB, driver 580.196.07), Ubuntu 24.04.5, JAX's CUDA 13 plugin. All 1,443 tests of the
suite passed, and the entry found no problems.

| Executor | Run | Size | Compile | Warm-up, per step | Steady, per step | Cells a second | Nominal bandwidth |
|---|---|---|---|---|---|---|---|
| PJRT (CUDA plugin) | coral | 8192 × 8192 | 255.2 ms | 19.5 ms (50 steps) | 9.70 ms (1000 steps) | 6,917 M | 110.67 GB/s |
| PJRT (CUDA plugin) | pearson-map | 8192 × 8192 | 300.1 ms | 19.8 ms (50 steps) | 9.72 ms (1000 steps) | 6,907 M | 110.52 GB/s |
| PJRT (CUDA plugin) | spirals | 8192 × 8192 | 267.8 ms | 19.6 ms (50 steps) | 9.71 ms (1000 steps) | 6,909 M | 110.54 GB/s |

| Executor | Coral's step | Size | Steady, per step | Of the full step | Cells a second |
|---|---|---|---|---|---|
| PJRT (CUDA plugin) | the full step, both maps | 8192 × 8192 | 9.69 ms (1000 steps) | 100% | 6,925 M |
| PJRT (CUDA plugin) | u's map alone | 8192 × 8192 | 6.19 ms (1000 steps) | 64% | 10,850 M |
| PJRT (CUDA plugin) | v's map alone | 8192 × 8192 | 6.21 ms (1000 steps) | 64% | 10,815 M |
| PJRT (CUDA plugin) | diffusion alone, wrapping around | 8192 × 8192 | 16.4 ms (1000 steps) | 169% | 4,104 M |
| PJRT (CUDA plugin) | diffusion alone, 0 beyond the edges | 8192 × 8192 | 9.79 ms (1000 steps) | 101% | 6,857 M |
| CPU executor | the full step, both maps | 2048 × 2048 | 119.2 ms (20 steps) | 100% | 35.2 M |
| CPU executor | u's map alone | 2048 × 2048 | 71.6 ms (20 steps) | 60% | 58.6 M |
| CPU executor | v's map alone | 2048 × 2048 | 72.7 ms (20 steps) | 61% | 57.7 M |
| CPU executor | diffusion alone, wrapping around | 2048 × 2048 | 108.2 ms (20 steps) | 91% | 38.8 M |
| CPU executor | diffusion alone, 0 beyond the edges | 2048 × 2048 | 106.4 ms (20 steps) | 89% | 39.4 M |

| Check, 512 × 512, 500 steps | Executor | u mean | u variance | v mean | v variance | v max |
|---|---|---|---|---|---|---|
| coral | PJRT (CUDA plugin) | 0.97522036 | 1.190585e-02 | 0.01172635 | 3.309875e-03 | 0.421377 |
| pearson-map | PJRT (CUDA plugin) | 0.82397864 | 7.527371e-02 | 0.07649283 | 1.799338e-02 | 0.548273 |
| spirals | PJRT (CUDA plugin) | 0.45712610 | 1.206259e-01 | 0.36566104 | 6.631131e-02 | 1.136108 |
| coral | CPU executor | 0.97522036 | 1.190585e-02 | 0.01172635 | 3.309875e-03 | 0.421377 |
| pearson-map | CPU executor | 0.82397864 | 7.527371e-02 | 0.07649283 | 1.799338e-02 | 0.548273 |
| spirals | CPU executor | 0.45712610 | 1.206259e-01 | 0.36566103 | 6.631131e-02 | 1.136108 |

**The reaction is free.** All three scenarios take 9.7 ms a step, within 0.2% of each other:
on the GPU, memory sets the pace, 111 GB/s nominally, and the arithmetic of Pearson's rates
and the spirals' division hides inside it. That's 4.8 times the M3 Max's speed.

**The two `map`s overlap.** Each alone takes 64% of the full step, so the full step costs 78%
of the sum of its parts: unlike the CPUs and the TPU, the GPU runs the two passes partly at
once.

**Wrapping around costs the GPU too:** 16.4 ms for diffusion on the torus against 9.8 ms with
0 beyond the edges, 1.7 times, so the cost isn't a quirk of the CPU plugin.

**The GPU's check is as close as the CPU executor's:** its statistics match the CPU
executor's to every printed digit, closer than XLA's CPU plugin does.

### TPU v5e on Google Cloud

Recorded 2026-12-24 with the harness's reaction entry, from commit `0231eb9`: a
`v5litepod-1` TPU VM (24 cores of an AMD EPYC 7B13, 47 GiB), Ubuntu 22.04.5, Google's
`libtpu`. All 1,443 tests of the suite passed, in 56 minutes, nearly all of it compiling, and
the entry found no problems: unlike the waves' F64 energy, the reaction needs no rules of the
TPU's own.

| Executor | Run | Size | Compile | Warm-up, per step | Steady, per step | Cells a second | Nominal bandwidth |
|---|---|---|---|---|---|---|---|
| PJRT (TPU plugin) | coral | 8192 × 8192 | 612.7 ms | 24.3 ms (50 steps) | 22.4 ms (1000 steps) | 3,000 M | 48.01 GB/s |
| PJRT (TPU plugin) | pearson-map | 8192 × 8192 | 645.7 ms | 24.3 ms (50 steps) | 22.4 ms (1000 steps) | 2,997 M | 47.95 GB/s |
| PJRT (TPU plugin) | spirals | 8192 × 8192 | 656.5 ms | 24.4 ms (50 steps) | 22.4 ms (1000 steps) | 2,999 M | 47.98 GB/s |

| Executor | Coral's step | Size | Steady, per step | Of the full step | Cells a second |
|---|---|---|---|---|---|
| PJRT (TPU plugin) | the full step, both maps | 8192 × 8192 | 22.4 ms (1000 steps) | 100% | 3,000 M |
| PJRT (TPU plugin) | u's map alone | 8192 × 8192 | 10.8 ms (1000 steps) | 48% | 6,200 M |
| PJRT (TPU plugin) | v's map alone | 8192 × 8192 | 10.8 ms (1000 steps) | 48% | 6,210 M |
| PJRT (TPU plugin) | diffusion alone, wrapping around | 8192 × 8192 | 20.8 ms (1000 steps) | 93% | 3,219 M |
| PJRT (TPU plugin) | diffusion alone, 0 beyond the edges | 8192 × 8192 | 9.68 ms (1000 steps) | 43% | 6,936 M |
| CPU executor | the full step, both maps | 2048 × 2048 | 71.1 ms (20 steps) | 100% | 59.0 M |
| CPU executor | u's map alone | 2048 × 2048 | 41.0 ms (20 steps) | 58% | 102 M |
| CPU executor | v's map alone | 2048 × 2048 | 41.9 ms (20 steps) | 59% | 100 M |
| CPU executor | diffusion alone, wrapping around | 2048 × 2048 | 58.2 ms (20 steps) | 82% | 72.1 M |
| CPU executor | diffusion alone, 0 beyond the edges | 2048 × 2048 | 58.2 ms (20 steps) | 82% | 72.1 M |

| Check, 512 × 512, 500 steps | Executor | u mean | u variance | v mean | v variance | v max |
|---|---|---|---|---|---|---|
| coral | PJRT (TPU plugin) | 0.97522036 | 1.190585e-02 | 0.01172635 | 3.309875e-03 | 0.421377 |
| pearson-map | PJRT (TPU plugin) | 0.82397864 | 7.527371e-02 | 0.07649283 | 1.799338e-02 | 0.548273 |
| spirals | PJRT (TPU plugin) | 0.45712610 | 1.206259e-01 | 0.36566104 | 6.631131e-02 | 1.136108 |
| coral | CPU executor | 0.97522036 | 1.190585e-02 | 0.01172635 | 3.309875e-03 | 0.421377 |
| pearson-map | CPU executor | 0.82397864 | 7.527371e-02 | 0.07649283 | 1.799338e-02 | 0.548273 |
| spirals | CPU executor | 0.45712610 | 1.206259e-01 | 0.36566103 | 6.631131e-02 | 1.136108 |

**The reaction is free here too.** All three scenarios take 22.4 ms a step, memory setting
the pace at 48 GB/s nominally: twice the M3 Max's speed, and 0.43 times the L4's.

**The two `map`s cost the sum of their parts,** 48% each, as on the CPUs.

**Wrapping around costs 2.1 times as much:** 20.8 ms for diffusion on the torus against
9.7 ms with 0 beyond the edges.

**Compiling takes 0.6 seconds a program,** against 0.04 on the M3 Max: the reason the suites
take nearly an hour here.

**On the VM's host, the CPU executor wraps for nothing:** 58.2 ms either way.

### EC2 c7a.4xlarge, AMD

Recorded 2026-12-24 with the harness's reaction entry, from commit `0231eb9`, on a
c7a.4xlarge in us-west-2: 16 vCPUs of an AMD EPYC 9R14 (Genoa, one thread per core), 31 GiB,
Ubuntu 24.04.5, Temurin JDK 25.0.5.1, XLA's CPU plugin. All 1,443 tests of the suite passed,
and the entry found no problems.

| Executor | Run | Size | Compile | Warm-up, per step | Steady, per step | Cells a second | Nominal bandwidth |
|---|---|---|---|---|---|---|---|
| PJRT (CPU plugin) | coral | 8192 × 8192 | 84.2 ms | 137.3 ms (50 steps) | 128.3 ms (1000 steps) | 523 M | 8.37 GB/s |
| PJRT (CPU plugin) | pearson-map | 8192 × 8192 | 81.5 ms | 136.6 ms (50 steps) | 125.5 ms (1000 steps) | 535 M | 8.55 GB/s |
| PJRT (CPU plugin) | spirals | 8192 × 8192 | 77.9 ms | 164.1 ms (50 steps) | 159.0 ms (1000 steps) | 422 M | 6.75 GB/s |

| Executor | Coral's step | Size | Steady, per step | Of the full step | Cells a second |
|---|---|---|---|---|---|
| PJRT (CPU plugin) | the full step, both maps | 8192 × 8192 | 126.2 ms (1000 steps) | 100% | 532 M |
| PJRT (CPU plugin) | u's map alone | 8192 × 8192 | 70.0 ms (1000 steps) | 55% | 959 M |
| PJRT (CPU plugin) | v's map alone | 8192 × 8192 | 67.5 ms (1000 steps) | 53% | 994 M |
| PJRT (CPU plugin) | diffusion alone, wrapping around | 8192 × 8192 | 134.8 ms (1000 steps) | 107% | 498 M |
| PJRT (CPU plugin) | diffusion alone, 0 beyond the edges | 8192 × 8192 | 28.2 ms (1000 steps) | 22% | 2,381 M |
| CPU executor | the full step, both maps | 2048 × 2048 | 85.2 ms (20 steps) | 100% | 49.2 M |
| CPU executor | u's map alone | 2048 × 2048 | 47.8 ms (20 steps) | 56% | 87.8 M |
| CPU executor | v's map alone | 2048 × 2048 | 47.1 ms (20 steps) | 55% | 89.1 M |
| CPU executor | diffusion alone, wrapping around | 2048 × 2048 | 71.3 ms (20 steps) | 84% | 58.8 M |
| CPU executor | diffusion alone, 0 beyond the edges | 2048 × 2048 | 66.2 ms (20 steps) | 78% | 63.3 M |

| Check, 512 × 512, 500 steps | Executor | u mean | u variance | v mean | v variance | v max |
|---|---|---|---|---|---|---|
| coral | PJRT (CPU plugin) | 0.97522035 | 1.190585e-02 | 0.01172635 | 3.309876e-03 | 0.421377 |
| pearson-map | PJRT (CPU plugin) | 0.82397863 | 7.527370e-02 | 0.07649283 | 1.799338e-02 | 0.548272 |
| spirals | PJRT (CPU plugin) | 0.45712610 | 1.206259e-01 | 0.36566106 | 6.631131e-02 | 1.136108 |
| coral | CPU executor | 0.97522036 | 1.190585e-02 | 0.01172635 | 3.309875e-03 | 0.421377 |
| pearson-map | CPU executor | 0.82397864 | 7.527371e-02 | 0.07649283 | 1.799338e-02 | 0.548273 |
| spirals | CPU executor | 0.45712610 | 1.206259e-01 | 0.36566103 | 6.631131e-02 | 1.136108 |

**The scenarios take 2.8 times as long as on the M3 Max:** 128 ms a step for coral. The
spirals' division costs 24% more here, the most of any machine.

**The two `map`s cost the sum of their parts,** 55% and 53%.

**Wrapping around costs the most here:** 135 ms for diffusion on the torus against 28 ms with
0 beyond the edges, 4.8 times; on the CPU executor, 8%.

### EC2 c7i.4xlarge, Intel

Recorded 2026-12-24 with the harness's reaction entry, from commit `0231eb9`, on a
c7i.4xlarge in us-west-2: 16 vCPUs of an Intel Xeon Platinum 8488C (Sapphire Rapids, 8 cores
with two threads each), 31 GiB, Ubuntu 24.04.5, Temurin JDK 25.0.5.1, XLA's CPU plugin. All
1,443 tests of the suite passed, and the entry found no problems.

| Executor | Run | Size | Compile | Warm-up, per step | Steady, per step | Cells a second | Nominal bandwidth |
|---|---|---|---|---|---|---|---|
| PJRT (CPU plugin) | coral | 8192 × 8192 | 109.3 ms | 157.2 ms (50 steps) | 146.7 ms (1000 steps) | 458 M | 7.32 GB/s |
| PJRT (CPU plugin) | pearson-map | 8192 × 8192 | 100.1 ms | 158.9 ms (50 steps) | 150.3 ms (1000 steps) | 446 M | 7.14 GB/s |
| PJRT (CPU plugin) | spirals | 8192 × 8192 | 95.8 ms | 166.2 ms (50 steps) | 156.8 ms (1000 steps) | 428 M | 6.85 GB/s |

| Executor | Coral's step | Size | Steady, per step | Of the full step | Cells a second |
|---|---|---|---|---|---|
| PJRT (CPU plugin) | the full step, both maps | 8192 × 8192 | 144.2 ms (1000 steps) | 100% | 465 M |
| PJRT (CPU plugin) | u's map alone | 8192 × 8192 | 65.5 ms (1000 steps) | 45% | 1,024 M |
| PJRT (CPU plugin) | v's map alone | 8192 × 8192 | 66.6 ms (1000 steps) | 46% | 1,007 M |
| PJRT (CPU plugin) | diffusion alone, wrapping around | 8192 × 8192 | 129.9 ms (1000 steps) | 90% | 517 M |
| PJRT (CPU plugin) | diffusion alone, 0 beyond the edges | 8192 × 8192 | 37.2 ms (1000 steps) | 26% | 1,803 M |
| CPU executor | the full step, both maps | 2048 × 2048 | 75.4 ms (20 steps) | 100% | 55.6 M |
| CPU executor | u's map alone | 2048 × 2048 | 41.5 ms (20 steps) | 55% | 101 M |
| CPU executor | v's map alone | 2048 × 2048 | 45.2 ms (20 steps) | 60% | 92.8 M |
| CPU executor | diffusion alone, wrapping around | 2048 × 2048 | 67.3 ms (20 steps) | 89% | 62.4 M |
| CPU executor | diffusion alone, 0 beyond the edges | 2048 × 2048 | 62.2 ms (20 steps) | 83% | 67.4 M |

| Check, 512 × 512, 500 steps | Executor | u mean | u variance | v mean | v variance | v max |
|---|---|---|---|---|---|---|
| coral | PJRT (CPU plugin) | 0.97522035 | 1.190585e-02 | 0.01172635 | 3.309876e-03 | 0.421377 |
| pearson-map | PJRT (CPU plugin) | 0.82397863 | 7.527370e-02 | 0.07649283 | 1.799338e-02 | 0.548272 |
| spirals | PJRT (CPU plugin) | 0.45712610 | 1.206259e-01 | 0.36566106 | 6.631131e-02 | 1.136108 |
| coral | CPU executor | 0.97522036 | 1.190585e-02 | 0.01172635 | 3.309875e-03 | 0.421377 |
| pearson-map | CPU executor | 0.82397864 | 7.527371e-02 | 0.07649283 | 1.799338e-02 | 0.548273 |
| spirals | CPU executor | 0.45712610 | 1.206259e-01 | 0.36566103 | 6.631131e-02 | 1.136108 |

**The scenarios take a little longer than on the c7a,** 147 ms a step for coral, as the
waves did; the spirals' division costs only 7% more.

**The two `map`s cost a little less than the sum of their parts,** 45% and 46%, so 91%
between them: the closest a CPU comes to overlapping them, though far from the 50% that one
shared pass would give.

**Wrapping around costs 3.5 times as much** on PJRT, 130 ms against 37 ms, and 8% on the CPU
executor.

### NVIDIA GeForce RTX 5070 Ti, Windows through WSL2

To come: the run is planned for 2026-12-24.

### The reactions across the machines

To come, once the RTX 5070 Ti's run is in.

## The Lenia example

The Lenia example's step (see `LeniaModel`): for each of a rule's kernels, a `crossCorrelate`
that wraps around the torus, then one `map` that applies the growth functions and clips,
writing every channel. The harness's lenia entry times it with `LeniaBench`, which keeps the
state on the device and copies it to the host once, at the end:

- **Orbium's rule,** from a swarm of Orbia as dense as the video's: one 25 × 25 kernel, 625
  weights a cell; 4096 × 4096, 5 steps of warm-up and 50 timed, on PJRT, and 512 × 512 on the
  CPU executor;
- **M limus:** three channels and 15 kernels of up to 47 × 47, about 22,000 weights a cell;
  2048 × 2048, 3 and 20, on PJRT, and 256 × 256 on the CPU executor;
- **the variants** (`LeniaVariants`): the kernel three ways (the composite, its expansion,
  and windows with a block's `dot`) at 1024 × 1024; wrapping three ways (`wrapped`'s border,
  none, and the border without its barrier) at 4096 × 4096; and M limus's channels by one
  `map` or one each at 2048 × 2048; on the CPU executor at 256 × 256, 512 × 512 and
  128 × 128;
- **the check:** Orbium at 256 × 256, the swarm at 512 × 512 and M limus at 256 × 256, 50
  steps from each start, on both executors.

Lenia's grids are smaller than the other examples' because its kernels are so much larger:
**kernel weights a second**, cells times the kernels' weights a cell over the time per step,
compares its rates with each other and across machines. Every run must stay physical, and the
check's statistics must agree between the executors and with macOS's below within 1e-4 (see
[harness](harness.md#the-entries)).

### macOS, Apple M3 Max

Recorded 2026-12-25 with the harness's lenia entry, built from the 3c.6 work before its
commit, which holds the same code: 16 cores, 48 GiB, macOS 26.3.1, Oracle JDK 27.0.1, XLA's
CPU plugin. The suites were skipped (they had just passed on the same tree), and the entry
found no problems.

| Executor | Run | Size | Compile | Warm-up, per step | Steady, per step | Cells a second | Kernel weights a second |
|---|---|---|---|---|---|---|---|
| PJRT (CPU plugin) | Orbium's rule, a swarm | 4096 × 4096 | 46.2 ms | 730.8 ms (5 steps) | 731.0 ms (50 steps) | 23.0 M | 14.3 G |
| PJRT (CPU plugin) | M limus | 2048 × 2048 | 180.8 ms | 5,494 ms (3 steps) | 5,252 ms (20 steps) | 0.8 M | 16.1 G |
| CPU executor | Orbium's rule, a swarm | 512 × 512 | 41.5 ms | 249.7 ms (1 step) | 162.3 ms (5 steps) | 1.6 M | 1.0 G |
| CPU executor | M limus | 256 × 256 | 223.7 ms | 1,918 ms (1 step) | 1,850 ms (5 steps) | 0.04 M | 0.7 G |

| Executor | Variant | Size | Steady, per step | Of its baseline | Kernel weights a second |
|---|---|---|---|---|---|
| PJRT (CPU plugin) | the kernel by crossCorrelate, the composite | 1024 × 1024 | 42.7 ms (20 steps) | 100% | 15.4 G |
| PJRT (CPU plugin) | the kernel by crossCorrelate's expansion | 1024 × 1024 | 170.6 ms (20 steps) | 400% | 3.8 G |
| PJRT (CPU plugin) | the kernel by windows and a block's dot | 1024 × 1024 | 50.3 ms (20 steps) | 118% | 13.0 G |
| PJRT (CPU plugin) | wrapping, by wrapped's border | 4096 × 4096 | 692.8 ms (20 steps) | 100% | 15.1 G |
| PJRT (CPU plugin) | no wrapping, 0 beyond the edges | 4096 × 4096 | 679.2 ms (20 steps) | 98% | 15.4 G |
| PJRT (CPU plugin) | wrapping, by a border without the barrier | 4096 × 4096 | 691.4 ms (20 steps) | 100% | 15.2 G |
| PJRT (CPU plugin) | one map writing three channels | 2048 × 2048 | 5,074 ms (20 steps) | 100% | 16.7 G |
| PJRT (CPU plugin) | a map for each channel | 2048 × 2048 | 5,093 ms (20 steps) | 100% | 16.6 G |
| CPU executor | the kernel by crossCorrelate, the composite | 256 × 256 | 65.7 ms (3 steps) | 100% | 0.6 G |
| CPU executor | the kernel by crossCorrelate's expansion | 256 × 256 | 684.5 ms (3 steps) | 1042% | 0.1 G |
| CPU executor | the kernel by windows and a block's dot | 256 × 256 | 161.4 ms (3 steps) | 246% | 0.3 G |
| CPU executor | wrapping, by wrapped's border | 512 × 512 | 177.4 ms (3 steps) | 100% | 0.9 G |
| CPU executor | no wrapping, 0 beyond the edges | 512 × 512 | 160.2 ms (3 steps) | 90% | 1.0 G |
| CPU executor | wrapping, by a border without the barrier | 512 × 512 | 206.6 ms (3 steps) | 117% | 0.8 G |
| CPU executor | one map writing three channels | 128 × 128 | 645.5 ms (3 steps) | 100% | 0.5 G |
| CPU executor | a map for each channel | 128 × 128 | 666.7 ms (3 steps) | 103% | 0.5 G |

| Check, 50 steps | Executor | Mass | Max | Σ a·cos θx | Σ a·sin θx | Channels' masses |
|---|---|---|---|---|---|---|
| orbium | PJRT (CPU plugin) | 73.418687 | 1.000000 | -69.926932 | -21.327227 | 73.4187 |
| swarm | PJRT (CPU plugin) | 587.385257 | 1.000000 | 182.583223 | 328.357918 | 587.3853 |
| limus | PJRT (CPU plugin) | 1352.034663 | 3.000000 | -881.071585 | 996.459477 | 463.0380, 332.2497, 556.7470 |
| orbium | CPU executor | 73.418757 | 1.000000 | -69.927004 | -21.327230 | 73.4188 |
| swarm | CPU executor | 587.385776 | 1.000000 | 182.583488 | 328.358112 | 587.3858 |
| limus | CPU executor | 1352.033754 | 3.000000 | -881.070285 | 996.459465 | 463.0370, 332.2497, 556.7471 |

**The rate depends on the work, not the scenario.** Orbium's rule and M limus run at 14 to 17
billion kernel weights a second on PJRT, though M limus applies 35 times as many weights a
cell: XLA's convolutions keep the M3 Max's cores busy either way. A step of Orbium's rule on
16.8 million cells takes 0.73 s; one of M limus on 4.2 million cells, 5.3 s.

**The composite is what makes Lenia practical.** On PJRT the expansion takes 4 times as long
as the convolution, at 1024 × 1024, where its stack of products needs about 3 GB; on the CPU
executor 10 times as long as the direct sum. Windows with a block's `dot`, as the earlier
examples computed their neighbourhoods, come within 18% of the convolution on PJRT, where
XLA fuses the 625-element `dot` into one loop, but take 2.5 times as long on the CPU executor.

**Wrapping costs 2% on PJRT, and the barrier doesn't matter here.** The border adds 2% to
the step against 0 beyond the edges, much less than the convolution itself. Without its
barrier the border costs the same: XLA can't fold slices into a convolution's input as it
can into an element-wise loop, so the barrier `wrapped` uses, which mattered for 3b's
windows, makes no difference to a convolution's. On the CPU executor, the border by rolls
adds 11%, and built from slices and joins 29%.

**One `map` for three channels saves nothing measurable,** on PJRT or the CPU executor
(0.4% and 3%): the step's time is the 15 convolutions', and the growth functions' pass is a
small part of it.

**PJRT is about 14 to 26 times faster than the CPU executor** in kernel weights a second:
14 to 17 billion against 0.6 to 1.0 billion.

**The executors agree:** in the check, every statistic within 1.4e-5 of the larger, or of 1,
the largest difference in M limus's sum along `_Y`, whose curving path is the most sensitive;
Orbium's and the swarm's within 1.6e-6. The CPU executor's statistics are the same to every
digit in the development container, on x86-64 Linux, and its PJRT plugin's within 8e-7 of
macOS's.

### Lenia across the machines

To come, once every machine has run the entry.

## The reaction–diffusion example, again in 3c

The harness's reaction entry, run again after 3c.1 rebuilt `windows(wrap = true)` on the
`wrapped` border and 3c.2 added the step as one `map` with two results (the variant `one-map`).
Its runs are as in [3b's section](#the-reactiondiffusion-example) above, with that variant
added.

### macOS, Apple M3 Max

Recorded 2026-12-25 in the same run as Lenia's, above.

| Executor | Run | Size | Compile | Warm-up, per step | Steady, per step | Cells a second | Nominal bandwidth |
|---|---|---|---|---|---|---|---|
| PJRT (CPU plugin) | coral | 8192 × 8192 | 38.9 ms | 30.5 ms (50 steps) | 26.9 ms (1000 steps) | 2,490 M | 39.85 GB/s |
| PJRT (CPU plugin) | pearson-map | 8192 × 8192 | 38.2 ms | 28.9 ms (50 steps) | 27.7 ms (1000 steps) | 2,425 M | 38.79 GB/s |
| PJRT (CPU plugin) | spirals | 8192 × 8192 | 36.1 ms | 23.4 ms (50 steps) | 21.9 ms (1000 steps) | 3,069 M | 49.10 GB/s |

| Executor | Coral's step | Size | Steady, per step | Of the full step | Cells a second |
|---|---|---|---|---|---|
| PJRT (CPU plugin) | the full step, both maps | 8192 × 8192 | 27.1 ms (1000 steps) | 100% | 2,476 M |
| PJRT (CPU plugin) | u's map alone | 8192 × 8192 | 12.3 ms (1000 steps) | 46% | 5,439 M |
| PJRT (CPU plugin) | v's map alone | 8192 × 8192 | 12.6 ms (1000 steps) | 46% | 5,333 M |
| PJRT (CPU plugin) | diffusion alone, wrapping around | 8192 × 8192 | 18.8 ms (1000 steps) | 69% | 3,575 M |
| PJRT (CPU plugin) | diffusion alone, 0 beyond the edges | 8192 × 8192 | 20.2 ms (1000 steps) | 75% | 3,315 M |
| PJRT (CPU plugin) | the full step, one map with two results | 8192 × 8192 | 25.2 ms (1000 steps) | 93% | 2,661 M |
| CPU executor | the full step, both maps | 2048 × 2048 | 40.1 ms (20 steps) | 100% | 105 M |
| CPU executor | u's map alone | 2048 × 2048 | 22.4 ms (20 steps) | 56% | 187 M |
| CPU executor | v's map alone | 2048 × 2048 | 21.1 ms (20 steps) | 53% | 199 M |
| CPU executor | diffusion alone, wrapping around | 2048 × 2048 | 30.7 ms (20 steps) | 77% | 136 M |
| CPU executor | diffusion alone, 0 beyond the edges | 2048 × 2048 | 28.4 ms (20 steps) | 71% | 148 M |
| CPU executor | the full step, one map with two results | 2048 × 2048 | 45.3 ms (20 steps) | 113% | 92.7 M |

The check's statistics are the same as 3b's to every printed digit, so they aren't repeated.

**Wrapping is now free on PJRT, and the step 1.7 times as fast.** Diffusion alone on the
torus takes 18.8 ms against 20.2 ms with 0 beyond the edges, 0.93 times, where in 3b it took
2.3 times as long (45.4 ms). With it, coral's step falls from 46.1 to 26.9 ms, and the
spirals' from 51.5 to 21.9 ms: the wrapped windows' joins were most of 3b's step.

**One `map` with two results saves 7% on PJRT, and costs 13% on the CPU executor.** On PJRT,
XLA computes each result in a loop of its own, as 3c.2 found, so the saving is small; on the
CPU executor the single pass writes its two results into one tensor along a new dimension,
which on this machine is slower than two passes that each write their own.
