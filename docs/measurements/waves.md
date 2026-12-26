# Measurements: the wave example

[Measurements](../measurements.md): [Life](life.md) · [waves](waves.md) · [reaction–diffusion](reaction.md) · [Lenia](lenia.md)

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
energy and the peak and 1e-2 for the sum (see [harness](../harness.md#the-entries)).

## macOS, Apple M3 Max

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

## NVIDIA L4 on Google Cloud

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

## TPU v5e on Google Cloud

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

## NVIDIA GeForce RTX 5070 Ti, Windows through WSL2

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

## EC2 c7a.4xlarge, AMD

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

## EC2 c7i.4xlarge, Intel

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

## The waves across the machines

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
