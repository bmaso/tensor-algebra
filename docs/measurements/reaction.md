# Measurements: the reaction–diffusion example

[Measurements](../measurements.md): [Life](life.md) · [waves](waves.md) · [reaction–diffusion](reaction.md) · [Lenia](lenia.md)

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
for the rest (see [harness](../harness.md#the-entries)). The timed runs aren't compared: after
a thousand steps, pattern formation has amplified rounding into different details.

## macOS, Apple M3 Max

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

## NVIDIA L4 on Google Cloud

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

## TPU v5e on Google Cloud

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

## EC2 c7a.4xlarge, AMD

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

## EC2 c7i.4xlarge, Intel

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

## NVIDIA GeForce RTX 5070 Ti, Windows through WSL2

Recorded 2026-12-25 with the harness's reaction entry, from commit `0231eb9`, on the same
desktop PC as phase 2's and 3a's runs: an AMD Ryzen 9 9900X (Zen 5, 12 cores, 24 threads)
with 31 GiB given to WSL2, Ubuntu 24.04.5, an NVIDIA GeForce RTX 5070 Ti (16 GiB, Windows
driver 610.88), JAX's CUDA 13 plugin. All 1,443 tests of the suite passed, and the entry found
no problems.

| Executor | Run | Size | Compile | Warm-up, per step | Steady, per step | Cells a second | Nominal bandwidth |
|---|---|---|---|---|---|---|---|
| PJRT (CUDA plugin) | coral | 8192 × 8192 | 129.9 ms | 9.40 ms (50 steps) | 3.50 ms (1000 steps) | 19,153 M | 306.45 GB/s |
| PJRT (CUDA plugin) | pearson-map | 8192 × 8192 | 135.1 ms | 13.3 ms (50 steps) | 3.47 ms (1000 steps) | 19,358 M | 309.73 GB/s |
| PJRT (CUDA plugin) | spirals | 8192 × 8192 | 128.4 ms | 8.74 ms (50 steps) | 3.54 ms (1000 steps) | 18,981 M | 303.70 GB/s |

| Executor | Coral's step | Size | Steady, per step | Of the full step | Cells a second |
|---|---|---|---|---|---|
| PJRT (CUDA plugin) | the full step, both maps | 8192 × 8192 | 3.50 ms (1000 steps) | 100% | 19,187 M |
| PJRT (CUDA plugin) | u's map alone | 8192 × 8192 | 2.32 ms (1000 steps) | 66% | 28,975 M |
| PJRT (CUDA plugin) | v's map alone | 8192 × 8192 | 2.29 ms (1000 steps) | 66% | 29,242 M |
| PJRT (CUDA plugin) | diffusion alone, wrapping around | 8192 × 8192 | 5.55 ms (1000 steps) | 159% | 12,091 M |
| PJRT (CUDA plugin) | diffusion alone, 0 beyond the edges | 8192 × 8192 | 3.49 ms (1000 steps) | 100% | 19,251 M |
| CPU executor | the full step, both maps | 2048 × 2048 | 55.7 ms (20 steps) | 100% | 75.3 M |
| CPU executor | u's map alone | 2048 × 2048 | 32.6 ms (20 steps) | 58% | 129 M |
| CPU executor | v's map alone | 2048 × 2048 | 30.2 ms (20 steps) | 54% | 139 M |
| CPU executor | diffusion alone, wrapping around | 2048 × 2048 | 47.1 ms (20 steps) | 85% | 89.0 M |
| CPU executor | diffusion alone, 0 beyond the edges | 2048 × 2048 | 41.6 ms (20 steps) | 75% | 101 M |

| Check, 512 × 512, 500 steps | Executor | u mean | u variance | v mean | v variance | v max |
|---|---|---|---|---|---|---|
| coral | PJRT (CUDA plugin) | 0.97522036 | 1.190585e-02 | 0.01172635 | 3.309875e-03 | 0.421377 |
| pearson-map | PJRT (CUDA plugin) | 0.82397864 | 7.527371e-02 | 0.07649283 | 1.799338e-02 | 0.548273 |
| spirals | PJRT (CUDA plugin) | 0.45712610 | 1.206259e-01 | 0.36566104 | 6.631131e-02 | 1.136108 |
| coral | CPU executor | 0.97522036 | 1.190585e-02 | 0.01172635 | 3.309875e-03 | 0.421377 |
| pearson-map | CPU executor | 0.82397864 | 7.527371e-02 | 0.07649283 | 1.799338e-02 | 0.548273 |
| spirals | CPU executor | 0.45712610 | 1.206259e-01 | 0.36566103 | 6.631131e-02 | 1.136108 |

**The fastest machine:** coral's step takes 3.50 ms on 67 million cells, 19.2 billion cells a
second, 2.8 times the L4's and 13 times the M3 Max's. The three scenarios take within 2% of
each other, memory setting the pace, as on the L4.

**The two `map`s overlap, as on the L4:** each alone takes 66% of the full step, so the full
step costs 76% of the sum of its parts.

**Wrapping around costs 1.6 times as much:** 5.55 ms for diffusion on the torus against
3.49 ms with 0 beyond the edges, close to the L4's 1.7; on the CPU executor, 13%.

**The CPU executor on a Zen 5 core** takes 55.7 ms for the full step at 2048 × 2048, between
the M3 Max's 40.5 ms and the c7i's 75.4 ms.

**The check matches the L4's to every printed digit,** the same plugin on another GPU, and the
CPU executor's to every digit but the last of the spirals' v mean.

## The reactions across the machines

Coral's step and its parts on PJRT at 8192 × 8192, with the state on the device, and the CPU
executor's full step at 2048 × 2048:

| Machine | Plugin | Coral, per step | Cells a second | Each `map` alone, of the full step | Wrapping's cost | CPU executor, per step |
|---|---|---|---|---|---|---|
| Apple M3 Max | CPU | 46.1 ms | 1,456 M | 53%, 54% | 2.3× | 40.5 ms |
| EC2 c7i.4xlarge (Intel) | CPU | 146.7 ms | 458 M | 45%, 46% | 3.5× | 75.4 ms |
| EC2 c7a.4xlarge (AMD) | CPU | 128.3 ms | 523 M | 55%, 53% | 4.8× | 85.2 ms |
| NVIDIA L4 | CUDA | 9.70 ms | 6,917 M | 64%, 64% | 1.7× | 119.2 ms |
| RTX 5070 Ti | CUDA | 3.50 ms | 19,153 M | 66%, 66% | 1.6× | 55.7 ms |
| TPU v5e | TPU | 22.4 ms | 3,000 M | 48%, 48% | 2.1× | 71.1 ms |

**Wrapping around costs every PJRT platform,** 1.6 to 4.8 times diffusion's time with 0
beyond the edges, the CPUs the most: the joins that each wrapped window's `roll` makes
seem to be what XLA can't fuse. On the CPU executor wrapping costs 0% to 13%. Phase 3c takes this up.

**Only the GPUs overlap the two `map`s,** each alone taking 64% to 66% of the full step; on
the CPUs and the TPU each takes about half, so the two cost the sum of their parts, and one
`map` writing both fields is worth trying, as 3c does.

**The reaction is free where memory sets the pace:** on the GPUs and the TPU the three
scenarios take the same time to within 2%. On the CPUs, the spirals' division costs 7% to 24%.

**Every machine agrees with the Mac's check,** the means within 1e-6, and the CUDA plugin's
statistics are the same on both GPUs.

## Again in 3c

The harness's reaction entry, run again after 3c.1 rebuilt `windows(wrap = true)` on the
`wrapped` border and 3c.2 added the step as one `map` with two results (the variant `one-map`).
Its runs are as in 3b's sections above, with that variant added.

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

### The reaction across the machines, in 3c

Every machine ran the reaction entry again in the same run as Lenia's, from commit `9fa57c5`.
Every check's statistics are the same as 3b's on the same machine to every printed digit. On
PJRT, at 8192 × 8192, with 3b's numbers from the sections above (the RTX 5070 Ti's from its
3b run of 2026-12-25, from commit `0231eb9`):

| Machine | Coral's step, 3b | Coral's step, 3c | Diffusion wrapped against filled, 3b | 3c | One `map` with two results, 3c |
|---|---|---|---|---|---|
| macOS, Apple M3 Max | 46.1 ms | 26.9 ms | 2.27 | 0.93 | 93% |
| EC2 c7a.4xlarge | 128.3 ms | 89.0 ms | 4.78 | 2.04 | 84% |
| EC2 c7i.4xlarge | 146.7 ms | 89.9 ms | 3.49 | 1.70 | 91% |
| TPU v5e | 22.4 ms | 13.3 ms | 2.15 | 1.22 | 95% |
| NVIDIA L4 | 9.70 ms | 14.2 ms | 1.68 | 0.99 | 67% |
| RTX 5070 Ti | 3.50 ms | 4.99 ms | 1.59 | 1.00 | 71% |

**On the CPUs and the TPU, 3c's border makes the step 1.4 to 1.7 times as fast,** and
wrapping costs much less than in 3b. On the CPU plugin's x86 machines and the TPU it still
costs something, 1.2 to 2 times filled diffusion's time: a 3 × 3 stencil is cheap enough that
copying the border shows, where Lenia's convolutions hide it.

**On the GPUs, the step got 1.4 to 1.5 times slower, though diffusion alone got faster.**
Wrapping alone is now free, 0.99 and 1.00 times filled diffusion, but the whole step, two
`map`s, is slower than in 3b. One `map` with two results gets 3b's time back: 3.49 ms on the
RTX 5070 Ti against 3b's 3.50, and 9.47 ms on the L4 against 9.70.

The cause isn't settled. The first suspect was the `optimization_barrier` behind `wrapped`'s
border, but an experiment on the L4 the next day (2026-12-26, commit `afb8d37`, on the branch
`phase-3c-post-dev`) ruled out removing it as the cure: without the barrier coral's step took
16.1 ms, against 14.2 ms with it in the same run, and wrapped diffusion went back to 1.7 times
filled diffusion. What fits both results is that the bordered field is stored once and then
read in full by each of the two `map`s, but that hasn't been confirmed. The mini-phase
[3-perf](../roadmap-phase-3.md#performance) takes it up.

**One `map` with two results saves 5% to 16% on the CPUs and the TPU,** and 29% to 33% on the
GPUs, all of what the step lost there.
