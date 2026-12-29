# Measurements: the Lenia example

[Measurements](../measurements.md): [Life](life.md) · [waves](waves.md) · [reaction–diffusion](reaction.md) · [Lenia](lenia.md)

The Lenia example's step (see `LeniaModel`): for each of a rule's kernels, a `crossCorrelate`
that wraps around the torus, then one `map` that applies the growth functions and clips,
writing every channel. The harness's lenia entry times it with `LeniaBench`, which keeps the
state on the device and copies it to the host once, at the end:

- **Orbium's rule,** from a swarm of Orbia as dense as the video's: one 25 × 25 kernel, 625
  weights a cell; 4096 × 4096, 5 steps of warm-up and 50 timed, on PJRT, and 512 × 512 on the
  CPU executor;
- **M limus:** three channels and 15 kernels of up to 47 × 47, 20,159 weights a cell;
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
[harness](../harness.md#the-entries)).

## macOS, Apple M3 Max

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
billion kernel weights a second on PJRT, though M limus applies 32 times as many weights a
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

## NVIDIA L4 on Google Cloud

Recorded 2026-12-25 with the harness's lenia and reaction entries, from commit `9fa57c5`, on
the same kind of machine as 3b's: a `g2-standard-4` in asia-east1-b (4 vCPUs of an Intel Xeon
at 2.2 GHz, 16 GiB) with an NVIDIA L4 (23 GiB, driver 580.196.07), Ubuntu 24.04.5, JAX's
CUDA 13 plugin. All 1,569 tests of the suite passed, and the entries found no problems.

| Executor | Run | Size | Compile | Warm-up, per step | Steady, per step | Cells a second | Kernel weights a second |
|---|---|---|---|---|---|---|---|
| PJRT (CUDA plugin) | Orbium's rule, a swarm | 4096 × 4096 | 17,467 ms | 37.5 ms (5 steps) | 18.7 ms (50 steps) | 897 M | 561 G |
| PJRT (CUDA plugin) | M limus | 2048 × 2048 | 90,075 ms | 163.1 ms (3 steps) | 135.0 ms (20 steps) | 31.1 M | 626 G |
| CPU executor | Orbium's rule, a swarm | 512 × 512 | 201.1 ms | 942.8 ms (1 step) | 515.8 ms (5 steps) | 0.5 M | 0.3 G |
| CPU executor | M limus | 256 × 256 | 946.3 ms | 5,962 ms (1 step) | 5,543 ms (5 steps) | 0.0 M | 0.2 G |

| Executor | Variant | Size | Steady, per step | Of its baseline | Kernel weights a second |
|---|---|---|---|---|---|
| PJRT (CUDA plugin) | the kernel by crossCorrelate, the composite | 1024 × 1024 | 1.70 ms (20 steps) | 100% | 385 G |
| PJRT (CUDA plugin) | the kernel by crossCorrelate's expansion | 1024 × 1024 | 62.2 ms (20 steps) | 3656% | 10.5 G |
| PJRT (CUDA plugin) | the kernel by windows and a block's dot | 1024 × 1024 | 1.38 ms (20 steps) | 81% | 477 G |
| PJRT (CUDA plugin) | wrapping, by wrapped's border | 4096 × 4096 | 20.6 ms (20 steps) | 100% | 510 G |
| PJRT (CUDA plugin) | no wrapping, 0 beyond the edges | 4096 × 4096 | 20.6 ms (20 steps) | 100% | 510 G |
| PJRT (CUDA plugin) | wrapping, by a border without the barrier | 4096 × 4096 | 18.7 ms (20 steps) | 91% | 560 G |
| PJRT (CUDA plugin) | one map writing three channels | 2048 × 2048 | 134.9 ms (20 steps) | 100% | 627 G |
| PJRT (CUDA plugin) | a map for each channel | 2048 × 2048 | 137.6 ms (20 steps) | 102% | 614 G |
| CPU executor | the kernel by crossCorrelate, the composite | 256 × 256 | 182.5 ms (3 steps) | 100% | 0.2 G |
| CPU executor | the kernel by crossCorrelate's expansion | 256 × 256 | 1,651 ms (3 steps) | 905% | 0.0 G |
| CPU executor | the kernel by windows and a block's dot | 256 × 256 | 430.6 ms (3 steps) | 236% | 0.1 G |
| CPU executor | wrapping, by wrapped's border | 512 × 512 | 504.4 ms (3 steps) | 100% | 0.3 G |
| CPU executor | no wrapping, 0 beyond the edges | 512 × 512 | 474.5 ms (3 steps) | 94% | 0.3 G |
| CPU executor | wrapping, by a border without the barrier | 512 × 512 | 587.7 ms (3 steps) | 117% | 0.3 G |
| CPU executor | one map writing three channels | 128 × 128 | 1,827 ms (3 steps) | 100% | 0.2 G |
| CPU executor | a map for each channel | 128 × 128 | 1,650 ms (3 steps) | 90% | 0.2 G |

| Check, 50 steps | Executor | Mass | Max | Σ a·cos θx | Σ a·sin θx | Channels' masses |
|---|---|---|---|---|---|---|
| orbium | PJRT (CUDA plugin) | 73.418783 | 1.000000 | -69.927030 | -21.327230 | 73.4188 |
| swarm | PJRT (CUDA plugin) | 587.385710 | 1.000000 | 182.583550 | 328.358162 | 587.3857 |
| limus | PJRT (CUDA plugin) | 1352.033809 | 3.000000 | -881.070286 | 996.459533 | 463.0370, 332.2497, 556.7471 |
| orbium | CPU executor | 73.418757 | 1.000000 | -69.927004 | -21.327230 | 73.4188 |
| swarm | CPU executor | 587.385776 | 1.000000 | 182.583488 | 328.358112 | 587.3858 |
| limus | CPU executor | 1352.033754 | 3.000000 | -881.070285 | 996.459465 | 463.0370, 332.2497, 556.7471 |

**Lenia is what a GPU is for.** Orbium's rule takes 18.7 ms a step on 4096 × 4096 cells,
561 billion kernel weights a second, 39 times the M3 Max's rate; M limus 135 ms, 626 billion.

**The convolution is the right lowering here,** 37 times as fast as the expansion. Windows and
a block's `dot` come in 19% faster still: on the GPU, the 625-element `dot` XLA fuses into one
loop beats its convolution for a single channel.

**Wrapping costs nothing:** `wrapped`'s border and 0 beyond the edges both take 20.6 ms. The
border built by hand from slices and joins, without a barrier, takes 18.7 ms, 9% less, but not
for want of the barrier: with the barrier taken out of `wrapped` itself, in an experiment the
next day (commit `afb8d37`, on the branch `phase-3c-post-dev`), the step took 21.6 ms against
21.3 ms with it.

**Compiling is slow for large kernels:** 17 seconds for Orbium's rule and 90 for M limus's 15
convolutions, presumably as XLA's GPU compiler tries algorithms for each.

**The GPU's check matches the CPU executor's** within 4e-7 of the larger statistic.

## TPU v5e on Google Cloud

Recorded 2026-12-25 with the harness's lenia and reaction entries, from commit `9fa57c5`: a
`v5litepod-1` TPU VM (24 cores of an AMD EPYC 7B13, 47 GiB), Ubuntu 22.04.5, Google's
`libtpu`. Of the suite's 1,569 tests, 1,567 passed, in 86 minutes, nearly all of it compiling.
Two failed: Lenia's comparison of the executors' fields after 50 steps found a largest
difference of 1.36e-4 in a cell, against a tolerance of 1e-4 chosen from the CPUs, which
agree within 1.6e-6; and the 1-D `crossCorrelate` test, which compiles 684 small programs,
passed the 10-minute limit on a test. Neither is a wrong result. The entries found no problems.

| Executor | Run | Size | Compile | Warm-up, per step | Steady, per step | Cells a second | Kernel weights a second |
|---|---|---|---|---|---|---|---|
| PJRT (TPU plugin) | Orbium's rule, a swarm | 4096 × 4096 | 153,407 ms | 4,472 ms (5 steps) | 4,464 ms (50 steps) | 3.8 M | 2.3 G |
| PJRT (TPU plugin) | M limus | 2048 × 2048 | 271,218 ms | 29,762 ms (3 steps) | 29,743 ms (20 steps) | 0.1 M | 2.8 G |
| CPU executor | Orbium's rule, a swarm | 512 × 512 | 105.9 ms | 598.3 ms (1 step) | 414.0 ms (5 steps) | 0.6 M | 0.4 G |
| CPU executor | M limus | 256 × 256 | 418.6 ms | 4,375 ms (1 step) | 4,225 ms (5 steps) | 0.0 M | 0.3 G |

| Executor | Variant | Size | Steady, per step | Of its baseline | Kernel weights a second |
|---|---|---|---|---|---|
| PJRT (TPU plugin) | the kernel by crossCorrelate, the composite | 1024 × 1024 | 129.8 ms (20 steps) | 100% | 5.0 G |
| PJRT (TPU plugin) | the kernel by crossCorrelate's expansion | 1024 × 1024 | 10.0 ms (20 steps) | 8% | 65.4 G |
| PJRT (TPU plugin) | the kernel by windows and a block's dot | 1024 × 1024 | 2.52 ms (20 steps) | 2% | 260 G |
| PJRT (TPU plugin) | wrapping, by wrapped's border | 4096 × 4096 | 4,464 ms (20 steps) | 100% | 2.3 G |
| PJRT (TPU plugin) | no wrapping, 0 beyond the edges | 4096 × 4096 | 4,464 ms (20 steps) | 100% | 2.3 G |
| PJRT (TPU plugin) | wrapping, by a border without the barrier | 4096 × 4096 | 4,517 ms (20 steps) | 101% | 2.3 G |
| PJRT (TPU plugin) | one map writing three channels | 2048 × 2048 | 29,743 ms (20 steps) | 100% | 2.8 G |
| PJRT (TPU plugin) | a map for each channel | 2048 × 2048 | 29,743 ms (20 steps) | 100% | 2.8 G |
| CPU executor | the kernel by crossCorrelate, the composite | 256 × 256 | 133.2 ms (3 steps) | 100% | 0.3 G |
| CPU executor | the kernel by crossCorrelate's expansion | 256 × 256 | 1,556 ms (3 steps) | 1168% | 0.0 G |
| CPU executor | the kernel by windows and a block's dot | 256 × 256 | 379.6 ms (3 steps) | 285% | 0.1 G |
| CPU executor | wrapping, by wrapped's border | 512 × 512 | 417.0 ms (3 steps) | 100% | 0.4 G |
| CPU executor | no wrapping, 0 beyond the edges | 512 × 512 | 364.8 ms (3 steps) | 87% | 0.4 G |
| CPU executor | wrapping, by a border without the barrier | 512 × 512 | 475.1 ms (3 steps) | 114% | 0.3 G |
| CPU executor | one map writing three channels | 128 × 128 | 1,499 ms (3 steps) | 100% | 0.2 G |
| CPU executor | a map for each channel | 128 × 128 | 1,462 ms (3 steps) | 98% | 0.2 G |

| Check, 50 steps | Executor | Mass | Max | Σ a·cos θx | Σ a·sin θx | Channels' masses |
|---|---|---|---|---|---|---|
| orbium | PJRT (TPU plugin) | 73.418653 | 1.000000 | -69.926899 | -21.327223 | 73.4187 |
| swarm | PJRT (TPU plugin) | 587.385223 | 1.000000 | 182.583326 | 328.357836 | 587.3852 |
| limus | PJRT (TPU plugin) | 1352.035384 | 3.000000 | -881.069401 | 996.462348 | 463.0380, 332.2493, 556.7481 |
| orbium | CPU executor | 73.418757 | 1.000000 | -69.927004 | -21.327230 | 73.4188 |
| swarm | CPU executor | 587.385776 | 1.000000 | 182.583488 | 328.358112 | 587.3858 |
| limus | CPU executor | 1352.033754 | 3.000000 | -881.070285 | 996.459465 | 463.0370, 332.2497, 556.7471 |

**`convolution` is the wrong lowering on a TPU, by a factor of 50.** Orbium's rule takes
4.46 s a step, 2.3 billion kernel weights a second, slower than the M3 Max; M limus 29.7 s.
At 1024 × 1024 the expansion takes 8% of the composite's time, and windows with a block's
`dot` 2%, 260 billion weights a second, close to the L4's 385 billion by convolution. Why
isn't established. A guess: a TPU's matrix units are built for convolutions with many channels
in and out, and Lenia's has one of each, at the highest precision, which takes them several
passes.

**The precision request holds:** the precision check found the one convolution in the
optimized HLO of Lenia's step at `operand_precision={highest,highest}`, and the check's
statistics agree with the CPU executor's within 1.5e-5 of the larger, or of 1.

**Wrapping costs nothing measurable** next to the convolution: 100% and 101%.

**Compiling takes minutes:** 153 seconds for Orbium's rule at 4096 × 4096, and 271 for M limus.

## EC2 c7a.4xlarge, AMD

Recorded 2026-12-25 with the harness's lenia and reaction entries, from commit `9fa57c5`, on
a c7a.4xlarge in us-west-2, as 3b's: 16 vCPUs of an AMD EPYC 9R14, 31 GiB, Ubuntu 24.04.5,
Temurin JDK 25.0.5.1, XLA's CPU plugin. All 1,569 tests of the suite passed. Four runs
crashed: every PJRT run at 4096 × 4096 (Orbium's rule and the three wrapping variants) ended
with `std::bad_alloc` in the plugin. The other runs and the check found no problems.

| Executor | Run | Size | Compile | Warm-up, per step | Steady, per step | Cells a second | Kernel weights a second |
|---|---|---|---|---|---|---|---|
| PJRT (CPU plugin) | Orbium's rule, a swarm | 4096 × 4096 | – | – (5 steps) | – (50 steps) | – | – |
| PJRT (CPU plugin) | M limus | 2048 × 2048 | 303.0 ms | 1,760 ms (3 steps) | 1,726 ms (20 steps) | 2.4 M | 49.0 G |
| CPU executor | Orbium's rule, a swarm | 512 × 512 | 73.0 ms | 430.7 ms (1 step) | 282.3 ms (5 steps) | 0.9 M | 0.6 G |
| CPU executor | M limus | 256 × 256 | 364.2 ms | 2,791 ms (1 step) | 2,693 ms (5 steps) | 0.0 M | 0.5 G |

| Executor | Variant | Size | Steady, per step | Of its baseline | Kernel weights a second |
|---|---|---|---|---|---|
| PJRT (CPU plugin) | the kernel by crossCorrelate, the composite | 1024 × 1024 | 40.7 ms (20 steps) | 100% | 16.1 G |
| PJRT (CPU plugin) | the kernel by crossCorrelate's expansion | 1024 × 1024 | 686.1 ms (20 steps) | 1687% | 1.0 G |
| PJRT (CPU plugin) | the kernel by windows and a block's dot | 1024 × 1024 | 44.6 ms (20 steps) | 110% | 14.7 G |
| PJRT (CPU plugin) | wrapping, by wrapped's border | 4096 × 4096 | skipped: the run crashed | – | – |
| PJRT (CPU plugin) | no wrapping, 0 beyond the edges | 4096 × 4096 | skipped: the run crashed | – | – |
| PJRT (CPU plugin) | wrapping, by a border without the barrier | 4096 × 4096 | skipped: the run crashed | – | – |
| PJRT (CPU plugin) | one map writing three channels | 2048 × 2048 | 1,737 ms (20 steps) | 100% | 48.7 G |
| PJRT (CPU plugin) | a map for each channel | 2048 × 2048 | 1,727 ms (20 steps) | 99% | 49.0 G |
| CPU executor | the kernel by crossCorrelate, the composite | 256 × 256 | 110.8 ms (3 steps) | 100% | 0.4 G |
| CPU executor | the kernel by crossCorrelate's expansion | 256 × 256 | 945.6 ms (3 steps) | 853% | 0.0 G |
| CPU executor | the kernel by windows and a block's dot | 256 × 256 | 237.9 ms (3 steps) | 215% | 0.2 G |
| CPU executor | wrapping, by wrapped's border | 512 × 512 | 289.2 ms (3 steps) | 100% | 0.6 G |
| CPU executor | no wrapping, 0 beyond the edges | 512 × 512 | 269.8 ms (3 steps) | 93% | 0.6 G |
| CPU executor | wrapping, by a border without the barrier | 512 × 512 | 326.4 ms (3 steps) | 113% | 0.5 G |
| CPU executor | one map writing three channels | 128 × 128 | 910.7 ms (3 steps) | 100% | 0.4 G |
| CPU executor | a map for each channel | 128 × 128 | 906.3 ms (3 steps) | 100% | 0.4 G |

| Check, 50 steps | Executor | Mass | Max | Σ a·cos θx | Σ a·sin θx | Channels' masses |
|---|---|---|---|---|---|---|
| orbium | PJRT (CPU plugin) | 73.418689 | 1.000000 | -69.926935 | -21.327225 | 73.4187 |
| swarm | PJRT (CPU plugin) | 587.385231 | 1.000000 | 182.583261 | 328.357887 | 587.3852 |
| limus | PJRT (CPU plugin) | 1352.034631 | 3.000000 | -881.071610 | 996.459415 | 463.0380, 332.2497, 556.7470 |
| orbium | CPU executor | 73.418757 | 1.000000 | -69.927004 | -21.327230 | 73.4188 |
| swarm | CPU executor | 587.385776 | 1.000000 | 182.583488 | 328.358112 | 587.3858 |
| limus | CPU executor | 1352.033754 | 3.000000 | -881.070285 | 996.459465 | 463.0370, 332.2497, 556.7471 |

The four crashed runs, rerun by hand on the same instance at 2048 × 2048 (and Orbium's rule
at 1024 × 1024), with their peak memory:

| Executor | Run | Size | Steady, per step | Of its baseline | Kernel weights a second | Peak memory |
|---|---|---|---|---|---|---|
| PJRT (CPU plugin) | Orbium's rule, a swarm | 1024 × 1024 | 44.3 ms (3 steps) | – | 14.8 G | 333 MiB |
| PJRT (CPU plugin) | Orbium's rule, a swarm | 2048 × 2048 | 72.0 ms (50 steps) | – | 36.4 G | 683 MiB |
| PJRT (CPU plugin) | wrapping, by wrapped's border | 2048 × 2048 | 72.7 ms (20 steps) | 100% | 36.1 G | 610 MiB |
| PJRT (CPU plugin) | no wrapping, 0 beyond the edges | 2048 × 2048 | 71.3 ms (20 steps) | 98% | 36.8 G | 599 MiB |
| PJRT (CPU plugin) | wrapping, by a border without the barrier | 2048 × 2048 | 74.9 ms (20 steps) | 103% | 35.0 G | 620 MiB |

**The crash isn't the machine running out of memory.** At 2048 × 2048 the runs need under
700 MiB; at 4096 × 4096 they'd need about 2.7 GB of the 31 GiB. The same run at 4096 × 4096
succeeds in the development container, x86-64 Linux with 2 cores and 7 GB, at a peak of
1.2 GB, and on macOS, the GPUs and the TPU. It fails the same way on the c7i, so the plugin
asks for one impossible allocation on these 16-core AVX-512 machines: a problem to report,
recorded here rather than worked around.

**The fastest CPU for Lenia:** 36 billion kernel weights a second for Orbium's rule and 49
billion for M limus, 2.5 to 3 times the M3 Max's. M limus's 15 convolutions keep the 16 cores
busiest.

**Wrapping costs nothing:** 98% without it, and 103% without the barrier.

## EC2 c7i.4xlarge, Intel

Recorded 2026-12-25 with the harness's lenia and reaction entries, from commit `9fa57c5`, on
a c7i.4xlarge in us-west-2, as 3b's: 16 vCPUs of an Intel Xeon Platinum 8488C, 31 GiB, Ubuntu
24.04.5, Temurin JDK 25.0.5.1, XLA's CPU plugin. All 1,569 tests of the suite passed. The same
four runs crashed as on the c7a, with `std::bad_alloc`; the others and the check found no
problems.

| Executor | Run | Size | Compile | Warm-up, per step | Steady, per step | Cells a second | Kernel weights a second |
|---|---|---|---|---|---|---|---|
| PJRT (CPU plugin) | Orbium's rule, a swarm | 4096 × 4096 | – | – (5 steps) | – (50 steps) | – | – |
| PJRT (CPU plugin) | M limus | 2048 × 2048 | 358.4 ms | 3,417 ms (3 steps) | 3,374 ms (20 steps) | 1.2 M | 25.1 G |
| CPU executor | Orbium's rule, a swarm | 512 × 512 | 82.6 ms | 445.2 ms (1 step) | 287.4 ms (5 steps) | 0.9 M | 0.6 G |
| CPU executor | M limus | 256 × 256 | 362.1 ms | 3,181 ms (1 step) | 2,978 ms (5 steps) | 0.0 M | 0.4 G |

| Executor | Variant | Size | Steady, per step | Of its baseline | Kernel weights a second |
|---|---|---|---|---|---|
| PJRT (CPU plugin) | the kernel by crossCorrelate, the composite | 1024 × 1024 | 69.8 ms (20 steps) | 100% | 9.4 G |
| PJRT (CPU plugin) | the kernel by crossCorrelate's expansion | 1024 × 1024 | 907.7 ms (20 steps) | 1300% | 0.7 G |
| PJRT (CPU plugin) | the kernel by windows and a block's dot | 1024 × 1024 | 51.2 ms (20 steps) | 73% | 12.8 G |
| PJRT (CPU plugin) | wrapping, by wrapped's border | 4096 × 4096 | skipped: the run crashed | – | – |
| PJRT (CPU plugin) | no wrapping, 0 beyond the edges | 4096 × 4096 | skipped: the run crashed | – | – |
| PJRT (CPU plugin) | wrapping, by a border without the barrier | 4096 × 4096 | skipped: the run crashed | – | – |
| PJRT (CPU plugin) | one map writing three channels | 2048 × 2048 | 3,377 ms (20 steps) | 100% | 25.0 G |
| PJRT (CPU plugin) | a map for each channel | 2048 × 2048 | 3,385 ms (20 steps) | 100% | 25.0 G |
| CPU executor | the kernel by crossCorrelate, the composite | 256 × 256 | 109.1 ms (3 steps) | 100% | 0.4 G |
| CPU executor | the kernel by crossCorrelate's expansion | 256 × 256 | 916.4 ms (3 steps) | 840% | 0.0 G |
| CPU executor | the kernel by windows and a block's dot | 256 × 256 | 234.6 ms (3 steps) | 215% | 0.2 G |
| CPU executor | wrapping, by wrapped's border | 512 × 512 | 292.6 ms (3 steps) | 100% | 0.6 G |
| CPU executor | no wrapping, 0 beyond the edges | 512 × 512 | 274.7 ms (3 steps) | 94% | 0.6 G |
| CPU executor | wrapping, by a border without the barrier | 512 × 512 | 323.5 ms (3 steps) | 111% | 0.5 G |
| CPU executor | one map writing three channels | 128 × 128 | 927.4 ms (3 steps) | 100% | 0.4 G |
| CPU executor | a map for each channel | 128 × 128 | 924.1 ms (3 steps) | 100% | 0.4 G |

| Check, 50 steps | Executor | Mass | Max | Σ a·cos θx | Σ a·sin θx | Channels' masses |
|---|---|---|---|---|---|---|
| orbium | PJRT (CPU plugin) | 73.418689 | 1.000000 | -69.926935 | -21.327225 | 73.4187 |
| swarm | PJRT (CPU plugin) | 587.385231 | 1.000000 | 182.583261 | 328.357887 | 587.3852 |
| limus | PJRT (CPU plugin) | 1352.034631 | 3.000000 | -881.071610 | 996.459415 | 463.0380, 332.2497, 556.7470 |
| orbium | CPU executor | 73.418757 | 1.000000 | -69.927004 | -21.327230 | 73.4188 |
| swarm | CPU executor | 587.385776 | 1.000000 | 182.583488 | 328.358112 | 587.3858 |
| limus | CPU executor | 1352.033754 | 3.000000 | -881.070285 | 996.459465 | 463.0370, 332.2497, 556.7471 |

The four crashed runs, rerun by hand on the same instance as on the c7a:

| Executor | Run | Size | Steady, per step | Of its baseline | Kernel weights a second | Peak memory |
|---|---|---|---|---|---|---|
| PJRT (CPU plugin) | Orbium's rule, a swarm | 1024 × 1024 | 75.2 ms (3 steps) | – | 8.7 G | 473 MiB |
| PJRT (CPU plugin) | Orbium's rule, a swarm | 2048 × 2048 | 134.2 ms (50 steps) | – | 19.5 G | 658 MiB |
| PJRT (CPU plugin) | wrapping, by wrapped's border | 2048 × 2048 | 134.7 ms (20 steps) | 100% | 19.5 G | 648 MiB |
| PJRT (CPU plugin) | no wrapping, 0 beyond the edges | 2048 × 2048 | 136.2 ms (20 steps) | 101% | 19.2 G | 635 MiB |
| PJRT (CPU plugin) | wrapping, by a border without the barrier | 2048 × 2048 | 138.0 ms (20 steps) | 102% | 19.0 G | 618 MiB |

**Half the c7a's speed,** 19.5 and 25 billion kernel weights a second: the c7i's 16 vCPUs are
8 cores with two threads each, and convolutions need cores.

**Windows with a block's `dot` beat the convolution** here, at 73% of its time, where on the
c7a they take 110%.

**Wrapping costs nothing:** 101% without it, 102% without the barrier.

**Its PJRT check is the c7a's to every digit,** the same plugin on x86-64.

## NVIDIA GeForce RTX 5070 Ti, Windows through WSL2

Recorded 2026-12-25 with the harness's lenia and reaction entries, from commit `9fa57c5`, as
3a's and 3b's: an AMD Ryzen 9 9900X (12 cores, 24 threads) with 31 GiB for WSL2 and an NVIDIA
GeForce RTX 5070 Ti (16 GiB, driver 610.88), Ubuntu 24.04.5 under WSL2, JAX's CUDA 13
plugin. All 1,569 tests of the suite passed, and the entries found no problems.

| Executor | Run | Size | Compile | Warm-up, per step | Steady, per step | Cells a second | Kernel weights a second |
|---|---|---|---|---|---|---|---|
| PJRT (CUDA plugin) | Orbium's rule, a swarm | 4096 × 4096 | 1,893 ms | 20.2 ms (5 steps) | 10.2 ms (50 steps) | 1,645 M | 1,028 G |
| PJRT (CUDA plugin) | M limus | 2048 × 2048 | 9,046 ms | 92.9 ms (3 steps) | 70.7 ms (20 steps) | 59.3 M | 1,196 G |
| CPU executor | Orbium's rule, a swarm | 512 × 512 | 74.2 ms | 273.2 ms (1 step) | 168.1 ms (5 steps) | 1.6 M | 1.0 G |
| CPU executor | M limus | 256 × 256 | 245.8 ms | 1,776 ms (1 step) | 1,611 ms (5 steps) | 0.0 M | 0.8 G |

| Executor | Variant | Size | Steady, per step | Of its baseline | Kernel weights a second |
|---|---|---|---|---|---|
| PJRT (CUDA plugin) | the kernel by crossCorrelate, the composite | 1024 × 1024 | 1.18 ms (20 steps) | 100% | 557 G |
| PJRT (CUDA plugin) | the kernel by crossCorrelate's expansion | 1024 × 1024 | 21.1 ms (20 steps) | 1796% | 31.0 G |
| PJRT (CUDA plugin) | the kernel by windows and a block's dot | 1024 × 1024 | 0.98 ms (20 steps) | 83% | 670 G |
| PJRT (CUDA plugin) | wrapping, by wrapped's border | 4096 × 4096 | 11.6 ms (20 steps) | 100% | 906 G |
| PJRT (CUDA plugin) | no wrapping, 0 beyond the edges | 4096 × 4096 | 12.1 ms (20 steps) | 104% | 868 G |
| PJRT (CUDA plugin) | wrapping, by a border without the barrier | 4096 × 4096 | 10.9 ms (20 steps) | 94% | 960 G |
| PJRT (CUDA plugin) | one map writing three channels | 2048 × 2048 | 71.5 ms (20 steps) | 100% | 1,183 G |
| PJRT (CUDA plugin) | a map for each channel | 2048 × 2048 | 71.3 ms (20 steps) | 100% | 1,186 G |
| CPU executor | the kernel by crossCorrelate, the composite | 256 × 256 | 68.2 ms (3 steps) | 100% | 0.6 G |
| CPU executor | the kernel by crossCorrelate's expansion | 256 × 256 | 487.9 ms (3 steps) | 716% | 0.1 G |
| CPU executor | the kernel by windows and a block's dot | 256 × 256 | 155.4 ms (3 steps) | 228% | 0.3 G |
| CPU executor | wrapping, by wrapped's border | 512 × 512 | 172.6 ms (3 steps) | 100% | 0.9 G |
| CPU executor | no wrapping, 0 beyond the edges | 512 × 512 | 162.3 ms (3 steps) | 94% | 1.0 G |
| CPU executor | wrapping, by a border without the barrier | 512 × 512 | 190.5 ms (3 steps) | 110% | 0.9 G |
| CPU executor | one map writing three channels | 128 × 128 | 522.8 ms (3 steps) | 100% | 0.6 G |
| CPU executor | a map for each channel | 128 × 128 | 529.4 ms (3 steps) | 101% | 0.6 G |

| Check, 50 steps | Executor | Mass | Max | Σ a·cos θx | Σ a·sin θx | Channels' masses |
|---|---|---|---|---|---|---|
| orbium | PJRT (CUDA plugin) | 73.418783 | 1.000000 | -69.927030 | -21.327230 | 73.4188 |
| swarm | PJRT (CUDA plugin) | 587.385710 | 1.000000 | 182.583550 | 328.358162 | 587.3857 |
| limus | PJRT (CUDA plugin) | 1352.033809 | 3.000000 | -881.070286 | 996.459533 | 463.0370, 332.2497, 556.7471 |
| orbium | CPU executor | 73.418757 | 1.000000 | -69.927004 | -21.327230 | 73.4188 |
| swarm | CPU executor | 587.385776 | 1.000000 | 182.583488 | 328.358112 | 587.3858 |
| limus | CPU executor | 1352.033754 | 3.000000 | -881.070285 | 996.459465 | 463.0370, 332.2497, 556.7471 |

**The fastest machine, by a wide margin:** Orbium's rule in 10.2 ms a step on 16.8 million
cells, a trillion kernel weights a second, 72 times the M3 Max's rate; M limus in 70.7 ms,
1.2 trillion: nearly twice the L4's speed.

**Windows with a block's `dot` beat the convolution** by 17%, as on the L4, and the border
built by hand is 6% faster than `wrapped`'s.

**Compiling is quick:** 1.9 seconds for Orbium's rule and 9 for M limus, a tenth of the L4's.

**Its check is the L4's to every digit,** the same plugin on another GPU.

## Lenia across the machines

| Machine | Orbium's rule, per step | Kernel weights a second | M limus, 2048 × 2048, per step | Kernel weights a second |
|---|---|---|---|---|
| macOS, Apple M3 Max | 731 ms, 4096 × 4096 | 14.3 G | 5,252 ms | 16.1 G |
| EC2 c7a.4xlarge | 72.0 ms, 2048 × 2048 | 36.4 G | 1,726 ms | 49.0 G |
| EC2 c7i.4xlarge | 134.2 ms, 2048 × 2048 | 19.5 G | 3,374 ms | 25.1 G |
| TPU v5e | 4,464 ms, 4096 × 4096 | 2.3 G | 29,743 ms | 2.8 G |
| NVIDIA L4 | 18.7 ms, 4096 × 4096 | 561 G | 135.0 ms | 626 G |
| RTX 5070 Ti | 10.2 ms, 4096 × 4096 | 1,028 G | 70.7 ms | 1,196 G |

The variants on PJRT, each as a share of its baseline's time (the composite's, `wrapped`'s
border's, one `map`'s), at 1024 × 1024, 4096 × 4096 (the c7a's and c7i's at 2048 × 2048) and
2048 × 2048:

| Machine | The kernel by its expansion | By windows and a block's `dot` | 0 beyond the edges | The border without its barrier | A `map` for each channel |
|---|---|---|---|---|---|
| macOS, Apple M3 Max | 400% | 118% | 98% | 100% | 100% |
| EC2 c7a.4xlarge | 1687% | 110% | 98% | 103% | 99% |
| EC2 c7i.4xlarge | 1300% | 73% | 101% | 102% | 100% |
| TPU v5e | 8% | 2% | 100% | 101% | 100% |
| NVIDIA L4 | 3656% | 81% | 100% | 91% | 102% |
| RTX 5070 Ti | 1796% | 83% | 104% | 94% | 100% |

**The best lowering of the kernel depends on the device.** `convolution` is best on the CPUs
but the c7i, close on the GPUs, and fifty times worse than a `dot` on the TPU: 3c.3's choice
of one lowering for every PJRT device is right for some and very wrong for one. The
expansion, how the earlier examples computed their neighbourhoods, beats the convolution only on
the TPU.

**Wrapping is free everywhere,** within 4% of 0 beyond the edges, where 3b measured it costing
1.6 to 4.8 times as much for its windows. The border built by hand, without a barrier, takes
within 3% of `wrapped`'s time on the CPUs and the TPU, and 6% to 9% less on the GPUs, where the
barrier itself isn't the reason (see the L4's section).

**One `map` for three channels saves nothing measurable** on any machine: the 15
convolutions are the step.

**The CPU executor ranks the variants alike everywhere:** the expansion 7 to 12 times the
direct sum's time, windows 2.1 to 2.9 times, wrapping by rolls 6% to 15% over 0 beyond the
edges, and the border built from slices and joins 10% to 17% over rolls. Its check's
statistics are the same to every digit on all six machines.

**The executors agree everywhere,** every PJRT check within 1.5e-5 of the larger statistic, or
of 1: M limus's on the CPU plugin and the TPU, 1.3e-5 and 1.5e-5, are the furthest, and
Orbium's and the swarm's are within 1.6e-6. The harness's comparison with macOS's, at 1e-4,
passes on every machine.
