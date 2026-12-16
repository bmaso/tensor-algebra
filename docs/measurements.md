# Measurements

Game of Life on a random 10,000 × 10,000 grid (100 million cells, seed 1, density 0.3), in
both versions, on both executors:

- **classic** is phase 1's `Life.program`, the walkthrough in [Life](life.md): eight
  translations and the grid joined and summed into a code per cell, then an 18-entry rule
  table looked up with `gather`. `LifeMain` runs it once per generation.
- **loop** is `LifeLoop.loop`: a 3 × 3 `reduceWindow` sum, two comparisons and two
  `select`s, run as a `Loop`. On the PJRT executor, all the generations between two
  snapshots are one device execution, with the grid staying on the device.

Both versions give the same generations: within each executor, both runs end with the same
final-grid hash, and every machine ends with the same hashes as every other.

The macOS runs were taken by hand with `LifeMain`; the Linux runs with the
[harness](harness.md), which runs the same four commands after the whole test suite.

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
equal, is a planner's job (see [Life](life.md#the-big-run)).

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

## Across the machines

Steady time per generation:

| Executor | Program | macOS, M3 Max | c7i (Intel) | c7a (AMD) |
|---|---|---|---|---|
| PJRT (CPU plugin) | classic | 24.5 ms | 152.8 ms | 194.6 ms |
| PJRT (CPU plugin) | loop | 13.6 ms | 7.5 ms | 10.3 ms |
| CPU executor | classic | 1,108 ms | 1,923 ms | 2,248 ms |
| CPU executor | loop | 1,411 ms | 2,512 ms | 2,597 ms |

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
