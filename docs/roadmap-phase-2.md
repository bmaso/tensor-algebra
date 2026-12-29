# Phase 2 roadmap: a PJRT executor

**Goal:** a PJRT executor for tensor-algebra. It translates tensor-algebra programs into
StableHLO modules, compiles them with a PJRT plugin, and runs them, on any hardware that has a
PJRT plugin. Phase 2 is done when a 10,000 × 10,000 Game of Life runs through it on:

- Apple Silicon CPU, on macOS;
- Intel and AMD CPUs, on Linux (AWS EC2);
- NVIDIA GPUs, on Linux (AWS EC2);
- Google TPUs, on Linux (a GCP TPU VM).

The CPU executor from phase 1 stays the reference: every PJRT result is checked against it.

**Status:** phase 2 is complete; see [Phase 2 outcome](#phase-2-outcome). The NVIDIA GPU run
was on Google Cloud rather than EC2, whose GPU quota wasn't granted.

The slices are worked on in order. Each one's goals are drafted and decided, its plan drafted
and approved, then it is implemented, tested and committed before the next one starts.

## The PJRT spike (done)

A side project outside this repository settled whether phase 2 can start on macOS. From Scala
on an M3 Max, with the Foreign Function & Memory API, it:

1. built the XLA CPU plugin for macOS on Apple Silicon from the OpenXLA sources (no usable
   prebuilt plugin exists for macOS);
2. loaded it and read its PJRT C API version, 0.120;
3. created a client, compiled a hand-written StableHLO module adding two 4-element `f32`
   arrays, copied two arrays to the device, executed, copied the result back, and checked it;
4. released everything.

What it settled:

- The plugin accepts StableHLO as MLIR text, so programs can be translated to text; no
  bytecode serializer is needed.
- Hand-written FFM bindings work, with struct sizes and field offsets generated from the PJRT
  header by a small C program rather than written by hand.
- A hand-encoded compile options message (one replica, one partition) is accepted.
- So the order below starts on macOS.

## Decisions made

**How StableHLO is exposed.** StableHLO's operations are the translator's target, not
tensor-algebra's vocabulary. Programs stay executor-neutral, and the primitives grow only as
far as needed to write Game of Life the way one naturally would with StableHLO:

- a windowed reduction, for a cell's neighbour count (`reduce_window`);
- `compare` and `select`, for the rule;
- a loop, for running generations on the device.

Each new primitive is implemented by the CPU executor too, so every primitive stays portable
and testable against it. Executor-specific operations, and composites that lower to native
operations (`matmul` to `dot_general`), were discussed and left for later.

**Loops with intermediate results.** A loop has an initial state, a body, a termination
condition and an emit interval, a count of iterations. It runs as a sequence of device
executions: each is one StableHLO `while` that stops after the interval's iterations or when
the condition holds, with the state staying on the device in between. Its result is an fs2
`Stream[F, …]` of snapshots, one per interval, ending with the final state.

- An emit *condition* (emit when a predicate holds) is a possible later extension.
- Emitting on a timer was rejected: the number of iterations between snapshots would differ
  from device to device and run to run, and the host and device would contend for the state.

**Tensors stay on the device.** Between runs, and between a loop's chunks, tensors stay on the
device; only snapshots are copied back. Without this, each 10,000 × 10,000 generation would
copy 100 MB each way.

## Slices

### Foundations

**1. PJRT bindings.** A new `pjrt` subproject, so `core` gains no native dependency, grown
from the spike's bindings and generated layouts. Native handles as cats-effect `Resource`s,
PJRT's completion events as `Async` effects, errors as exceptions carrying the plugin's
message. The plugin found by configuration, and its API version checked when loaded. Done when
the add-two-arrays round trip runs as a test on macOS, skipped where no plugin is configured.
*Done:* 91f8d27.

**2. Device-resident tensors.** A device tensor type in `core`, with explicit copies to and
from `HostTensor`, and executors taking device tensors as inputs and returning them as
outputs. On the CPU executor, the device is host memory, so the API is the same for every
executor. The largest API design of the phase, which is why it comes early.
*Done:* 6c8d4f4.

### The PJRT executor, on macOS

**3. The PJRT executor and its first operations.** The StableHLO emitter, the mapping of
dimensions to StableHLO's positional axes, the element types (`U8` → `ui8`, `I32` → `i32`,
`I64` → `i64`, `F32` → `f32`, `F64` → `f64`), and `compile`, `run`, `runInto` and `explain`.
Translates `slice`, `broadcast`, `reshape`, `pivot` and `join`. Differential tests run every
operation's specs and properties on both executors and compare: exactly for integers, within a
tolerance for floating point.
*Done:* 9cf3e7e.

**4. The remaining phase 1 operations.** `translate`, `reduce`, `cast` and `gather`, with their
exact edge cases: fill values, `cast`'s saturation and NaN rule, and `gather`'s out-of-bounds
policies. Milestone: phase 1's Game of Life runs unchanged on the PJRT executor on macOS.
*Done:* 9835944.

| tensor-algebra | StableHLO |
|---|---|
| `translate` | `pad` with the fill value, then `slice` |
| `slice` | `slice` |
| `broadcast` | `broadcast_in_dim`, with a `reshape` for repeats |
| `reshape` | `reshape` |
| `pivot` | `transpose` |
| `join` | `concatenate` |
| `reduce` | `reduce` with add, multiply, max or min |
| `cast` | `convert`, with explicit clamping where our saturating rules differ |
| `gather` | `gather`, with `clamp` or `select` for the out-of-bounds policies |

**5. Linux CPU in CI.** The Linux CPU plugin, taken from its wheel, and a CI job running the
PJRT test suite on every push, so that every later slice is checked on a second platform.
*Done:* 23c6675 (the plugin built from XLA, not taken from a wheel) and 0d48f9f.

### New primitives for Game of Life

**6. `compare` and `select`.** First decided: whether `compare` returns `U8` 0 or 1, or a new
`Bool` element type is added. Both operations implemented by the CPU executor and translated,
with differential tests.
*Done:* a1d3f53 (a new `Bool` element type).

**7. Windowed reduction.** A reduction over a sliding window, such as a 3 × 3 sum, implemented
by the CPU executor and translated to `reduce_window`.
*Done:* a154171.

### Loops

**8. The loop primitive.** The program node (initial state, body, termination condition, emit
interval) and its result as an fs2 stream of snapshots, implemented first by the CPU executor.
Settles what a loop's state is (one tensor or several) and what a snapshot carries (the whole
state or a chosen part).
*Done:* b8b84a2 (a state of one or more tensors; snapshots carry the whole state).

**9. Loops on PJRT.** Each chunk one StableHLO `while`, the state staying on the device between
chunks, and only snapshots copied back. Differential tests against slice 8's CPU results.
*Done:* e4a0af3.

### Game of Life, and the environments

**10. Game of Life, written naturally.** A second Life example using slices 6 to 9, whose
snapshots match phase 1's Life exactly. The 10,000 × 10,000 run and its measurements on macOS,
on both executors.
*Done:* 321bbdc.

**11. The environment harness.** A runnable jar, and a script for each environment that runs
the test suite and the Life comparison and writes a results file. Used for the Linux CPU
measurement runs on EC2, on Intel and AMD.
*Done:* 4497f2a and 6b642ee.

**12. NVIDIA GPU.** Obtain and check the CUDA PJRT plugin, run the harness on an EC2 GPU
instance, and record the results.
*Done:* 91b1458 and fc6eb48, on an L4 on Google Cloud.

**13. Google TPU.** Obtain and check `libtpu`'s PJRT plugin, run the harness on a GCP TPU VM,
and record the results. TPU quota may delay this slice; its code and script can be finished
first and its results recorded once access comes through.
*Done:* d45b3d1 to e18d840, on a TPU v5e.

### Wrap-up

**14. Documentation.** The guide, the operations reference (the new primitives, and how each
operation translates to StableHLO), the Life walkthrough with both versions, plugin setup on
each platform, the measurements, and the README updated for phase 2.
*Done:* the commit that adds this line.

## Decisions made in the slices

| Decision | Slice | Outcome |
|---|---|---|
| Where the bindings live | 1 | A `pjrt` subproject; `core` has no native dependency |
| Struct layouts | 1 | Generated from `pjrt_c_api.h` by `gen_layout.c`, never written by hand |
| Device tensors | 2 | `DeviceTensor`, immutable, owned by its executor; on the CPU executor, host memory |
| Dimensions to axes | 3 | One axis per dimension of the support, highest first, so `_X` varies fastest |
| The CPU plugin | 5 | Built from XLA at a pinned commit and published as release assets, for Linux and macOS |
| `compare`'s result | 6 | A new `Bool` element type, with `Max` as "any" and `Min` as "all" |
| `reduceWindow`'s defaults | 7 | Centred anchor, odd sizes only without one; the reduction's identity as fill |
| A loop's state and snapshots | 8 | One or more tensors; each snapshot carries the whole state; the condition is checked before each iteration |
| Loops on PJRT | 9 | One StableHLO `while` per chunk, body and condition as functions |
| Small windows | 10 | Up to 32 positions as shifted copies, stacked and reduced: XLA's CPU backend is much slower on `reduce_window` |
| The harness | 11 | A bundle that runs the suites and Life with only a JDK, one script per environment |
| The GPU and TPU plugins | 12, 13 | From PyPI, pinned by hash: JAX's CUDA plugin with NVIDIA's libraries in lock files, and `libtpu` |
| Copies to the host | 13 | Always row-major, with an explicit host layout, whatever order the device keeps |
| `F64` on a TPU | 13 | Emulated by XLA; the tests compare it within a tolerance, and the guide describes the differences |
| Floating-point `Max` and `Min` | 4, 12 | Comparisons and selects, with ties between 0.0 and −0.0 decided by the sign bit: XLA's GPU compiler doesn't keep signed zeros through arithmetic |

## Questions answered

- **How to obtain the GPU and TPU plugins:** from PyPI. The CUDA plugin is JAX's
  `jax-cuda13-pjrt` or `jax-cuda12-pjrt`, which needs NVIDIA's libraries, also from PyPI;
  the TPU plugin is `libtpu.so` inside Google's `libtpu` wheel. Only the CPU plugin had to be
  built. All of them are pinned in `pjrt/native/plugins.txt`, and CI checks every wheel.
- **Cloud access and cost:** EC2's GPU quota request was refused for a new account, so the GPU
  run was on Google Cloud, which had L4 quota but no free L4s in the first few regions tried;
  `asia-east1-b` had one. The TPU v5e was available in `us-central1-a`. Each run cost a few
  dollars.
- **`U8` on TPUs:** correct, and fast enough: the loop version of Life is fastest on the TPU.
- **Matching our semantics exactly:** done everywhere, with three findings. A TPU emulates
  `F64`, so its results differ from IEEE 754 doubles (see the guide); XLA's GPU compiler
  doesn't keep signed zeros through arithmetic, so `Max` and `Min` read the sign bit; and a
  TPU keeps buffers in its own memory order, so copies to the host ask for row-major order.
  `cast`'s saturation, `gather`'s policies and NaN handling are written out with comparisons
  and selects, and pass on every platform.
- **Device memory limits:** not explored. The 10,000 × 10,000 runs fit easily on a 16 GB
  TPU and a 24 GB GPU; what happens when a program doesn't fit is whatever the plugin
  reports, raised as an exception.
- **StableHLO versions:** every plugin accepts the MLIR text the executor writes. The CPU and
  TPU plugins implement PJRT C API 0.120, the CUDA plugin 0.118; the bindings accept any
  plugin with the same major version that has the functions they call.

## Phase 2 outcome

Phase 2 is complete.

- **What exists:** a `pjrt` subproject with FFM bindings to the PJRT C API; a PJRT executor
  that translates programs to StableHLO and runs them through any plugin, with device
  tensors and loops; three new primitives (`compare`, `select`, `reduceWindow`) and a `Bool`
  element type, on both executors; loops as fs2 streams of snapshots; Life written both ways;
  and a harness that runs the test suite and Life on a new machine.
- **Where it runs:** macOS on Apple silicon; Linux on Intel and AMD; an NVIDIA L4 GPU; a
  Google TPU v5e. Every platform passes the whole test suite and computes the same
  generations of Life.
- **What the measurements show:** the loop version of Life takes 1.8 ms per generation on
  the TPU and 3.5 ms on the GPU, at 10,000 × 10,000, against 13.6 ms on the M3 Max's CPU
  plugin and 1.4 s on the CPU executor. See [Measurements](measurements/life.md).
- **Left for later:** everything in the list below, and a TPU run of the final commit
  before the first release, since slice 12's change to `Max` and `Min` was tested on CPUs
  and the GPU but not on a TPU.

## Out of scope for phase 2

- The rest of StableHLO's operations, beyond what Game of Life needs.
- An emit condition for loops, and timer-based emits.
- `if` and `case`.
- Composites that lower to native operations, and executor-specific operations.
- Several devices at once, and sharding a program across them.
- Our own planner: XLA does the fusion, scheduling and parallelism for PJRT programs.
- Apple GPUs, unless a usable Metal PJRT plugin turns up.
