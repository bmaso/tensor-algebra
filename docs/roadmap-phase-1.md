# Phase 1 roadmap: Game of Life on a CPU executor

**Goal:** settle the client API, build a CPU reference executor and the operations
Conway's Game of Life needs, and document all of it.

Development proceeds in slices, one commit per slice. Each slice is independently
describable and testable, and leaves the build green.

**Out of scope for phase 1:**

- GPU execution, planning and fusion (the CPU executor computes each operation in full)
- data larger than memory, and streaming from disk
- `iterate`/`scan` as in-program operations (Life loops in Scala over a compiled step)
- `map`/`explode` and the scalar-function language
- custom reductions, whose combining functions need that scalar-function language (phase 1
  has the closed set `Sum`, `Product`, `Max`, `Min`)
- multi-dimensional and batched `gather`, and an out-of-bounds policy that fails the run
- `scatter`, `reverse`, and wrap-around (`Wrap`) boundaries

## Foundations

### 0. Build and test scaffolding

- munit, munit-cats-effect and munit-scalacheck.
- Minimum JDK 22, required by the Foreign Function & Memory API.
- A GitHub Actions workflow running `sbt test`.
- *Done when:* CI passes on a trivial test.

### 1. `Dim`, `Shape`, `Index`

- Move the POC files in.
- Tests: canonical form (entries equal to the default are dropped; equal values compare
  equal); `support`, `order`, `dimensionality`, `isCompact`, `compacted`, `contains`;
  `indices` visits every element exactly once; property tests that construction is
  independent of entry order.
- *Done when:* the shape vocabulary is implemented, tested and described in the README.

### 2. Element types

- `ElemType[E]` with a host type per element type; tags `U8`, `I32`, `I64`, `F64`.
- Range-checked conversions.
- *Done when:* round-trip and out-of-range tests pass.

### 3. `HostTensor`

- Off-heap (`MemorySegment`), allocated and freed as a `Resource`.
- Read and write by `Index`; `fromArray`/`toArray`; layout with `_X` varying fastest.
- *Done when:* allocation, access and release (including release on error) are tested.

## Client API skeleton

### 4. Program graph

- Symbolic `Size`, with shapes allowed to contain symbolic sizes.
- `Expr[E]` nodes, `Const` (`tabulate`, `fromArray`) and `Input`.
- `Program` with typed input and output ports.
- Shape inference, and a readable printout of the graph.
- *Done when:* a leaves-only program can be built, its shapes inferred, and its graph printed.

### 5. CPU executor and the run API

- `Executor[F]`, `Sizing`, `compile` (binds sizes, validates shapes), `explain`.
- `run` returning outputs as a `Resource`, and `runInto` writing into caller-supplied buffers.
- *Done when:* an identity program (output = input) runs end to end. This fixes the shape
  of the client API before any real operations exist.

## Operations Life needs

Each operation slice includes shape inference, CPU evaluation and tests.

### 6. `translate` and `slice`

With `Boundary.Fill(v)` for cells shifted in from outside the grid.

### 7. `broadcast`, `reshape`, `pivot`

`pivot` isn't needed for Life, but slice 9 uses it to test matrix multiplication.

### 8. `join`

Stacking along a new dimension, and concatenating along an existing one.

### 9. `reduce` and `cast`

- `reduce` over a set of named dimensions with a reduction (`Sum`, `Product`, `Max`, `Min`),
  written `x.reduce(_Z, _W)(Sum)`.
- `cast` between element types: integers wrap when narrowed; floating point to integer
  truncates and saturates.
- Test: matrix multiplication built from slices 7–9 reproduces the two 2020 matmul test
  vectors in [`2020-test-vectors.md`](2020-test-vectors.md).

### 10. `crossCorrelate`

- A derived operation: a library function built from primitives, not a new primitive,
  written `m.crossCorrelate(k)` like the primitives. Any number of dimensions (the kernel's
  support), an anchor (the centre by default) and a fill value.
- `matmul` moves from the slice 9 tests into the library as a derived operation too.
- Test: reproduces the three 2020 cross-correlation test vectors.

### 11. `gather`

- `table.gather(indices)`: lookup into a table along at most one dimension, with `U8`,
  `I32` or `I64` indices (floating-point indices don't compile) and an out-of-bounds policy
  (`OutOfBounds.Fill(v)`, zero by default, or `OutOfBounds.Clamp`).
- Tests: elementary CA rules 30 and 90 from a single live cell (rule 90 against its
  exact closed form), and every rule against a simulator; each generation is
  `rule.gather(cells.crossCorrelate(k421))`, run with `runInto` into alternating buffers.

## Life, end to end

### 12. Game of Life

- The build split into two sbt subprojects, `core` (the library) and `examples`, both
  aggregated by the root project so `sbt test` runs both.
- An `examples` subproject with:
  - `Life.program`: one generation, encoding each cell as `9·alive + live neighbours` (a
    join of the 8 translations and 9 views of the grid, summed) and looking the code up in
    an 18-entry rule table with `gather`;
  - `LifeSimulation.steps`: an fs2 stream of timed generations, two buffers alternating as
    current and next generation via `runInto`, with periodic snapshots;
  - `Pbm.write`: snapshots as binary PBM images;
  - `LifeMain`: a runnable main for large runs.
- Library additions: `HostTensor.fromBytes` and `toBytes` for bulk `U8` data.
- Tests: a block is unchanged; a blinker repeats every 2 generations; after 4
  generations a glider equals the original translated by (1, 1); an R-pentomino and a
  random 64×64 grid match a plain nested-loop simulator cell for cell (50 and 100
  generations); the two encodings agree on random grids.
- *Done when:* 100 generations of a random 10,000 × 10,000 grid complete. No speed target.

### 12a. Views for translate and repeats

Slices 7 and 8 made index-only operations views in the CPU executor, with a policy choosing
between viewing and materializing each node. Two operations still have only a materialized
implementation; this slice gives them views too:

- `translate` as a **masked view**: elements outside a region read as the fill value.
- `broadcast` with repeats as a **modular view**: coordinates along a dimension wrap around
  (`i mod n`), which strides alone can't express.

Each is a new kind of view tree node: row splitting (`pieces`) handles it (fill pieces and
data pieces; repeated runs), with combination rules for `slice`, `pivot`, `join` and the
rest, and tests under both the "view" and "materialize" policies.

A mature implementation needs these, and a future planner/optimizer benefits from having
both implementations to choose between. The slice 12 Life run on a 10,000 × 10,000 grid
provides measurements to compare against: its eight translations are currently new tensors.

**Baseline (slice 12, 2026-12-09).** `LifeMain --size 10000 --generations 100 --every 25`
on an Apple M3 Max with 48 GB, JDK 27, single-threaded CPU executor:

| Measure | Value |
|---|---|
| Time per generation | 1,343 ms on average (100 generations in 134.3 s); 1,276–1,406 ms after the first |
| First generation | 1,588 ms (JVM warm-up) |
| Throughput | about 74 million cells per second (13.4 ns per cell) |
| Intermediates per run (`explain`) | 953.7 MiB: 8 translations of 95.4 MiB, the codes and the looked-up result |
| Other memory | 2 grid buffers of 95.4 MiB, one snapshot of 95.4 MiB on the heap when due |

With translations as masked views, `explain` should drop the eight translations (763 MiB),
leaving 191 MiB of intermediates per run.

The run also printed cats-effect "CPU is probably starving" warnings: each node's kernel
runs as one long step on the compute pool (the reduce and gather take hundreds of
milliseconds each at this size). Whether kernels should `cede`, be split into chunks, or run
on a separate pool is an open question for the executor.

### 13. Documentation

- README: concepts (support, order, dimensionality, compact shapes, programs vs.
  executors), an API tour, an operations reference (including the reductions and the
  `cast` conversion rules), and a Life walkthrough.
- Scaladoc pass over the public API.

Each slice adds the README section for what it introduces; this slice assembles and
polishes them.

## Decisions to make along the way

| Decision | Slice | Suggestion |
|---|---|---|
| Symbolic sizes that turn out to be 1: allow or forbid? | 4 | Allow; recompute the real support when sizes are bound |
| `HostTensor` on-heap or off-heap | 3 | Off-heap from the start, since it's public API |
| `crossCorrelate` primitive or derived? | 10 | Derived for now |
| `explain` output format | 5 | Plain text first |
