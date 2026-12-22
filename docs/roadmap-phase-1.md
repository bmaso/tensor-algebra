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
between viewing and materializing each node. This slice gives the last two their views:

- `translate` as a **masked view** (`Masked`): its input's view placed at an offset within
  the shape, with every element shifted in from outside reading the fill value. A translate
  entirely past the edge is all fill (`Filled`).
- `broadcast` with repeats as a **tiled view** (`Tiled`): coordinates wrap around
  (`(i + phase) mod n`), which strides alone can't express.

Row splitting (`Piece.of`) handles each: a run of fill is a piece with stride 0 over a
single stored fill value, so every kernel reads the new views unchanged. `slice`, `pivot`,
`broadcast` and `join` combine with them (a slice inside the input loses its mask; a slice
within one tile is a plain view); `reshape` still copies them. The old translate and repeat
kernels are gone: materializing any view is a copy of it. Tests run under both the "view"
and "materialize" policies.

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

**After slice 12a (2026-12-09).** Same command and machine:

| Measure | Baseline (12) | After 12a |
|---|---|---|
| Intermediates per run (`explain`) | 953.7 MiB | 190.7 MiB: just the codes and the looked-up result |
| Time per generation | 1,343 ms on average | 1,604 ms on average (1,566–1,729 ms after the first) |
| First generation | 1,588 ms | 1,771 ms |

Memory fell five-fold, but each generation is about 19% slower. The sum still makes 17
passes over the whole grid (one per joined part, each reading and writing the 100 MB
accumulator), and these now read through masks; a likely extra cost is that the hot reduce
loop now sees fill pieces in a heap segment as well as the grid's native memory, which
usually makes the JIT's code slower. Not measured further: the CPU executor is the reference
implementation, and speed is not its goal. A plain Java loop over a `byte[]` would very
likely be several times faster; closing that gap (fusion, loop order, tiling, dividing the
work) is a planner's job.

### 12b. Executor performance and scheduling

The slice 12 and 12a runs showed two problems: each kernel ran as one long, uninterrupted
step on the cats-effect compute pool (triggering "CPU is probably starving" warnings), and
each generation took far longer than a plain loop would, mostly because of how the kernels
moved through memory. The CPU executor stays a simple, single-threaded reference; this
slice fixes the scheduling and makes three local changes, none of which changes a result:

- **Chunks.** Each kernel is a job over ranges of output rows, run in chunks of about a
  million source elements with `cede` between them. The CPU executor now requires `Async[F]`
  (host tensors still need only `Sync[F]`).
- **Reduce, output row by output row.** Each output row combines the matching row of every
  reduced combination while it is in cache, instead of one pass over the whole tensor per
  combination. Each element still folds its inputs in layout order.
- **Gather with primitive reads and writes**, instead of one `MemorySegment.copy` per element.
- **Fill values in native memory**, allocated once per run, so the hot loops see one kind of
  memory segment.

*Done when:* the 10,000 × 10,000 Life run prints no starvation warnings and is faster than
both earlier runs (1,343 ms and 1,604 ms per generation).

**After slice 12b (2026-12-09).** Same command and machine:

| Measure | Slice 12 | 12a | 12b |
|---|---|---|---|
| Intermediates per run | 953.7 MiB | 190.7 MiB | 190.7 MiB |
| Time per generation (average) | 1,343 ms | 1,604 ms | 1,296 ms |
| Range after the first | 1,276–1,406 ms | 1,566–1,729 ms | 1,271–1,327 ms |
| Starvation warnings | 9 | 1 | 0 |

Both goals are met: no starvation warnings, and the fastest of the three runs. The speed-up
is modest, though, about 19% over 12a and 4% over the baseline, far short of the several-fold
gain expected from the reduce reordering. So memory traffic was not the main cost; the
per-element work in the kernels (`MemorySegment` access with its checks, row pieces built
for each of 17 parts of every row) dominates. Finding out exactly where the time goes would
take profiling, which isn't worth it for the reference implementation: speed is not its goal,
and a planner (fusion, tiling, dividing the work) is where performance belongs.

### 13. Documentation

- The README became a short front page (status, a quick start, the core ideas), with three
  documents in `docs/`: a [guide](guide.md) to the API, an [operations reference](operations.md)
  with one entry per operation (signature, what it computes, shape rules, errors with their
  messages, how the CPU executor stores it, an example), and a [Life walkthrough](examples/life.md).
- Every example with a stated result is computed by a test (`DocExamplesSpec` in `core`,
  `LifeDocSpec` in `examples`) and checked against the text.
- A Scaladoc pass over the public API of both subprojects; `sbt doc` fails on warnings, and
  runs in CI.

## Decisions made

| Decision | Slice | Outcome |
|---|---|---|
| `HostTensor` on or off the heap | 3 | Off-heap, through the Foreign Function & Memory API; `Resource`s for allocation |
| Symbolic sizes that turn out to be 1 | 4 | Allowed: a size bound to 1 drops out of the support |
| `explain` output format | 5 | Plain text, one line per node, with its storage and memory |
| Outputs and aliasing | 5 | Outputs are always new tensors; `runInto` rejects an output that is an input or another output |
| Index-only operations | 7, 8, 12a | Views in the CPU executor (strided, joined, masked, tiled), with a storage policy that can materialize any of them for tests |
| `join` | 8 | A view of its parts; sizes along the join dimension must be numbers |
| Reductions | 9 | A closed `Reduction` enum (`Sum`, `Product`, `Max`, `Min`), written `x.reduce(dims*)(op)`; elements combined in the element type |
| `cast` conversions | 9 | Integers wrap when narrowed; floating point to integer truncates and saturates, NaN to 0 |
| `crossCorrelate` primitive or derived | 10 | Derived, like `matmul`: extension methods built from primitives, with scratch dimensions |
| `gather` | 11 | `table.gather(indices)`, `U8`, `I32` or `I64` indices, `Fill` or `Clamp` for stray indices and no failing policy |
| Build layout | 12 | Two subprojects, `core` and `examples`, aggregated by a root project |
| Life's encoding | 12 | A join of 8 translations and 9 views of the grid, summed, then an 18-entry lookup |
| Scheduling | 12b | The CPU executor requires `Async`; kernels run in chunks with `cede` between them |
| Multi-threading the CPU executor | 12b | Not done: it stays a simple, single-threaded reference |

## Phase 1 outcome

Phase 1 is complete.

- **What exists:** shapes over every dimension with defaults; five element types; off-heap
  host tensors; programs as typed, inspectable graphs with size variables; nine primitive
  operations (`translate`, `slice`, `broadcast`, `reshape`, `pivot`, `join`, `reduce`, `cast`,
  `gather`) and two derived ones (`matmul`, `crossCorrelate`); a single-threaded CPU executor
  with views, `explain`, chunked kernels and cancellation; and Life, with elementary cellular
  automata, as worked examples.
- **What the measurements show:** on a 10,000 × 10,000 Life grid, the CPU executor computes
  190.7 MiB of intermediates and takes about 1.3 s per generation on an Apple M3 Max, likely
  several times slower than a hand-written loop. It is the reference that other executors
  will be checked against, not a fast implementation.
- **Deliberately left out:** everything in the out-of-scope list at the top of this roadmap.

Phase 2 comes next, and isn't planned yet.
