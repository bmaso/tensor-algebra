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

- `reduce` over a set of named dimensions with a monoid (sum, product, max, min).
- Test: matrix multiplication built from slices 7–9 reproduces the two 2020 matmul test
  vectors in [`2020-test-vectors.md`](2020-test-vectors.md).

### 10. `crossCorrelate`

- A derived operation: a library function built from primitives, not a new primitive.
- Test: reproduces the three 2020 cross-correlation test vectors.

### 11. `gather`

- Lookup into a 1-D table, with an out-of-bounds policy.
- Tests: elementary CA rules 30 and 90 from a single live cell (rule 90 against its
  exact closed form).

## Life, end to end

### 12. Game of Life

- An `examples` sbt subproject with the one-generation program and a Scala loop over it:
  two buffers alternating as current and next generation via `runInto`, and an fs2
  stream of snapshots written as PBM images.
- Tests: a block is unchanged; a blinker repeats every 2 generations; after 4
  generations a glider equals the original translated by (1, 1); a random 64×64 grid
  matches a plain nested-loop simulator cell for cell for 100 generations.
- *Done when:* the 10,000 × 10,000 run completes. No speed target.

### 13. Documentation

- README: concepts (support, order, dimensionality, compact shapes, programs vs.
  executors), an API tour, an operations reference, and a Life walkthrough.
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
