# Mini-phase 3c roadmap: Lenia

Part of [phase 3](roadmap-phase-3.md). **Goal:** creatures that look alive, as phase 3's third
example: Lenia, a continuous generalization of Conway's Game of Life, whose large, smooth
kernels and smooth growth rule make self-organizing patterns that glide, rotate, pulse and
divide; written with what 3a and 3b built, and asking for three features they found the need
for: large kernels computed as convolutions, wrapping around the grid cheaply, and a `map`
with several outputs.

## The example

Bert Chan's Lenia, published from 2018 (*Lenia: Biology of Artificial Life*, Complex Systems,
2019), replaces each part of Life with something smooth. Each cell holds a value between 0 and
1 rather than 0 or 1; its neighbourhood is a large ring-shaped kernel, 13 or more cells in
radius, weighted by a smooth bump, rather than eight neighbours; and its rule is a smooth
growth function, a bell curve, rather than a table. Each step:

```
U  = K ∗ A                        the kernel's weighted sum of each cell's neighbourhood
A' = clip(A + dt · G(U), 0, 1)    G(u) = 2·exp(−(u − μ)² / 2σ²) − 1
```

Neighbourhoods near the target density `μ` grow, and everything else decays. With the right
`μ`, `σ` and kernel, self-organizing creatures appear; the best known is Orbium, a glider about
20 cells across. Like 3b's example, Lenia lives on a torus.

Three scenarios, each a video:

1. **Orbium:** a single creature gliding across the grid, Lenia's signature picture.
2. **A soup:** a seeded random start that sorts itself into creatures, which move, collide,
   and die out or persist.
3. **Several channels:** two or three fields with kernels between them, each updated from
   shared neighbourhoods by one `map` with several outputs.

## What it asks of tensor-algebra

- **Large kernels as convolutions.** A kernel of radius 13 has 27 × 27 = 729 elements, and
  `crossCorrelate` today makes one shifted copy of the grid per element. It becomes a
  composite: the PJRT executor implements it as StableHLO's `convolution`, and the CPU
  executor computes it directly.
- **Wrapping around cheaply.** 3b found that windows that wrap around, each element a `roll`
  joining slices of the grid, make diffusion 1.7 to 4.8 times as costly through XLA as windows
  filled beyond the edges, on every PJRT platform measured. A helper builds a wrapped border
  once, a halo as wide as the kernel's reach, copied from the opposite edges, and ordinary
  windows or a convolution run inside it; `windows(wrap = true)` is rebuilt on it.
- **A `map` with several outputs.** One `map` producing several fields from shared operands,
  so that a step updating several channels reads each neighbourhood once. 3b found that its
  two `map`s, one per field, cost about the sum of their parts on every CPU and the TPU.
- **`exp` in formulas,** for the growth function and the kernel's bump: already in the scalar
  language.

## Decisions made

| Decision | Outcome |
|---|---|
| Scenarios | Orbium, a soup, and one scenario of several channels |
| The kernel | `crossCorrelate` as a composite, as StableHLO's `convolution` on PJRT and a direct sum on the CPU executor; the FFT, which StableHLO also has, left for a later phase |
| Wrapping | A helper that builds a wrapped border of a given width once, used by the convolution and by a rebuilt `windows(wrap = true)`, and measured against 3b's variants |
| Several outputs | A `map` with several outputs, designed early in 3c in a slice of its own, since it changes `map`'s signature, `show`, `explain` and both executors |
| Orbium's pattern | Copied from Chan's published patterns if their license allows, with the license's notice kept beside it and the page attributing it; otherwise found from seeded random starts |
| Videos | 1024 × 1024 cells at one cell a pixel, as in 3b: Lenia's creatures are 20 to 40 cells across; the timed runs at 8192 × 8192 |
| Precision on the TPU | Settled early: the PJRT lowering asks for full `F32` precision in convolutions, which a TPU otherwise computes in reduced precision on its matrix units, and a test confirms the TPU agrees with the CPU executor |
| Measurements | The same six machines; the kernel computed three ways (windows and a block, `crossCorrelate`'s expansion, the convolution), wrapping with the new border against `roll`, and one `map` per channel against one `map` with several outputs |
| The post kit | Media sized for posts, captions and alt text, and a handoff for the article, as phase 3 decides for every example |

## Slices

### 3c.1 Wrapped borders

A helper, `x.wrapped(margin)`, that grows a tensor by `margin` cells on each side along the
dimensions the margin names, the new cells copied from the opposite edges, built from slices
and joins once; `windows(wrap = true)` rebuilt on it, taking ordinary windows inside the border
and slicing the result back, so each window element is a plain shift rather than a `roll`.
Tests of `wrapped` against its definition, `windows(wrap = true)` unchanged (3b's tests pass as
they are), the errors, and views on the CPU executor; the reference and the guide.
*Done when:* the tests pass, and 3b's `diffusion-wrapped` variant, timed on PJRT's CPU plugin,
costs close to `diffusion-filled` rather than 2 to 5 times as much.

### 3c.2 A `map` with several outputs

A design note first, approved before any code: the signature (a formula returning a tuple of
scalars gives a tuple of `Expr`s), how the outputs share one node, how `show` and `explain`
print it, how loops take its outputs as their state, and its limits. Then both executors: one
pass writing every output on the CPU executor, one StableHLO computation XLA can fuse on PJRT.
Tests of every output against separate `map`s, `show`, `explain`, loops and the errors; 3b's
step rewritten as one `map` with two outputs, compared and timed as a new reaction variant.
*Done when:* the tests pass on both executors, and the reaction's one-`map` step matches the
two-`map` step exactly.

### 3c.3 `crossCorrelate` as a composite

`crossCorrelate` becomes a composite: StableHLO's `convolution` on PJRT, asking for full `F32`
precision; a direct sum on the CPU executor; the expansion kept as its meaning and fallback.
A `wrap` setting builds 3c.1's border once and convolves inside it. Tests of the composite
against its expansion (1-D to 3-D kernels, odd and even sizes, offsets, fills, wrapping), with
kernels as `Const`s and `Input`s, the precision request in the StableHLO, and a kernel of radius
13 on both executors; the reference's composites and `explain`.
*Done when:* the composite matches its expansion on both executors, and a 27 × 27 kernel on a
1024 × 1024 grid runs at a reasonable speed on PJRT's CPU plugin.

### 3c.4 The Lenia engine and Orbium

The package `bmaso.tensoralg.examples.lenia`: kernels of smooth rings, normalized, built on the
host; the growth function with `exp`; the step as the wrapped convolution, the growth and the
clip; statistics in `F64`, with mass and centre of mass; a colormap, and a still of the kernel;
`LeniaMain` for videos. Orbium's cells and parameters copied from Chan's patterns with their
notice, after reading the repository's `LICENSE.md`, or found from seeded starts. Tests against
a plain model in doubles, of the kernel (sums to 1, symmetric), the growth function, an empty
grid staying empty, and Orbium keeping its mass and moving steadily over a thousand steps.
*Done when:* Orbium glides on both executors, its drafts look right to the author, and the
tests pass.

*Settled in planning:* Orbium's video is a 256 × 256 torus at 4 pixels a cell, still 1024 ×
1024 pixels, since at one pixel a cell a creature 20 cells across is a dot; the soup keeps one
pixel a cell. Orbium's kernel is a 25 × 25 table, not 27 × 27: every cell at the radius or
beyond is 0. Orbium's cells are Chan's, from `Python/animals.json` in his repository (MIT,
copyright 2018 Bert Chan), decoded by `examples/tools/lenia-rle.py`, with the notice kept in
both files.

### 3c.5 The soup, several channels, and the media

A seeded random soup; several channels, with kernels between them and one growth function per
kernel, stepped by one `map` with several outputs, from a published multi-channel creature if
its license allows, or a simple two-species arrangement found on drafts. The media as in 3b:
full-size videos made on the author's Mac, web copies, clips, stills and post images by a
script, `media.md` with captions and alt text, and the release `examples-lenia`. Tests of both
scenarios against the plain model, several outputs against separate `map`s, and seeded starts.
*Done when:* the three videos look right to the author and are published, and the tests pass.

*Settled in planning:*
- **The soup became a swarm.** Orbium's rule, run on random patches, either dies out within
  about 150 steps or explodes into the chaotic phase that fills the whole torus, more surely
  the larger the grid: single-kernel Lenia sits right at that edge, and Chan's soups that sort
  themselves into creatures come from rules of several kernels. So the scenario is a swarm of
  Orbia at seeded random places and orientations, which glide and collide, most collisions
  killing both: 32 on 1024 × 1024, since at twice that density one collision soon sets off the
  chaos.
- **Several channels:** Chan's M limus, from `Python/found/233.json` (MIT, as Orbium), stepped
  with dt = 1, as his model takes the time step from the first kernel, whose `T` is 1, on
  256 × 256 cells at 4 pixels a cell, its channels' colors mixed over navy.
- **The kernel core and growth function are Chan's Python versions':** his `kn = 1` and
  `gn = 1`, which Orbium and M limus both give, are the polynomial core `(4t(1 − t))⁴` and the
  polynomial growth function, not the exponential and Gaussian ones 3c.4 first used (his
  JavaScript version's and his paper's first). Orbium glides with either; with Chan's, as here,
  its mass settles near 73.7 rather than 71.2.

### 3c.6 Measurements

A harness entry `lenia`: each scenario's step at 8192 × 8192 on PJRT, and smaller runs on the
CPU executor; variants for the kernel three ways (windows and a block, `crossCorrelate`'s
expansion, the composite), wrapping with the border against `roll`, and the multi-channel step
as separate `map`s against one with several outputs; a check against macOS's statistics, with
the TPU's agreement at full precision confirmed. Run on the six machines, with the reaction
entry again, so that 3b's wrapping variant shows the border's gain everywhere.
*Done when:* every machine has run the entry, and the numbers, with the gains from wrapping
and several outputs, are recorded.

*Found in the runs* (2026-12-25; the numbers in [measurements](measurements/lenia.md#lenia-across-the-machines)):
- **The best lowering of the kernel depends on the device.** `convolution` is right on the
  M3 Max and the c7a and close on the GPUs, where windows with a block's `dot` are 17% to 19%
  faster; on the TPU it is 50 times slower than the `dot`, so Lenia runs there at 2.3 billion
  kernel weights a second against the L4's 561 billion. The TPU's matrix units suit
  convolutions with many channels, and Lenia's has one in and one out, at the highest
  precision, which the precision check confirmed the TPU keeps.
- **Wrapping is free for Lenia everywhere,** within 4% of 0 beyond the edges. For the
  reaction, 3c's border makes the step 1.4 to 1.7 times as fast on the CPUs and the TPU.
- **But the border's barrier costs the GPUs.** Coral's step got 1.4 to 1.5 times slower on
  the L4 and the RTX 5070 Ti, whose 3b run, on 2026-12-25, found wrapping costing 1.59 times
  filled diffusion, as on the L4: in 3b XLA fused the wrapping windows into the `map`s, and the
  `optimization_barrier` seems to stop it. One `map` with two results, or Lenia's border
  without the barrier, gets the time back.
- **One `map` for several channels saves nothing for Lenia,** whose step is its convolutions,
  and 5% to 33% for the reaction.
- **XLA's CPU plugin crashes at 4096 × 4096 on the c7a and the c7i,** with `std::bad_alloc`
  in every PJRT Lenia run at that size, though the runs need under 3 GB of their 31 GiB and
  succeed on a 2-core x86 machine with 7 GB; rerun by hand at 2048 × 2048. To report to XLA.
- **On the TPU, two tests failed for its sake, not ours:** Lenia's fields after 50 steps
  differ from the CPU executor's by 1.36e-4 in a cell, over a tolerance of 1e-4 chosen from
  the CPUs, and the 1-D `crossCorrelate` test's 684 compiles passed the 10-minute limit. Both
  are for 3c.7: a TPU tolerance, and a sample of the cases on slow-compiling executors.

### 3c-post-dev: lowering for the device

Decided after 3c.6, as a development interlude before 3c.7, so that the page and the article
can show the result: the PJRT executor learns which device it runs on and chooses its
lowerings for it, rather than one StableHLO for every device. Client code lists a plugin's
devices and chooses one (today the executor takes the first); a lowering profile, chosen from
the device's platform and kind and overridable, reaches the StableHLO emitter and `explain`;
and the choices 3c measured become the profile's: `wrapped`'s barrier off on GPUs,
`crossCorrelate` as windows and a `dot` on TPUs, and the precision measured there. Every
lowering can be forced on the CPU plugin, so all are tested without renting a machine. It is
3c's main technical improvement, the one Lenia's measurements called for. One executor with a
`Lowering` value, not a subclass for each platform: the choices are deep in the StableHLO
emitter, not in the executor, and as data they can be mixed, forced anywhere for testing, and
printed. TPU runs use `--no-suites` to avoid most of the compiling; a compilation cache waits
for a later phase. In two slices:

**3c-post-dev.1 Choosing the device, and the barrier.** `PjrtExecutor.devices` and a `device`
choice when building an executor; `Lowering`, with `cpu`, `gpu`, `tpu` and `forPlatform`,
overridable; the emitter and `explain` take it; `gpu` leaves out `wrapped`'s barrier. Every
lowering's suites on the CPU plugin; the TPU test fixes from 3c.6 (a TPU tolerance for Lenia's
comparison of the executors, and a sample of the 1-D `crossCorrelate` cases); the harness's
runs of each lowering, and `device_kind` and `lowering` in every run's record.
*Done when:* coral's step on both GPUs is back at 3b's time or better (3.50 ms on the RTX
5070 Ti, 9.70 ms on the L4), macOS is unchanged, and every lowering passes the suites.

**3c-post-dev.2 `crossCorrelate` and precision on TPUs.** `Lowering.Correlation.Windows`, the
composite rewritten into wrapping windows and a `dot`, with a size limit that keeps very large
kernels as convolutions; `Lowering.Precision` HIGH and DEFAULT for the convolution, HIGHEST
staying the default; `tpu` switching to the windows; a HIGH-precision variant and compile
times on the TPU. *Done when:* Orbium's rule on the TPU runs near the windows variant's speed,
M limus compiles in reasonable time, and nothing is slower on the GPUs or macOS.

### 3c.7 The page and the post kit

`docs/examples/lenia.md`, technical, with checked code fragments and the numbers; the
examples index, the README's platforms table, and the roadmaps with "What 3c found"; the
handoff for the article and the post, `docs/handoff-3c-article.md`, with the article's
structure, the call to action and the TL;DR; the pull request, with its players.
*Done when:* the page reads well, every check passes, the handoff is ready, and the pull
request is merged.

Each slice's goals and plan are drafted and approved before it is implemented; each ends with
the tests run on both executors and the author's Mac, and a commit. Phase 3b's RTX 5070 Ti run
was taken on 2026-12-25, beside 3c's; `phase-3b` is merged into `phase-3c` once 3b's pull
request is merged.
