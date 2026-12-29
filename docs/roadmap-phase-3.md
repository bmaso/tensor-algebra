# Phase 3 roadmap: examples

**Goal:** a series of worked examples, each a well-known simulation or algorithm with a
striking visualization, built on tensor-algebra and run on every platform phase 2 reached:
macOS on Apple silicon, Linux on Intel and AMD, NVIDIA GPUs and Google TPUs. The library grows
as each example needs it, and every new feature is implemented by both executors and checked
between them, as in phase 2.

Each example is also the subject of a post, with video, about how it is written in
tensor-algebra. So each example's documentation is part of the work, not an afterthought.

**Status:** 3a, the wave equation, is complete ([Waves on a pond](examples/wave.md));
3b, reaction–diffusion, is complete ([Reaction and diffusion](examples/reaction.md)); and 3c,
Lenia, is complete ([Lenia](examples/lenia.md)). [3-perf](#performance) is next. The
[examples](examples/README.md) page lists every finished example.

## How phase 3 is organized

Phase 3 is a sequence of **mini-phases**, 3a, 3b, …, each developing one example. A
mini-phase works like a phase 2 slice, only larger: its goals are drafted and decided, its plan
drafted and approved, then it is implemented in a few slices, tested and committed before the
next one starts. A typical mini-phase has these slices, though some need fewer and some more:

1. **Library features:** what the example needs that the library lacks, in `core` and on both
   executors, with the CPU executor as the reference and differential tests between them.
2. **The example:** the program under `examples`, its tests, a runnable main, and its video.
3. **Measurements:** the example's run in the harness, on every platform.
4. **Documentation:** the example's page, ready to become a post.

Mini-phases are worked on in order, but the order below is a plan, not a commitment: when a
later example turns out to fit better earlier, it moves.

## Decisions made

**The API follows the [design principles](design-principles.md):** a small core that defines
meaning, *composites* that are named compositions of core operations, which executors may
implement directly, such as `reduceWindow` as StableHLO's `reduce_window`, and *helpers*,
which are plain functions of core operations. New features are designed by them, and the
features 3a adds follow the [design of windows, blocks and composites](design-map-windows.md),
decided during 3a.

**Element-wise math is `map`, with a scalar-function language.** Arithmetic is written once, for
one element, as a Scala lambda over symbolic scalars, and becomes a single node applied to every
element:

```scala
val next = map(u, prev, lap)((u, p, l) => u * 2.0 - p + l * c2)
```

The lambda builds an expression tree; it runs on no data. This is how embedded DSLs such as
Squeryl work, and it gives one language for every per-element computation: `map`'s functions,
and later the combining functions of custom reductions. The CPU executor evaluates a `map` in
one pass over memory, so chains of arithmetic cost one pass, not one per operation; the PJRT
executor translates it into StableHLO's element-wise operations, which XLA fuses.

A `map` operand can also give its formula a small tensor at each position, a *block*: with
`near = u.windows(…)`, the operand `near.over(_X, _Y)` gives each cell its neighbourhood, which
the formula indexes and weights. Inside a formula, `position(_X)` is the current element's
index, so masks, walls and sources need no coordinate grids.

**Videos are made with `ffmpeg`.** The examples' snapshots become frames, colored by a tensor
program where that helps, and are piped as raw RGB into an `ffmpeg` child process that writes an
MP4 (H.264). A small `Video` class in `examples` wraps this, and every example uses it. No frame
files are kept, beyond a still or two per example as PNG. `ffmpeg` is needed only to make videos,
not to build or test the library.

**Every example is under `examples`**, in a package of its own, such as
`bmaso.tensoralg.examples.wave`, with a main that runs it and makes its video.

**Every example's documentation has four parts**, on a page of its own, `docs/examples/<name>.md`:

1. **The subject:** briefly, what is being simulated or computed, and why people find it, or its
   pictures, interesting.
2. **Videos and pictures** of the example.
3. **The tensor-algebra features it highlights.**
4. **The code, explained:** the central computation, how the domain's things are represented as
   tensors, and how the algorithm is written in tensor-algebra's operations.

`docs/examples/README.md` lists the examples, each with a still and a line, and the README links
to it.

**Every example comes with its post kit.** Each example becomes a LinkedIn post and a short
Substack article, so its mini-phase produces what they need: videos as release assets and as
web copies under 10 MB, a highlight clip of about 15 seconds, stills sized for the docs
(1024 × 1024) and for the posts (1080 × 1080 and 1200 × 630), a caption and alt text for each,
a page written to be borrowed from, and a handoff for the conversation writing the posts, with
the story, the media and the numbers.

**Every example is measured on every platform.** Covering many platforms is one of the
library's strengths, so each mini-phase ends with numbers from macOS, Linux on Intel and AMD, an
NVIDIA GPU and a Google TPU, taken with the harness, as phase 2's were.

## Decisions for mini-phase 3a

These apply to every example, so they are settled once, in the first mini-phase:

- **How a `map` is written:** its scalar types and operators, plain values, how its operands'
  shapes must agree, multiple outputs, and how `show` and `explain` print it.
- **Which scalar functions come first:** arithmetic, comparisons and `select` inside a `map`,
  and the mathematical functions (`exp`, `log`, `sqrt`, `sin`, `cos`, `tanh`, `pow`, …), each
  with its semantics written down.
- **How floating-point results are checked.** Life is integer arithmetic, so every platform
  gave the same bits. Simulations in floating point won't: XLA reorders and fuses arithmetic,
  and each backend computes `exp` and `sin` its own way. The harness and the differential tests
  need tolerances or statistics where phase 2 had hashes, and the guide's "Differences between
  platforms" needs the rules.
- **The harness for more than Life:** each example's run as a harness entry, with its own
  check of the results and its own numbers in the results file.
- **Where videos live:** in the repository, in Git LFS, as release assets, or only in the posts.
- **Rendering particles:** the examples with particles (3f to 3k) need points drawn into frames.
  Until `scatter` exists (3n), that can be done on the host, in `Video`'s helpers; after, on the
  device.

## Mini-phases

The features each needs are a first estimate; its goals settle them.

### Grids and stencils

**3a. The wave equation.** Ripples in a pond, with interference between several sources. Two
states, the current and previous heights, and a Laplacian stencil.
*Needs:* `map` and the scalar-function language; windows, blocks in `map` and `position`;
composites, with `reduceWindow` as the first; `Video` and colormaps; the harness for any
example; the floating-point checking rules; the `docs/examples` pages.
**Done:** see the [3a roadmap](roadmap-phase-3a.md) and [Waves on a pond](examples/wave.md).

**3b. Reaction-diffusion: predators and prey.** Two species diffusing and reacting, forming
spots, stripes and waves of pursuit.
*Needs:* a state of several fields; diffusion as a stencil; parameters as plain values.
**Done:** see the [3b roadmap](roadmap-phase-3b.md) and [Reaction and diffusion](examples/reaction.md).

**3c. Lenia.** Life with smooth kernels and continuous states, whose creatures look alive.
*Needs:* large kernels, so `crossCorrelate` as a composite that PJRT implements as StableHLO's
`convolution`, rather than as shifted copies; `exp` for the growth function; wrapping around
cheaply. Lenia lives on a torus, and 3b.4 found that windows that wrap around, each element a
`roll` joining two slices, make diffusion far more costly through XLA than windows filled
beyond the edges: 2.3 times on the M3 Max, 3.5 on the c7i, 4.8 on the c7a, 1.7 on the L4, 1.6
on the RTX 5070 Ti and 2.1 on the TPU v5e, against 0 to 13% on the CPU executor. Since every
PJRT platform pays, GPU and TPU included, the fix belongs in the library rather than in one
plugin's lowering: a wrapped border built once, a halo as wide as the kernel's reach copied
from the opposite edges, with ordinary windows, or a convolution, inside it, so one join per
step instead of one per window element. Lenia's kernels reach a dozen cells or more, hundreds
of window elements, so it needs this more than 3b did. Also a `map` with several outputs: 3b.4
found that a step's two `map`s, one per field, cost about the sum of their parts on every CPU
and the TPU, so one `map` producing both fields from shared neighbourhoods could save up to
half such a step (less on the GPU, which overlaps the two).
**Done:** see the [3c roadmap](roadmap-phase-3c.md) and [Lenia](examples/lenia.md).

### Performance

**3-perf. The first three examples, fast on every platform.** A mini-phase without a new
example, after 3c and before 3d: the waves, the reactions and Lenia reworked, in the library or
in the examples, so that a later mini-phase never slows down an earlier one. 3c.6 found two
problems ([reactions](measurements/reaction.md#the-reaction-across-the-machines-in-3c),
[Lenia](measurements/lenia.md#lenia-across-the-machines)):

- **The reaction's step on GPUs** takes 1.4 to 1.5 times as long as in 3b: 14.2 ms against
  9.70 on the L4, and 4.99 against 3.50 on the RTX 5070 Ti. It's faster than in 3b on the CPUs
  and the TPU.
- **Lenia on the TPU** is slower than on any of the CPUs, 4.46 s a step for Orbium's rule against
  the M3 Max's 731 ms.

*First:* measure the waves again, since 3c changed the library under them and didn't rerun them.
*Leads:* the reaction's step as one `map` with two results, which already matches 3b on both
GPUs (9.47 and 3.49 ms); the kernel by windows and a block's `dot`, 50 times faster than the
convolution on the TPU; and choosing the StableHLO for the device, whose first version, with
choosing a plugin's device, is on the branch `phase-3c-post-dev`. That branch also shows what
doesn't work: leaving `wrapped`'s barrier out on a GPU.
*Also:* the harness compares each run with the best one recorded for the same machine and flags
what got slower; and the two tests that fail on a TPU get a tolerance and a sample of cases that
suit it.
*Done when:* no example is slower on PJRT than in its best earlier mini-phase on any machine,
beyond run-to-run variation, and the GPUs and the TPU beat every CPU on all three examples.

### Element-wise iteration with masking

**3d. Mandelbrot and Julia sets.** Infinite detail from a two-line formula, and zooms into it.
*Needs:* complex arithmetic, as blocks of two along a dimension, with block-valued results
from `map`, or a complex element type (decided here, with 3v in mind); escape counts with masks; a loop that stops when no point is still iterating.

**3e. Ray-marched signed distance fields.** A whole renderer, of shapes and soft shadows, from
tensor operations, one ray per pixel.
*Needs:* vectors as blocks along a dimension, with block-valued results; per-ray loops with
masks.

**3f. Lorenz attractor ensembles.** 100,000 trajectories from nearly the same start, showing
chaos spreading them over the attractor.
*Needs:* an ODE integrator (Runge–Kutta) in `map`, with each state a block of three;
particle rendering.

### All-pairs interactions

**3g. n-body gravity.** Galaxies and clusters from Newton's law, all pairs at once.
*Needs:* all-pairs work with `broadcast` and `reduce`; `sqrt`; `matmul` as a composite that
PJRT implements as `dot_general`, if the measurements want it.

**3h. Particle Life.** A random attraction matrix between species gives cells that seem to move
with purpose.
*Needs:* indexing a matrix by species; seeded random starts.

**3i. Flocking.** Murmurations from three local rules: separation, alignment, cohesion.
*Needs:* neighbourhoods as masks on all-pairs distances.

**3j. Kuramoto oscillators.** Fireflies falling into sync.
*Needs:* `sin` of all-pairs phase differences, and the mean-field form that avoids them.

**3k. Coulomb crystals.** Charged particles in a trap settling into lattices.
*Needs:* little beyond 3g; damping, and a stopping condition.

### Stochastic

**3l. The Ising model.** Magnetization appearing at the critical temperature, with
checkerboard Metropolis updates.
*Needs:* random numbers that are the same on every executor: a counter-based generator, such as
Philox, written in the scalar language, which needs unsigned 32-bit integers and bit
operations.

**3m. An SIR epidemic.** Infection spreading over a grid, then over a graph.
*Needs:* random numbers; for the graph, a sparse adjacency matrix, which needs 3n's `scatter`
and so may move after it.

### Gather, scatter and irregular access

**3n. Physarum.** Slime-mould agents sampling a trail map and depositing onto it, as it
diffuses: particles and a grid together.
*Needs:* `scatter`, accumulating into indices; `gather` from a 2-D grid.

**3o. Mass-spring cloth.** Cloth draping and tearing, from forces summed over edges.
*Needs:* `scatter` by edge index.

**3p. k-means.** Clustering points, and an image's colors, by distances, an argmin and segment
means.
*Needs:* custom reductions in the scalar language, for argmin; segment sums with `scatter`.

**3q. PageRank.** Power iteration on a sparse matrix, ranking the pages of a real graph.
*Needs:* sparse matrix–vector products, from `gather` and `scatter`.

### Linear algebra and iterative methods

**3r. Hopfield networks.** Storing patterns and recalling them from noisy copies.
*Needs:* `matmul`, as a composite implemented as `dot_general`; `sign`.

**3s. Sinkhorn optimal transport.** One image's colour palette morphing into another's.
*Needs:* `exp` and `log` of large matrices; iterations to convergence.

### Fluids

**3t. Stable fluids.** Stam's method: advection and a Jacobi pressure solve, with dye swirling
in the flow.
*Needs:* `gather` with bilinear interpolation, from a 2-D grid; an iterative solver inside a
loop.

**3u. Lattice Boltzmann.** Flow past a cylinder shedding a vortex street.
*Needs:* a 9-channel grid; streaming as translations; collision in `map`.

### Spectral methods

**3v. Split-step Schrödinger.** A wave packet tunnelling through a barrier.
*Needs:* complex numbers; an `fft` primitive, translated to StableHLO's `fft`, with the CPU
executor's own.

**3w. A spectral Poisson solver.** The gravitational or electric potential of a density field.
*Needs:* little beyond 3v.

### The stress test

**3x. Smoothed-particle hydrodynamics.** A fluid of particles, splashing.
*Needs:* neighbour search, by binning particles into cells, which needs sorting or `scatter`
counts; it tests irregular access harder than anything before it.

## Open questions

- Whether `F64` is worth having in examples at all, given its emulation on a TPU, or whether
  examples use `F32` throughout.
- Device memory: the largest examples (all-pairs at large `n`, 3x) may be the first to find
  its limits, and what happens then.
- Video sizes and frame rates that suit the posts.
- Whether examples whose interesting part is the same as an earlier one's (3k after 3g, 3w after
  3v) are worth a mini-phase each, or fold into their neighbour's.

## Work for a later phase

### Compiling less on a TPU

On a TPU, compiling is most of a run's time. The test suites took 56 minutes on 3b's v5e
against 4 on the L4, and 3c's took longer. One of `crossCorrelate`'s combinatorial tests
compiles 684 small programs and hit the 10-minute test limit, so a small program takes about
a second to compile. The harness's Lenia runs took about 3 minutes each, most of it compiling
before a few seconds of running. The compiler is part of `libtpu` and runs on the TPU VM's
host CPU, which is modest on a single-chip v5e; the TPU only runs the result. Three steps, in
order of payoff for the effort:

1. **Fewer compiles in the suites.** On executors that compile slowly, the combinatorial tests
   run a sample of their cases, and the CPU executor, which needs milliseconds a case, keeps the
   full set. A test-suite change only.
2. **A persistent compilation cache.** PJRT can serialize a compiled executable to bytes and
   load it back (`PJRT_Executable_Serialize`, and loading through the client), as JAX's
   persistent compilation cache does. The key is a hash of the StableHLO text, the compile
   options, the plugin's version and the device kind. Before compiling, the PJRT executor
   looks for the key in a cache folder and loads the executable in milliseconds if it's there;
   otherwise it compiles and saves it. This helps within one run too, since the suites compile
   the same programs many times. The harness reports a cached load apart from a compile, so
   published compile times stay honest.
3. **Compiling ahead of time, elsewhere.** XLA can compile for a TPU with none attached, against
   a description of the target (a v5e, one chip): PJRT's C API has topology descriptions and
   compiling against them, and JAX uses this for TPUs. The cache's entries could then be made
   on a faster machine and shipped in the harness's bundle. The constraints:
   - `libtpu` runs only on Linux, so not on macOS directly; a Linux x86-64 machine with more
     CPU than the TPU VM's would do, such as a cloud VM or WSL on the 5070 Ti's machine.
   - An executable loads only into the same `libtpu` version on the same chip generation, so
     the version is pinned, as the plugin fetch already does.
   - The binding hasn't used PJRT's topology or serialization functions yet. Checking that
     they're reachable through the plugin's C API is the first step.

## Out of scope for phase 3

- Features no example needs.
- A planner for the CPU executor, beyond what `map` gives for free.
- Several devices at once, and sharding.
- Interactive visualization: examples make videos and pictures, not live windows.
