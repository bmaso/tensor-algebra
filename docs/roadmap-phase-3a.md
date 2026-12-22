# Mini-phase 3a roadmap: the wave equation

Part of [phase 3](roadmap-phase-3.md). **Goal:** ripples in a pond, with interference between
several sources, as the first example of phase 3; `map` with its scalar-function language,
which nearly every later example needs; and, following the
[design principles](design-principles.md), windows, blocks in `map`, positions and composites,
as [designed](design-map-windows.md) during 3a.

**Status:** complete. The example is written up in [Waves on a pond](examples/wave.md), and
measured on six machines in [Measurements](measurements.md#the-wave-example).

## The example

Drop stones into still water and rings spread, pass through each other, and reflect off the
banks; where two sets of rings meet they reinforce in some places and cancel in others. The
water's surface is a grid of heights, and each time step computes every cell's next height
from its current height, its previous height and the Laplacian stencil of its eight neighbours,
with a little damping, sources (drops, or points that oscillate steadily) and a mask for fixed
obstacles. Three scenarios, each a short video:

1. **Raindrops:** random drops on a pond, their rings crossing and reflecting.
2. **Two sources:** two points oscillating in step, and the interference fringes between them.
3. **A double slit:** plane waves through two gaps in a barrier, and the diffraction beyond.

## Decisions made

| Decision | Outcome |
|---|---|
| Element type | `F32` throughout |
| Scenarios | Raindrops, two sources, a double slit |
| Boundaries | Reflecting walls, with an optional absorbing border |
| Time-dependent sources | A `map` takes scalar operands besides same-shaped tensors; the time travels in the loop's state as a scalar |
| `map`'s outputs | One per `map` in 3a; block-valued results come with the first example that needs them (3d or 3f) |
| `map`'s design | Windows, blocks (`over` and `Block`), `position` and composites, as in [the design](design-map-windows.md), added in 3a.4 and 3a.5 before the example, instead of starting `map` over |
| Stencil | The 9-point isotropic Laplacian, with a Courant number of 0.5 |
| Colors | A dark diverging colormap, `dolphin`, from the colors of the author's header image: navy calm water, warm crests, cool troughs; walls in teal |
| Functions on the CPU executor | `StrictMath`, so the reference gives the same bits on every JVM and machine |
| The harness's check | Statistics of the final field (its energy, sum and largest heights), within tolerance, not exact hashes |
| Videos | Release assets of the repository, one release per example, linked from its page; PNG stills in the repository |
| Measurement size | 8192 × 8192, 1,000 timed steps on PJRT; videos from grids of about 1024 × 1024. Other sizes may be tried when measuring |

## Slices

**3a.1. `map` and the scalar-function language, on the CPU executor.** The scalar language
(arithmetic, negation, comparisons, `select`, `min`/`max`/`abs`, casts, `sqrt`, `exp`, `log`,
`sin`, `cos`, `tanh`, `pow`, `floor`, plain values), with each operation's semantics written
down; the `map` primitive, with same-shaped tensor operands and scalar operands, one output,
and its shape rules and errors; `show` and `explain`; the CPU executor's one-pass evaluation,
specialized by element type, with `StrictMath`; tests against a plain reference model; the
operations reference entry and a guide section, checked by `DocExamplesSpec`.
*Done when:* every program with a `map` runs on the CPU executor with its documented results. **Done** (`2e90ff2`).

**3a.2. `map` on the PJRT executor, and the floating-point rules.** Each scalar operation
translated to StableHLO, with our semantics written out where StableHLO's differ; scalar
operands as broadcasts; the tolerances each operation is compared within, on each platform,
and a section on floating-point functions in the guide's "Differences between platforms";
differential and property tests extended to `map`; a quick harness run on the RTX 5070 Ti.
*Done when:* the suites pass on macOS, in CI and on the 5070 Ti. **Done** (`952bb30`).

**3a.3. `Video` and colormaps.** In `examples`: `Video`, piping raw RGB frames into an `ffmpeg`
child process that writes an MP4; colormaps as tensor programs (a `map` and a `gather`) that run
on the device; scaling a large grid down to the video's size; PNG stills; a Life video as the
pipeline's first test. `ffmpeg` stays optional: its tests are skipped without it.
*Done when:* a Life video is one command on macOS. **Done** (`1c6f924`).

**3a.4. Windows, blocks and positions.** As [designed](design-map-windows.md): first, a
prototype of the Scala typing of `map` operands that are plain or blocked; then `position`, the
current element's index inside a formula; `slice` with a step; `windows`, a helper of
translations and joins; and blocks in `map`, `x.over(dims…)` with the `Block` API, expanded into
sliced operands when the `map` is built, so that executors run them unchanged. On both
executors, with tests against the plain reference, the guide and the operations reference.
*Done when:* the wave's step can be written as in the design, and runs on both executors. **Done** (`2095356`).

**3a.5. Composites.** The `Composite` node, with its name, parameters, operands and
decomposition; each executor implementing some directly and expanding the rest; `show` and
`explain` saying which; property tests of every direct implementation against its
decomposition. `reduceWindow` as the first composite, with `offset` in place of `anchor` and a
new `step`. The operations reference organized into core operations, composites and helpers.
*Done when:* `reduceWindow` is a composite on both executors, and its tests pass. **Done** (`daff237`).

**3a.6. The wave example.** The package `bmaso.tensoralg.examples.wave`, written with windows,
blocks and positions: the loop's state (the current and previous heights, and the step), the
9-point Laplacian, the step as one `map` (damping, absorbing border, walls, sources), a
stability check, the three scenarios, statistics of a field, the `dolphin` colormap and walls
drawn in frames, and `WaveMain`, which runs a scenario, makes its video and still, and prints
its statistics and timing. Tests against a plain reference model, for symmetry, energy and wave
speed, and between the executors. The three videos made, reviewed and published as the
release `examples-wave`.
*Done when:* the videos look right and are published, and the tests pass. **Done** (`e3e8535`).

**3a.7. The harness for any example, and the measurements.** Examples as harness entries, each
with its own runs, check and numbers, Life first and the waves second. The wave entry: 8192 ×
8192, a warm-up and 1,000 timed steps on PJRT, a shorter timed run on the CPU executor, and a
common shorter run on both whose statistics are compared within tolerance with each other and
with macOS's; the block stencil compared with the alternatives. Sessions on macOS, EC2 c7i and
c7a, the L4 on Google Cloud, the 5070 Ti and the TPU v5e. The waves in `docs/measurements.md`.
*Done when:* every platform has run the wave entry, and the numbers are recorded. **Done** (`b44b6f0` to `e6c6c06`, with the two fixes below).

**3a.8. The example's documentation.** `docs/examples/wave.md` in four parts: the subject; the
videos and stills; the features it highlights; the code explained (the central computation, the
pond, its sources and obstacles, and a step in tensor-algebra's operations), with the numbers
from every platform. `docs/examples/README.md`, the examples index, linked from the README. A
final check of links, examples and everything 3a changed.
*Done when:* the page reads as a post, and every check passes. **Done.**

Each slice's plan is drafted and approved before it is implemented; each ends with the tests
run and one commit.

## What 3a found

- **`map` needed blocks.** Written with whole-tensor operands only, the wave's step took
  thirteen of them. Windows, blocks and positions (3a.4) made it one `map` of three, and
  led to the [design principles](design-principles.md): a small core, named composites
  and helpers.
- **How a stencil is written matters on CPUs, little on GPUs.** One `map` of a block is never
  slower than the alternatives; on the CPU plugin, ten operands take 1.3 to 1.6 times as long
  and reduced windows 4.4 to 5.7 times.
- **Measuring found bugs the tests hadn't.** The Laplacian's weights, as sixths in `F32`,
  didn't add up to 0, and the steady sources, driven by a sine, added water and grew with
  the pond's size: both fixed in 3a.7 (`b44b6f0`, `b7e7422`), and the videos remade.
- **A TPU's `F64` keeps `F32`'s range,** measured in 3a.7 and now in its floating-point
  rules.
