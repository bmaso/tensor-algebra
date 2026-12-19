# Mini-phase 3a roadmap: the wave equation

Part of [phase 3](roadmap-phase-3.md). **Goal:** ripples in a pond, with interference between
several sources, as the first example of phase 3, and `map` with its scalar-function language,
which nearly every later example needs.

## The example

Drop stones into still water and rings spread, pass through each other, and reflect off the
banks; where two sets of rings meet they reinforce in some places and cancel in others. The
water's surface is a grid of heights, and each time step computes every cell's next height
from its current height, its previous height and the Laplacian stencil of its four neighbours,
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
| `map`'s outputs | One per `map` in 3a; several come with 3d, for complex numbers |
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
*Done when:* every program with a `map` runs on the CPU executor with its documented results.

**3a.2. `map` on the PJRT executor, and the floating-point rules.** Each scalar operation
translated to StableHLO, with our semantics written out where StableHLO's differ; scalar
operands as broadcasts; the tolerances each operation is compared within, on each platform,
and a section on floating-point functions in the guide's "Differences between platforms";
differential and property tests extended to `map`; a quick harness run on the RTX 5070 Ti.
*Done when:* the suites pass on macOS, in CI and on the 5070 Ti.

**3a.3. `Video` and colormaps.** In `examples`: `Video`, piping raw RGB frames into an `ffmpeg`
child process that writes an MP4; colormaps as tensor programs (a `map` and a `gather`) that run
on the device; scaling a large grid down to the video's size; PNG stills; a Life video as the
pipeline's first test. `ffmpeg` stays optional: its tests are skipped without it.
*Done when:* a Life video is one command on macOS.

**3a.4. The wave example.** The package `bmaso.tensoralg.examples.wave`: the loop's state (the
current and previous heights, and the time), the Laplacian, the step as one `map` (damping,
absorbing border, obstacles, sources), a stability check on the time step, the three scenarios,
and `WaveMain`, which runs a scenario, makes its video and still, and prints its statistics and
timing. Tests against a plain reference model, for symmetry and for energy, and between the
executors. The three videos made, reviewed and published as the release `examples-wave`.
*Done when:* the videos look right and are published, and the tests pass.

**3a.5. The harness for any example, and the measurements.** Examples as harness entries, each
with its own runs, check and numbers, Life first and the waves second. The wave entry: 8192 ×
8192, a warm-up and 1,000 timed steps on PJRT, a shorter timed run on the CPU executor, and a
common shorter run on both whose statistics are compared within tolerance with each other and
with macOS's. Sessions on macOS, EC2 c7i and c7a, the L4 on Google Cloud, the 5070 Ti and the
TPU v5e, which also gives phase 2's pending TPU run. The waves in `docs/measurements.md`.
*Done when:* every platform has run the wave entry, and the numbers are recorded.

**3a.6. The example's documentation.** `docs/examples/wave.md` in four parts: the subject; the
videos and stills; the features it highlights; the code explained (the central computation, the
pond, its sources and obstacles as tensors, and a step in tensor-algebra's operations), with the
numbers from every platform. `docs/examples/README.md`, the examples index, linked from the
README. A final check of links, examples and everything 3a changed.
*Done when:* the page reads as a post, and every check passes.

Each slice's plan is drafted and approved before it is implemented; each ends with the tests
run and one commit.
