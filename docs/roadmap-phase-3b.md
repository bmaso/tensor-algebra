# Mini-phase 3b roadmap: reaction–diffusion

Part of [phase 3](roadmap-phase-3.md). **Goal:** patterns that grow themselves, as phase 3's
second example: two chemicals or two species spreading across a grid and reacting where they
meet, forming spots that divide, coral-like stripes and mazes, and spiral waves of predators
chasing prey; written with what 3a built, a state of several fields, diffusion as a block
stencil, reactions as formulas and parameters that vary across the grid through `position`.

## The example

Alan Turing proposed in 1952 that two substances, diffusing at different rates and reacting
with each other, could turn a nearly uniform start into stable patterns, and that animal coat
patterns might form that way. Each cell of a grid holds the amounts of two fields; each time
step, each field spreads to its neighbours (diffusion) and changes by a formula of both fields
at that cell (reaction). Two models share one engine:

1. **Gray–Scott:** chemical V feeds on U, which is replenished at a feed rate F, while V decays
   at a kill rate k. F and k pick the pattern: spots, stripes, mazes, "mitosis", "coral".
2. **Predator–prey:** prey grow and spread, predators eat them with a saturating appetite and
   die without them (the Rosenzweig–MacArthur model, with diffusion), forming waves of pursuit
   and spirals.

Three scenarios, each a video:

1. **Coral growth:** Gray–Scott from a few seeded squares, growing into stripes that fill the
   grid.
2. **Pearson's map:** Gray–Scott with F varying along one axis and k along the other, so each
   region grows its own kind of pattern, as in Pearson's 1993 paper.
3. **Spirals:** predators invading a grid of prey from a few seeded segments; the waves behind
   the invasion fronts break where they meet, curl into spirals, and break up into patches of
   pursuit.

## Decisions made

| Decision | Outcome |
|---|---|
| Models | Both, Gray–Scott and predator–prey, on one engine |
| Scenarios | Coral growth, Pearson's map, spirals |
| Several fields | Two `map`s over the same neighbourhoods, one per field; no multi-output `map` until an example needs one, with the CPU executor's cost of two passes measured in 3b.4 |
| Diffusion | The 9-point Laplacian with whole-number weights, shared with the wave example |
| Edges | A torus: windows that wrap around, from a new helper `roll` and `windows(wrap = true)`, so patterns tile without edge effects and diffusion keeps each field's total |
| Parameters | Plain values in the formulas, compiled once per scenario; Pearson's F and k as formulas of `position` |
| Time stepping | Forward Euler in `F32`, with the stability bound on the time step checked when a scenario is built |
| Starts | Seeded from the host, so every machine begins identically |
| Videos | 1024 × 1024 cells at one cell a pixel, since Gray–Scott's features are 10 to 20 cells across; starts with about one patch per 128 × 128 cells, so a larger grid shows more pattern and fills in the same number of steps |
| Colors | Two new colormaps from the author's header palette: a sequential one, navy through teal to cream, for one concentration; a two-field blend for predator–prey, prey in teal and predators in warm orange over navy |
| Checking across platforms | Short check runs from the seeded start, each field's mean, variance and extremes compared within tolerance between executors and with macOS; the long timed runs checked only for staying physical (concentrations in range, no NaN), since pattern formation amplifies rounding |
| Measurements | The same six machines, 8192 × 8192 with 1,000 timed steps on PJRT |
| A level-set before 3b | None: API rough edges 3b runs into, such as `map`'s ten-operand limit or `ArgOf` needing a lambda, are fixed as part of 3b |
| The post kit | Media sized for posts, captions and alt text, and a handoff for the article, as phase 3 decides for every example |

## Slices

**3b.1. Colormaps for concentrations.** In `examples.video`: a sequential colormap from the
header's palette, navy through teal to cream, for one non-negative field, in the same
256-entry form as `dolphin`; and a two-field coloring, a frame program that blends two fields
over navy, prey in teal and predators in warm orange, on the device, with the same
downscaling and overlay as `Frames.colored`. Tests of the color tables, the blend's corners
(neither field, either, both) and the frames on both executors; `docs/video.md` gains both.
*Done when:* a test frame of each, on both executors, matches its expected colors, and drafts
look right to the author. **Done** (`3ee07da`).

**3b.2. The engine, and Gray–Scott.** The package `bmaso.tensoralg.examples.reaction`: the
loop's state (two fields and the step), each field's diffusion by the shared 9-point
Laplacian, the step as two `map`s over the same neighbourhoods with forward Euler, the time
step's stability check, seeded starts from the host, statistics in `F64` (each field's mean,
variance and extremes), Gray–Scott's reaction, the coral scenario, and `ReactionMain`, which
runs a scenario and writes its video, still and statistics. Tests against a plain model in
doubles for a few steps on both executors; diffusion alone conserving each field's total;
uniform steady states staying steady; the stability check's messages.
*Done when:* the coral scenario makes a video on both executors, its drafts look right, and the
tests pass. **Done** (`ca3113a`).

**3b.3. Pearson's map, predator–prey, and the media.** Pearson's map, with F and k formulas of
`position`, chosen to show the whole range of patterns; the Rosenzweig–MacArthur reaction on the
3b.2 engine; the spirals scenario, colored with the two-field blend. Each tuned on drafts at
512 × 512, then made at full size. The media, sized for the docs and the posts:

- videos of 1024 × 1024 cells at one cell per pixel, made on the author's M3 Max, and
  1024 × 1024 web copies under 10 MB, for the pull request's inline players and a native
  LinkedIn upload;
- a highlight clip of about 15 seconds from each scenario, its most striking stretch;
- stills at 1024 × 1024 in `docs/examples/reaction/`, and post versions of each, a square
  1080 × 1080 for LinkedIn and a landscape 1200 × 630 for Substack and link previews;
- a one-line caption and alt text for each still and video, all listed in
  `docs/examples/reaction/media.md`.

The videos, web copies, clips and post images are published as the release
`examples-reaction`, which keeps them out of git history; `examples/media/` holds the scripts
that make them from the full-size videos.

Tests: predator–prey's equilibrium staying put and its fields non-negative; Pearson's
parameters varying as specified; both reactions against the plain model.
*Done when:* the videos look right to the author and are published, and the tests pass. **Done** (`ca8d837`).

**3b.4. Measurements.** `ReactionBench` and the harness entry `reaction`, beside `life` and
`wave`: a scenario at 8192 × 8192, 50 warm-up and 1,000 timed steps on PJRT, and a shorter run on
the CPU executor; check runs of every scenario, a few hundred steps from the seeded start,
whose statistics are compared within tolerance between the executors and with macOS; the long
runs checked for staying physical. macOS first, its results recorded as the reference, then
EC2 c7i and c7a, the L4, the RTX 5070 Ti and the TPU v5e, with `--entries reaction`. The results
in `docs/measurements.md`: each machine's tables and a summary across the machines, including
what the two `map`s cost on the CPU executor beside PJRT's fused step.
*Done when:* every machine has run the reaction entry, and the numbers are recorded.

**3b.5. The example's page and the post kit.** `docs/examples/reaction.md` in the four parts,
written to be borrowed from: an opening paragraph that stands alone as a summary, a clear
section on what's new in tensor-algebra, the stills with inline players, the code explained
with fragments checked against the source as `WaveDocSpec` does, and the numbers in one table
with their findings in a line each. The examples index; the README's platforms table, if a
column for 3b earns its place; the roadmaps marked done, with a "What 3b found" note. The post
kit: `docs/handoff-3b-article.md` for the article conversation, kept out of commits, with the
story of 3b, the media with file names, sizes, captions and alt text, the numbers with their
provenance, and pointers into the page and the code. The pull request's description, and its
comment with the web copies.
*Done when:* the page reads as a post, every check passes, the article conversation has
everything it needs without asking for media or numbers, and the pull request is ready to
merge.

Each slice's plan is drafted and approved before it is implemented; each ends with the tests
run and one commit.

## What 3b found

- **Wrapping around is costly through XLA.** Windows that wrap around, each element a `roll`
  joining slices of the grid, make diffusion 1.6 to 4.8 times as costly on every PJRT platform
  as windows filled beyond the edges, and cost 0 to 13% on the CPU executor. Handed to 3c,
  whose Lenia lives on a torus with far larger kernels: a wrapped border built once.
- **Two `map`s cost the sum of their parts,** on every CPU and the TPU, and 76% to 78% of it on
  the GPUs. Handed to 3c too, as a `map` with several outputs reading each neighbourhood once.
- **The reaction is free on GPUs and TPUs.** All three scenarios take the same time there:
  memory sets the pace. Varying rates with position is free everywhere.
- **An unstable equilibrium is a bad start.** The spirals were first seeded from
  predator–prey's equilibrium, which rounding alone set cycling; predators invading a world of
  prey make the spirals instead.
- **A variant can blow up.** Timing one field's `map` with the other held let `v` grow without
  bound from coral's patches; the variants start from the uniform state.
- **The platforms agree closely.** The check's tolerances were tightened from 10⁻⁵ and 10⁻³ to
  10⁻⁶ and 10⁻⁵ before the cloud runs, and every machine met them, the TPU included, with no
  rules of its own.
- **The TPU's suites take nearly an hour,** almost all of it compiling, so the harness gained
  `--no-suites`, for a quick run of the entries alone before the full run.

