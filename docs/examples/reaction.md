# Reaction and diffusion

This example simulates two substances that react with each other and spread across a grid,
and turns the result into videos. One engine runs three scenarios: Gray–Scott chemistry
growing coral from a few seeds, the same chemistry with its two rates varied across the grid
to show all its patterns at once, and predators chasing prey in spiral waves. Each step is two
tensor-algebra `map`s, on a grid that wraps around at its edges. It runs unchanged on CPUs,
two NVIDIA GPUs and a Google TPU, which agree on the answer to within a millionth. The code is
in the `examples` subproject, in package `bmaso.tensoralg.examples.reaction`.

It is phase 3's second worked example, after [waves on a pond](wave.md), and shares that
example's stencil. What it adds is a second field, formulas plugged into a general engine,
rates that vary from cell to cell, and a grid without edges.

Contents: [Two fields on a torus](#two-fields-on-a-torus) · [Three scenarios](#three-scenarios) ·
[What the example asks of tensor-algebra](#what-the-example-asks-of-tensor-algebra) ·
[What measuring found](#what-measuring-found) · [The code](#the-code) ·
[The numbers](#the-numbers) · [Running it](#running-it)

## Two fields on a torus

Each cell holds two amounts, `u` and `v`. Every step, each amount spreads a little to the
neighbouring cells, by diffusion, and changes by a reaction that depends only on the cell's own
amounts. Turing showed in 1952 that this is enough to make patterns, if the two substances
spread at different speeds.

In the Gray–Scott model, `V` turns `U`
into more `V`, `U` is fed in everywhere at a rate `F`, and `V` is removed at a rate `F + k`:

```
u' = u + dt · (Du·∇²u − u·v² + F·(1 − u))
v' = v + dt · (Dv·∇²v + u·v² − (F + k)·v)
```

`U` spreads twice as fast as `V` (`Du = 0.2`, `Dv = 0.1` cells² a step, Pearson's rates on
this grid). A patch of `V` grows by eating the `U` around it, while fresh `U` diffuses in from
further away faster than `V` can follow, so growth runs along fronts and leaves stripes and
spots behind. `F` and `k` decide which.

`∇²` is the 9-point Laplacian of the [wave example](wave.md#the-step), now shared by both
examples. Time steps by forward Euler with `dt = 1`, stable while `D · dt ≤ 3/8` for this
Laplacian, which the scenario checks when it's built.

The grid is a torus: the cells along each edge are neighbours of those along the opposite one.
Patterns tile without edge effects, and diffusion keeps each field's total exactly, apart from
rounding, which one of the tests relies on.

## Three scenarios

Each video is 20 seconds of a 1024 × 1024 grid, one cell per pixel. Every machine starts from
the same arrays, seeded on the host.

### Coral

[![Coral growth](reaction/reaction-coral.png)](https://github.com/bmaso/tensor-algebra/releases/download/examples-reaction/reaction-coral.mp4)

https://github.com/user-attachments/assets/1205a018-39c3-4494-a1f5-ce9d4317cd21

Gray–Scott with `F = 0.0545` and `k = 0.062`, from 64 seeded patches of `V`: each patch grows
stripes that branch and fold until they meet, filling the grid in about 12,000 steps. `v` is
shown in lagoon's colors, navy through teal to cream.

### Pearson's map

[![Pearson's map](reaction/reaction-pearson-map.png)](https://github.com/bmaso/tensor-algebra/releases/download/examples-reaction/reaction-pearson-map.mp4)

https://github.com/user-attachments/assets/b97f7019-6e18-4eed-94fc-b6b2bc078587

The same reaction with `k` rising from 0.050 at the left to 0.068 at the right, and `F` from
0.01 at the bottom to 0.07 at the top, after John Pearson's 1993 survey. Each region grows the
pattern its own rates make: a band of mazes and stripes runs diagonally between a uniform
glow in the upper left, where `V` takes over everywhere, and plain navy in the lower right,
where it dies out; spots form beneath the band. Because the grid wraps around, a thin seam
runs along the bottom and right edges, where the rates jump from one end of their range to
the other.

### Spirals

[![Spirals](reaction/reaction-spirals.png)](https://github.com/bmaso/tensor-algebra/releases/download/examples-reaction/reaction-spirals.mp4)

https://github.com/user-attachments/assets/a4f1e062-29bc-4868-a7f7-7e75e363f71e

A different reaction on the same engine: the Rosenzweig–MacArthur model of prey `u` and
predators `v`.

```
du = u·(1 − u) − u·v / (u + h)
dv = κ·u·v / (u + h) − m·v
```

With `κ = 2`, `h = 0.4` and `m = 0.7`, its equilibrium is unstable: where both species live,
their numbers cycle. Predators invade a world of prey from 16 seeded segments. Each invasion
front leaves cycling populations behind it as travelling waves; where waves from different
fronts collide, they break, and the broken ends curl into spirals, which in turn break up into
ever-changing patches. Prey are teal, predators orange, both together cream. Both species
diffuse at the same rate, `D = 2`, with `dt = 0.125`.

The first attempt started from the equilibrium, disturbed along the segments. It failed:
rounding alone set the unstable background cycling, and spirals broke up within seconds.

## What the example asks of tensor-algebra

**A grid without edges.** `windows` takes `wrap = true`. As built for this example, each window
element became a `roll`, a cyclic shift built from two slices joined in the other order; since
mini-phase 3c, the windows read one bordered copy of the grid instead. See [Windows](../guide.md#windows-blocks-and-positions) and
[`wrapped`](../operations.md#wrapped).

**Reactions as formulas.** A `Reaction` gives each field's rate of change as a formula of the
cell's `u`, `v` and position. The engine adds diffusion and takes the steps, so Gray–Scott and
predator–prey differ only in two formulas each, and in their starts.

**Rates that vary across the grid.** A `Coefficient` is a constant or a ramp along an axis,
given both as a formula of `position` for the programs and as a number for the plain model the
tests compare with. Pearson's map is coral's reaction with two ramps.

**Two fields colored together.** `Frames.blended` colors each cell by a 256 × 256 table indexed
by both fields' levels, so the spirals' frame shows predators and prey at once. See
[Making videos](../video.md#two-fields).

## What measuring found

The [harness](../harness.md) runs every scenario, and coral's step taken apart five ways, on
six machines.

- **The reaction is free on the GPUs and the TPU.** All three scenarios take the same time
  there, within 2%: memory sets the pace. On CPUs, the spirals' division costs 7 to 24%.
- **The two `map`s cost the sum of their parts,** each 45 to 55% of the full step on the CPUs
  and the TPU. On the GPUs each takes 64 to 66%: they run the passes partly at once.
- **Wrapping around is costly through XLA,** 1.6 to 4.8 times as much as filling beyond the
  edges, and nearly free on the CPU executor. Each window element is its own `roll`, joining
  slices of the whole grid, and XLA doesn't fuse those joins into the stencil's pass as it
  fuses ordinary shifts. Mini-phase 3c, for [Lenia](lenia.md), gave `windows` a border copied
  once instead. That made coral's step 1.4 to 1.7 times faster on the CPUs and the TPU, but 1.4
  to 1.5 times slower on the GPUs, which an upcoming development phase will address
  ([the runs](../measurements/reaction.md#the-reaction-across-the-machines-in-3c)).
- **A start that overflowed.** Timing each field's `map` alone, with the other field held, sent
  `v` to infinity from coral's patches, since nothing used up the `U` it feeds on. The
  variants now start from the uniform state, which costs the same and stays finite.
- **The machines agree.** The check's statistics match macOS's within 10⁻⁶ for the means and
  10⁻⁵ for the rest, ten to a hundred times tighter than planned; most agree to every printed
  digit.

## The code

### The step

Each field is one `map` over its own wrapped 3 × 3 neighbourhoods, taking the other field at
the cell. This is `u`'s:

<!-- from: examples/src/main/scala/bmaso/tensoralg/examples/reaction/ReactionModel.scala -->
```scala
map(Laplacian.neighbourhood(u, wrap).over(_X, _Y), v) { (near, v) =>
  val u = near(_U := 1, _V := 1)
  val diffused = u + near.dot(Laplacian.weights) * spread
  if react then diffused + scenario.reaction.du(Cell(u, v, position(_X), position(_Y))) * dt else diffused
}
```

`spread` is `Du · dt / 6`, the Laplacian's divisor folded in. `wrap` and `react` default to
true; the harness turns them off to time the step's parts. The loop's state is the two fields
and the step number, and stays on the device.

### Reactions

Gray–Scott with constant rates puts them in as literals:

<!-- from: examples/src/main/scala/bmaso/tensoralg/examples/reaction/Reaction.scala -->
```scala
def du(c: Cell): Scalar[F32] =
  val fed = feed match
    case Coefficient.Constant(f) => c.u * -f + f
```

and predator–prey is two lines:

<!-- from: examples/src/main/scala/bmaso/tensoralg/examples/reaction/Reaction.scala -->
```scala
def du(c: Cell): Scalar[F32] = c.u - c.u * c.u - c.u * c.v / (c.u + h)
def dv(c: Cell): Scalar[F32] = c.u * c.v / (c.u + h) * kappa - c.v * m
```

### A rate across the grid

A ramp is a formula of the cell's position, evaluated inside the `map`:

<!-- from: examples/src/main/scala/bmaso/tensoralg/examples/reaction/Coefficient.scala -->
```scala
def scalar(x: Scalar[I32], y: Scalar[I32]): Scalar[F32] = (if axis == _X then x else y).cast[F32] * slope + from
```

### Two fields in one frame

<!-- from: examples/src/main/scala/bmaso/tensoralg/examples/reaction/ReactionModel.scala -->
```scala
case Shown.Both(blend, uRange, vRange) =>
  Frames.blended(Frames.downscale(u, scale), Frames.downscale(v, scale), blend, uRange, vRange)
```

### Checking it

The tests run every scenario against a plain model in doubles, cell by cell, within 10⁻⁵
after 40 steps, on both executors. They also check that diffusion alone keeps each field's
total, that the uniform state stays exactly uniform, that a centred patch stays
mirror-symmetric, that predator–prey's equilibrium stays put and its species non-negative, and
that each variant changes only what it should.
([tests](../../examples/src/test/scala/bmaso/tensoralg/examples/reaction/ReactionSuite.scala))

## The numbers

Each scenario's step at 8192 × 8192 cells (67 million) on PJRT, with the state on the device,
and how much longer diffusion takes wrapping around than with 0 beyond the edges, as measured in
mini-phase 3b, before `windows` changed
([all the numbers](../measurements/reaction.md), and
[the same runs in 3c](../measurements/reaction.md#the-reaction-across-the-machines-in-3c)):

| Machine | Plugin | Coral | Pearson's map | Spirals | Wrapping's cost |
|---|---|---|---|---|---|
| Apple M3 Max | CPU | 46.1 ms | 46.7 ms | 51.5 ms | 2.3× |
| EC2 c7i.4xlarge (Intel) | CPU | 146.7 ms | 150.3 ms | 156.8 ms | 3.5× |
| EC2 c7a.4xlarge (AMD) | CPU | 128.3 ms | 125.5 ms | 159.0 ms | 4.8× |
| NVIDIA L4 | CUDA | 9.70 ms | 9.72 ms | 9.71 ms | 1.7× |
| NVIDIA RTX 5070 Ti | CUDA | 3.50 ms | 3.47 ms | 3.54 ms | 1.6× |
| Google TPU v5e | TPU | 22.4 ms | 22.4 ms | 22.4 ms | 2.1× |

- **The RTX 5070 Ti updates 19.2 billion cells a second,** 13 times the M3 Max, and the L4
  6.9 billion, 2.3 times the TPU.
- **The CPU executor** takes 40.5 ms a step at 2048 × 2048 on the M3 Max, 104 million cells a
  second, about 14 times slower than its CPU plugin; wrapping costs it 3%.
- **Pearson's map costs at most 3% more than coral** on any machine: varying the rates with
  position is free.
- **Every machine agrees** with the Mac's check, within 10⁻⁶ for the means.

## Running it

```
sbt "examples/runMain bmaso.tensoralg.examples.reaction.ReactionMain --scenario spirals --executor pjrt --stills stills"
```

This writes `reaction-spirals.mp4` and a still of its last frame, at the default 1024 × 1024
cells; `--scenario` takes `coral`, `pearson-map` or `spirals`, and `--still-at` picks the
still's time. It needs `TENSORALG_PJRT_PLUGIN` set to a PJRT plugin (see
[Platforms](../platforms.md)) and ffmpeg installed; on the M3 Max each takes 11 to 18
seconds. Without `--executor pjrt` the CPU executor makes the same video more slowly.

`ReactionBench` times one scenario or variant and prints its statistics:

```
sbt "examples/runMain bmaso.tensoralg.examples.reaction.ReactionBench --scenario coral --size 2048 --executor pjrt"
```

The published videos, web copies, clips and post images, with their captions, are listed in
[media.md](reaction/media.md); [`examples/media/`](../../examples/media/reaction-media.sh)
remakes them from the full-size videos.
