# Lenia

Lenia is Conway's Game of Life with everything smoothed: values between 0 and 1 instead of
live and dead, a wide soft-edged ring instead of eight neighbours, and a growth curve instead
of a rule table. Creatures appear in it that hold their shape and travel. This example runs
two of them, Orbium and M limus, both found by Lenia's author, Bert Chan, and turns the result
into videos. A step is a weighted sum of each cell's neighbourhood for every kernel, and one
`map`. It runs unchanged on CPUs, two NVIDIA GPUs and a Google TPU, though not equally fast.
The code is in the `examples` subproject, in package `bmaso.tensoralg.examples.lenia`.

It is phase 3's third worked example, after [waves on a pond](wave.md) and
[reaction and diffusion](reaction.md). What it adds is size: where those read a cell's 3 × 3
neighbourhood, Orbium's kernel is 25 × 25, and M limus has fifteen, up to 47 × 47.

Contents: [From Life to Lenia](#from-life-to-lenia) · [Three scenarios](#three-scenarios) ·
[What the example asks of tensor-algebra](#what-the-example-asks-of-tensor-algebra) ·
[What measuring found](#what-measuring-found) · [The code](#the-code) ·
[The numbers](#the-numbers) · [Running it](#running-it)

## From Life to Lenia

A step of [Life](life.md) counts each cell's live neighbours and looks up whether the cell
lives. Lenia keeps the two halves and makes each continuous:

```
U  = K ∗ A                        each cell's neighbourhood, weighted by the kernel K
A' = clip(A + dt · G(U), 0, 1)    grow or shrink a little, by the growth function G
```

- **The kernel `K`** is a ring around the cell. Its weights rise smoothly from 0 at the centre
  to a peak halfway out and fall back to 0 at the radius, and add up to 1, so `U` is a weighted
  average of the neighbourhood.
- **The growth function `G`** is a bump: 1 where `U` is a target density `μ`, falling to −1 away
  from it over a width set by `σ`. Neighbourhoods near the target grow, and all others decay.
- **The time step `dt`** makes each change small, so shapes move smoothly rather than jumping.

Chan's extended Lenia has several channels, each a grid of its own, and any number of kernels.
Each kernel reads one channel and writes its growth into one, with a weight, so channels can
feed and restrain each other.

What a cell's step reads has grown a long way across these examples:

| Example | Each cell's step reads | Weights a cell |
|---|---|---|
| [Life](life.md) | a 3 × 3 neighbourhood | 9 |
| [Waves](wave.md) | a 3 × 3 neighbourhood | 9 |
| [Reaction and diffusion](reaction.md) | a 3 × 3 neighbourhood of each of two fields | 18 |
| Orbium | a 25 × 25 neighbourhood | 625 |
| M limus | 15 neighbourhoods, up to 47 × 47, across three channels | 20,159 |

The counts are of the whole square tables, including the zeros in a ring's corners and centre.
Like the reactions, Lenia lives on a torus: each edge neighbours the opposite one.

## Three scenarios

### Orbium

[![Orbium](lenia/lenia-orbium.png)](https://github.com/bmaso/tensor-algebra/releases/download/examples-lenia/lenia-orbium.mp4)

https://github.com/user-attachments/assets/d2f67c4f-1955-4f76-8317-b3474811517b

Lenia's best-known creature, *Orbium unicaudatus*, alone on 256 × 256 cells at 4 pixels a cell.
It is about 20 cells across. Its kernel is one ring of radius 13, with `μ = 0.15`, `σ = 0.015`
and `dt = 0.1`. Nothing in the rule says to move: the shape's lopsidedness makes it grow at the
front and decay behind, and it glides for as long as the simulation runs.

### The swarm

[![The swarm](lenia/lenia-swarm.png)](https://github.com/bmaso/tensor-algebra/releases/download/examples-lenia/lenia-swarm.mp4)

https://github.com/user-attachments/assets/7a2b27ca-5bab-46b4-975f-250cc1480318

The same rule on 1024 × 1024 cells at one pixel a cell, from 32 Orbia at seeded random places,
turned eight ways. They glide in straight lines, and where two meet, both usually vanish.

This was meant to be a soup of random values that sorts itself into creatures. With Orbium's
rule it doesn't: every random start tried either died out within about 150 steps or grew into a
chaos that filled the grid.

### M limus

[![M limus](lenia/lenia-limus.png)](https://github.com/bmaso/tensor-algebra/releases/download/examples-lenia/lenia-limus.mp4)

https://github.com/user-attachments/assets/3b9a6b9b-e49d-44c9-9ce8-2b0d0b15220c

A creature of three channels, about 40 cells across, on 256 × 256 cells at 4 pixels a cell,
with `dt = 1`. Each channel has its own color, teal, coral and gold, added together over navy.
Nine of its fifteen kernels link a channel to itself, and six link one channel to another; those
six are what make the three channels one body. It travels a curving path.

![M limus's fifteen kernels](lenia/lenia-limus-kernel.png)

*Its fifteen kernels, to scale, in Chan's order: one ring or two each, reaching from 12 to 23
cells.*

## What the example asks of tensor-algebra

**Large kernels.** `crossCorrelate` sums each cell's neighbourhood weighted by a kernel. It is a
composite: it has a definition in core operations, a shifted copy of the grid for each weight,
and an executor may do better. The CPU executor sums directly, and the PJRT executor uses
StableHLO's `convolution`. See [`crossCorrelate`](../operations.md#crosscorrelate).

**Wrapping around, once.** With `wrap = true`, the grid is first given a border copied from its
opposite edges, as wide as the kernel reaches, and the sum then needs no special cases. The
border is an operation of its own, [`wrapped`](../operations.md#wrapped), which
`windows(wrap = true)` now uses too.

**A `map` that returns several values.** M limus's formula takes a block of fifteen sums and a
block of three channels, and returns a block of three new values, so one pass writes every
channel. See [Element-wise formulas](../guide.md#element-wise-formulas-with-map).

## What measuring found

The [harness](../harness.md) runs Lenia on six machines, with its kernel, its wrapping and its
channels each written more than one way.

- **The best way to compute the kernel depends on the device.** `convolution` is fastest on two
  of the three CPUs. On the GPUs, each cell's window written as a block with a `dot` takes 81 to
  83% of its time. On the TPU, that takes 2%.
- **So Lenia is slow on the TPU,** slower than on any of the CPUs, because the example uses
  `convolution` everywhere. Why it's so slow there isn't established.
- **Wrapping around is free,** within 4% of not wrapping, on every machine.
- **One `map` for all three channels saves nothing measurable.** The fifteen kernels are nearly
  all of the step.
- **The reactions got slower on GPUs.** The new border made
  [reaction and diffusion](reaction.md)'s step faster on the CPUs and the TPU, but 1.4 to 1.5
  times slower on both GPUs. The cause isn't settled
  ([measurements](../measurements/reaction.md#the-reaction-across-the-machines-in-3c)).
- **XLA's CPU plugin crashes at 4096 × 4096** on the two EC2 machines, though not on the Mac;
  they were measured at 2048 × 2048.
- **The machines agree.** After 50 steps, the statistics of each executor's field match the CPU
  executor's within 2 × 10⁻⁶ for Orbium and the swarm, and 2 × 10⁻⁵ for M limus.

An upcoming development phase will address the two slowdowns.

## The code

### A kernel

A kernel's weight depends only on the distance from the centre. `peaks` holds each ring's
height, and `fraction` how much of the radius the kernel covers:

<!-- from: examples/src/main/scala/bmaso/tensoralg/examples/lenia/Kernel.scala -->
```scala
def raw(x: Int, y: Int): Double =
  val d = math.sqrt(x.toDouble * x + y.toDouble * y) / radius
  if d <= 0 || d >= fraction then 0.0
  else
    val b = peaks.size * d / fraction
    val t = b - math.floor(b)
    if t <= 0 then 0.0 else peaks(math.min(b.toInt, peaks.size - 1)) * core(t)
```

`core` is the ring's cross-section, `(4t(1 − t))⁴`, as in Chan's Python code. The table is
computed on the host, divided by its sum, and becomes a constant in the program.

### Growth

The growth function is a formula, `2·max(0, 1 − (u − μ)² / 9σ²)⁴ − 1`:

<!-- from: examples/src/main/scala/bmaso/tensoralg/examples/lenia/Growth.scala -->
```scala
def apply(u: Scalar[F32]): Scalar[F32] =
  val d = u - mu
  shape match
    case Growth.Shape.Polynomial =>
      val q  = (d * d * (-1.0 / (9 * sigma * sigma)) + 1.0).max(0.0)
      val q2 = q * q
      q2 * q2 * 2.0 - 1.0
```

### The step

The step's first half is one line for any number of kernels. Each rule names the channel it
reads:

<!-- from: examples/src/main/scala/bmaso/tensoralg/examples/lenia/LeniaModel.scala -->
```scala
val sums = scenario.rules.zip(kernels).map((r, k) => channel(a, r.source).crossCorrelate(k, wrap = true))
```

The second half gives one channel its new value, from the channels' values `a` and the sums `u`.
It adds up the growth from every rule that writes channel `c`:

<!-- from: examples/src/main/scala/bmaso/tensoralg/examples/lenia/LeniaModel.scala -->
```scala
private def updated(c: Int, a: Int => Scalar[F32], u: Int => Scalar[F32]): Scalar[F32] =
  val writing = scenario.rules.indices.filter(scenario.rules(_).destination == c)
  if writing.isEmpty then a(c)
  else
    val growth = writing.map { k =>
      val g = scenario.rules(k).growth(u(k))
      if scenario.weights(k) == 1.0 then g else g * scenario.weights(k)
    }.reduceLeft(_ + _)
    (a(c) + growth * scenario.dt).max(0.0).min(1.0)
```

The Scala loop runs while the program is being built, not while it runs, so the formula that
reaches the device is plain arithmetic. `all` is `updated` for every channel, as a block when
there is more than one. For Orbium, with one channel and one kernel, the `map` takes two plain
values:

<!-- from: examples/src/main/scala/bmaso/tensoralg/examples/lenia/LeniaModel.scala -->
```scala
else map(a, sums.head)((a, u) => all(_ => a, _ => u))
```

For M limus, the fifteen sums are joined along a new dimension, `_U`, and the formula takes
blocks of channels and of sums:

<!-- from: examples/src/main/scala/bmaso/tensoralg/examples/lenia/LeniaModel.scala -->
```scala
val us = sums.head.join(_U, sums.tail*)
if many then map(a.over(_X, _Y), us.over(_X, _Y))((ab, ub) => all(c => ab(_C := c), k => ub(_U := k)))
```

### A creature's rules

Orbium's rule is one line:

<!-- from: examples/src/main/scala/bmaso/tensoralg/examples/lenia/Scenarios.scala -->
```scala
val orbiumRule: Rule = Rule(0, 0, 1.0, Kernel(13), Growth(0.15, 0.015))
```

M limus's are fifteen, such as this one, by which channel 0 shapes channel 1:

<!-- from: examples/src/main/scala/bmaso/tensoralg/examples/lenia/Limus.scala -->
```scala
Spec(source = 0, destination = 1, weight = 0.45, fraction = 0.66, peaks = List(11.0 / 12, 1.0), mu = 0.341, sigma = 0.1388),
```

### Checking it

The tests run Orbium and M limus against a plain model in doubles, on both executors. They also
check that Orbium keeps its mass and glides steadily for 1,000 steps, that M limus keeps each
channel's mass and travels, that an empty grid stays empty, and that the kernels and cells are
as decoded from Chan's files.
([tests](../../examples/src/test/scala/bmaso/tensoralg/examples/lenia/LeniaSuite.scala))

## The numbers

A step on PJRT, with the state on the device, and how many kernel weights that applies a second
([all the numbers](../measurements/lenia.md)). Orbium's rule runs on 4096 × 4096 cells, or
2048 × 2048 where marked *, and M limus on 2048 × 2048:

| Machine | Plugin | Orbium's rule | Weights a second | M limus | Weights a second |
|---|---|---|---|---|---|
| Apple M3 Max | CPU | 731 ms | 14.3 billion | 5,252 ms | 16.1 billion |
| EC2 c7i.4xlarge (Intel) | CPU | 134.2 ms* | 19.5 billion | 3,374 ms | 25.1 billion |
| EC2 c7a.4xlarge (AMD) | CPU | 72.0 ms* | 36.4 billion | 1,726 ms | 49.0 billion |
| NVIDIA L4 | CUDA | 18.7 ms | 561 billion | 135.0 ms | 626 billion |
| NVIDIA RTX 5070 Ti | CUDA | 10.2 ms | 1,028 billion | 70.7 ms | 1,196 billion |
| Google TPU v5e | TPU | 4,464 ms | 2.3 billion | 29,743 ms | 2.8 billion |

- **The RTX 5070 Ti applies over a trillion weights a second.** M limus takes it 71 ms a step on
  4.2 million cells, 24 times faster than the fastest CPU here.
- **The rate hardly depends on the creature.** M limus applies 32 times as many weights a cell
  as Orbium, at much the same rate or a little better.
- **Compiling takes time on some devices:** for M limus, under half a second on the CPUs, 9
  seconds on the RTX 5070 Ti, 90 on the L4 and over 4 minutes on the TPU.

## Running it

```
sbt "examples/runMain bmaso.tensoralg.examples.lenia.LeniaMain --scenario orbium --executor pjrt --stills stills"
```

This writes `lenia-orbium.mp4`, a still of its last frame and a picture of its kernel.
`--scenario` takes `orbium`, `swarm` or `limus`. It needs `TENSORALG_PJRT_PLUGIN` set to a PJRT
plugin (see [Platforms](../platforms.md)) and ffmpeg installed. Without `--executor pjrt` the
CPU executor makes the same video more slowly.

`LeniaBench` times one scenario or variant and prints its statistics:

```
sbt "examples/runMain bmaso.tensoralg.examples.lenia.LeniaBench --scenario limus --size 512 --executor pjrt"
```

The published videos, web copies, clips and post images, with their captions, are listed in
[media.md](lenia/media.md); [`examples/media/`](../../examples/media/lenia-media.sh) remakes
them from the full-size videos.

## Credit

Lenia is Bert Chan's: *Lenia: Biology of Artificial Life*, Complex Systems, 2019. Orbium's and M
limus's cells and parameters are copied from his [Lenia repository](https://github.com/Chakazul/Lenia)
under its MIT license, whose notice is kept in
[`Orbium.scala`](../../examples/src/main/scala/bmaso/tensoralg/examples/lenia/Orbium.scala) and
[`Limus.scala`](../../examples/src/main/scala/bmaso/tensoralg/examples/lenia/Limus.scala).
