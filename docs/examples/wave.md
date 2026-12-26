# Waves on a pond

This example simulates ripples on a pond and turns them into videos. Raindrops fall on still
water, two points bob in step, and a straight wave meets a wall with two gaps in it. Each step
of the simulation is a single tensor-algebra program, written once and run unchanged on a
laptop's CPU, two NVIDIA GPUs and a Google TPU, which all agree on the answer. The code is in
the `examples` subproject, in package `bmaso.tensoralg.examples.wave`.

It is phase 3's first worked example, as [Life](life.md) was phase 2's. Life needed whole
numbers and a lookup; waves need floating point, a nine-point stencil and things that move
the water from inside the formula. Writing it changed the library: the stencil asked for
features `map` didn't have, and measuring it on six machines found three bugs.

Contents: [Waves on a grid](#waves-on-a-grid) · [Three ponds](#three-ponds) ·
[What the example asks of tensor-algebra](#what-the-example-asks-of-tensor-algebra) ·
[What measuring found](#what-measuring-found) · [The code](#the-code) ·
[The numbers](#the-numbers) · [Running it](#running-it)

## Waves on a grid

The pond's surface is a grid of heights, one number for each cell, starting flat at 0. A
wave is a disturbance that each cell passes to its neighbours: a cell higher than the cells
around it is pulled down, a lower one pulled up, and the water's momentum carries each cell
past the middle, so the disturbance spreads outward as a ring.

The simulation steps time forward with the *leapfrog* scheme, which needs only the current
heights `u` and the previous ones, `prev`:

```
next = u + (1 − γ)·(u − prev) + c²·∇²u + sources
```

- `u − prev` is each cell's motion over the last step, carried forward: momentum. A damping
  `γ` takes a small fraction of it away each step.
- `∇²u`, the *Laplacian*, measures how far each cell sits from the average of its
  neighbours: that's the pull towards them.
- `c`, the *Courant number*, is how far a wave travels in one step, in cells. Here it is 0.5;
  above √3/2 the scheme becomes unstable and the waves grow without bound.
- `sources` are whatever disturbs the water this step: a raindrop, a bobbing point.

The Laplacian uses a cell's whole 3 × 3 neighbourhood, with weights 1, 4 and −20 over 6
(corners, edges, centre). The common five-point version, which uses only the four nearest
neighbours, travels faster along the grid's axes than along its diagonals, so its ripples
come out slightly square. The nine-point weights make them round.

## Three ponds

Each scenario works for a square pond of any size, with its wavelengths and features scaled
to it. The videos are 2048 × 2048 cells, 20 seconds long. Each plays under its still, at
1024 × 1024; click a still to download the full-size video from the
[release](https://github.com/bmaso/tensor-algebra/releases/tag/examples-wave).

[![Raindrops](wave/wave-raindrops.png)](https://github.com/bmaso/tensor-algebra/releases/download/examples-wave/wave-raindrops.mp4)

https://github.com/user-attachments/assets/d56fe3c2-8848-4986-80a0-e731f1407d18

**Raindrops.** A drop lands every 40 steps somewhere on a walled, slightly damped pond. Its
rings spread, cross each other's, and reflect off the banks, and the pond slowly fills with a
fine crossing pattern of old ripples. Where each drop lands comes from an integer hash
computed inside the formula, the same on every executor.

[![Two sources](wave/wave-two-sources.png)](https://github.com/bmaso/tensor-algebra/releases/download/examples-wave/wave-two-sources.mp4)

https://github.com/user-attachments/assets/072d77a5-e662-41fa-ab89-79f540662e3b

**Two sources.** Two points bob in step. Where their waves meet crest to crest they add up;
where a crest meets a trough they cancel, and calm lines fan out between bands of waves: the
classic interference pattern. The pond's edges absorb waves instead of reflecting them, so
the water looks open.

[![Double slit](wave/wave-double-slit.png)](https://github.com/bmaso/tensor-algebra/releases/download/examples-wave/wave-double-slit.mp4)

https://github.com/user-attachments/assets/045d21d7-3e36-40f9-9e5f-169ec19ec988

**Double slit.** A straight wave front rolls in from the left and meets a wall with two gaps.
Each gap sends out its own rings, and these interfere into fringes, the experiment that
showed light is a wave. Between the source and the wall, waves bouncing back make a bright
standing pattern.

The colors are the *dolphin* colormap: navy for still water, indigo through blue to cyan for
troughs, plum through magenta and orange to yellow for crests, so that the bigger a wave, the
brighter it glows. Walls are drawn in teal.

## What the example asks of tensor-algebra

**One `map` of a block.** The step reads each cell's nine neighbours. Before this example, a
formula's operands were whole tensors, one value per cell, so a stencil needed one shifted
copy of the grid per neighbour, plus coordinate grids for walls and sources: thirteen
operands for this step. Now `windows` gives each cell its 3 × 3 neighbourhood as a view along
two new dimensions, costing no memory, and `x.over(_X, _Y)` hands the formula that
neighbourhood as a small `Block`, with `apply`, `dot`, `sum` and the rest. The whole step is
one `map`, one pass over memory. See
[Windows, blocks and positions](../guide.md#windows-blocks-and-positions).

**Positions in formulas.** `position(_X)` is the cell's own coordinate, inside the formula.
Walls, the absorbing borders and the sources are all written as conditions on positions, so
no grid of coordinates or masks is stored or read. See [Positions](../guide.md#positions).

**Loops on the device.** The simulation is a `Loop`: its state, the heights, the previous
heights and the step number, stays on the GPU or TPU between steps, and only the snapshots for
the video's frames come back. See [Loops](../guide.md#loops).

**Composites.** The design work behind blocks also produced composites: named compositions
of core operations, such as `reduceWindow`, that an executor may implement directly or
expand. The wave step doesn't need one, but the harness times a version written with windows
reduced first, and the video's downscaling uses `reduceWindow`. See
[Composites](../operations.md#composites) and the
[design principles](../design-principles.md#1-a-small-core-and-named-composites): a small
core, named composites, and helpers.

**Colormaps and overlays.** Frames are colored on the device, with a 256-entry colormap and an
overlay for the walls, so a frame comes back as bytes ready for ffmpeg. See
[Making videos](../video.md).

## What measuring found

The [harness](../harness.md) runs the example on every machine, and checks that every
executor's results agree with each other and with a Mac's. Its first full-size runs found:

- **Weights that didn't cancel.** As sixths rounded to `F32`, the Laplacian's weights add up
  to 1.8 × 10⁻⁷ instead of 0, which made the pond's water level creep up. Now they are whole
  numbers, with the 1/6 applied once.
  ([test](../../examples/src/test/scala/bmaso/tensoralg/examples/wave/WaveSuite.scala))
- **Sources that added water.** Driven by a sine from step 0, the bobbing points pushed the
  water one way more than the other, and the level drifted; their strength also grew with the
  pond's size. Now they push by a cosine, scaled by the wave's frequency squared.
  ([test](../../examples/src/test/scala/bmaso/tensoralg/examples/wave/WaveSuite.scala))
- **A TPU's `F64` isn't IEEE's.** Its 64-bit floats are emulated with pairs of 32-bit ones, and
  keep 32-bit range: 10³⁹ becomes infinite. The tests now know each platform's rules.
  ([test](../../pjrt/src/test/scala/bmaso/tensoralg/pjrt/PlatformRulesSpec.scala))
- **Raindrops on a few lines.** A linear hash put the drops along a few rows; a squared one
  scatters them. ([test](../../examples/src/test/scala/bmaso/tensoralg/examples/wave/PondSpec.scala))

## The code

### The step

The heart of the example is `WaveModel.loop`. Its state is the heights `u`, the previous
heights and the step number; each iteration returns the next state:

<!-- from: examples/src/main/scala/bmaso/tensoralg/examples/wave/WaveModel.scala -->
```scala
Loop(s"wave ${scenario.name}")(state) { (u, prev, step) =>
  val near = Laplacian.neighbourhood(u)
  val next = map(near.over(_X, _Y), prev, step) { (near, prev, step) =>
    val x     = position(_X)
    val y     = position(_Y)
    val here  = near(_U := 1, _V := 1)
    val keep  = pond.dampingAt(x, y) * -1 + 1
    val src   = scenario.sources.map(_.height(pond)(x, y, step)).reduceOption(_ + _).getOrElse(here * 0)
    val moved = here + (here - prev) * keep + near.dot(Laplacian.weights) * (pond.c2 / Laplacian.Divisor) + src
    pond.inWall(x, y).select[F32](0f, moved)
  }
  (next, u, map(step)(_ + 1))
}
```

Line by line, it is the formula above. `map` takes three operands: the neighbourhoods,
iterated over `_X` and `_Y` so that the formula gets each cell's 3 × 3 `Block`; the previous
heights; and the step number, a scalar. `near(_U := 1, _V := 1)` is the cell itself, the
block's centre. `near.dot(Laplacian.weights)` weights the nine neighbours and sums them.
Damping, sources and walls are formulas of the cell's position `x` and `y`. A cell inside a
wall is held at 0, which is what makes waves reflect from it. The new state shifts the
heights along: `next` becomes the current heights, and `u` the previous ones.

The neighbourhoods and the weights are defined once, in an object `Laplacian` that the
examples share:

<!-- from: examples/src/main/scala/bmaso/tensoralg/examples/Laplacian.scala -->
```scala
def neighbourhood(u: Expr[F32], wrap: Boolean = false): Expr[F32] =
  u.windows(Shape(_X := 3, _Y := 3), into = Map(_X -> _U, _Y -> _V), wrap = wrap)
```

<!-- from: examples/src/main/scala/bmaso/tensoralg/examples/Laplacian.scala -->
```scala
val weights: Const[F32] = Const.tabulate[F32](Shape(_U := 3, _V := 3)) { i =>
  (i(_U) == 1, i(_V) == 1) match
    case (true, true)                  => -20f
    case (true, false) | (false, true) => 4f
    case _                             => 1f
}
```

`windows` reads 0 beyond the grid's edges, so the pond's own edges are fixed banks. (The
reaction–diffusion example wraps around instead.)

### The pond and its sources

A `Pond` holds the grid's size, its walls as rectangles, which edges absorb waves, and the
damping. Each part is a formula of positions. A wall test is a comparison of the cell's
coordinates with the rectangle's:

<!-- from: examples/src/main/scala/bmaso/tensoralg/examples/wave/Pond.scala -->
```scala
def contains(x: Scalar[I32], y: Scalar[I32]): Scalar[Bool] = x >= x0 && x < x1 && y >= y0 && y < y1
```

An absorbing edge damps more and more towards the edge, quadratically, over a band a sixteenth
of the pond wide, so waves fade out instead of bouncing back.

A source adds a little to each cell's next height every step. A bobbing point adds
`amplitude · ω² · cos(ω·step)`, falling off with distance from its centre:

<!-- from: examples/src/main/scala/bmaso/tensoralg/examples/wave/Pond.scala -->
```scala
def height(pond: Pond)(x: Scalar[I32], y: Scalar[I32], step: Scalar[I32]): Scalar[F32] =
  val phase = (step % period).cast[F32] * (2 * math.Pi / period)
  phase.cos * Source.strength(amplitude, period) * bump((x - cx).cast[F32], (y - cy).cast[F32], radius)
```

The phase comes from the step number modulo the period, in integers, so it stays exact
however long the simulation runs. The cosine makes the pushes average to zero from the first
step, and the `ω²` makes `amplitude` the height the water actually moves by. A plane wave is
the same along a strip, and a raindrop is one cycle of a sine at a hashed position.

The scenarios build ponds from these. The double slit's is a wall a quarter of the way across,
four cells thick, with two gaps 1.5 wavelengths wide and 6 apart, and a plane wave near the
left edge.

### The loop and the frames

`WaveMain` compiles the loop and a frame program, then streams snapshots, a few steps apart,
through the frame program into ffmpeg:

<!-- from: examples/src/main/scala/bmaso/tensoralg/examples/wave/WaveMain.scala -->
```scala
loop
  .stream(s0, perFrame, Some(last * perFrame))
  .zipWithIndex
  .evalTap((snapshot, k) => report(k, snapshot.state))
  .flatMap((snapshot, k) => Stream.resource(frame.run(snapshot.state._1)).evalTap(still(k, _)))
  .through(Video.sink[IO](o.output, o.pixels, o.pixels, Video.Settings(fps = o.fps)))
  .compile
  .drain
```

The frame program averages 2 × 2 cells into a pixel, colors the result, and draws the walls
on top:

<!-- from: examples/src/main/scala/bmaso/tensoralg/examples/wave/WaveModel.scala -->
```scala
val field = Frames.downscale(u, scale)
val overlay =
  if pond.walls.isEmpty then None
  else
    // each block's centre, in the pond's cells, tested against the walls
    val walls = map(field) { _ =>
      pond.inWall(position(_X) * scale + scale / 2, position(_Y) * scale + scale / 2)
    }
    Some((walls, Colormap.Wall))
Frames.colored(field, Colormap.dolphin, -range, range, overlay)
```

### Checking the physics

The simulation reports statistics as it runs, computed in `F64`: the sum of the heights, the
largest one, and an energy that the leapfrog scheme keeps constant, apart from rounding, when
nothing damps or drives the water:

<!-- from: examples/src/main/scala/bmaso/tensoralg/examples/wave/WaveModel.scala -->
```scala
val kinetic = map(u, prev) { (a, b) =>
  val d = a.cast[F64] - b.cast[F64]
  d * d
}.reduce(_X, _Y)(Reduction.Sum)
val potential = map(Laplacian.neighbourhood(prev).over(_X, _Y), u) { (near, a) =>
  a.cast[F64] * near.dot(Laplacian.weights).cast[F64]
}.reduce(_X, _Y)(Reduction.Sum)
```

The tests check every scenario against a plain model written with arrays of doubles, check
that a ring travels at the Courant speed and keeps its energy, and run the same scenarios on
both executors, which must agree.

## The numbers

Each step of the double slit at 8192 × 8192 cells (67 million), and the bare stencil written
three ways, on PJRT, with the state on the device ([all the numbers](../measurements.md#the-wave-example)):

| Machine | Plugin | Double slit | Stencil: block | Ten operands | Reduced windows |
|---|---|---|---|---|---|
| Apple M3 Max | CPU | 17.3 ms | 15.8 ms | 21.0 ms | 69.5 ms |
| EC2 c7i.4xlarge (Intel) | CPU | 29.0 ms | 31.0 ms | 49.8 ms | 144.1 ms |
| EC2 c7a.4xlarge (AMD) | CPU | 27.3 ms | 23.9 ms | 34.6 ms | 136.0 ms |
| NVIDIA L4 | CUDA | 8.55 ms | 8.57 ms | 8.58 ms | 8.55 ms |
| NVIDIA RTX 5070 Ti | CUDA | 3.01 ms | 2.88 ms | 3.00 ms | 3.13 ms |
| Google TPU v5e | TPU | 6.05 ms | 6.06 ms | 6.08 ms | 21.4 ms |

- **The fastest machine,** the RTX 5070 Ti, updates 22 billion cells a second, about 390 times
  the CPU executor on the same PC.
- **The block is never slower** than the alternatives, and on CPUs it is much faster: ten
  operands take 1.3 to 1.6 times as long, and reduced windows 4.4 to 5.7 times.
- **The rest of the step is nearly free.** Walls, borders, damping and the source cost at most
  14% more than the bare stencil.
- **Every machine agrees** with the Mac's results, energies within 4 × 10⁻⁶. The CPU plugin
  gives the same digits on ARM, Intel and AMD, and the CUDA plugin on both GPUs.

## Running it

```
sbt "examples/runMain bmaso.tensoralg.examples.wave.WaveMain --scenario double-slit --executor pjrt --stills stills"
```

This writes `wave-double-slit.mp4` and a still of its last frame, at the default 2048 × 2048
cells. It needs `TENSORALG_PJRT_PLUGIN` set to a PJRT plugin (see
[Platforms](../platforms.md)) and ffmpeg installed; with the CPU plugin it takes about a
minute. Without `--executor pjrt`, the CPU executor makes the same video, more slowly: several
minutes on a fast machine. `--size 512` makes a quick draft.
