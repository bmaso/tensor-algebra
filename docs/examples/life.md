# Life, step by step

This walkthrough builds Conway's Game of Life as a tensor program, then runs it, twice. The
first version, *classic*, uses only phase 1's operations: it encodes each cell and its
neighbours as a number, and looks the rule up in a table. The second, *loop*, is written the
way phase 2's operations allow, with a window sum, comparisons and a loop that keeps the grid
on the device. Both give exactly the same generations. The finished code is in the `examples`
subproject, in package `bmaso.tensoralg.examples.life`: `Life` and `LifeLoop`.

Contents: [The rules](#the-rules) · [Neighbours as translations](#neighbours-as-translations) ·
[Encoding each cell](#encoding-each-cell) · [The rule as a lookup](#the-rule-as-a-lookup) ·
[The program](#the-program) · [Running it](#running-it) ·
[Life, written naturally](#life-written-naturally) · [The big run](#the-big-run) ·
[Other automata](#other-automata)

## The rules

Life is played on a grid of cells, each alive or dead. In each generation, every cell looks
at its eight neighbours:

- a dead cell with exactly 3 live neighbours comes alive (a *birth*);
- a live cell with 2 or 3 live neighbours stays alive (a *survival*);
- every other cell is dead in the next generation.

Here the grid is a `U8` tensor, `w` cells along `_X` by `h` along `_Y`, holding 1 for a live
cell and 0 for a dead one. Cells beyond the edges count as dead. The grid in the examples
below holds a glider:

```
. # . . .
. . # . .
# # # . .
. . . . .
. . . . .
```

## Neighbours as translations

A cell's neighbour to the left is the grid translated one step to the right: after
`grid.translate(Offset(_X := 1))`, the element at `(x, y)` is the grid's element at
`(x − 1, y)`. Cells shifted in from beyond the edge are 0, which is exactly "dead".

```
grid.translate(Offset(_X := 1))

. . # . .
. . . # .
. # # # .
. . . . .
. . . . .
```

The eight neighbours are the eight translations by one step in each direction:

```scala
val neighbours: List[Offset] =
  for dy <- List(-1L, 0L, 1L); dx <- List(-1L, 0L, 1L) if dx != 0L || dy != 0L
  yield Offset(_X := dx, _Y := dy)
```

## Encoding each cell

The rules depend on two things: whether a cell is alive, and how many neighbours are. Both
fit in one number, the cell's *code*:

    code = 9 · alive + live neighbours

A dead cell's code is its neighbour count, from 0 to 8; a live cell's is 9 more, from 9 to
17. Codes are computed by joining the eight translations and nine copies of the grid itself
along `_Z`, then summing along `_Z`:

```scala
def codes(grid: Expr[U8]): Expr[U8] =
  val parts = neighbours.map(o => grid.translate(o)) ++ List.fill(9)(grid)
  parts.head.join(_Z, parts.tail*).reduce(_Z)(Sum)
```

A part can appear in a join more than once, and every part is a view, so the nine copies cost
nothing. In the glider grid:

- the live cell at `(2, 2)` has 2 live neighbours, so its code is 11;
- the dead cell at `(1, 3)` has 3, so its code is 3;
- the live cell at `(0, 2)` has 1, so its code is 10.

The same codes come from [`crossCorrelate`](../operations.md#crosscorrelate) with a kernel
weighted 9 at the centre, `grid.crossCorrelate(k9)`. It reads more simply, but computes nine
products per cell on the way; the join needs none.

## The rule as a lookup

Whether a cell is alive next depends only on its code, so the rules become an 18-entry
table, 1 at codes 3 (a birth), 11 and 12 (survivals with 2 and 3 neighbours) and 0
elsewhere. [`gather`](../operations.md#gather) looks each cell's code up in it:

```scala
val rule: Const[U8] =
  Const.tabulate[U8](Shape(_X := 18))(i => if Set(3L, 11L, 12L)(i(_X)) then 1 else 0)

def generation(grid: Expr[U8]): Expr[U8] = rule.gather(codes(grid))
```

So the cell at `(2, 2)` survives, the cell at `(1, 3)` is born, and the cell at `(0, 2)` dies.

## The program

The program takes a grid of any size, `w` by `h`, and returns the next generation:

```scala
val Width  = Size("w")
val Height = Size("h")

val program: Program[Input[U8], Expr[U8]] =
  Program("life")(Input[U8]("grid", ShapeExpr(_X := Width, _Y := Height)))(generation)
```

Compiled for a 64×64 grid, its `explain` shows that every translation and the join are views
of the grid. The only tensors a generation computes are the codes and the result:

```
compiled life for h = 64, w = 64, on cpu
  %0 = input "grid" : u8{_X: 64, _Y: 64}                                                                                caller's tensor, 4.0 KiB
  %1 = const : u8{_X: 18}                                                                                               new tensor per run, 18 B
  %2 = translate %0 by {_X: -1, _Y: -1} fill 0 : u8{_X: 64, _Y: 64}                                                     view of %0, no memory
  %3 = translate %0 by {_Y: -1} fill 0 : u8{_X: 64, _Y: 64}                                                             view of %0, no memory
  %4 = translate %0 by {_X: 1, _Y: -1} fill 0 : u8{_X: 64, _Y: 64}                                                      view of %0, no memory
  %5 = translate %0 by {_X: -1} fill 0 : u8{_X: 64, _Y: 64}                                                             view of %0, no memory
  %6 = translate %0 by {_X: 1} fill 0 : u8{_X: 64, _Y: 64}                                                              view of %0, no memory
  %7 = translate %0 by {_X: -1, _Y: 1} fill 0 : u8{_X: 64, _Y: 64}                                                      view of %0, no memory
  %8 = translate %0 by {_Y: 1} fill 0 : u8{_X: 64, _Y: 64}                                                              view of %0, no memory
  %9 = translate %0 by {_X: 1, _Y: 1} fill 0 : u8{_X: 64, _Y: 64}                                                       view of %0, no memory
  %10 = join %2, %3, %4, %5, %6, %7, %8, %9, %0, %0, %0, %0, %0, %0, %0, %0, %0 along _Z : u8{_X: 64, _Y: 64, _Z: 17}   view of %0, no memory
  %11 = reduce %10 over _Z with sum : u8{_X: 64, _Y: 64}                                                                new tensor per run, 4.0 KiB
  %12 = gather %11 from %1, out of bounds fill 0 : u8{_X: 64, _Y: 64}                                                   new tensor per run, 4.0 KiB
  out "out0" = %12                                                                                                      copied into the output tensor, 4.0 KiB
  memory per run: 18 B for constants, 8.0 KiB for intermediates, 4.0 KiB for outputs (run only)
```

## Running it

`LifeSimulation.steps` compiles the program once and runs it as an fs2 stream, one generation
per element. Two grid tensors take turns as the current and the next generation: each step
runs `compiled.runInto(current)(next)`, then swaps them. Each step records how long it took,
and every `every`-th generation comes with a snapshot of the grid. Nothing is computed until
the stream is pulled, and stopping it (with `take`, an error or cancellation) releases the
tensors and the executor.

```scala
val start = Grid.place(6, 6, (Pattern.Glider, 0, 0))

LifeSimulation.snapshots[IO](6, 6, start, every = 4).take(2).compile.toList
// generations 0 and 4
```

`Grid.place` puts named patterns on an empty grid, and `Grid.random` makes a random one from
a seed and a density. After 4 generations, the glider is itself again, one cell down and to
the right:

```
generation 0        generation 4

. # . . . .         . . . . . .
. . # . . .         . . # . . .
# # # . . .         . . . # . .
. . . . . .         . # # # . .
. . . . . .         . . . . . .
. . . . . .         . . . . . .
```

`Pbm.write` writes snapshots as binary PBM images, one bit per cell, which most image viewers
open.

## Life, written naturally

Phase 2 added three things that let Life be written as its rules are stated: a windowed sum,
comparisons with `select`, and loops. This version is `LifeLoop`.

### Neighbours as a window

[`reduceWindow`](../operations.md#reducewindow) combines each cell with the cells in a window
around it. A 3 × 3 window centred on the cell, summed, counts the cell itself and its eight
neighbours; cells beyond the edge read 0, dead, as before:

```scala
val s = grid.reduceWindow(Shape(_X := 3, _Y := 3))(Sum)
```

`reduceWindow` is a *composite*: it means a window of translations of the grid, summed,
exactly as phase 1 wrote by hand, but each executor implements it directly, the CPU executor by
folding views of the grid and PJRT by code XLA fuses into one loop (see
[composites](../operations.md#composites)).

In the glider grid:

- the live cell at `(2, 2)` has 2 live neighbours, so its sum is 3;
- the dead cell at `(1, 3)` has 3, so its sum is 3;
- the live cell at `(0, 2)` has 1, so its sum is 2;
- the live cell at `(1, 2)` has 3, so its sum is 4.

### The rule as comparisons

Because the sum counts the cell itself, the rules come down to two cases. A sum of 3 is
either a dead cell with 3 neighbours, a birth, or a live cell with 2, a survival: alive
either way. A sum of 4 is either a live cell with 3 neighbours, a survival, or a dead cell
with 4, which stays dead: so the cell stays as it is. Every other sum is dead.
[`compare`](../operations.md#compare) and [`select`](../operations.md#select) say exactly that:

```scala
def rule(grid: Expr[U8]): Expr[U8] =
  val s = grid.reduceWindow(Shape(_X := 3, _Y := 3))(Sum)
  (s === 3).select(1, (s === 4).select(grid, 0))
```

So the cells at `(2, 2)` and `(1, 2)` survive, the cell at `(1, 3)` is born, and the cell at
`(0, 2)` dies, as with the lookup: `rule` and `generation` compute the same grid.

### Generations as a loop

A [`Loop`](../guide.md#loops) runs the rule generation after generation inside the executor:

```scala
val grid = Input[U8]("grid", ShapeExpr(_X := Life.Width, _Y := Life.Height))
val loop = Loop("life")(grid)(rule)
```

`compileLoop` compiles it for a size, and the compiled loop runs as an fs2 stream of
snapshots, one every `every` generations, until the limit:

```scala
val start = Grid.place(6, 6, (Pattern.Glider, 0, 0))

executor.compileLoop(LifeLoop.loop, Sizing(Life.Width := 6, Life.Height := 6)).flatMap { compiled =>
  HostTensor.fromBytes[IO](Shape(_X := 6, _Y := 6))(start).use { grid =>
    compiled
      .stream(grid, every = 4, maxIterations = Some(4))
      .map(snapshot => (snapshot.iteration, snapshot.state.toBytes))
      .compile
      .toList
  }
}
// generations 0 and 4: the same two grids as above
```

Where the classic version runs one program per generation, swapping two grids, the loop
runs all the generations between two snapshots as one *chunk*. On the PJRT executor a chunk
is a single device execution of a StableHLO `while`, and the grid stays in the device's memory
from the first generation to the last; only snapshots are copied back. The CPU executor runs
the same loop one generation at a time. The same code runs on either: pass
`PjrtExecutor.fromEnvironment[IO]` instead of `CpuExecutor.resource[IO]`.

## The big run

`LifeMain` runs Life on a random grid, printing the program's `explain`, the time each
generation takes, and the snapshot files it writes:

```
sbt "examples/runMain bmaso.tensoralg.examples.life.LifeMain --size 10000 --generations 100 --every 25"
```

Its options are `--size N` (or `--width` and `--height`), `--generations`, `--every`,
`--seed`, `--density` (the share of live cells at the start) and `--out` (the snapshot
directory, `snapshots` by default).

On a 10,000 × 10,000 grid, 100 million cells, the program computes 190.7 MiB of intermediate
tensors per generation. Three runs on an Apple M3 Max, as the CPU executor changed:

| | Intermediates per generation | Time per generation |
|---|---|---|
| Translations as new tensors | 953.7 MiB | 1,343 ms |
| Translations as views | 190.7 MiB | 1,604 ms |
| Chunked kernels, reduce row by row | 190.7 MiB | 1,296 ms |

That is about 77 million cells a second, on one core. A hand-written loop over a `byte[]`
would very likely be several times faster: it reads each cell's neighbours once and computes
no intermediate tensors at all. The CPU executor isn't meant to compete with it. It is the
simple reference that other executors are checked against; making programs fast (fusing
operations, choosing loop orders and tiles, dividing the work between cores or a GPU's
threads) is a planner's job.

`LifeMain --program loop` runs the loop version instead, and `--executor pjrt` runs either on
the PJRT executor, through the plugin `TENSORALG_PJRT_PLUGIN` names. On the same M3 Max, at
10,000 × 10,000:

| Executor | Classic | Loop |
|---|---|---|
| PJRT, XLA's CPU plugin | 24.5 ms | 13.6 ms |
| CPU executor | 1,108 ms | 1,411 ms |

On the PJRT executor, XLA fuses each version into a few loops over the grid and spreads them
over the cores; the loop version's are the simpler, and it takes 44% less time. On the CPU
executor, which computes every node in a pass of its own, the loop version's five passes
cost more than the classic version's two. On a GPU or a TPU, where the loop version keeps the
grid in the device's memory and the classic version copies it there and back every
generation, the loop version is 10 to 17 times faster: 1.1 ms per generation on an NVIDIA
RTX 5070 Ti, and 1.8 ms on a TPU v5e.
Every machine's numbers, and why, are in [Measurements](../measurements/life.md).

## Other automata

The same two steps, encode then look up, run any cellular automaton whose rule depends on a
small neighbourhood. An elementary (one-dimensional) automaton encodes each cell as
`4·left + 2·centre + right` with the kernel `[4, 2, 1]`, and looks the code up in its rule's
8-entry table; see [Encode, then look up](../operations.md#encode-then-look-up) for rule 30.
