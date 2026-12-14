# Life, step by step

This walkthrough builds Conway's Game of Life as a tensor program, then runs it. The finished
code is in the `examples` subproject, in package `bmaso.tensoralg.examples.life`.

Contents: [The rules](#the-rules) · [Neighbours as translations](#neighbours-as-translations) ·
[Encoding each cell](#encoding-each-cell) · [The rule as a lookup](#the-rule-as-a-lookup) ·
[The program](#the-program) · [Running it](#running-it) · [The big run](#the-big-run) ·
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

The same codes come from [`crossCorrelate`](operations.md#crosscorrelate) with a kernel
weighted 9 at the centre, `grid.crossCorrelate(k9)`. It reads more simply, but computes nine
products per cell on the way; the join needs none.

## The rule as a lookup

Whether a cell is alive next depends only on its code, so the rules become an 18-entry
table, 1 at codes 3 (a birth), 11 and 12 (survivals with 2 and 3 neighbours) and 0
elsewhere. [`gather`](operations.md#gather) looks each cell's code up in it:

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

`LifeMain --program loop` runs a second version, `LifeLoop`, written the way the library
allows since phase 2: each cell's 3 × 3 window sum with `reduceWindow`, the rule with
comparisons and `select`, and the generations as a `Loop`, so that on the PJRT executor the
grid stays on the device between snapshots. Its generations are exactly this program's. Both
versions' times on both executors, at 10,000 × 10,000, are in [Measurements](measurements.md).

## Other automata

The same two steps, encode then look up, run any cellular automaton whose rule depends on a
small neighbourhood. An elementary (one-dimensional) automaton encodes each cell as
`4·left + 2·centre + right` with the kernel `[4, 2, 1]`, and looks the code up in its rule's
8-entry table; see [Encode, then look up](operations.md#encode-then-look-up) for rule 30.
