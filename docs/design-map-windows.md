# Design: windows, blocks in `map`, positions and composites

**Status:** accepted, with the recommendations in [Open questions](#7-open-questions), and
implemented in mini-phase 3a's slices 3a.4 (windows, blocks and positions) and 3a.5
(composites) ([roadmap](roadmap-phase-3a.md)).

**Notes from 3a.5's implementation:** composites are one generic node, holding the
composite's parameters, its operands and its decomposition, built (and so checked) with the
composite. Executors list the composites they implement directly, and a program's
`prepared` form expands the rest, placing each decomposition's nodes before the composite, which
then stands for their value. The expand switch is `program.expandingComposites` (and
`loop.expandingComposites`), so it works the same on every executor. `reduceWindow` took
`offset` and `step`, and `crossCorrelate` `offset`.

**Notes from 3a.4's implementation:**

- The match type infers the lambda's parameter types as hoped, so no fallback was needed. A
  function value written elsewhere is passed as a lambda, `map(x)(a => f(a))`, so that its
  parameter types are known.
- `into` is a plain Scala `Map[Dim, Dim]`, since `DimMap` is already the name of an internal
  class.
- `map` takes the part of a join a block element falls in itself, rather than relying on XLA to
  fold a slice of a concatenation: blocks of windows over tensors with size variables need it,
  since `slice` needs known sizes.
- `MapTiming stencil` times the wave's step three ways, the grids copied to the device and the
  result back in every run. On an M3 Max at 8192 × 8192, 20 runs each:

  | | CPU executor | PJRT (CPU plugin) |
  |---|---|---|
  | One `map` with a block | 356 ms | 166 ms |
  | Ten operands (a window sum, translations, coordinate grids) | 715 ms | 172 ms |
  | Windows reduced, then a `map` | 1,169 ms | 222 ms |

  On the CPU executor the block is twice as fast as the ten operands, and over three times as
  fast as reducing the windows first. On PJRT the copies dominate, and XLA fuses the other two
  versions well, so they are much closer. 3a.7 measures it on every platform, with the state
  kept on the device.

This design follows the [design principles](design-principles.md), above all the first: a
small core that defines meaning, and named composites that executors may implement directly.
It adds four things:

1. **`windows`,** a helper: each element's neighbourhood, or each tile, as new dimensions,
   built from translations and joins, which are already views. Its `step` needs one small
   core addition, a step for `slice`.
2. **Blocks in `map`:** an operand `x.over(_X, _Y)` gives the formula, at each position, the
   small tensor of `x`'s other dimensions there, as a `Block`.
3. **`position`,** a scalar inside a formula: the current element's index along a dimension.
4. **Composites,** the mechanism, with `reduceWindow` as the first one, aligned with `windows`.

## Why

Writing the wave equation's step showed the gap. The step needs the 3 × 3 neighbourhood of
each cell, the cell's coordinates (for walls, borders and sources) and a scalar time. With
today's operations, every neighbour has to be a separate translated operand, and every
coordinate a separate grid:

```scala
val window = u.reduceWindow(Shape(_X := 3, _Y := 3))(Sum)   // a separate pass over memory
val n = u.translate(Offset(_Y := -1)); val s = u.translate(Offset(_Y := 1))
val w = u.translate(Offset(_X := -1)); val e = u.translate(Offset(_X := 1))
val xs = Const.tabulate[I32](Shape(_X := W))(_(_X)).broadcast(_Y := H)
val ys = Const.tabulate[I32](Shape(_Y := H))(_(_Y)).broadcast(_X := W)

val next = map(u, prev, window, n, s, w, e, xs, ys, step) {
  (u, p, win, n, s, w, e, x, y, k) => …
}
```

Ten operands, half of them plumbing, and still two passes over memory per step. The same
need, a small tensor per position, comes back in later mini-phases: vectors per pixel or per
particle (ray marching, Lorenz ensembles, flocking, n-body), complex numbers (Mandelbrot), and
kernels (Lenia).

With this design, the step is:

```scala
val near = u.windows(Shape(_X := 3, _Y := 3), into = Map(_X -> _U, _Y -> _V))
val next = map(near.over(_X, _Y), prev, step) { (near, prev, step) =>
  val x    = position(_X)
  val y    = position(_Y)
  val here = near(_U := 1, _V := 1)
  val v    = here + (1 - pond.damping(x, y)) * (here - prev) + c2 * near.dot(Laplacian) + sources(x, y, step)
  pond.inWall(x, y).select[F32](0, v)
}
```

Three operands, one pass, and a formula that reads like the physics.

## 1. `windows`

```scala
extension [E](x: Expr[E])
  def windows(using et: ElemType[E])(
      size:   Shape,                          // _X := 3, _Y := 3
      into:   Map[Dim, Dim],                  // _X -> _U, _Y -> _V
      step:   Shape          = Shape.ones,    // 1 along every windowed dimension
      offset: Option[Offset] = None,          // None: centred, −(size − 1) / 2
      fill:   et.Host        = et.zero
  ): Expr[E]
```

**Computes:** a view of `x`'s windows. Each dimension `d` named in `size` is *windowed*:

- along `d`, the result has one position per window, `⌈n / step(d)⌉` of them for an `x` of
  size `n` along `d`;
- each window's elements go along the new dimension `into(d)`, `size(d)` of them;
- the element of the result at position `p` along `d` and window index `j` along `into(d)`
  is `x`'s element at `p · step(d) + offset(d) + j` along `d`, with every other dimension
  unchanged, or `fill` where that lies outside `x`.

The four parts of a window, in words:

| Part | Meaning | Default |
|---|---|---|
| **size** | how many elements a window spans along each windowed dimension | required |
| **step** | how far apart successive windows start | 1: a window at every position |
| **offset** | where a window starts, relative to its position | centred, −(size − 1)/2, which needs odd sizes |
| **fill** | the value of elements outside `x` | the element type's zero |

**Common windows:**

```scala
// Each cell's 3 × 3 neighbourhood, centred, zero outside the grid
u.windows(Shape(_X := 3, _Y := 3), into = Map(_X -> _U, _Y -> _V))

// Non-overlapping 2 × 2 tiles: step equal to size, starting at each position
f.windows(Shape(_X := 2, _Y := 2), into = Map(_X -> _U, _Y -> _V),
          step = Shape(_X := 2, _Y := 2), offset = Some(Offset.zero))

// The 5 elements to the right of each element, along _X only
v.windows(Shape(_X := 5), into = Map(_X -> _W), offset = Some(Offset(_X := 1)))
```

**Shape rules and errors,** when the node is built:

- `size`, `step` and `into` name the same dimensions:
  `windows needs an into dimension for every windowed dimension, but _Y has none`;
- sizes and steps are positive;
- an `into` dimension must not be in `x`'s support or be another windowed dimension:
  `windows can't put _X's windows along _Y, which x already uses`;
- without an `offset`, every size must be odd:
  `windows needs an offset for a window of even size 2 along _X`;
- a windowed dimension may be outside `x`'s support (size 1), as for `reduceWindow`.

Size variables: a windowed dimension's size may be a variable, with positions `⌈n / step⌉`;
window sizes, steps and offsets are numbers.

**A helper, not a core operation.** Under the [principles](design-principles.md), an operation
is core only if the existing core can't express it, and `windows` with step 1 already can: the
window element `j` along `into(d)` is `x` translated by `−(offset(d) + j)` along `d`, with
`translate`'s fill. So `windows` builds one translation per window element and joins them along
the `into` dimensions, exactly as `crossCorrelate`'s expansion does today. No executor needs
anything new:

- **On the CPU executor,** translations and joins are views, so the windows are a view.
- **On PJRT,** translations are pads and slices, and joins concatenations, all of which XLA
  fuses into whatever consumes them.
- **Taken apart again,** a slice at one window element of the joined translations is that
  translation itself: the CPU executor's view algebra already simplifies a slice of a join to
  the part it falls in, and XLA's simplifier should fold a slice of a concatenation the same
  way. If it doesn't, `map` can take the part itself when it slices the block, since the slice
  and the join are both in view when the `map` is built. So a block
  element (section 2) costs one translated read, and nothing is ever materialized.

**Steps need a step for `slice`.** With a step greater than 1, each window element is also
strided: every `step(d)`-th translated element. That needs `slice` to take a step, which is a
small addition to the core: on the CPU executor a strided view, the stride multiplied by the
step; on PJRT, the `strides` attribute `stablehlo.slice` already has. Strided slices are useful
on their own, for subsampling.

**Not a composite either,** for now: no executor has a faster way to produce a window as a whole
tensor than the translations. The exception is very large windows, whose decomposition has one
translation per element. Those belong to composites that consume windows, such as
`crossCorrelate`, which PJRT can implement as a single `stablehlo.convolution`.

**Not in this design:** a *stride* within a window (dilation), and wrap-around or clamped edges.
Each can be added when an example needs it: dilation as another parameter; wrap and clamp as
fill modes, which on the CPU executor need index arithmetic rather than strides.

## 2. Blocks in `map`

```scala
/** An operand of `map` that is iterated over `over`; at each position, the formula receives
  * the small tensor of x's other dimensions there. */
final class Blocked[E] private[tensoralg] (val expr: Expr[E], val over: Set[Dim])

extension [E](x: Expr[E]) def over(dims: Dim*): Blocked[E]

/** A small tensor inside a formula: symbolic, like Scalar, with a concrete shape. */
final class Block[E] private[tensoralg]:
  def shape: Shape
  def apply(at: DimEntry*): Scalar[E]                                         // near(_U := 1, _V := 1)
  def map[R](f: Scalar[E] => Scalar[R]): Block[R]
  def zip[B, R](that: Block[B] | Const[B])(f: (Scalar[E], Scalar[B]) => Scalar[R]): Block[R]
  def reduce(dims: Dim*)(op: Reduction): Block[E]                             // over some dimensions
  def sum(using IsNumber[E]): Scalar[E]                                       // over all of them
  def max(using IsNumber[E]): Scalar[E]
  def min(using IsNumber[E]): Scalar[E]
  def dot(weights: Block[E] | Const[E])(using IsNumber[E]): Scalar[E]         // Σ this × weights
  def slice(from: Index, size: Shape): Block[E]

object Block:
  /** A block built from scalars along one dimension, for results: Block(_W)(x, y, z). */
  def apply[E](d: Dim)(elems: Scalar[E]*): Block[E]

/** The formula's argument for each kind of operand. */
type ArgOf[O] = O match
  case Blocked[e] => Block[e]
  case Expr[e]    => Scalar[e]

// The overloads, for 1 to N operands, each operand an Expr or a Blocked:
def map[O1, O2, O3, R](x1: O1, x2: O2, x3: O3)(
    f: (ArgOf[O1], ArgOf[O2], ArgOf[O3]) => Scalar[R]
)(using Operand[O1], Operand[O2], Operand[O3]): Expr[R]
```

**Meaning.** `x.over(_X, _Y)` names the dimensions `map` iterates over. The formula runs once
for each position in those dimensions, and for a blocked operand it receives everything else
of `x` at that position: a `Block` with `x`'s remaining dimensions. A plain operand is the case
where `over` names all of its dimensions, so nothing is left, and its block has no dimensions:
a single value, which is exactly a `Scalar`. So there is one rule for every operand: it is
iterated over the result's dimensions, and the formula gets what's left at each position.

**Shape rules,** when the node is built:

- the dimensions iterated over, and their sizes, are the same for every operand: a plain
  operand's shape, or a blocked operand's `over` dimensions; that is the result's shape;
- scalar operands, as today, apply to every position;
- a block's other dimensions must have concrete sizes, and at most `MaxBlock` elements in
  all, proposed 1,024: `a block of 4,096 elements is too large for a formula (at most 1,024):
  iterate over more of its dimensions`.

**Everything inside a formula is static.** A block's shape is known when the formula is built,
and its indices are Scala `Int`s, so every block operation unrolls into a fixed tree of scalar
nodes: `near.dot(Laplacian)` becomes nine products and a sum, with the constant's values as
literals. Nothing new reaches the executors but more operands:

**Lowering.** A blocked operand stands for one plain operand per block element the formula
uses: the operand sliced at that element's fixed index in the block's dimensions. That happens
when the `map` is built, in `core`'s API, so executors never see a block: they see a `Mapped`
node with more operands, each an ordinary slice. On the CPU executor each slice is a view, and
for windows a single translated read; on PJRT a slice that XLA fuses. So the CPU evaluator and
the PJRT translation of 3a.1 and 3a.2 run blocks unchanged. The limit of 10 remains only on how
many operands `map`'s overloads take, not on the operands of a `Mapped` node.

**The Scala types.** `ArgOf` is a match type, so the lambda's parameter types follow from the
operands: `Block[F32]` for `near.over(_X, _Y)`, `Scalar[F32]` for `prev`. Whether Scala 3
infers lambda parameter types through a match type in an overload is the main technical risk
of this design, and the first thing to prototype. If it doesn't, the fallback is to make
every parameter a `Block`, with `Scalar` as a `Block` of no dimensions, so that a plain
operand's argument is used exactly as today.

### Block-valued results

*Proposed in 3a, deferred to the first example that needed it, and built in 3c.2 for Lenia's
channels and for reaction–diffusion's two fields.*

A formula may also return a `Block`. The result then has the dimensions iterated over plus the
block's, and one `map` computes every element of the block at each position, in one pass:

```scala
// Lorenz ensembles: 100,000 states, each a vector (x, y, z) along _W
val next = map(state.over(_X)) { v =>
  val (x, y, z) = (v(_W := 0), v(_W := 1), v(_W := 2))
  Block(_W)(x + dt * σ * (y - x), y + dt * (x * (ρ - z) - y), z + dt * (x * y - β * z))
}
```

**The formula's type.** Every `map` overload's formula returns `Scalar[R] | Block[R]`, and the
result is an `Expr[R]` either way. A prototype confirmed that Scala 3 infers `R` from either
kind of result, through the match types of the parameters, and that a formula returning
anything else is an ordinary type error ("Found: (3 : Int), Required: Scalar[R] | Block[R]"),
so no type class is needed.

**Building a result block.** `Block(_F)(a, b, c)` makes a block of scalars along one new
dimension, as before; `Block.tabulate(Shape(_F := 2, _G := 3))(i => …)` makes one along
several, each element a formula of its index.

**The rules.** A result block's dimensions must be new: not among the dimensions iterated
over, so that each result element is one tensor of the iterated shape. A blocked operand's own
dimensions can be used again, as `_W` is above: the block's elements are the operand's slices,
which don't have them. Every element has the one element type, `R`. A result block has at most 64 elements
(`Block.MaxResults`), against an operand block's 1,024: each result element is a formula of its
own, and no example yet needs more than three. A block of no elements is an error.

**The node.** `Mapped` keeps one formula per result element, `formulas`, built by one call of
the formula, so that they share their subexpressions, and the result block's shape, `result`,
empty for an ordinary `map`. Its shape is the iterated shape with `result`'s dimensions added.
An ordinary `map` is the case of one formula and no result block, so nothing written before
changes.

**Executors.** The CPU executor compiles all the formulas into one program of instructions,
where a subexpression several outputs use is computed once, and writes each result element
through a view of the output at that block index: one pass over the positions, reading each
operand once. The PJRT executor writes each formula's element-wise operations over the
iterated shape, shared nodes once, and concatenates the results along the block's dimensions,
which XLA should fuse into one loop writing every element.

*As built:* XLA's CPU backend doesn't. Given `map2`'s slices of the concatenation, it folds
each slice into the result it picks out, and computes each output in a fusion of its own,
reading every operand: the same reads as separate `map`s, and the same time (reaction's step at
2048², 6.7–6.9 ms against 7.0–7.7 ms for two `map`s). An `optimization_barrier` after the
concatenation, as `wrapped` uses, keeps the one fusion, but it then writes the block and
copies each output out of it, and was slower (7.8–8.4 ms). So the lowering is left without a
barrier, and what GPU and TPU backends make of it is measured in 3c.6. The CPU executor does
compute both results in one pass, reading each operand once, though at 2048² on two cores it
is compute-bound, and the times are the same (60–63 ms either way).

**Separate tensors: `map2`, `map3`, `map4`.** For loops whose state is several fields, such as
reaction–diffusion's `u` and `v`, helpers take a formula returning a tuple of 2 to 4 scalars and
give a tuple of tensors:

```scala
val (nextU, nextV) = map2(nearU.over(_X, _Y), nearV.over(_X, _Y)) { (nu, nv) => (…, …) }
```

Each is a block-valued `map` along a scratch dimension, the lowest dimension no operand uses,
and a `slice` per output: views on the CPU executor, slices XLA fuses on PJRT. Like `map`, each
has one overload for each number of operands, from 1 to 10. A `slice` needs known sizes, so for
now these do too.

**`show` and `explain`.** `show` prints one node, with each element's formula labelled by its
index in the block, after the nodes they share,
`map %0 block {_F: 2} { let s1 = a * 2.0; _F := 0: s1 + 1.0; _F := 1: s1 - 1.0 } : f32{_X: 4, _F: 2}`;
the CPU executor's `explain` says how many results the pass writes, and shows `map2`'s outputs
as views of it.

**Not yet.** Results of different element types, which would take a tuple of `Expr`s of
different types in the node, and result blocks of more than 64 elements: neither changes
anything here when it's added.

Complex numbers, as blocks of two along a dimension, and vectors, as blocks of three, are the
later examples this also serves (3d and 3f).

## 3. `position`

```scala
/** Inside a formula: the current element's index along d. */
def position(d: Dim): Scalar[I32]
```

**Meaning:** at each element of the result, its index along `d`, from 0. Along a dimension
outside the result's support it is 0. It's a node of the formula like any other, so
`position(_X).cast[F32] * dx` is a coordinate in metres.

**Errors:** a `position` along a dimension whose size is a variable that could exceed `I32`'s
range is caught at compile time.

**Lowering:** on the CPU executor, a lane of consecutive indices; on PJRT, `stablehlo.iota`.

It replaces coordinate grids: walls, borders, sources, masks and anything else that depends on
where an element is can be computed in the formula, with no memory at all. At 8192 × 8192 two
coordinate grids would cost 512 MB and two more reads of every element per step.

## 4. Composites

As the [principles](design-principles.md#1-a-small-core-and-named-composites) describe, a
composite is a named composition of core operations, which executors may implement directly.

**The node.** A composite builds a `Composite` node holding:

- its **name**, such as `reduceWindow`;
- its **parameters**, such as the window's size, step, offset, fill and reduction;
- its **operands**;
- its **decomposition**, an `Expr` of core operations over the operands.

`show` prints the composite by name, with its parameters, and `explain` says whether the
executor implements it directly or expands it, and in the second case shows the expansion.

**The executors.** Each executor has a table of the composites it implements directly. When
it compiles a program, for each composite it either uses its own implementation, which may
choose by size, as PJRT's `reduceWindow` does, or replaces the node by its decomposition and
compiles that. Everything else about compiling is unchanged.

**The tests.** For every composite and every executor with a direct implementation, a property
test compares the direct implementation with the decomposition, on the same executor and on the
CPU executor's decomposition, over random shapes, parameters and values.

**User-defined composites** can come later: the mechanism is the same, but an executor would
need a way to register an implementation for a composite it didn't ship with.

### `reduceWindow`, the first composite

```scala
def reduceWindow(using et: ElemType[E])(
    size:   Shape,
    step:   Shape          = Shape.ones,
    offset: Option[Offset] = None,
    fill:   Option[et.Host] = None          // None: the identity of op
)(op: Reduction): Expr[E]
```

**Decomposition:** `x.windows(size, into, step, offset, fill).reduce(into dims…)(op)`, with
`into` the lowest dimensions `x` doesn't use, as `crossCorrelate`'s scratch dimensions are
chosen today.

**Changes from today's:** `anchor` becomes `offset`, with `offset = −anchor`, matching
`windows` and `translate`; and `step` is new, so strided reductions, such as a 2 × 2 block
average for a video frame, are one operation.

**Direct implementations:** the CPU executor's existing kernel, extended to steps; on PJRT, the
existing shifted copies for windows of up to 32 elements and `stablehlo.reduce_window` above,
whose `window_strides` and `padding` attributes take the step, offset and fill directly.

## 5. Today's operations, under the principles

| Operation | Kind | Notes |
|---|---|---|
| `translate`, `slice`, `broadcast`, `reshape`, `pivot`, `join` | Core | Views |
| `windows` | Helper | New: translations joined along new dimensions, so a view |
| `slice` with a step | Core | New: a strided view, needed by `windows`' step |
| `reduce`, `gather`, `map` (with blocks and `position`) | Core | |
| Loops, inputs, constants | Core | |
| `reduceWindow` | Composite | Section 4 |
| `crossCorrelate` | Composite | Built in 3c.3, for Lenia's large kernels: `stablehlo.convolution` at the highest precision on PJRT, for floating point; a sum of weighted views on the CPU executor; with `wrap`, inside a `wrapped` border. Its decomposition is still the stack of translations, a product with the kernel and a `reduce`. On XLA's CPU plugin the convolution beat the decomposition at every size from 3 × 3, by 7 to 12 times at 27 × 27 (on 256² and 512² grids; at 1024² the decomposition ran out of memory); the CPU executor's sum took 1.2–1.3 s for 27 × 27 at 1024² |
| `matmul` | Composite | Today a helper. As a composite, PJRT can use `stablehlo.dot_general`, which the linear algebra mini-phase needs |
| `cast`, `compare`, `select` | Helpers | Each is a one-operation `map`, and no executor has anything faster. Making them helpers removes three kinds of node, with their kernels and translations, without changing any result |

The migrations don't all need to happen at once. `reduceWindow` moves with `windows`;
`crossCorrelate` and `matmul` when the mini-phases that need their native implementations
start; `cast`, `compare` and `select` in a cleanup before the first release.

## 6. Examples, written both ways

### The wave equation

Today's operations are in [Why](#why). With this design:

(As built in 3a.6, the weights are whole numbers and the 1/6 is applied after the sum, since
the sixths, rounded to `F32`, add up to 1.8e-7 rather than 0; the harness's stencil comparison
found it in 3a.7. The steady sources also changed in 3a.7: they push by `amplitude · ω² ·
cos(ω·step)`, so that they add no water, and move it by about `amplitude` whatever their
period. The sketch keeps its first form.)

```scala
object Wave:

  /** The 9-point isotropic Laplacian's weights: 1 4 1 / 4 −20 4 / 1 4 1, over 6. */
  val Laplacian: Const[F32] = Const.tabulate[F32](Shape(_U := 3, _V := 3)) { i =>
    (i(_U) == 1, i(_V) == 1) match
      case (true, true)                  => -20f / 6
      case (true, false) | (false, true) => 4f / 6
      case _                             => 1f / 6
  }

  def loop(sc: Scenario): Loop[(Input[F32], Input[F32], Input[I32])] =
    val grid  = Shape(_X := sc.pond.width, _Y := sc.pond.height)
    val c2    = sc.pond.courant * sc.pond.courant
    val state = (Input[F32]("u", grid), Input[F32]("prev", grid), Input[I32]("step", Shape.scalar))

    Loop("wave")(state) { (u, prev, step) =>
      val near = u.windows(Shape(_X := 3, _Y := 3), into = Map(_X -> _U, _Y -> _V))
      val next = map(near.over(_X, _Y), prev, step) { (near, prev, step) =>
        val x    = position(_X)
        val y    = position(_Y)
        val here = near(_U := 1, _V := 1)
        val src  = sc.sources.map(_.height(x, y, step)).reduce(_ + _)
        val v    = here + (1 - sc.pond.damping(x, y)) * (here - prev) + c2 * near.dot(Laplacian) + src
        sc.pond.inWall(x, y).select[F32](0, v)
      }
      (next, u, map(step)(_ + 1))
    }
```

The pond's parts are ordinary Scala functions that build formulas, so a scenario is plain data:

```scala
final case class Pond(…):
  def inWall(x: Scalar[I32], y: Scalar[I32]): Scalar[Bool] =
    walls.map(r => x >= r.x0 && x < r.x1 && y >= r.y0 && y < r.y1).reduce(_ || _)

final case class Point(cx: Int, cy: Int, radius: Double, amplitude: Double, period: Int) extends Source:
  def height(x: Scalar[I32], y: Scalar[I32], step: Scalar[I32]): Scalar[F32] =
    val dx    = (x - cx).cast[F32]
    val dy    = (y - cy).cast[F32]
    val phase = (step % period).cast[F32] * (2 * math.Pi / period)
    phase.sin * amplitude * (-(dx * dx + dy * dy) / (radius * radius)).exp
```

### Life

Today, Life's rule is a window sum, comparisons and selects, and with this design it stays exactly that,
because `reduceWindow` is the composite that says what Life means:

```scala
def rule(grid: Expr[U8]): Expr[U8] =
  val s = grid.reduceWindow(Shape(_X := 3, _Y := 3))(Sum)
  (s === 3).select(1, (s === 4).select(grid, 0))
```

It could also be written with a block, in one `map`:

```scala
def rule(grid: Expr[U8]): Expr[U8] =
  val near = grid.windows(Shape(_X := 3, _Y := 3), into = Map(_X -> _U, _Y -> _V))
  map(near.over(_X, _Y)) { near =>
    val s = near.sum
    (s === 3).select[U8](1, (s === 4).select(near(_U := 1, _V := 1), 0))
  }
```

Both mean the same. The first is the one to write: it says "a window sum, then a rule", and
an executor can use its fastest window sum. The second is a single pass by construction, and
shows the general form; it's what you'd write if the rule weighted its neighbours.

### A frame at half size

`Frames.downscale` today reshapes a field so that each 2 × 2 tile lies along its own
dimensions, reduces them, and scales the sums by a `map`:

```scala
val blocks = field.reshape(Shape(_X := 2, _Y := w / 2, _Z := 2, _W := h / 2)).reduce(_X, _Z)(Sum)
map(blocks)(s => s * 0.25).reshape(Shape(_X := w / 2, _Y := h / 2))
```

With a strided `reduceWindow` it's one composite and a scale, with no reshapes:

```scala
val sums = field.reduceWindow(Shape(_X := 2, _Y := 2), step = Shape(_X := 2, _Y := 2),
                              offset = Some(Offset.zero))(Sum)
map(sums)(_ * 0.25)
```

Or, with tiles as blocks, in one `map`:

```scala
val tiles = field.windows(Shape(_X := 2, _Y := 2), into = Map(_X -> _U, _Y -> _V),
                          step = Shape(_X := 2, _Y := 2), offset = Some(Offset.zero))
map(tiles.over(_X, _Y))(t => t.sum * 0.25)
```

## 7. Open questions

1. **Block-valued results: now or later?** Recommendation: designed now, as above, and
   implemented with the first example that needs them.
2. **The block size limit:** 1,024 elements? Large enough for any stencil or small kernel,
   small enough that formulas stay manageable. Lenia's kernels, which are larger, go through
   `crossCorrelate` instead.
3. **Wrap-around and clamped edges for `windows`:** recommendation: when an example needs
   them; periodic grids are likely in 3b or 3c.
4. **Dilation:** recommendation: when an example needs it.
5. **`cast`, `compare` and `select` as helpers:** recommendation: yes, in a cleanup slice
   before the first release.
6. **If the match type doesn't infer,** every argument becomes a `Block`, with `Scalar` as its
   zero-dimensional case. To be settled by the prototype.
7. **The name `over`:** it reads as "iterate over these". The alternative names the block's
   dimensions instead, `x.blocks(_U, _V)`; `over` seems clearer, since the dimensions iterated
   over are the ones the result has.
