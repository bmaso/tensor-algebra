# Guide

A tour of the library's API, in the order you meet it: shapes, element types, host tensors,
programs, and running them. Every operation is described in the
[operations reference](operations.md); [Life](examples/life.md) builds a complete program from scratch.

`import bmaso.tensoralg.*` brings in everything below, except the PJRT executor, which is in
the `pjrt` subproject: `import bmaso.tensoralg.pjrt.PjrtExecutor`.

Contents: [Shapes and indices](#shapes-and-indices) · [Element types](#element-types) ·
[Host tensors](#host-tensors) · [Programs](#programs) ·
[Plain values in operations](#plain-values-in-operations) ·
[Element-wise formulas with `map`](#element-wise-formulas-with-map) ·
[Windows, blocks and positions](#windows-blocks-and-positions) ·
[Compiling and running](#compiling-and-running) · [The PJRT executor](#the-pjrt-executor) ·
[Loops](#loops) ·
[Differences between platforms](#differences-between-platforms) · [`explain` and memory](#explain-and-memory) ·
[Chunks and cancellation](#chunks-and-cancellation) · [What's not here yet](#whats-not-here-yet)

## Shapes and indices

### The model

Every tensor has a size in **every** dimension, of which there are (in principle) infinitely
many. All but finitely many of those sizes are 1. Likewise, every index has a coordinate in
every dimension, and all but finitely many coordinates are 0. A 3×3 matrix is 3 along `_X`,
3 along `_Y`, and 1 along every other dimension; every element sits at coordinate 0 in
`_Z`, `_W` and beyond.

This is the same convention we use when writing numbers. The number 42 has a 0 in the
hundreds place, the thousands place, and every place after that; we leave those digits out
because they don't change its value. Coordinates work the same way: an index's coordinates
in the dimensions it doesn't mention are 0, and leaving them out doesn't change which element
it refers to. Sizes default to 1 for the matching reason: a tensor's element count is the
product of its sizes, and multiplying by 1 changes nothing, so a dimension of size 1 adds no
elements. The tensor simply doesn't extend in that direction.

### Dimensions

A `Dim` is an absolute dimension number. The first 52 have names: `_X` (0), `_Y` (1),
`_Z` (2), `_W` (3), then the rest of the alphabet in order, `_A` (4) to `_V` (25). The next
26 repeat that sequence with doubled letters: `_XX` (26), `_YY`, `_ZZ`, `_WW`, then `_AA` (30)
to `_VV` (51). Any other dimension is `Dim(n)`, up to `Dim.MaxOrdinal`.

Because dimensions are absolute, a shape is a *map* from dimension to size, not a list of
sizes. Transposing a tensor moves its data to different dimensions; it doesn't reorder
anything. In particular, a set of dimensions has no order of its own: `{_X, _Y}` and
`{_Y, _X}` are the same set.

### Shapes

`:=` pairs a dimension with its size:

```scala
val square = Shape(_X := 3, _Y := 3)
val sparse = Shape(_X := 10, _P := 4)

square(_X)                                  // 3
square(_Z)                                  // 1: outside the support, every size is 1
Shape(_X := 3) == Shape(_X := 3, _Y := 1)   // true
```

The vocabulary for describing a shape:

| Term | Meaning |
|---|---|
| **support** | the dimensions with size greater than 1, in ascending order |
| **order** | how many dimensions are in the support |
| **dimensionality** | the highest dimension in the support, plus one; 0 for a scalar |
| **compact** | order equals dimensionality: the support is `_X`, `_Y`, … with no gaps |

| Shape | `support` | `order` | `dimensionality` | `isCompact` |
|---|---|---|---|---|
| `Shape.scalar` | {} | 0 | 0 | yes |
| `Shape(_X := 3, _Y := 3)` | {`_X`, `_Y`} | 2 | 2 | yes |
| `Shape(_X := 10, _P := 4)` | {`_X`, `_P`} | 2 | 20 | no |

"2-D" in everyday speech means *order 2 and compact*. The second and third shapes above are
both order 2, but only the second is 2-D in that sense. `compacted` moves a shape's sizes
down to the lowest dimensions, so `sparse.compacted` is `Shape(_X := 10, _Y := 4)`.

`elementCount` is the number of elements (throwing `ArithmeticException` if it would
overflow a `Long`), and `indices` iterates over every index in the shape, lowest dimension
varying fastest:

```scala
Shape(_X := 2, _Y := 2).indices.toList
// List(Index{}, Index{_X: 1}, Index{_Y: 1}, Index{_X: 1, _Y: 1})
```

A size less than 1 is rejected: `Shape(_X := 0)` throws `IllegalArgumentException` with the
message `size along _X must be >= 1, got 0`.

### Indices

```scala
val i = Index(_X := 2, _W := 1)
i(_X)              // 2
i(_Y)              // 0: outside the support, every coordinate is 0
square.contains(i) // false: i is 1 along _W, where square has size 1
```

Coordinates are 0-based and at least 0. Writing a coordinate of 0 is optional:
`Index(_X := 1, _Y := 0)` and `Index(_X := 1)` are the same index, and
`Index(_X := 0, _Y := 0)` is `Index.origin`. An index doesn't know which shape it belongs to;
`contains` checks.

### Offsets

An `Offset` is a shift in each dimension, for [`translate`](operations.md#translate). Like an
index it defaults to 0 along every dimension it doesn't mention, but its values may be
negative: `Offset(_X := 1, _Y := -1)`. `Offset.zero` shifts nothing.

### Size variables and symbolic shapes

A program is usually written for any problem size. A `Size` is a size whose value is known
only when the program is compiled, and a `ShapeExpr` is a shape whose sizes may be numbers or
size variables:

```scala
val H = Size("h")
val W = Size("w")

val gridShape = ShapeExpr(_X := H, _Y := W)
val mixed     = ShapeExpr(_X := H, _Y := 3)

gridShape.bind(Map(H -> 100L, W -> 200L))  // Right(Shape{_X: 100, _Y: 200})
gridShape.bind(Map(H -> 100L))             // Left("no value for size w")
```

Size variables are assumed to be at least 1. One bound to 1 simply drops out of the shape's
support. Each `Size(...)` call creates a new variable, identified by the object rather than
its name; a program rejects two different variables with the same name.

## Element types

Every tensor has an element type, written as a type parameter: `HostTensor[U8]`,
`Expr[F32]`, and so on. The element types are tags with no values; `ElemType[E]` holds
everything the library knows about one.

| Type | Elements | Host type | Bytes |
|---|---|---|---|
| `U8` | unsigned 8-bit integers, 0 to 255 | `Int` | 1 |
| `I32` | signed 32-bit integers | `Int` | 4 |
| `I64` | signed 64-bit integers | `Long` | 8 |
| `F32` | 32-bit IEEE 754 floating point | `Float` | 4 |
| `F64` | 64-bit IEEE 754 floating point | `Double` | 8 |
| `Bool` | `true` or `false`: comparisons' results, `select`'s conditions | `Boolean` | 1 |

The **host type** is the Scala type you write element values in. `U8` uses `Int`, not
`Byte`: Scala's `Byte` is signed (so 200 would be −56), and Scala arithmetic produces `Int`
anyway, so expressions like `if alive then 1 else 0` need no conversion.

```scala
val u8 = ElemType[U8]
u8.check(200)      // 200, an Int
u8.check(256)      // throws IllegalArgumentException: 256 is not a valid u8
```

Only `U8` restricts its host type; every `Int`, `Long`, `Float`, `Double` or `Boolean` is a
valid value of the other types, including NaN and infinities for the floating-point types.

`Bool` is what [`compare`](operations.md#compare) gives and [`select`](operations.md#select)
takes. It orders `false` before `true`; its `max` is "or" and its `min` "and", so
`reduce(…)(Max)` asks whether any element is true and `reduce(…)(Min)` whether all are.
`Sum` and `Product` aren't defined for it: cast to an integer type to count. Casting to `Bool`
gives whether a value isn't zero; casting from it gives 1 or 0.

### Arithmetic

Each element type provides `zero`, `one`, `add`, `mul`, `min`, `max` and an `ordering`, with
the semantics a GPU uses, so that the CPU executor and the PJRT executor, on any device, agree:

- **Integer arithmetic wraps around.** For `U8`, 200 + 100 = 44 and 16 × 16 = 0; for `I32`,
  `Int.MaxValue + 1` is `Int.MinValue`.
- **Floating-point arithmetic is IEEE 754.** `min` and `max` follow `java.lang.Math`: NaN if
  either operand is NaN, and −0.0 counts as smaller than +0.0.
- The floating-point `ordering` is the IEEE total order, which puts NaN after +∞.

Arithmetic assumes its operands are valid values and doesn't re-check them. Converting
between element types is the [`cast`](operations.md#cast) operation.

## Host tensors

A `HostTensor[E]` holds a tensor's data in host memory. The memory is off the JVM heap
(using Java's Foreign Function & Memory API), so a host tensor isn't limited to `Int`-sized
arrays and adds no garbage-collection work.

### Creating and using a host tensor

Host tensors are cats-effect `Resource`s: memory is allocated when the resource is acquired
and freed when it is released, including on errors and cancellation.

```scala
import cats.effect.IO
import bmaso.tensoralg.*

val shape = Shape(_X := 3, _Y := 3)

HostTensor.tabulate[IO, U8](shape)(i => if i(_X) == i(_Y) then 1 else 0).use { t =>
  IO {
    val corner: Int = t(Index.origin)   // 1: reads are typed with the host type, Int for U8
    t(Index(_X := 1)) = 7                // writes are range-checked
    t.toArray                           // Array(1, 7, 0, 0, 1, 0, 0, 0, 1)
  }
}
```

The constructors all return `Resource[F, HostTensor[E]]`, for any `F[_]: Sync`:

| Constructor | Contents |
|---|---|
| `HostTensor.allocate[F, E](shape)` | all zeros |
| `HostTensor.fill[F, E](shape)(value)` | every element `value` |
| `HostTensor.tabulate[F, E](shape)(i => …)` | the function's value at each index |
| `HostTensor.fromArray[F, E](shape)(array)` | the array's values, in layout order |
| `HostTensor.fromBytes[F](shape)(bytes)` | a `U8` tensor of the bytes, in layout order |

Reading (`t(i)`) and writing (`t(i) = v`) individual elements are ordinary synchronous calls,
since wrapping every element access in an effect would be far too slow; the `Resource` is the
effectful boundary.

For large `U8` tensors, `fromBytes` and `t.toBytes` move the whole tensor in one bulk copy,
one byte per element (a byte `b` is the value `b & 0xff`). `toArray` gives a `U8` tensor's
elements as `Int`s, which takes four times the memory: 400 MB for a 10,000 × 10,000 grid
instead of 100 MB. `toBytes` is only for `U8` tensors; on any other, it doesn't compile.

### Layout

Elements are stored densely with `_X` varying fastest, the same order as `Shape.indices`
and the order `toArray`, `fromArray`, `toBytes` and `fromBytes` use. Only the dimensions in
the shape's support take up space: `Shape(_X := 10, _P := 4)` is stored exactly like
`Shape(_X := 10, _Y := 4)`. Values are stored in the platform's native byte order.

### Errors

| Situation | Exception |
|---|---|
| writing an invalid value, such as 256 into a `U8` tensor | `IllegalArgumentException` |
| reading or writing at an index outside the shape | `IndexOutOfBoundsException` |
| using a tensor after its `Resource` has been released | `IllegalStateException` |
| `fromArray` or `fromBytes` with the wrong number of values | `IllegalArgumentException` |
| `toArray` or `toBytes` on a tensor with more elements than a JVM array can hold | `UnsupportedOperationException` |

Element access is not synchronized: if several threads write to the same tensor, the caller
must coordinate them.

## Programs

A **program** describes a computation as a value: typed inputs, a graph of nodes, and typed
outputs. Building a program computes nothing; an executor compiles it for particular sizes
and runs it.

### Inputs and constants

A program's data comes from two kinds of node:

- an **`Input`** is a named, typed placeholder for data supplied when the program runs:
  `Input[U8]("grid", ShapeExpr(_X := H, _Y := W))`;
- a **`Const`** is a small tensor of fixed values that is part of the program, with a
  concrete shape and range-checked values:

```scala
val weights = Const.tabulate[U8](Shape(_X := 3, _Y := 3)) { i =>
  if i(_X) == 1 && i(_Y) == 1 then 1 else 2
}
val half = Const.scalar[F64](0.5)
```

Both are `Expr`s, the type of every node in a program graph. Each node carries its element
type and its (possibly symbolic) shape, and the [operations](operations.md) build new nodes
from existing ones. Using the same node twice shares it.

### Defining a program

A program is built from its inputs and a body that returns its outputs. The body receives
the inputs themselves, and returns one expression or a tuple of them:

```scala
val grid = Input[U8]("grid", ShapeExpr(_X := H, _Y := W))
val a    = Input[U8]("a", Shape.scalar)
val b    = Input[F32]("b", Shape(_X := 4))

val identity = Program("identity")(grid)(g => g)               // Program[Input[U8], Input[U8]]
val swap     = Program("swap")((a, b)) { (x, y) => (y, x) }     // tuple in, tuple out
val labelled = Program("labelled")(grid)(g => g.named("next"))
val noInputs = Program("constant")(EmptyTuple)(_ => weights)
```

The program's type records its exact input and output types, so running it can check the
data you supply and return correctly typed results. Outputs are labelled `out0`, `out1`, …
unless named with `named`.

When a program is built, it checks that its inputs are declared once each with distinct
names, that every input the outputs depend on is one of its declared inputs, that it has at
least one output, that output labels are distinct, and that size-variable names are
unambiguous. Each problem is an `IllegalArgumentException`, such as
`program p uses input "grid", which is not one of its inputs`.

### Printing a program

`show` lists a program's nodes in dependency order, with their (possibly symbolic) shapes:

```
program demo
  %0 = input "grid" : u8{_X: h, _Y: w}
  %1 = const : u8{_X: 3, _Y: 3} = [2, 2, 2, 2, 1, 2, 2, 2, 2]
  out "next" = %0
  out "out1" = %1
```

## Plain values in operations

Some operations take a plain value where a tensor operand is expected: `n === 3` compares a
tensor with the number 3, and `p.select(grid, 0)` picks `grid`'s element or 0. The
operations that accept them are [`compare`](operations.md#compare) and its operators (`===`,
`=!=`, `<`, `<=`, `>`, `>=`), and [`select`](operations.md#select). Formulas inside a `map`
take plain values too, with rules of their own (see
[Element-wise formulas with `map`](#element-wise-formulas-with-map)).

A plain value stands for a tensor filled with that value:

- **Its shape** is the shape of the tensor it's used with: for `compare`, the tensor compared
  (the one the method is called on); for `select`, the condition. Size variables included:
  with `n` of shape `{_X: w, _Y: h}`, `n === 3` compares with a `{_X: w, _Y: h}` tensor of 3s.
- **Its element type** is the tensor operand's: in `n === 3`, the 3 is a `U8` if `n` is; in
  `p.select(grid, 0)`, the 0 has `grid`'s type.
- **Two plain values,** as in `select(1, 0)`, leave nothing to give the element type, so it's
  written: `p.select[U8](1, 0)`. Without it the expression doesn't compile.
- **An invalid value** is rejected when the node is built: `n === 300`, with a `U8` `n`, throws
  `300 is not a valid u8`.

A call always has a tensor in it to give the shape, since `compare` and `select` are methods
on a tensor (the compared tensor, or the condition): there is no "both operands plain".

In the program, a plain value is a scalar constant broadcast to the shape, and `show` and
`explain` list both nodes like any others:

```
program p
  %0 = input "n" : u8{_X: w, _Y: h}
  %1 = const : u8{} = [3]
  %2 = broadcast %1 to {_X: w, _Y: h} : u8{_X: w, _Y: h}
  %3 = compare %0 eq %2 : bool{_X: w, _Y: h}
  out "out0" = %3
```

These are operands. The values some operations take as *settings* are different:
`translate`'s `fill` and `gather`'s `OutOfBounds.Fill(v)` are parameters of the operation,
not tensors, and have no shape of their own.

## Element-wise formulas with `map`

`map` computes each element of its result from its operands' elements at the same index,
with a formula written once, for one element. One step of the wave equation, say, takes a
cell's height, its previous height and its Laplacian:

```scala
val W = Size("w")
val H = Size("h")
val u    = Input[F32]("u", ShapeExpr(_X := W, _Y := H))
val prev = Input[F32]("prev", ShapeExpr(_X := W, _Y := H))
val lap  = Input[F32]("lap", ShapeExpr(_X := W, _Y := H))

val next = map(u, prev, lap)((u, p, l) => u * 2.0 - p + l * 0.25)
```

The formula is a Scala function, but it runs on no data. Its parameters are `Scalar`s, one per
operand, standing for "the element here"; calling the function once, when the node is built,
records what it does to them as a tree of scalar operations, and that tree is what every
executor translates. The operations are those of
[the scalar-function language](operations.md#the-scalar-function-language): arithmetic,
comparisons, logic, `select`, casts and floating-point functions, as methods (`a.sqrt`,
`a.min(b)`).

### Types

Each parameter has its operand's element type, and the result has the formula's. Operations
are checked by the compiler: `sqrt` of an integer, `+` on `Bool` or `+` between an `I32` and an
`F32` doesn't compile. Mixing types takes a `cast`, as on tensors:

```scala
// counts = [0, 2, 8], a U8 vector
map(counts)(n => n.cast[F32] / 8)                 // [0.0, 0.25, 1.0]

// field = [1.0, 2.0, 3.0, 4.0], an F32 vector, and mask = [true, false, true, false]
map(field, mask)((x, m) => m.select(x * 10, 0))   // [10.0, 0.0, 30.0, 0.0]
```

### Plain values

Plain values go on the right of an operator, and as a `select`'s branches: `u * 2.0`, not
`2.0 * u`. For `F32` and `F64`, any `Double`, `Float` or `Int` is accepted and rounded to the
type, so `u * 0.1` works for an `F32` `u`; for `I64`, an `Int` is accepted too. A value that
isn't valid for its type is rejected when the formula is built: `n + 300`, for a `U8` `n`,
throws `300 is not a valid u8`. A `select` whose true branch is a plain value has its type
written: `m.select[F32](0.0, x)`.

Values computed in Scala are plain values too: in
`map(u)(x => x * c * c)`, a `Double` `c` is captured when the node is built.

### Scalar operands

An operand whose shape has no support is a *scalar operand*: its one element applies to
every element of the result. A loop's time is the usual one:

```scala
val field = Input[F32]("field", ShapeExpr(_X := W))
val time  = Input[F32]("t", Shape.scalar)

val ripples = Loop("ripples")((field, time)) { (f, t) =>
  (map(f, t)((x, t) => x + (t * 3.0).sin), map(t)(t => t + 0.1))
}
```

A `map` of scalar operands only, such as `map(t)(t => t + 0.1)`, is a scalar. Every other
operand must have the same shape, and that is the result's shape.

### Shared parts

A scalar kept in a `val` and used twice is one node of the formula, computed once per
element, and printed once, as a `let`:

```scala
map(a, b) { (a, b) =>
  val d = a - b
  d * d + d
}
// show:  %2 = map %0, %1 { let s1 = a - b; s1 * s1 + s1 } : f64{_X: 3}
```

### On the executors

The CPU executor computes a `map` in one pass over memory, however long its formula, with no
tensor for any part of it; its operands are read through views, so a `map` over a grid's
translations reads the grid itself. The PJRT executor writes the formula as StableHLO's
element-wise operations, which XLA fuses into one kernel, and keeps the operations reference's
semantics where StableHLO's own differ (see the reference's `map`). Floating-point functions
and fused operations can differ in their last bits between platforms: see
[Differences between platforms](#differences-between-platforms).

## Windows, blocks and positions

A stencil needs each cell's neighbourhood, and a formula often needs to know where a cell is.
Three features give these to `map` without plumbing: [`windows`](operations.md#windows), which
makes each cell's neighbourhood a few new dimensions; *blocks*, which hand a formula the small
tensor at each position; and `position`, the current element's index.

### Windows

`windows` gives each element's window along new dimensions. Each windowed dimension names the
dimension its windows' elements go along:

```scala
// v = [1, 2, 3, 4], an I32 vector
v.windows(Shape(_X := 3), into = Map(_X -> _U))
// [[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 0]]: element j of each window along _U
```

A window has a size, a step, an offset and a fill. With the defaults, there is a window at
every position, centred on it, and zero outside the tensor; a step and an offset give tiles
instead:

```scala
// four 2 × 2 tiles of a 4 × 4 field: step equal to size, each starting at its position
field.windows(Shape(_X := 2, _Y := 2), into = Map(_X -> _U, _Y -> _V),
              step = Shape(_X := 2, _Y := 2), offset = Some(Offset.zero))
```

Windows are translations of the tensor, joined along the new dimensions, so on the CPU they
are views and cost no memory. A step uses [`slice`](operations.md#slice)'s step, which takes
every few elements, also as a view.

For a grid on a torus, where the cells along one edge are neighbours of those along the
other, `wrap = true` takes each window's positions modulo the grid's size instead of filling
beyond the edges. The tensor is given a border, copied from its opposite edges, by the
composite [`wrapped`](operations.md#wrapped), as wide as the windows reach, and each window
element is a slice of it: views on the CPU, and one border per step on PJRT:

```scala
// v = [1, 2, 3, 4]
v.windows(Shape(_X := 3), into = Map(_X -> _U), wrap = true)
// [[4, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 1]]
```

### Blocks in formulas

An operand `x.over(_X, _Y)` is *blocked*: the `map` runs once for each position along `_X` and
`_Y`, and at each position the formula receives everything else of `x` there, as a `Block`. For
windows, that is each cell's neighbourhood. The wave equation's step takes it, weights it with
the 9-point Laplacian by `dot`, and adds the rest. The weights are whole numbers, six times
the Laplacian's, with the 1/6 applied after the sum: as sixths, rounded to `F32`, they wouldn't
add up to exactly 0.

```scala
val laplacian = Const.tabulate[F32](Shape(_U := 3, _V := 3)) { i =>
  (i(_U) == 1, i(_V) == 1) match
    case (true, true)                  => -20f
    case (true, false) | (false, true) => 4f
    case _                             => 1f
}

val near = u.windows(Shape(_X := 3, _Y := 3), into = Map(_X -> _U, _Y -> _V))
val next = map(near.over(_X, _Y), prev) { (near, prev) =>
  near(_U := 1, _V := 1) * 2 - prev + near.dot(laplacian) * (0.25 / 6)
}
```

The formula's parameters follow from the operands: `near` is a `Block[F32]` and `prev` a
`Scalar[F32]`. A block is indexed at fixed positions, `near(_U := 1, _V := 1)`, and has folds
(`sum`, `max`, `min`, `reduce` over some of its dimensions, `dot`), `map`, `zip` and `slice`;
the [operations reference](operations.md#blocks) lists them. All of it is fixed when the formula
is built, so it unrolls into ordinary scalar operations, and each element the formula uses is
one read: the step above reads `u` nine times through views, and `prev` once, in one pass over
memory.

A block needn't come from windows. Any tensor iterated over some of its dimensions gives a
block of the others, such as each row of a matrix:

```scala
// m = [[0, 1, 2], [10, 11, 12], [20, 21, 22], [30, 31, 32]], an I32 matrix
map(m.over(_Y))(row => row(_X := 2) * 100 + row(_X := 0))   // [200, 1210, 2220, 3230]
```

Life's rule can be written either way. With a window sum, as in [Life, step by step](examples/life.md):

```scala
val s = grid.reduceWindow(Shape(_X := 3, _Y := 3))(Sum)
(s === 3).select(1, (s === 4).select(grid, 0))
```

or with a block, in one `map`:

```scala
val near = grid.windows(Shape(_X := 3, _Y := 3), into = Map(_X -> _U, _Y -> _V))
map(near.over(_X, _Y)) { near =>
  val s = near.sum
  (s === 3).select[U8](1, (s === 4).select(near(_U := 1, _V := 1), 0))
}
```

Both mean the same. The first says "a window sum, then a rule", and each executor uses its own
window sum; the second is one pass by construction, and is what you'd write if the rule
weighted its neighbours.

### Several results

A formula can return several results at each element, as a block: the result gains the block's
dimensions, and one pass computes them all.

```scala
// u = [5, 6, 7, 8], an F32 vector
map(u)(x => Block(_Y)(x * 2, x + 1))   // along _X and _Y: [10, 12, 14, 16, 6, 7, 8, 9]
```

For results wanted as separate tensors, such as the two fields of a reaction–diffusion step,
`map2`, `map3` and `map4` take a formula returning a tuple:

```scala
val (below, above) = map2(u)(x => (x - 1, x + 1))   // [4, 5, 6, 7] and [6, 7, 8, 9]
```

The results share what the formulas share, computed once, and have one element type. A
result block's dimensions must be new to the `map`, and it has at most 64 elements;
`Block.tabulate(shape)(i => …)` builds one along several dimensions. The [operations
reference](operations.md#several-results) has the details.

### Positions

Inside a formula, `position(_X)` is the current element's index along `_X`, as an `I32`. Walls,
masks, borders and sources can be computed from positions, with no coordinate grids in memory:

```scala
// u = [5, 6, 7, 8], an F32 vector
map(u)(x => (position(_X) < 2).select[F32](0f, x))   // [0, 0, 7, 8]
```

Along a dimension outside the result's support, a position is 0.

## Compiling and running

An **executor** compiles a program for particular sizes and runs it. The CPU executor is the
reference implementation: it computes each node, in dependency order, into host tensors.
Compiling is where an executor plans the work; running only follows the plan.

### Compiling

Executors are acquired as `Resource`s, so that executors holding devices or caches are used
the same way. The CPU executor needs an `Async` effect, such as `IO`. Compiling binds the
program's size variables, by `Size` object, using a `Sizing`:

```scala
val H = Size("h")
val W = Size("w")
val grid     = Input[U8]("grid", ShapeExpr(_X := H, _Y := W))
val identity = Program("identity")(grid)(g => g)

CpuExecutor.resource[IO].use { executor =>
  executor.compile(identity, Sizing(H := 100, W := 100)).flatMap { compiled =>
    IO.println(compiled.explain)
    // ...
  }
}
```

`compile` raises a `CompileException`:

- if a size variable the program uses has no value: `no value for size w`;
- if the `Sizing` gives a value for one it doesn't use:
  `Sizing gives a value for size q, which program identity doesn't use`;
- if an operation's sizes don't fit once the variables have values, with the operation's own
  message (see the [operations reference](operations.md)).

### Running

Inputs are supplied positionally, typed by the program's input ports: one `HostTensor` for a
single input, a tuple of them for several, and `EmptyTuple` for none. Outputs come back the
same way. Passing a tensor of the wrong element type, or the wrong number of tensors, doesn't
compile.

`run` returns the outputs as new tensors, in a `Resource`; they are released when it is.
Outputs are never the input tensors, and inputs are never modified.

```scala
HostTensor.tabulate[IO, U8](Shape(_X := 100, _Y := 100))(i => (i(_X) % 2).toInt).use { in =>
  compiled.run(in).use { out =>      // out: HostTensor[U8]
    IO(out.toArray)
  }
}
```

`runInto` writes the outputs into tensors you supply, which suits repeated runs that
alternate between two buffers, as [Life](examples/life.md) does:

```scala
compiled.runInto(current)(next)
```

Each output tensor must have the output's shape, and must not be one of the inputs or another
output. `run` and `runInto` raise a `RunException` if a tensor has the wrong shape, has
already been released, or (for `runInto`) is used both as an input and an output, or as two
outputs.

A compiled program holds no mutable state, so it can be run concurrently, and compiled once
to be run many times.

### Keeping tensors on the device

An executor can also hold tensors in its own device's memory, as `DeviceTensor`s, so that a
sequence of runs passes tensors from one run to the next without copying them to the host and
back. `toDevice` copies a host tensor to the device, `runOnDevice` runs a program on device
tensors and returns new ones, and `toHost` copies a result back:

```scala
executor.toDevice(start).use { grid =>          // grid: DeviceTensor[U8]
  compiled.runOnDevice(grid).use { next =>      // next: DeviceTensor[U8]
    executor.toHost(next).use(t => IO(t.toBytes))
  }
}
```

Inputs and outputs are typed by the program's ports, as for `run`. A device tensor's elements
can't be read or written directly, and never change: each run gives new tensors. A device
tensor belongs to the executor that made it, and must be released before the executor is;
using one after it has been released, or with another executor, raises a `RunException`.

On the CPU executor, the device's memory is host memory, so device tensors save nothing
there. They are for executors whose devices have memory of their own, such as GPUs and TPUs,
where copying a large tensor to the host and back on every run can cost more than the run.

## The PJRT executor

The PJRT executor runs programs on any hardware that has a PJRT plugin: CPUs, NVIDIA GPUs and
Google TPUs among them. It translates each program into a StableHLO module, and the plugin's
compiler, XLA, compiles it for the device; the [operations reference](operations.md) says how
each operation translates. Its results are the CPU executor's, which its tests check it
against, with the few exceptions in
[Differences between platforms](#differences-between-platforms).

### Creating one

A plugin is a shared library; [Platforms](platforms.md) says where each platform's comes from
and how to fetch it. The executor is a `Resource`, created from the plugin's path or from the
`TENSORALG_PJRT_PLUGIN` environment variable:

```scala
import java.nio.file.Path
import bmaso.tensoralg.pjrt.PjrtExecutor

PjrtExecutor.fromEnvironment[IO]                       // the plugin TENSORALG_PJRT_PLUGIN names
PjrtExecutor.resource[IO](Path.of("/opt/pjrt/pjrt_c_api_cpu_plugin.so"))
```

Acquiring it raises an `IllegalStateException` if the variable isn't set, and an
`IllegalArgumentException` if there is no usable plugin at the path: no file, a different
major version of the PJRT C API, or a plugin lacking a function the executor calls. Releasing
it releases everything it compiled; device tensors it made must be released first.

### Choosing the device, and the lowering

The executor runs on the plugin's first device unless you choose another. `devices` lists them,
each with its id, its kind and its platform, and `device` chooses the first it accepts:

```scala
import bmaso.tensoralg.pjrt.{Lowering, PjrtDevice}

val plugin = Path.of("/opt/pjrt/xla_cuda_plugin.so")
PjrtExecutor.devices[IO](plugin)                              // List(device 0 (NVIDIA L4), device 1 (NVIDIA L4))
PjrtExecutor.resource[IO](plugin, device = PjrtDevice.withId(1))
PjrtExecutor.resource[IO](plugin, device = PjrtDevice.ofKind("5070"))
PjrtExecutor.fromEnvironmentWith[IO](device = _.id == 1)      // the plugin TENSORALG_PJRT_PLUGIN names
```

Choosing none of them raises an `IllegalArgumentException` that lists the devices there are.

The executor writes StableHLO for the device's platform: a few choices in it are faster on
some platforms than on others, and XLA can't undo them. These choices are a `Lowering`, and
each platform has its own, `Lowering.cpu`, `Lowering.gpu` and `Lowering.tpu`, chosen by
`Lowering.forPlatform`; [Platforms](platforms.md#lowering-for-the-device) says what each
chooses and why. Another can be given, to compare them or to test one on another device:

```scala
PjrtExecutor.resource[IO](plugin, lowering = Some(Lowering.gpu))
```

Every lowering gives the same results on every device: they differ only in speed.

### The same program on either executor

Both executors are an `Executor[F]`, so code given one runs unchanged on the other:

```scala
val N     = Size("n")
val cells = Input[U8]("cells", ShapeExpr(_X := N))
val pairs = Program("pairs")(cells)(c => c.join(_Z, c.translate(Offset(_X := 1))).reduce(_Z)(Sum))

def pairsOn(executor: Resource[IO, Executor[IO]]): IO[List[Int]] =
  executor.use { ex =>
    ex.compile(pairs, Sizing(N := 4)).flatMap { compiled =>
      HostTensor.fromArray[IO, U8](Shape(_X := 4))(Array(1, 2, 3, 4)).use { in =>
        compiled.run(in).use(out => IO(out.toArray.toList))
      }
    }
  }

pairsOn(CpuExecutor.resource[IO])           // List(1, 3, 5, 7)
pairsOn(PjrtExecutor.fromEnvironment[IO])   // List(1, 3, 5, 7)
```

### How it differs from the CPU executor

- **XLA plans the work.** The executor hands XLA the whole program as one module, and XLA
  decides what to fuse and how to store intermediate results; there are no views. `explain`
  shows the module, between the sizes, platform and lowering, such as
  `compiled pairs for n = 4, on PJRT (cpu, lowering cpu)`, with the device's kind after the
  platform when it says more, as in `on PJRT (cuda, NVIDIA L4, lowering gpu)`, and the device
  memory a run needs for its inputs,
  constants and outputs, such as
  `device memory per run: 4 B for inputs, 0 B for constants, 4 B for outputs; XLA decides how intermediates are stored`.
- **Compiling costs more:** tens to hundreds of milliseconds on a CPU or GPU, and a second or
  more on a TPU. Compile a program once and run it many times.
- **Device tensors are in the device's memory.** On a GPU or TPU, keeping tensors on the
  device between runs ([above](#keeping-tensors-on-the-device)) and running loops on it
  ([Loops](#loops)) saves copying them to the host and back.

### Client options

Some plugins take options when the executor's client is created. They come from the
`TENSORALG_PJRT_CREATE_OPTIONS` environment variable, as comma-separated `name=value` pairs,
each typed by how it looks: `true` or `false`, a whole number, a decimal, or a string. The
CUDA plugin, for one, reserves most of the GPU's memory for each client unless told not to:

```
TENSORALG_PJRT_CREATE_OPTIONS=preallocate=false
```

With the variable unset, the client gets no options, as the CPU and TPU plugins expect.

## Loops

A `Loop` repeats a computation on a state, all inside the executor: on the PJRT executor, the
state stays in the device's memory between iterations, and is copied to the host only when
you ask for a snapshot.

### Defining a loop

A loop has a **state**, one or more inputs; a **body**, which computes the next state from
the current one; and optionally a **condition**, which stops it:

```scala
val grid = Input[U8]("grid", ShapeExpr(_X := W, _Y := H))

def next(g: Expr[U8]): Expr[U8] =
  val s = g.reduceWindow(Shape(_X := 3, _Y := 3))(Sum)
  (s === 3).select(1, (s === 4).select(g, 0))

val life      = Loop("life")(grid)(next)
val untilDead = life.until(g => g.reduce(_X, _Y)(Max) === 0)
```

The body returns an expression for each state input, in the same order, with the same
element type and the same shape: for a state of type `(Input[I64], Input[I64])` it returns
an `(Expr[I64], Expr[I64])`, so a body of the wrong element types doesn't compile:

```scala
val fibonacci = Loop("fibonacci")((Input[I64]("a", Shape.scalar), Input[I64]("b", Shape.scalar))) {
  (a, b) => (b, a.join(_X, b).reduce(_X)(Sum))                 // (a, b) to (b, a + b)
}
```

Shapes are checked when the loop is built if they are concrete, and when it is compiled
otherwise. The condition must be a scalar `Expr[Bool]`: reduce it with `Max` for "any
element" or `Min` for "every element". Calling `until` again replaces the condition. `show`
lists the body's program and the condition's.

The loop runs like a `while` loop: **the condition is checked before each iteration,
including the first**. A loop whose condition holds for its initial state runs no
iterations.

### Running a loop

`compileLoop` compiles a loop for concrete sizes, as `compile` does a program. A compiled
loop runs as an fs2 stream of `LoopSnapshot`s:

```scala
executor.compileLoop(life, Sizing(W := 64, H := 64)).flatMap { compiled =>
  compiled
    .stream(start, every = 10, maxIterations = Some(100))
    .map(snapshot => (snapshot.iteration, snapshot.state.toBytes))
    .compile
    .toList
}
```

- `stream(initial, every, maxIterations)` starts from host tensors, copied to the device
  first. `streamOnDevice` starts from device tensors of the same executor.
- A snapshot holds the iteration number, 0 for the initial state; the whole state, copied to
  host tensors; and, for the last snapshot, why the loop stopped: `ConditionHeld` or
  `LimitReached`. `last` tells you whether it is the last.
- Snapshots are emitted at iteration 0, at every iteration divisible by `every`, and at the
  iteration where the loop stops, once even when that iteration is also divisible by `every`.
- **A snapshot's host tensors are valid until the next element of the stream is pulled**,
  and are released then: copy what you need to keep, as `toBytes` does above.
- The iteration limit belongs to each run, not to the loop: `None` runs until the condition
  holds, or forever if there is none. When both stop the loop at the same iteration, the
  reason given is `ConditionHeld`.
- The stream runs the loop as it is pulled. Taking a few snapshots, or interrupting the
  stream, stops it, and the state the loop made is released.
- `every` must be at least 1, and `maxIterations` at least 0; otherwise the stream raises
  an `IllegalArgumentException`.

`streamOnDevice` **borrows its initial tensors**: the loop never releases them. Since device
tensors never change, the same tensors can start several runs, at the same time or one after
another, and still be inputs to ordinary programs afterwards. Each iteration's new state
belongs to the loop, which releases it once the next state has been computed, and releases
the last when the stream ends. A compiled loop holds no mutable state, so runs can go on
concurrently.

### How executors run a loop

An executor runs the iterations between two snapshots as a **chunk**: up to the next
iteration divisible by `every`, or to the limit, stopping early if the condition holds.
Chunks never change the snapshots, only how much work each device execution does.

- **The PJRT executor** runs each chunk as one execution of a StableHLO module: a `while`
  that calls the body, then the condition, as functions, with the state staying on the
  device. Only the number of iterations run and whether the condition holds, a few bytes,
  come back to the host after a chunk. A chunk can't be stopped partway, so interrupting the
  stream takes effect when the current chunk ends: with a large `every` and no limit, that
  can be a while.
- **The CPU executor** runs one iteration per chunk: a run of the body as a program, then a
  run of the condition and a one-byte copy to the host. Interrupting it takes effect after
  the current iteration.

On either, a snapshot copies the whole state to the host. A chunk's input buffers are never
reused for its outputs, so a loop needs room for two copies of its state on the device: the
current one, and the next. `explain` on a compiled loop shows how it will run: the PJRT
executor's module, or the CPU executor's body and condition programs.

## Differences between platforms

A program gives the same results on every executor and every platform tested: the CPU
executor, and the PJRT executor on CPUs (macOS on Apple silicon, Linux on Intel and AMD), on an
NVIDIA GPU and on a Google TPU. The exceptions, all of them about floating point:

- **Floating-point sums and products** may combine their elements in a different order on
  different executors and platforms, so they can differ in their last bits.
- **Floating-point functions in a `map`** (`exp`, `log`, `sin`, `cos`, `tanh`, `pow`) are
  `StrictMath`'s on the CPU executor, correctly rounded for `F32`; each platform's own may
  differ in the last bits, within the bounds in
  [Floating point in formulas](#floating-point-in-formulas) below.
- **Several floating-point operations in one formula** can round differently: a GPU may fuse a
  product and a sum, `a * b + c`, into one operation with one rounding. Results agree to a few
  roundings of the largest value the formula computes.
- **Subnormal values,** the tiny ones below the smallest normal value, aren't handled
  everywhere: XLA's `pow` computes inaccurately with subnormal arguments, on CPUs, on the
  NVIDIA L4 and on the TPU v5e. Every other operation handles them.
- **`F64` on a TPU is emulated.** TPUs have no 64-bit floating-point hardware, and XLA stands
  in for each `F64` value with a pair of `F32`s. Such a value has `F32`'s range: above about
  3.4 × 10³⁸ it becomes infinite (`exp(100.0)` is), below about 1.2 × 10⁻³⁸ it keeps only
  `F32`'s subnormal precision, and below about 1.4 × 10⁻⁴⁵ it becomes zero (all measured on a
  v5e). It has about 48 bits of precision, so results can differ in their last few bits, even
  after a copy to the TPU and back; and it doesn't keep IEEE 754's rules for NaN and -0.0 in
  every operation. Programs that need IEEE 754 doubles shouldn't use `F64` on a TPU.

Everything else in `F32` and `F64` is exact: a single `+`, `-`, `*`, `/`, `%`, `sqrt`, `floor`,
`abs`, negation, `min` or `max`, all defined exactly by IEEE 754, comparisons, `select` and
casts. Integer and `Bool` results are exact everywhere, `I64` included: on a TPU, where it is
emulated too, its emulation is exact. Results always come back in the order this guide
describes, whatever order a device keeps them in in its own memory: a TPU, for one, chooses
its own.

### Floating point in formulas

The worst case measured for each function, in units in the last place (ulps): the distance to
the CPU executor's result, counted in steps between neighbouring representable values. One ulp
of an `F32` near 1.0 is about 1.2 × 10⁻⁷. Each was measured over a sweep of the function's
domain: `exp` over its whole finite range, `log` over every magnitude, `sin` and `cos` from
−1000 to 1000, `tanh` from −20 to 20, and `pow` of bases from 0.01 to 100, and negative bases
with whole exponents, to exponents from −10 to 10.

`F32` / `F64`:

| Function | CPU executor | CPU plugin, Linux x86-64 | CPU plugin, macOS (M3 Max) | CUDA plugin, NVIDIA L4 | TPU plugin, v5e |
|---|---|---|---|---|---|
| `exp` | 0 / 0 | 0 / 1 | 0 / 1 | 0 / 1 | 0 / – |
| `log` | 0 / 0 | 0 / 1 | 0 / 1 | 0 / 1 | 0 / 8 |
| `sin` | 0 / 0 | 0 / 1 | 0 / 1 | 0 / 1 | 0 / 9 |
| `cos` | 0 / 0 | 0 / 1 | 0 / 1 | 0 / 1 | 0 / 9 |
| `tanh` | 0 / 0 | 0 / 0 | 0 / 2 | 0 / 0 | 0 / 8 |
| `pow` | 0 / 0 | 0 / 1 | 1 / 1 | 0 / 1 | 0 / 8 |

The CPU executor is the reference: its `F32` functions are correctly rounded, being `StrictMath`'s
computed in `F64` and rounded once. XLA's `F32` functions are, over these sweeps, nearly as good
on CPUs and as good on the GPU and the TPU; its `F64` ones are within a rounding or two. The
tests allow one ulp more than the worst case measured on each platform. On the TPU, whose `F64`
is emulated with about 48 bits of precision, `F64` results are checked within 1 × 10⁻¹² of their
size rather than in ulps; `exp`'s worst case was at the bottom of its range, where precision
drops to `F32`'s, and is to be measured above it. `pow` follows `StrictMath.pow` everywhere, including where C
and XLA differ: ±1 to an infinite or NaN power is NaN, not 1.

## `explain` and memory

`explain` describes how a compiled program will run: each node with its concrete shape, and
where its elements will be.

```
compiled identity for h = 100, w = 100, on cpu
  %0 = input "grid" : u8{_X: 100, _Y: 100}   caller's tensor, 9.8 KiB
  out "out0" = %0                            copied into the output tensor, 9.8 KiB
  memory per run: 0 B for constants, 0 B for intermediates, 9.8 KiB for outputs (run only)
```

Each node is one of:

| Note | Meaning |
|---|---|
| `caller's tensor` | an input: the tensor passed to `run` |
| `new tensor per run` | a constant, or a node that computes new values (`reduce`, `cast`, `gather`) |
| `view of %0, no memory` | a view of the listed nodes' tensors |
| `fill only, no memory` | a view that reads nothing: a translate entirely past the edge |
| `copy of %1 (not contiguous)` | a reshape of a view that isn't one run in layout order |
| `materialized view, new tensor per run` | a view copied into its own tensor (not done by default) |
| `new tensor per run (implemented directly: …)` | a [composite](#composites) the executor implements itself |
| `expanded: the value of %13, no memory` | a composite expanded into its decomposition, whose last node is listed |

Program outputs are always copied into their own tensors. The last line totals the memory a
run allocates.

### Views

On the CPU, every operation that only rearranges elements is a *view*: it describes where
its elements are in other nodes' tensors instead of copying them, and costs no memory.

- `slice`, `pivot`, `broadcast` from size 1, and `reshape` of contiguous data are an offset
  and a stride per dimension into another node's tensor. Views of views collapse into one.
- `join` is a list of its parts' views, so stacking tensors copies nothing.
- `translate` is a *masked* view: its input's view placed at an offset, with every element
  shifted in from outside reading the fill value.
- `broadcast` with repeats is a *tiled* view: its input's view, with coordinates wrapping
  around.

```
compiled prep for h = 2, w = 2, on cpu
  %0 = const : u8{_X: 3, _Y: 3}                                   new tensor per run, 9 B
  %1 = reshape %0 to {_Z: 9} : u8{_Z: 9}                          view of %0, no memory
  %2 = broadcast %1 to {_X: h, _Y: w} : u8{_X: 2, _Y: 2, _Z: 9}   view of %0, no memory
  %3 = pivot %2 _Z <-> _W : u8{_X: 2, _Y: 2, _W: 9}               view of %0, no memory
  out "out0" = %3                                                 copied into the output tensor, 36 B
  memory per run: 9 B for constants, 0 B for intermediates, 36 B for outputs (run only)
```

Operations that compute new values (`reduce`, `cast`, `gather`) read their inputs through
views. Summing a stack of translations reads the grid itself, three times, with the masks
applied as it goes; the only tensor computed is the sum:

```
compiled neighbours for h = 3, w = 3, on cpu
  %0 = input "grid" : u8{_X: 3, _Y: 3}                      caller's tensor, 9 B
  %1 = translate %0 by {_X: 1} fill 0 : u8{_X: 3, _Y: 3}    view of %0, no memory
  %2 = translate %0 by {_X: -1} fill 0 : u8{_X: 3, _Y: 3}   view of %0, no memory
  %3 = join %1, %0, %2 along _Z : u8{_X: 3, _Y: 3, _Z: 3}   view of %0, no memory
  %4 = reduce %3 over _Z with sum : u8{_X: 3, _Y: 3}        new tensor per run, 9 B
  out "out0" = %4                                           copied into the output tensor, 9 B
  memory per run: 0 B for constants, 9 B for intermediates, 9 B for outputs (run only)
```

A view that isn't one contiguous run in layout order (a pivot, a join, a translate or a
repeat) is copied when a later `reshape` needs its elements in that order.

### Composites

A composite such as [`reduceWindow`](operations.md#reducewindow) is one node of the program,
which an executor implements directly where it has something faster than the core operations
it's made of. `explain` says so:

```
compiled count on cpu
  %0 = input "grid" : u8{_X: 4, _Y: 4}                                                                  caller's tensor, 16 B
  %1 = reduceWindow %0 size {_X: 3, _Y: 3} offset {_X: -1, _Y: -1} fill 0 with sum : u8{_X: 4, _Y: 4}   new tensor per run, 16 B (implemented directly: a window of 9 views of %0)
  out "out0" = %1                                                                                       copied into the output tensor, 16 B
  memory per run: 0 B for constants, 16 B for intermediates, 16 B for outputs (run only)
```

`program.expandingComposites` compiles the same program with every composite expanded into its
decomposition, here `windows` then `reduce`. The results are the same; `explain` lists the
decomposition's nodes, and the composite becomes its value:

```
compiled count on cpu
  %0 = input "grid" : u8{_X: 4, _Y: 4}                                                                   caller's tensor, 16 B
  %1 = translate %0 by {_X: 1, _Y: 1} fill 0 : u8{_X: 4, _Y: 4}                                          view of %0, no memory
  …
  %12 = join %4, %7, %11 along _Z : u8{_X: 4, _Y: 4, _Z: 3, _W: 3}                                       view of %0, no memory
  %13 = reduce %12 over _Z, _W with sum : u8{_X: 4, _Y: 4}                                               new tensor per run, 16 B
  %14 = reduceWindow %0 size {_X: 3, _Y: 3} offset {_X: -1, _Y: -1} fill 0 with sum : u8{_X: 4, _Y: 4}   expanded: the value of %13, no memory
  out "out0" = %14                                                                                       copied into the output tensor, 16 B
  memory per run: 0 B for constants, 16 B for intermediates, 16 B for outputs (run only)
```

Expanding is a way to test a direct implementation, and to measure whether it's faster on your
platform; the [design principles](design-principles.md) explain why composites work this way.

[`crossCorrelate`](operations.md#crosscorrelate) is a composite too, for large kernels such as
Lenia's 27 × 27 rings. Its decomposition stacks one translation of the grid per kernel element,
so the CPU executor instead sums the weighted translations straight into the result, and the
PJRT executor writes a `convolution`, at the highest precision so that a TPU doesn't reduce it.
With `wrap = true`, the grid wraps around its edges, as on a torus:

```scala
// v = [1, 2, 3, 4], k = [1, 10, 100]
v.crossCorrelate(k, wrap = true)   // [214, 321, 432, 143]
```

## Chunks and cancellation

The CPU executor computes each node in chunks of about a million source elements, and yields
to other work (`cede`) between chunks. A long run on a large grid therefore shares the
cats-effect compute pool with the rest of your program instead of holding a thread for
seconds, and cancelling a run takes effect within a chunk, not at the end of a node. Chunks
never change results: each computes whole rows of its output, in the same order.

The CPU executor is single-threaded and computes every intermediate tensor in full. It is the
reference that other executors are checked against, not a fast implementation; see the
measurements in [Life](examples/life.md#the-big-run).

## What's not here yet

- **Operations:** `reverse`; `explode`; `scatter`; custom reductions, with combining
  functions in the scalar-function language; `map` with results of different types; multi-dimensional and batched `gather`; wrap-around
  boundaries for `translate`; reshapes of symbolic shapes; a general `permute`; `if` and
  `case`.
- **Loops:** an emit condition, emitting a snapshot when a predicate holds.
- **Running programs:** a planner for the CPU executor (fusing operations, reusing buffers,
  dividing the work), keeping constants between runs, reusing a loop's state buffers on the
  device, several devices at once and sharding a program across them, and Apple GPUs.
- **Data:** other element types (`I8`, `I16`, `U16`, `U32`, `F16`, `BF16`, …), and host tensors
  backed by memory-mapped files for data larger than RAM.
