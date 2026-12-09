# Tensor Algebra

A Scala 3 library for describing tensor computations as programs, and compiling and
running them on different hardware: a reference JVM executor first, then a GPU executor.

**Status:** restarted in December 2026. Nothing usable yet.

## Direction

- **Programs are data.** A computation is an inspectable graph built from a small set of
  primitive operations: index operations (translate, broadcast, reshape, slice, join,
  reverse, pivot), value operations (map, explode, reduce), and data-dependent indexing
  (gather, scatter).
- **Sizes come in at compile time.** Programs are written against symbolic sizes; an
  executor specializes, plans and compiles them for concrete sizes and a device.
- **Effects at the edges.** Execution is `cats-effect`-friendly, with device memory,
  host buffers and streams of results as `Resource`s and `fs2` streams.
- **Single machine first.** Tiling within a kernel and within a device, with data that
  doesn't fit on the device streamed from host memory or memory-mapped files.
- **Validation through cellular automata**, such as elementary CA, totalistic rules and
  the Game of Life, whose results can be checked exactly.

## Shapes and indices

`import bmaso.tensoralg.*` brings in the types below.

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

```scala
val square = Shape(_X := 3, _Y := 3)
val sparse = Shape(_X := 10, _P := 4)

square(_X)        // 3
square(_Z)        // 1: every dimension outside the support has size 1
Shape(_X := 3) == Shape(_X := 3, _Y := 1)  // true
```

The vocabulary for describing a shape:

| Term | Meaning |
|---|---|
| **support** | the dimensions with size greater than 1, listed in ascending order |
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
// List(
//   Index(_X := 0, _Y := 0),
//   Index(_X := 1, _Y := 0),
//   Index(_X := 0, _Y := 1),
//   Index(_X := 1, _Y := 1))
```

Writing a coordinate of 0 is optional, since 0 is the default: `Index(_X := 1, _Y := 0)` and
`Index(_X := 1)` are the same index, and `Index(_X := 0, _Y := 0)` is `Index.origin`.

### Indices

```scala
val i = Index(_X := 2, _W := 1)
i(_X)              // 2
i(_Y)              // 0: every dimension outside the support has coordinate 0
square.contains(i) // false: i is 1 along _W, where square has size 1
```

Coordinates are 0-based. An index doesn't know which shape it belongs to; `contains` checks.

### Not here yet

- **Symbolic sizes**, such as a grid of `h × w` where `h` and `w` are only known when a
  program is compiled.
- **Memory layout.** A shape is purely logical; how elements are laid out in memory belongs
  to the buffers that hold them.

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

The **host type** is the Scala type you write element values in. `U8` uses `Int`, not
`Byte`: Scala's `Byte` is signed (so 200 would be -56), and Scala arithmetic produces `Int`
anyway, so expressions like `if alive then 1 else 0` need no conversion.

```scala
val u8 = ElemType[U8]
u8.check(200)      // 200, an Int
u8.check(256)      // throws IllegalArgumentException: 256 is not a valid u8
```

Only `U8` restricts its host type; every `Int`, `Long`, `Float` or `Double` is a valid value
of the other types, including NaN and infinities for the floating-point types.

### Arithmetic

Each element type provides `zero`, `one`, `add`, `mul`, `min`, `max` and an `ordering`, with
the same semantics a GPU uses, so that CPU and GPU executors agree:

- **Integer arithmetic wraps around.** For `U8`, 200 + 100 = 44 and 16 × 16 = 0; for `I32`,
  `Int.MaxValue + 1` is `Int.MinValue`.
- **Floating-point arithmetic is IEEE 754.** `min` and `max` follow `java.lang.Math`: NaN if
  either operand is NaN, and -0.0 counts as smaller than +0.0. GPU `fmin`/`fmax` differ on
  NaN; that will be reconciled when a GPU executor exists.
- The floating-point `ordering` is the IEEE total order, which puts NaN after +∞.

Arithmetic assumes its operands are valid values and doesn't re-check them.

### Not here yet

- Other element types (`I8`, `I16`, `U16`, `U32`, `Bool`, …), added when needed.
- Converting between element types: the `cast` operation, coming later in phase 1.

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

The constructors, all returning `Resource[F, HostTensor[E]]` for any `F[_]: Sync`:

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
instead of 100 MB. `toBytes` is only for `U8` tensors; anything else doesn't compile.

### Layout

Elements are stored densely with `_X` varying fastest, the same order as `Shape.indices`
and the order `toArray` and `fromArray` use. Only the dimensions in the shape's support take
up space: `Shape(_X := 10, _P := 4)` is stored exactly like `Shape(_X := 10, _Y := 4)`.
Values are stored in the platform's native byte order.

### Errors

| Situation | Exception |
|---|---|
| writing an invalid value, such as 256 into a `U8` tensor | `IllegalArgumentException` |
| reading or writing at an index outside the shape | `IndexOutOfBoundsException` |
| using a tensor after its `Resource` has been released | `IllegalStateException` |
| `fromArray` with the wrong number of values | `IllegalArgumentException` |
| `toArray` on a tensor with more elements than a JVM array can hold | `UnsupportedOperationException` |

Element access is not synchronized: if several threads write to the same tensor, the caller
must coordinate them.

### Not here yet

- Host tensors backed by memory-mapped files, for data larger than RAM.
- Copying data between tensors, or to and from a GPU.

## Programs

A **program** describes a computation as a value: typed inputs, a graph of nodes, and typed
outputs. Building a program runs nothing; an executor compiles it for particular sizes and
runs it (coming in the next step of phase 1).

### Size variables and symbolic shapes

A program is usually written for any problem size. A `Size` is a size whose value is known
only when the program is compiled, and a `ShapeExpr` is a shape whose sizes may be numbers or
size variables:

```scala
val H = Size("h")
val W = Size("w")

val gridShape = ShapeExpr(_X := H, _Y := W)
val mixed     = ShapeExpr(_X := H, _Y := 3)

gridShape.bind(Map(H -> 100L, W -> 200L))  // Right(Shape(_X := 100, _Y := 200))
gridShape.bind(Map(H -> 100L))             // Left("no value for size w")
```

Size variables are assumed to be at least 1. One bound to 1 simply drops out of the shape's
support. Each `Size(...)` call creates a new variable; a program rejects two different
variables with the same name, because sizes are given values by name.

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
type and its (possibly symbolic) shape. Using the same node twice shares it.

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
```

The program's type records its exact input and output types, so running it can check the
data you supply and return correctly typed results. Outputs are labelled `out0`, `out1`, …
unless named with `named`.

When a program is built, it checks that its inputs are declared once each with distinct
names, that every input the outputs depend on is one of its declared inputs, that output
labels are distinct, and that size-variable names are unambiguous.

### Printing a program

`show` lists a program's nodes in dependency order:

```
program demo
  %0 = input "grid" : u8{_X: h, _Y: w}
  %1 = const : u8{_X: 3, _Y: 3} = [2, 2, 2, 2, 1, 2, 2, 2, 2]
  out "next" = %0
  out "out1" = %1
```

### Not here yet

The only nodes so far are inputs and constants, so a program can only pass them through.
Operations (`translate`, `join`, `reduce`, `gather`, and the rest) arrive in later steps of
phase 1.

## Running programs

An **executor** compiles a program for particular sizes and runs it. The CPU executor is the
reference implementation: it computes each node in full, in dependency order, into host
tensors.

### Compiling

Executors are acquired as `Resource`s, so that executors holding devices or caches are used
the same way. The CPU executor needs an `Async` effect, such as `IO`:
`CpuExecutor.resource[IO]`. Compiling binds the program's size variables, by `Size` object, using a
`Sizing`:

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

`compile` raises a `CompileException` if a size variable the program uses has no value, or if
the `Sizing` gives a value for one it doesn't use. `explain` describes how the compiled
program will run, with concrete shapes and memory use:

```
compiled identity for h = 100, w = 100, on cpu
  %0 = input "grid" : u8{_X: 100, _Y: 100}   caller's tensor, 9.8 KiB
  out "out0" = %0                            copied into the output tensor, 9.8 KiB
  memory per run: 0 B for constants, 0 B for intermediates, 9.8 KiB for outputs (run only)
```

### Running

Inputs are supplied positionally, typed by the program's input ports: one `HostTensor` for a
single input, or a tuple of them. Outputs come back the same way. Passing a tensor of the
wrong element type, or the wrong number of tensors, doesn't compile.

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
alternate between two buffers:

```scala
compiled.runInto(current)(next)
```

Each output tensor must have the output's shape, and must not be one of the inputs or another
output.

`run` and `runInto` raise a `RunException` if a tensor has the wrong shape, has already been
released, or (for `runInto`) is used both as an input and an output, or as two outputs.

A compiled program holds no mutable state, so it can be run concurrently.

The CPU executor computes each node in chunks of about a million source elements, and yields
to other work (`cede`) between chunks. A long run on a large grid therefore shares the
cats-effect compute pool with the rest of your program instead of holding a thread for
seconds, and cancelling a run takes effect within a chunk, not at the end of a node.

### Views: index-only operations cost no memory

On the CPU, every operation that only rearranges elements is a *view*: it describes where
its elements are in other nodes' tensors instead of copying them, and costs no memory.

- `slice`, `pivot`, `broadcast` from size 1, and `reshape` of contiguous data are an offset
  and a stride per dimension into another node's tensor. Views of views collapse into one.
- `join` is a list of its parts' views, so stacking tensors copies nothing.
- `translate` is a *masked* view: its input's view placed at an offset, with every element
  shifted in from outside reading the fill value.
- `broadcast` with repeats is a *tiled* view: its input's view, with coordinates wrapping
  around.

`explain` shows which nodes are views:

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
views, so summing a stack of translations reads the grid itself, three times, with the
masks applied as it goes. The only tensor computed is the sum:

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

A view that can't be described as one contiguous run (a pivot, a join, a translate or a
repeat) is copied when a later `reshape` needs its elements in layout order, and a
translate entirely past the edge (an offset at least as large as the size) is `fill only`.
Program outputs are always copied into their own tensors.

### Not here yet

- A planner: fusing operations, reusing buffers, and keeping constants between runs. For
  now every operation produces a new intermediate tensor, held until the run ends.
- GPU execution.

## Operations

Operations are methods on `Expr`, each building a new node: `g.translate(…)`, `g.slice(…)`,
`g.broadcast(…)`, `g.reshape(…)`, `g.pivot(…)`, `g.join(…)`, `g.reduce(…)(…)`, `g.cast[…]`, `table.gather(…)`.
Building a node checks shapes straight away, so a mistake is reported where it is written.
Checks that depend on size variables happen when the program is compiled, and raise a
`CompileException`.

### `translate`

`x.translate(offset, fill)` shifts a tensor's contents by an `Offset`, keeping its shape.
The result's element at index `i` is the input's element at `i - offset`, or `fill` where
that falls outside the input. A positive offset moves data towards higher coordinates:

```
input                           [1, 2, 3]
translate(Offset(_X := 1))      [0, 1, 2]
translate(Offset(_X := -1))     [2, 3, 0]
translate(Offset(_X := 1), 9)   [9, 1, 2]
```

```scala
val shifted = grid.translate(Offset(_X := 1, _Y := -1))          // fill defaults to zero
val padded  = grid.translate(Offset(_X := 1, _Y := -1), fill = 7)
```

Offsets may be negative, and any offset is allowed: one at least as large as the size, or a
non-zero offset along a dimension where the tensor has size 1, gives a result of nothing but
`fill`. The fill value is range-checked when the node is built.

### `slice`

`x.slice(from, size)` is the rectangular part of a tensor starting at index `from`, with
shape `size`, re-based so that its coordinates start at 0:

```scala
val m        = Input[I32]("m", Shape(_X := 4, _Y := 4))
val interior = m.slice(from = Index(_X := 1, _Y := 1), size = Shape(_X := 2, _Y := 2))
val row      = m.slice(from = Index(_Y := 2), size = Shape(_X := 4))   // shape {_X: 4}
```

A dimension sliced to size 1 leaves the result's support, so a row of a matrix is a tensor
along `_X` only. The slice must fit inside its input; that is checked when the node is built
for dimensions of known size, and when the program is compiled for dimensions whose size is a
size variable. Slice sizes are concrete numbers.

### `broadcast`

`x.broadcast(targets…)` repeats a tensor along the given dimensions, out to the given sizes.
Each target must be a whole multiple of the tensor's size along that dimension, and may be a
number or a size variable:

```
input                                 [1, 2, 3]            (along _X)
broadcast(_Y := 2)                    [1, 2, 3, 1, 2, 3]   (3×2)
broadcast(_X := 6)                    [1, 2, 3, 1, 2, 3]   (6)
```

```scala
val tiled = kernel.broadcast(_X := H, _Y := W)
```

The result's element at `i` is the input's element at `i` with each broadcast dimension's
coordinate taken modulo the input's size. The multiple is checked when the node is built if
both sizes are numbers, and when the program is compiled otherwise.

### `reshape`

`x.reshape(to)` gives the same elements, in the same layout order (`_X` varying fastest), a
different shape with the same number of elements: 3×3 to 9, 2×6 to 3×4, and so on. For now
both the input's shape and `to` must be concrete.

### `pivot`

`x.pivot(d1, d2)` exchanges two dimensions: the result's element at `i` is the input's
element at `i` with the coordinates of `d1` and `d2` swapped. `m.pivot(_X, _Y)` transposes a
matrix. Size variables are swapped along with the dimensions.

### `join`

`a.join(d, b, c, …)` places tensors one after another along dimension `d`: `a` first, then
`b` starting where `a` ends, and so on. Along `d` the result's size is the sum of the parts'
sizes; along every other dimension the parts must all have the same size.

```scala
val rows    = a.join(_Y, b)            // two 3-vectors along _X: a 3×2 matrix
val stacked = m1.join(_Z, m2, m3)      // three matrices: a 3-deep stack along _Z
val wider   = m.join(_X, column)       // a column added to the right of a matrix
```

Joining along a new dimension stacks; joining along a dimension the parts already have
concatenates. Parts can have different sizes along `d`, but those sizes must be numbers, not
size variables. Sizes along other dimensions may be size variables: different numbers are
rejected when the join is built, and different variables are checked when the program is
compiled. `a.join(d)` with no other parts is `a` itself.

Together with `slice`, `join` builds other rearrangements, all of them views; a roll along
`_X` by 2 of a 5-vector is

```scala
x.slice(Index(_X := 3), Shape(_X := 2)).join(_X, x.slice(Index.origin, Shape(_X := 3)))
```

### `reduce`

`x.reduce(d1, d2, …)(op)` combines elements along the named dimensions with one of four
reductions: `Sum`, `Product`, `Max` or `Min`. The result's element at `i` combines every
element of `x` whose coordinates agree with `i` outside the reduced dimensions.

```scala
val rowSums = m.reduce(_X)(Sum)        // a 3×2 matrix gives a vector along _Y
val total   = m.reduce(_X, _Y)(Sum)    // every dimension: a scalar
val counts  = stack.reduce(_Z)(Sum)    // Life: the nine translations, summed
```

Each reduced dimension ends up with size 1, so it drops out of the support. Because size 1 is
the default, the result already lines up with `x` for a later `broadcast`: there is no
"keep dimensions" option to remember. Size variables along reduced dimensions simply
disappear. Reducing a dimension where `x` has size 1 changes nothing, and `x.reduce()(Sum)`
is `x`.

Elements are combined in the element type, so integer sums and products wrap around: cast
to a wider type first when you need room. `Max` and `Min` on floating point follow
`java.lang.Math` (NaN wins). The CPU executor combines each result element's inputs as a
left fold in layout order; other executors may combine in a different order, which can
change floating-point results by rounding.

The reductions are a closed set for now. Custom reductions need a way to write the
combining function that every executor can translate, including a GPU's; that comes with
the scalar-function language, after phase 1.

### `cast`

`x.cast[T]` converts every element to element type `T`. Casting to `x`'s own type gives `x`.

| From | To | Rule | Examples |
|---|---|---|---|
| integer | wider integer | exact (`U8` is unsigned) | 200 (u8) → 200 (i32) |
| integer | narrower integer | keeps the low bits: wraps around | 300 → 44 (u8); -1 → 255 (u8) |
| integer | floating point | nearest value | 2⁵³ + 1 (i64) → 2⁵³ (f64) |
| `F32` | `F64` | exact | |
| `F64` | `F32` | nearest value; ±∞ out of range | 1e40 → ∞ |
| floating point | integer | truncates towards zero, then saturates; NaN → 0 | 300.7 → 255 (u8); -2.9 → -2 (i32) |

The integer rules match how integer arithmetic already wraps, and how C and GPUs convert.
The floating-point rules match Java's conversions and GPUs' saturating, round-towards-zero
conversions.

### `gather`

`table.gather(indices)` looks up each element of `indices` in `table`. Each element of
`indices` is a position in the table, so the result has the indices' shape and the table's
element type: its element at `i` is `table(indices(i))`.

Here the table is the squares of 0 to 4, so entry `k` is `k²`, and the indices pick entries
3, 0, 4 and 1:

```scala
val squares = Const.fromArray[I32](Shape(_X := 5))(Array(0, 1, 4, 9, 16))
val picks   = Const.fromArray[U8](Shape(_X := 4))(Array(3, 0, 4, 1))

squares.gather(picks)   // [9, 0, 16, 1]
```

The indices can have any shape, and the result has the same one. A 3×2 matrix of positions
gives a 3×2 matrix of squares:

```scala
val positions = Const.fromArray[U8](Shape(_X := 3, _Y := 2))(Array(0, 1, 2,
                                                                    4, 4, 3))
squares.gather(positions)   // [ 0,  1, 4,
                            //  16, 16, 9]
```

Positions outside the table (negative, or 5 and above here) follow an out-of-bounds policy:

```scala
val strays = Const.fromArray[I32](Shape(_X := 4))(Array(-1, 2, 5, 9))

squares.gather(strays)                         // [ 0, 4,  0,  0]   zero, the default
squares.gather(strays, OutOfBounds.Fill(-1))   // [-1, 4, -1, -1]   a value of your choice
squares.gather(strays, OutOfBounds.Clamp)      // [ 0, 4, 16, 16]   the nearest end: entry 0 or 4
```

- The table lies along at most one dimension, any one; a scalar is a table of one entry. Its
  size may be a size variable, and it may be an `Input`, so a rule can be chosen at run time.
- Indices are `U8`, `I32` or `I64`. Floating-point indices don't compile; `cast` them first.
- There is no policy that fails the run on a stray index: a GPU can't stop a kernel part
  way, and `Fill` and `Clamp` behave the same on every executor.

#### Encode, then look up

`gather` applies any rule to small neighbourhoods, once each neighbourhood is encoded as one
number, and `crossCorrelate` with a weighted kernel does the encoding. One generation of an
elementary cellular automaton gives each cell the code `4·left + 2·centre + right`, from 0
to 7, and looks it up in the rule's table, whose entry `k` is bit `k` of the rule number:

```scala
val rule30 = Const.fromArray[U8](Shape(_X := 8))(Array(0, 1, 1, 1, 1, 0, 0, 0)) // 30 = 0b00011110
val k421   = Const.fromArray[U8](Shape(_X := 3))(Array(4, 2, 1))
val cells  = Const.fromArray[U8](Shape(_X := 5))(Array(0, 0, 1, 0, 0))

val codes = cells.crossCorrelate(k421)   // [0, 1, 2, 4, 0]
rule30.gather(codes)                     // [0, 1, 1, 1, 0]
```

The live cell is the right-hand neighbour of cell 1 (code 1), the centre of cell 2
(code 2), and the left-hand neighbour of cell 3 (code 4); rule 30's entries 1, 2 and 4 are
all 1, so those three cells are alive in the next generation.

Life works the same way in two dimensions. The kernel `[[1 1 1] [1 9 1] [1 1 1]]` gives each
cell the code `9·alive + live neighbours`, from 0 to 17, and an 18-entry table is alive at
codes 3 (a birth), 11 and 12 (survivals).

### Element-wise arithmetic from `join` and `reduce`

There is no element-wise multiply operation, and none is needed: join two tensors along a
new dimension, then reduce that dimension. `a.join(_W, b).reduce(_W)(Product)` is the
element-wise product of `a` and `b`; with `Sum`, their sum; with `Max`, their maximum.

## Derived operations

Some operations are *derived*: library functions built from the primitives above, adding no
new kinds of node. They are written like the primitives, but each builds several nodes, so a
program's `show` and an executor's `explain` print the expansion. Where an expansion needs
extra dimensions, it uses *scratch dimensions*: the lowest dimensions none of the operands
use (`_Z` and `_W` for 2-D operands).

### `matmul`

`a.matmul(b)` is the matrix product, with rows along `_Y` and columns along `_X`: `a` is K
along `_X` and N along `_Y`, `b` is M along `_X` and K along `_Y`, and the result is M along
`_X` and N along `_Y`. Both operands must lie along `_X` and `_Y` only. The expansion moves
the shared dimension to a scratch dimension, broadcasts each matrix to the result's size,
multiplies, and sums:

```scala
val a2 = a.pivot(_X, _Z).broadcast(_X := M)   // N × K, repeated for each of M columns
val b2 = b.pivot(_Y, _Z).broadcast(_Y := N)   // M × K, repeated for each of N rows
a2.join(_W, b2).reduce(_W)(Product).reduce(_Z)(Sum)
```

On the CPU the pivots, broadcasts and join are views, so the only tensors computed are the
products and the result.

### `crossCorrelate`

`m.crossCorrelate(k)` computes, at every index `i`,

    c(i) = Σ over kernel indices j:  m(i + j − anchor) · k(j)

with `m` taken as 0 outside its bounds. The kernel is not flipped (that would be
convolution), and the result has `m`'s shape. The kernel's support decides which dimensions
are correlated, so 1-D, 2-D and 3-D kernels work alike; along any other dimension each
slice of `m` is correlated separately.

```scala
val blurred = image.crossCorrelate(box3x3)                         // anchored at the centre
val counts  = grid.crossCorrelate(ones3x3)                         // Life: neighbours + self
val ahead   = series.crossCorrelate(k2, anchor = Some(Index.origin)) // an even-sized kernel
val padded  = image.crossCorrelate(box3x3, fill = 255)             // a different boundary
```

- The kernel's shape must be concrete, but its values can be an `Input`'s, supplied when the
  program runs. `m` may have size variables.
- `anchor` is the kernel index lined up with each result index. By default it is the
  kernel's centre, which needs an odd size along every dimension; an even-sized kernel must
  give one.
- `fill` is `m`'s value outside its bounds, the element type's zero by default.
- Products and sums are in the element type, so integer results wrap around.

The expansion translates `m` once per kernel element (the anchor's term is `m` itself),
joins the translations along a scratch dimension, lines the kernel up along that dimension
with `reshape` and `broadcast`, and multiplies and sums with `join` and `reduce`:

```
program cc
  %0 = input "m" : i32{_X: 4}
  %1 = translate %0 by {_X: 1} fill 0 : i32{_X: 4}
  %2 = translate %0 by {_X: -1} fill 0 : i32{_X: 4}
  %3 = join %1, %0, %2 along _Y : i32{_X: 4, _Y: 3}
  %4 = const : i32{_X: 3} = [1, 10, 100]
  %5 = reshape %4 to {_Y: 3} : i32{_Y: 3}
  %6 = broadcast %5 to {_X: 4} : i32{_X: 4, _Y: 3}
  %7 = join %3, %6 along _Z : i32{_X: 4, _Y: 3, _Z: 2}
  %8 = reduce %7 over _Z with product : i32{_X: 4, _Y: 3}
  %9 = reduce %8 over _Y with sum : i32{_X: 4}
  out "out0" = %9
```

The translations, joins, reshape and broadcast are views; the products are a new tensor,
nine per element for a 3×3 kernel. Fusing them into the sum is a job for a future planner.

## Examples

The build has two subprojects: `core`, the library, and `examples`, programs built on the
library's public API. `sbt test` runs both test suites; `sbt core/test` runs the library's
alone.

### Conway's Game of Life

`bmaso.tensoralg.examples.life.Life.program` computes one generation of a grid of any size,
with cells beyond the edges counted as dead. It encodes each cell's neighbourhood as one
number and looks it up in a rule table:

```scala
def codes(grid: Expr[U8]): Expr[U8] =          // 9·alive + live neighbours, 0 to 17
  val parts = neighbours.map(o => grid.translate(o)) ++ List.fill(9)(grid)
  parts.head.join(_Z, parts.tail*).reduce(_Z)(Sum)

def generation(grid: Expr[U8]): Expr[U8] = rule.gather(codes(grid))   // 1 at codes 3, 11, 12
```

The nine copies of `grid` in the join are views of one tensor, so they cost nothing;
`grid.crossCorrelate(k)` with a kernel weighted 9 at the centre gives the same codes, but
computes nine products per cell on the way.

`LifeSimulation.steps` compiles the program once and runs it as an fs2 stream, one
generation per element. Two grid tensors take turns as the current and next generation
(with `runInto`), each step is timed, and every *k*-th generation comes with a snapshot.
`Pbm.write` writes snapshots as binary PBM images. To run Life on a random grid:

```
sbt "examples/runMain bmaso.tensoralg.examples.life.LifeMain --size 10000 --generations 100 --every 25"
```

Options: `--size N` (or `--width` and `--height`), `--generations`, `--every`, `--seed`,
`--density` (the share of live cells at the start) and `--out` (the snapshot directory,
`snapshots` by default). The run prints the program's `explain`, which for a 10,000 × 10,000
grid reports about 191 MiB of intermediate tensors per generation: the codes and the
result. The eight translations and the join are views of the grid, and the sum combines all
17 parts of each row while that row is in the CPU's cache, so each generation reads the grid
roughly once.

## Building

Requirements:

- **JDK 22 or later.** The library uses the Foreign Function & Memory API, final in JDK 22.
  The build stops with a clear message on an older JDK. CI runs on JDK 25.
- **sbt 2.x.** The exact version is pinned in `project/build.properties`.

```
sbt compile   # compile
sbt test      # run all tests
```

## History

The 2020 prototype (Scala 2.13, Mill, a Free-monad API and a lazy-view JVM interpreter)
is on `master` and tagged `v0-2020-prototype`. Its design notes and test vectors are in
[`docs/2020-design-notes.md`](docs/2020-design-notes.md) and
[`docs/2020-test-vectors.md`](docs/2020-test-vectors.md).
