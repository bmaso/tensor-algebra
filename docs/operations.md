# Operations reference

Every operation builds a new node of a program: `grid.translate(…)`, `m.slice(…)`,
`table.gather(…)` are methods on `Expr`, the type of a node, and `map(u, v)(…)` is a function of
its operands. Nothing is computed until an executor runs the program.

Shapes are checked when a node is built, so a mistake is reported where it is written, as an
`IllegalArgumentException`. Checks that depend on the value of a size variable happen when the
program is compiled, and raise a `CompileException` with the same kind of message.

There are two kinds of operation:

- **Primitives** are the nodes of a program: `translate`, `slice`, `broadcast`, `reshape`,
  `pivot`, `join`, `reduce`, `reduceWindow`, `cast`, `gather`, `compare`, `select` and `map`.
  Each is described below in the same way: what it computes, its shape rules, its errors, how the CPU
  executor stores it, what the PJRT executor translates it into, and an example with its
  result.
- **Derived operations**, `matmul` and `crossCorrelate`, are library functions built from the
  primitives. They add no kind of node: a program's `show` and an executor's `explain` print
  their expansion.

**On PJRT** says which StableHLO operations the PJRT executor writes for each primitive, and
how it keeps this page's semantics where StableHLO's own operation doesn't promise them. A
tensor becomes a StableHLO tensor with one axis per dimension of its support, the highest
dimension first, so that `_X` varies fastest, as in layout order; dimensions of size 1 have
no axis. A whole program becomes one module, which XLA compiles: it fuses what it can, so the
operations below are a starting point, not what runs. `explain` on a compiled program prints
its module.

In the examples, a vector is written as a list of its elements, and a matrix as rows (along
`_Y`) of columns (along `_X`): the matrix `[[1, 2, 3], [4, 5, 6]]` is 3 along `_X` and 2
along `_Y`, with `1, 2, 3` as its first row. Elements are stored in the same order, `_X`
varying fastest.

Contents: [`translate`](#translate) · [`slice`](#slice) · [`broadcast`](#broadcast) ·
[`reshape`](#reshape) · [`pivot`](#pivot) · [`join`](#join) · [`reduce`](#reduce) ·
[`reduceWindow`](#reducewindow) ·
[`cast`](#cast) · [`gather`](#gather) · [`compare`](#compare) · [`select`](#select) ·
[`map`](#map) ([the scalar-function language](#the-scalar-function-language)) · [`matmul`](#matmul) ·
[`crossCorrelate`](#crosscorrelate) · [Patterns](#patterns)

## Primitives

### `translate`

```scala
def translate(offset: Offset, fill: Host = zero): Expr[E]
```

**Computes:** the input shifted by `offset`: the result's element at `i` is the input's
element at `i − offset`, or `fill` where that lies outside the input. A positive offset moves
data towards higher coordinates.

**Shape:** the input's shape. Any offset is allowed, including negative ones and ones at
least as large as the size; along a dimension of size 1, any non-zero offset shifts
everything out.

**Errors:** a `fill` that isn't a valid value of the element type, when the node is built:
`256 is not a valid u8`.

**On the CPU:** a *masked view* of its input, costing no memory. An offset at least as large
as the size leaves nothing of the input: `explain` reports `fill only, no memory`.

**On PJRT:** `pad`, with the offset as low padding and its negation as high padding, padding
with `fill`; negative padding cuts elements off. An offset that leaves nothing of the input is
a `broadcast_in_dim` of `fill`.

**Example:**

```scala
// [1, 2, 3]
v.translate(Offset(_X := 1))             // [0, 1, 2]
v.translate(Offset(_X := -1))            // [2, 3, 0]
v.translate(Offset(_X := 1), fill = 9)   // [9, 1, 2]
v.translate(Offset(_X := 3), fill = 5)   // [5, 5, 5]

// [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
m.translate(Offset(_X := 1, _Y := -1))   // [[0, 4, 5], [0, 7, 8], [0, 0, 0]]
```

### `slice`

```scala
def slice(from: Index, size: Shape): Expr[E]
```

**Computes:** the part of the input starting at `from`, with shape `size`, re-based so that
its coordinates start at 0: the result's element at `i` is the input's element at
`from + i`.

**Shape:** `size`. A dimension sliced to size 1 leaves the support, so one row of a matrix is
a tensor along `_X` alone. `size` is a concrete `Shape`.

**Errors:** a slice that doesn't fit inside its input, when the node is built for dimensions
of known size and when the program is compiled for dimensions whose size is a size variable:
`slice from {_X: 3} size {_X: 2} does not fit inside its input, which has size 4 along _X`.

**On the CPU:** a view, costing no memory. A slice of a translate that stays inside the
original input is a plain view of the input, with no mask.

**On PJRT:** `slice`, with unit strides, then a `reshape` if the slice's support is smaller
than its input's.

**Example:**

```scala
// [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]]
m.slice(Index(_X := 1, _Y := 1), Shape(_X := 2, _Y := 2))   // [[5, 6], [9, 10]]
m.slice(Index(_Y := 2), Shape(_X := 4))                      // [8, 9, 10, 11], along _X
```

### `broadcast`

```scala
def broadcast(targets: (DimEntry | SizeEntry)*): Expr[E]
```

**Computes:** the input repeated along the given dimensions, out to the given sizes: the
result's element at `i` is the input's element at `i` with each broadcast dimension's
coordinate taken modulo the input's size along it.

**Shape:** the input's shape, with each target dimension's size replaced by its target. A
target may be a number (`_Y := 2`) or a size variable (`_Y := H`), and must be a whole
multiple of the input's size along that dimension: from size 1 to any size, or from size 3 to
6, 9, ….

**Errors:**

- a target less than 1, when the node is built: `broadcast size along _Y must be >= 1, got 0`;
- a dimension given twice, when the node is built: `dimension _Y is given more than once`;
- a target that isn't a multiple, when the node is built if both sizes are numbers and when
  the program is compiled otherwise:
  `broadcast to {_X: 4} needs a multiple of the input's size 3 along _X`.

**On the CPU:** a view, costing no memory: from size 1, a stride of 0; with repeats, a *tiled
view* whose coordinates wrap around.

**On PJRT:** `broadcast_in_dim`. Repeats of a size larger than 1 split each repeated axis in
two, the repeat count outside the original size, and a `reshape` merges them again.

**Example:**

```scala
// [1, 2, 3]
v.broadcast(_Y := 2)   // [[1, 2, 3], [1, 2, 3]]
v.broadcast(_X := 6)   // [1, 2, 3, 1, 2, 3]

// [1, 2]
w.broadcast(_X := 4, _Z := 2)   // [1, 2, 1, 2] repeated twice along _Z: [1, 2, 1, 2, 1, 2, 1, 2]
```

### `reshape`

```scala
def reshape(to: Shape): Expr[E]
```

**Computes:** the same elements, in the same layout order (`_X` varying fastest), with a
different shape.

**Shape:** `to`, which must have as many elements as the input. Both shapes must be concrete.

**Errors**, when the node is built:

- an input whose shape involves size variables:
  `reshape needs an input of concrete shape, got {_X: h}`;
- a different number of elements: `reshape to {_X: 5} has 5 elements, but its input has 6`.

**On the CPU:** a view of contiguous data, costing no memory. The input of a reshape that
isn't one contiguous run in layout order (a pivot, a join, a translate, a repeat) is copied
first: `explain` reports `copy of %1 (not contiguous)`.

**On PJRT:** `reshape`: StableHLO's reshape reads and writes elements in the same row-major
order as layout order.

**Example:**

```scala
// [[0, 1, 2], [3, 4, 5]]
m.reshape(Shape(_X := 6))           // [0, 1, 2, 3, 4, 5]
m.reshape(Shape(_X := 2, _Y := 3))  // [[0, 1], [2, 3], [4, 5]]
```

### `pivot`

```scala
def pivot(d1: Dim, d2: Dim): Expr[E]
```

**Computes:** the input with dimensions `d1` and `d2` exchanged: the result's element at `i`
is the input's element at `i` with the coordinates of `d1` and `d2` swapped.
`m.pivot(_X, _Y)` transposes a matrix, and `pivot(d, d)` changes nothing.

**Shape:** the input's shape with the sizes along `d1` and `d2` exchanged, size variables
included.

**Errors:** none.

**On the CPU:** a view with two strides exchanged, costing no memory.

**On PJRT:** `transpose`, with the permutation that exchanges the two dimensions' axes.

**Example:**

```scala
// [[0, 1, 2], [3, 4, 5]]
m.pivot(_X, _Y)   // [[0, 3], [1, 4], [2, 5]]
```

### `join`

```scala
def join(d: Dim, others: Expr[E]*): Expr[E]
```

**Computes:** this tensor and `others`, in order, placed one after another along `d`: the
result's element at `i` comes from the part whose range along `d` contains `i(d)`, with that
coordinate re-based to the part. Joining along a dimension where every part has size 1
*stacks* them; joining along one where they are larger *concatenates* them. A part may appear
more than once.

**Shape:** along `d`, the sum of the parts' sizes, each of which must be a number. Along every
other dimension, the parts' common size, which may be a size variable. With no `others`, the
result is this tensor itself.

**Errors:**

- a part whose size along `d` is a size variable, when the node is built:
  `join along _X needs a known size along _X, but part 1 has size h`;
- parts with different sizes along another dimension, when the node is built for numbers:
  `join along _Z needs every part to have the same size along _Y, but part 1 has 3 and part 2 has 4`,
  and when the program is compiled for size variables:
  `join along _Y needs every part to have the same size along _X, but part 1 has h = 3 and part 2 has w = 4`.

**On the CPU:** a view of its parts, wherever they are, costing no memory.

**On PJRT:** `concatenate` along the join dimension's axis, after a `reshape` of any part that
lacks an axis the result has.

**Example:**

```scala
// a = [1, 2, 3], b = [4, 5, 6]
a.join(_Y, b)   // [[1, 2, 3], [4, 5, 6]]
a.join(_X, b)   // [1, 2, 3, 4, 5, 6]

// m = [[1, 2], [3, 4]], c = [5, 6] (along _Y: a column)
m.join(_X, c)   // [[1, 2, 5], [3, 4, 6]]
```

Together with `slice`, `join` builds other rearrangements, all of them views. A rotation
along `_X` by 2 of a 5-vector:

```scala
// [1, 2, 3, 4, 5]
x.slice(Index(_X := 3), Shape(_X := 2)).join(_X, x.slice(Index.origin, Shape(_X := 3)))
// [4, 5, 1, 2, 3]
```

### `reduce`

```scala
def reduce(dims: Dim*)(op: Reduction): Expr[E]
```

**Computes:** the input's elements combined along each of `dims` with `op`: the result's
element at `i` combines every input element whose coordinates agree with `i` outside `dims`.

| `op` | Combines with | Notes |
|---|---|---|
| `Sum` | `+` | integers wrap around |
| `Product` | `×` | integers wrap around |
| `Max` | the larger | floating point: NaN if any element is NaN |
| `Min` | the smaller | floating point: NaN if any element is NaN; −0.0 is smaller than +0.0 |

Elements are combined in the element type: cast to a wider type first when a sum needs
room. The CPU executor combines each result element's inputs as a left fold, in layout order;
other executors may combine them in a different order, which can change floating-point
results by rounding.

**Shape:** the input's shape with each reduced dimension at size 1, so out of the support.
The result lines up with the input for a later `broadcast`. Size variables along reduced
dimensions simply disappear. Reducing a dimension where the input has size 1 changes
nothing, and `x.reduce()(Sum)` is `x` itself.

**Errors:** a dimension named twice, when the node is built: `reduce names _X twice`.

**On the CPU:** a new tensor. Its input is read through views, so a reduce of a join of
translations reads the original grid.

**On PJRT:** `reduce` over the reduced dimensions' axes, starting from the reduction's
identity, combining with `add`, `multiply`, `maximum` or `minimum`, or for `Bool` with `or`
(`Max`) and `and` (`Min`). For floating point, `Max` and `Min` are written out with
comparisons and `select`s, because StableHLO's `maximum` and `minimum` don't promise this
page's rules: a NaN wins, found by comparing each value with itself; and a tie between 0.0
and −0.0 is decided by the sign bit, read through a `bitcast_convert` to the integer of the
same width. XLA combines a sum's elements in its own order, so floating-point sums and
products can differ from the CPU executor's in their last bits.

**Example:**

```scala
// [[1, 2, 3], [4, 5, 6]]
m.reduce(_X)(Sum)        // [6, 15], along _Y
m.reduce(_Y)(Sum)        // [5, 7, 9]
m.reduce(_X, _Y)(Sum)    // 21, a scalar
m.reduce(_X)(Max)        // [3, 6]
m.reduce(_Y)(Product)    // [4, 10, 18]

// U8 [200, 100]
u.reduce(_X)(Sum)        // 44: 300 wraps around
```

For `Bool`, `Max` is "any" and `Min` is "all". `Sum` and `Product` aren't defined for it,
and are rejected when the node is built:
`` `reduce` with Sum isn't defined for bool: use Max for any, Min for all, or cast to an integer type to count ``.

The reductions are a closed set. Custom reductions need a combining function that every
executor can translate, including the PJRT executor's; that comes with the scalar-function
language, in a later phase.

### `reduceWindow`

```scala
def reduceWindow(window: Shape, anchor: Option[Index] = None, fill: Option[Host] = None)(op: Reduction): Expr[E]
```

**Computes:** each element combined with its neighbours in a window around it: the result's
element at `i` combines, with `op`, the input's elements at `i + j − anchor` for every index
`j` of `window`, in `window`'s layout order. Positions outside the input read `fill`.

- **The window** gives a size along each dimension: any dimensions, in the input's support or
  not.
- **The anchor** is the window position that lines up with each element. By default it is the
  window's centre, which needs an odd size along every windowed dimension; an even-sized
  window needs one given, as for [`crossCorrelate`](#crosscorrelate).
- **The fill** is by default the identity of `op`, so that positions outside the input count
  for nothing:

  | `op` | default fill |
  |---|---|
  | `Sum` | 0 |
  | `Product` | 1 |
  | `Max` | the lowest value: −∞ for floating point, `false` for `Bool` |
  | `Min` | the highest value: +∞ for floating point, `true` for `Bool` |

The reductions behave as in [`reduce`](#reduce): integers wrap, floating-point `Max` and `Min`
let NaN win and count −0.0 as smaller than 0.0, and `Bool` has `Max` and `Min` only.

**Shape:** the input's shape, size variables included. A window of size 1 everywhere gives the
input itself.

**Errors**, when the node is built:

- an even size with no anchor: `reduceWindow needs an anchor for a window of even size 2 along _X`;
- an anchor outside the window: `reduceWindow's anchor {_X: 3} lies outside the window {_X: 3}`;
- a fill that isn't valid for the element type: `256 is not a valid u8`;
- `Sum` or `Product` on `Bool`.

**On the CPU:** a new tensor. The window is the input's translation by each window offset,
joined along a dimension the input doesn't use and reduced along it: the translations and the
join are views of the input, costing no memory, and `explain` says how many.

**On PJRT:** for a window of up to 32 elements, one `pad` of the input per window position,
shifted by that position's offset and padded with `fill`, stacked with `concatenate` and
combined with a `reduce` over the stack, as the `reduce` above: XLA fuses this into one loop,
where it compiles `reduce_window` much more slowly for a CPU. A larger window is one
`reduce_window`, padded with `fill` by a `pad` first when `fill` isn't the reduction's
identity.

**Example:**

```scala
// v = [1, 2, 3, 4]
v.reduceWindow(Shape(_X := 3))(Sum)                       // [3, 6, 9, 7]
v.reduceWindow(Shape(_X := 3))(Max)                       // [2, 3, 4, 4]
v.reduceWindow(Shape(_X := 3), fill = Some(100))(Sum)     // [103, 6, 9, 107]
v.reduceWindow(Shape(_X := 2), anchor = Some(Index.origin))(Sum)   // [3, 5, 7, 4]
```

Game of Life with a window: `s`, the 3×3 sum, counts each cell together with its neighbours,
and the rule is `(s === 3).select(1, (s === 4).select(grid, 0))`:

| Cell | Neighbours | `s` | Next |
|---|---|---|---|
| alive | 2 | 3 | alive: survives |
| dead | 3 | 3 | alive: a birth |
| alive | 3 | 4 | alive: survives (the cell as it is) |
| dead | 4 | 4 | dead (the cell as it is) |
| either | any other | anything else | dead |

### `cast`

```scala
def cast[T]: Expr[T]
```

**Computes:** every element converted to element type `T`:

| From | To | Rule | Examples |
|---|---|---|---|
| integer | wider integer | exact (`U8` is unsigned) | 200 (u8) → 200 (i32) |
| integer | narrower integer | keeps the low bits: wraps around | 300 → 44 (u8); −1 → 255 (u8) |
| integer | floating point | nearest value | 2⁵³ + 1 (i64) → 2⁵³ (f64) |
| `F32` | `F64` | exact | |
| `F64` | `F32` | nearest value; ±∞ out of range | 1e40 → ∞ |
| floating point | integer | truncates towards zero, then saturates; NaN → 0 | 300.7 → 255 (u8); −2.9 → −2 (i32) |
| any | `Bool` | whether the value isn't zero: NaN → true, −0.0 → false | 255 → true; 0.0 → false |
| `Bool` | any | 1 or 0 | true → 1 (u8), 1.0 (f64) |

The integer rules match how integer arithmetic wraps, and how C and GPUs convert. The
floating-point rules match Java's conversions, and GPUs' saturating, round-towards-zero
conversions.

**Shape:** the input's shape. Casting to the input's own type gives the input itself.

**Errors:** none.

**On the CPU:** a new tensor, read from its input through views.

**On PJRT:** `convert`, for integer to integer, integer to floating point and floating point
to floating point. Floating point to integer needs more, because `convert` leaves values out
of range undefined: after the `convert`, `compare`s and `select`s give the integer type's
largest value for values above its range, its smallest for values below it, and 0 for NaN. A cast to `Bool` is a `compare` with zero.

**Example:**

```scala
// I32 [300, -1, 255]
v.cast[U8]    // [44, 255, 255]

// F64 [300.7, -3.2, NaN]
f.cast[U8]    // [255, 0, 0]
f.cast[I32]   // [300, -3, 0]
```

### `gather`

```scala
def gather[I](indices: Expr[I], outOfBounds: OutOfBounds[Host] = OutOfBounds.Fill(zero)): Expr[E]
```

**Computes:** each element of `indices` looked up in this tensor, the *table*: the result's
element at `i` is `table(indices(i))`. An index that is negative, or at least the table's
size, follows `outOfBounds`:

- `OutOfBounds.Fill(v)` gives `v` (the default is the element type's zero);
- `OutOfBounds.Clamp` gives the nearest end of the table.

There is no policy that fails the run on a stray index: a GPU can't stop a kernel part way,
and `Fill` and `Clamp` behave the same on every executor.

**Shape:** the indices' shape, with the table's element type. The table lies along at most
one dimension, any one; a scalar is a table of one entry. Its size may be a size variable,
and it may be an `Input`, so a rule can be chosen when the program runs. Indices are `U8`,
`I32` or `I64`: floating-point indices don't compile (`No given instance of type
IndexType[F32]`); cast them first.

**Errors**, when the node is built:

- a table along two or more dimensions:
  `gather needs a table along at most one dimension, but its shape is {_X: 3, _Y: 2}`;
- a fill value that isn't valid for the table's element type: `300 is not a valid u8`.

**On the CPU:** a new tensor. The table and the indices are read through views.

**On PJRT:** `gather` from the table, reshaped to one axis, with the indices converted to
`I64` and clamped into range with `clamp`, so the `gather` never reads outside the table.
With a fill value, `compare`s find the indices that were out of range, and a `select` puts
the fill value there.

**Example:** the table holds the squares of 0 to 4, so entry `k` is `k²`.

```scala
val squares = Const.fromArray[I32](Shape(_X := 5))(Array(0, 1, 4, 9, 16))

// picks: U8 [3, 0, 4, 1]
squares.gather(picks)                          // [9, 0, 16, 1]

// positions: U8 [[0, 1, 2], [4, 4, 3]]
squares.gather(positions)                      // [[0, 1, 4], [16, 16, 9]]

// strays: I32 [-1, 2, 5, 9]
squares.gather(strays)                         // [0, 4, 0, 0]       zero, the default
squares.gather(strays, OutOfBounds.Fill(-1))   // [-1, 4, -1, -1]
squares.gather(strays, OutOfBounds.Clamp)      // [0, 4, 16, 16]    entry 0 or entry 4
```

### `compare`

```scala
def compare(op: Comparison, other: Expr[E] | HostOf[E]): Expr[Bool]
def ===(other: Expr[E] | HostOf[E]): Expr[Bool]   // and =!=, <, <=, >, >=
```

**Computes:** whether `this(i) op other(i)` holds, for each index `i`, as a `Bool`. `op` is
`Eq`, `Ne`, `Lt`, `Le`, `Gt` or `Ge`; the operators `===`, `=!=`, `<`, `<=`, `>` and `>=` are
the same comparisons. Integers compare exactly, and `U8` unsigned. Floating point follows IEEE
754: NaN is unequal to everything, itself included, so only `Ne` holds for it, and −0.0
equals 0.0. `Bool` orders `false` before `true`.

`other` is a tensor of the same element type, or a plain value; see
[Plain values in operations](guide.md#plain-values-in-operations).

**Shape:** the operands' shape, which must be the same for both, size variables included.

**Errors:**

- operands of different shapes, when the node is built for numbers and when the program is
  compiled for size variables:
  `compare needs its operands to have the same shape, but the left operand has size 3 along _X and the right operand has 4`;
- a plain value that isn't valid for the element type, when the node is built:
  `300 is not a valid u8`.

**On the CPU:** a new tensor of bytes, 0 or 1, reading its operands through views; a plain
value is a broadcast constant, costing no memory.

**On PJRT:** `compare`, with the comparison type (`FLOAT`, `SIGNED` or `UNSIGNED`) written
out from the element type, so that `U8` and `Bool` compare as unsigned and NaN compares as
IEEE 754 says.

**Example:**

```scala
// v = [1, 5, 3], w = [1, 2, 3]
v === 3            // [false, false, true]
v > 2              // [false, true, true]
v.compare(Le, w)   // [true, false, true]
// F64 f = [NaN, -0.0]
f === f            // [false, true]
```

### `select`

```scala
extension (p: Expr[Bool]) def select[E](onTrue: Expr[E] | HostOf[E], onFalse: Expr[E] | HostOf[E]): Expr[E]
```

**Computes:** `onTrue(i)` where `p(i)` is true, and `onFalse(i)` where it is false: an
element-wise `p ? onTrue : onFalse`. Nested selects choose among more cases:
`(n === 3).select(1, (n === 2).select(grid, 0))` is Life's rule.

Either branch can be a plain value, taking the condition's shape and the other branch's
element type; with two plain values the element type is written, `p.select[U8](1, 0)`. See
[Plain values in operations](guide.md#plain-values-in-operations).

**Shape:** the condition's shape, which both branches must have.

**Errors:** branches of a different shape from the condition, when the node is built for
numbers and when the program is compiled for size variables:
`select needs its operands to have the same shape, but the condition has size 5 along _X and the false operand has 2`;
a plain value that isn't valid for the element type.

**On the CPU:** a new tensor, reading the condition and both branches through views.

**On PJRT:** `select`, with the same three operands.

**Example:**

```scala
// v = [1, 5, 3]
(v > 2).select(v, 0)           // [0, 5, 3]
(v === 3).select[I32](-1, 7)   // [7, 7, -1]
```

### `map`

```scala
def map[A, B, …, R](a: Expr[A], b: Expr[B], …)(formula: (Scalar[A], Scalar[B], …) => Scalar[R]): Expr[R]
```

**Computes:** each element from the operands' elements at the same index, by a formula written
once, for one element: `map(u, prev, lap)((u, p, l) => u * 2.0 - p + l * 0.25)`. The formula is
a function of symbolic [`Scalar`](#the-scalar-function-language)s, one per operand, called once
when the node is built: it builds a tree of scalar operations and computes nothing. A `map`
takes 1 to 10 operands, each with an element type of its own, and its result has the formula's
element type.

A scalar kept in a `val` and used twice is one node of the formula, computed once per
element:

```scala
map(a, b) { (a, b) =>
  val d = a - b
  d * d + d
}
```

**Shape:** operands whose shape has no support are *scalar operands*, such as a loop's time,
and apply to every element. The other operands must all have one shape, which is the result's.
With only scalar operands, the result is a scalar.

**Errors:**

- operands that aren't scalar and have different shapes, when the node is built for numbers
  and when the program is compiled for size variables:
  `map needs its operands to have the same shape, but operand 2 has size 3 along _X and operand 3 has 2`;
- a plain value that isn't valid for its type, when the node is built: `300 is not a valid u8`;
- an operation on a type it isn't defined for, such as `sqrt` of an `I32`, `+` on `Bool`, or
  `+` between an `I32` and an `F32` without a `cast`, doesn't compile.

**On the CPU:** a new tensor, computed in one pass over memory however long the formula: the
operands are read through views, in blocks of 512 elements, with no tensor for any part of
the formula. A `map` over translations of a grid, such as a stencil, reads the grid itself.

**On PJRT:** one StableHLO operation per node of the formula, on tensors of the result's
shape, which XLA fuses into one kernel; a scalar operand is a `broadcast_in_dim`, and a plain
value a scalar `constant` broadcast. Most operations translate directly: `add`, `subtract`,
`multiply`, `negate`, floating-point `divide` and `remainder`, integer `maximum` and
`minimum`, `compare`, `select`, `and`, `or`, `xor`, `not`, `sqrt`, `exponential`, `log`, `sine`,
`cosine`, `tanh` and `floor`. The rest keep this page's semantics with comparisons and
selects:

- integer `/` and `%` divide by 1 wherever the divisor is 0, or the most negative value is
  divided by −1 (which can trap), then select the results above;
- signed `abs` is a `select` of the value and its negation; `U8`'s is the value, and its
  negation `0 - x`;
- floating-point `min` and `max` are written as `reduce`'s `Max` and `Min` are;
- casts are written as the `cast` primitive's;
- `pow` is `power`, with ±1 to an infinite or NaN power selected to NaN, as `StrictMath.pow`
  gives it.

Floating-point functions and fused operations can differ from the CPU executor's results in
their last bits: see [Differences between platforms](guide.md#differences-between-platforms).

**Printing:** `show` and `explain` print a `map` as one node, with the operands named `a`,
`b`, `c`, … in order and the formula as it is written in code. A part used more than once is
written once, as a `let`:

```
%3 = map %0, %1, %2 { a * 2.0 - b + c * 0.25 } : f32{_X: 4}
%4 = map %0, %1 { let s1 = a - b; s1 * s1 + s1 } : f64{_X: 3}
```

**Example:**

```scala
// u = [1, 2, 3, 4], prev = [0, 2, 4, 8] and lap = [4, 0, -4, 8], all F32
map(u, prev, lap)((u, p, l) => u * 2.0 - p + l * 0.25)   // [3, 2, 1, 2]

// x = [-3, -1, 0, 1, 5, 9], an I32 vector
map(x)(a => (a > 0 && a < 6).select(a, -100))           // [-100, -100, -100, 1, 5, -100]
map(x)(a => a / 2 + a % 2)                              // [-2, -1, 0, 1, 3, 5]

// v = [1, 2, 3] and t = 0.5, a scalar, both F32
map(v, t)((x, t) => x + t)                              // [1.5, 2.5, 3.5]
```

#### The scalar-function language

A formula's parameters and everything computed from them are `Scalar`s. Their operations are
methods, so that `import bmaso.tensoralg.*` doesn't bring names such as `min` and `sqrt` into
scope:

| Operation | For | Result |
|---|---|---|
| `a + b`, `a - b`, `a * b`, `-a` | numbers | integers wrap around (`U8` modulo 256); floating point is IEEE 754 |
| `a / b` | numbers | floating point is IEEE 754. Integers truncate towards zero; `x / 0` is −1 for `I32` and `I64` and 255 for `U8`, and the most negative value divided by −1 is itself |
| `a % b` | numbers | the remainder of `/`, with the dividend's sign; `x % 0` is `x` for integers. Floating point is C's `fmod`, NaN for `x % 0` |
| `a.min(b)`, `a.max(b)` | numbers | as `reduce`'s `Max` and `Min`: NaN if either is NaN, and −0.0 is smaller than 0.0 |
| `a.abs` | numbers | integers wrap: the most negative value is its own; floating point clears the sign |
| `a.sqrt`, `a.exp`, `a.log`, `a.sin`, `a.cos`, `a.tanh`, `a.floor`, `a.pow(b)` | `F32`, `F64` | `StrictMath`'s results: `F64` as `StrictMath` gives them, `F32` computed in `F64` and rounded once |
| `a === b`, `a =!= b`, `a < b`, `a <= b`, `a > b`, `a >= b` | every type | a `Bool`, as [`compare`](#compare) gives it: `U8` unsigned, `Bool` with `false` first, floating point IEEE 754 (NaN unequal to everything, −0.0 equal to 0.0) |
| `p && q`, `p \|\| q`, `p ^ q`, `!p` | `Bool` | and, or, exclusive or, not |
| `p.select(x, y)` | a `Bool` condition, branches of any one type | `x` where `p` holds, `y` where it doesn't, as [`select`](#select) |
| `a.cast[T]` | any type to any type | as [`cast`](#cast): integers wrap when narrowed; floating point to integer truncates and saturates, NaN to 0; to `Bool`, whether the value isn't zero |

**Plain values** can be given where a scalar is expected, on the right of an operator and as a
`select`'s branches, as in `u * 2.0`. A plain value is the scalar type's host type, or, for
`F32` and `F64`, any `Double`, `Float` or `Int`, rounded to the type, and for `I64` an `Int`.
It is checked when the formula is built. When a `select`'s true branch is a plain value, its
element type is written: `p.select[F32](0.0, x)`.

The functions are `StrictMath`'s on the CPU executor, so that the reference gives the same
results on every machine and JVM. The PJRT executor's are XLA's, which may differ from them in
the last bits: the guide's [Differences between platforms](guide.md#differences-between-platforms)
gives the bounds measured on each platform.

## Derived operations

A derived operation builds several nodes, and the PJRT executor translates those nodes as
above: there is no `dot_general` or `convolution` in its modules. Where its expansion needs
extra dimensions, it uses *scratch dimensions*: the lowest dimensions that none of its operands use (`_Z` and
`_W` for operands along `_X` and `_Y`).

### `matmul`

```scala
def matmul(b: Expr[E]): Expr[E]
```

**Computes:** the matrix product `a · b`, with rows along `_Y` and columns along `_X`.

**Shape:** `a` is K along `_X` and N along `_Y`; `b` is M along `_X` and K along `_Y`; the
result is M along `_X` and N along `_Y`. Any of them may be size variables.

**Errors**, when the node is built:

- an operand with a dimension other than `_X` and `_Y`:
  `matmul needs matrices along _X and _Y, but the right one has dimension _Z`;
- shared sizes that are different numbers:
  `matmul needs the left matrix's size along _X to equal the right one's along _Y, but they are 2 and 3`.

Different size variables are found when the program is compiled, and reported by the join in
the expansion.

**Expansion:** both matrices are pivoted so the shared dimension lies along `_Z`, broadcast
to the result's size, joined along `_W`, multiplied by reducing `_W` with `Product`, and
summed along `_Z`. On the CPU the pivots, broadcasts and join are views; the products and the
result are new tensors.

**Example:**

```scala
// a = [[0, 1, 2], [3, 4, 5]], b = [[0, 1], [2, 3], [4, 5]]
a.matmul(b)   // [[10, 13], [28, 40]]
```

### `crossCorrelate`

```scala
def crossCorrelate(kernel: Expr[E], anchor: Option[Index] = None, fill: Host = zero): Expr[E]
```

**Computes:** at every index `i` of the input `m`,

    c(i) = Σ over kernel indices j:  m(i + j − anchor) · kernel(j)

with `m` taken as `fill` outside its bounds. The kernel is not flipped (that would be
convolution). Products and sums are in the element type, and the sum is a left fold over the
kernel's indices in layout order.

**Shape:** the input's shape. The kernel's support decides which dimensions are correlated,
so 1-D, 2-D and 3-D kernels work alike; along any other dimension each slice of the input is
correlated separately. The kernel's shape must be concrete, but its values may be an
`Input`'s; the input may have size variables. `anchor` is the kernel index lined up with
each result index: by default the kernel's centre, which needs an odd size along every
dimension.

**Errors**, when the node is built:

- a kernel whose shape involves size variables:
  `crossCorrelate needs a kernel of known size, but its shape is {_X: n}`;
- an even-sized kernel with no anchor:
  `crossCorrelate needs an anchor for a kernel of even size 2 along _X`;
- an anchor outside the kernel: `crossCorrelate's anchor {_X: 2} lies outside the kernel {_X: 2}`.

**Expansion:** one translation of the input per kernel element (the anchor's term is the
input itself), joined along a scratch dimension; the kernel reshaped along that dimension and
broadcast to the input's shape; the two joined along a second scratch dimension, multiplied by
reducing it with `Product`, and summed. On the CPU the translations, joins, reshape and
broadcast are views; the products and the result are new tensors.

**Compared with `reduceWindow`:** `crossCorrelate` weights each window position by its
kernel element and sums; [`reduceWindow`](#reducewindow) combines the window's elements without
weights, with any reduction, `Max` and `Min` included. A 3×3 kernel of ones and a 3×3 `Sum`
window give the same result.

**Example:**

```scala
// [1, 2, 3, 4] with kernel [1, 10, 100]
v.crossCorrelate(k)                              // [210, 321, 432, 43]
v.crossCorrelate(k, anchor = Some(Index.origin)) // [321, 432, 43, 4]

// [[0, 1, 2], [3, 4, 5], [6, 7, 8]] with kernel [[0, 1, 2], [2, 1, 0], [0, 0, 1]]
m.crossCorrelate(k)   // [[4, 6, 4], [12, 23, 15], [17, 33, 27]]
```

## Loops

A loop isn't an operation: it is built from a body and a condition, which are ordinary
expressions of its state, and compiled with `compileLoop` (see
[Loops](guide.md#loops) in the guide). On the PJRT executor, a loop becomes one StableHLO
module whose `@main` takes the state and a count of iterations to run, and returns the new
state, the number of iterations run, and whether the condition holds. Inside it, a
`stablehlo.while` carries an iteration counter, the count, a flag for the condition, and the
state; the body and the condition are private functions, called from its regions with
`func.call`. The condition is computed once before the `while` and once after each
iteration, and the `while` continues while the counter is below the count and the flag is
false.

## Patterns

### Element-wise arithmetic from `join` and `reduce`

Element-wise arithmetic is a [`map`](#map), but sums, products and extremes of tensors of one
type can also be written with the primitives that existed before it: join the tensors along a
new dimension, then reduce that dimension. A `map` computes a whole formula in one pass; each
`join` and `reduce` is a pass of its own.

```scala
// a = [1, 2, 3], b = [4, 5, 6]
a.join(_W, b).reduce(_W)(Product)   // [4, 10, 18]
a.join(_W, b).reduce(_W)(Sum)       // [5, 7, 9]
a.join(_W, b).reduce(_W)(Max)       // [4, 5, 6]
```

### Encode, then look up

`gather` applies any rule to small neighbourhoods, once each neighbourhood is encoded as one
number, and `crossCorrelate` with a weighted kernel does the encoding. One generation of an
elementary cellular automaton gives each cell the code `4·left + 2·centre + right`, from 0 to
7, and looks it up in the rule's table, whose entry `k` is bit `k` of the rule number:

```scala
val rule30 = Const.fromArray[U8](Shape(_X := 8))(Array(0, 1, 1, 1, 1, 0, 0, 0)) // 30 = 0b00011110
val k421   = Const.fromArray[U8](Shape(_X := 3))(Array(4, 2, 1))
val cells  = Const.fromArray[U8](Shape(_X := 5))(Array(0, 0, 1, 0, 0))

val codes = cells.crossCorrelate(k421)   // [0, 1, 2, 4, 0]
rule30.gather(codes)                     // [0, 1, 1, 1, 0]
```

The live cell is the right-hand neighbour of cell 1 (code 1), the centre of cell 2 (code 2)
and the left-hand neighbour of cell 3 (code 4); rule 30's entries 1, 2 and 4 are all 1, so
those three cells are alive in the next generation. [Life](life.md) works the same way in two
dimensions.
