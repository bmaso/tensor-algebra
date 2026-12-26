# Operations reference

Every operation builds a new node of a program: `grid.translate(…)`, `m.slice(…)`,
`table.gather(…)` are methods on `Expr`, the type of a node, and `map(u, v)(…)` is a function of
its operands. Nothing is computed until an executor runs the program.

Shapes are checked when a node is built, so a mistake is reported where it is written, as an
`IllegalArgumentException`. Checks that depend on the value of a size variable happen when the
program is compiled, and raise a `CompileException` with the same kind of message.

Operations are of three kinds, as the [design principles](design-principles.md) describe:

- **Core operations** define what every program means, and every executor implements them:
  `translate`, `slice`, `broadcast`, `reshape`, `pivot`, `join`, `reduce`, `cast`, `gather`,
  `compare`, `select` and `map`. Each is described below in the same way: what it computes,
  its shape rules, its errors, how the CPU executor stores it, what the PJRT executor translates
  it into, and an example with its result.
- **Composites** are named compositions of core operations, which an executor may implement
  directly: `reduceWindow`, `wrapped` and `crossCorrelate`. Each is described with its *decomposition*, which is its meaning,
  and how each executor implements it.
- **Helpers**, `windows`, `roll` and `matmul`, are library functions built from core
  operations. They add no kind of node: a program's `show` and an executor's `explain` print
  their expansion.

**On PJRT** says which StableHLO operations the PJRT executor writes for each core operation, and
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

Contents: [Core operations](#core-operations): [`translate`](#translate) · [`slice`](#slice) · [`broadcast`](#broadcast) ·
[`reshape`](#reshape) · [`pivot`](#pivot) · [`join`](#join) · [`reduce`](#reduce) ·
[`cast`](#cast) · [`gather`](#gather) · [`compare`](#compare) · [`select`](#select) ·
[`map`](#map) ([blocks](#blocks), [positions](#positions), [the scalar-function language](#the-scalar-function-language)) ·
[Composites](#composites): [`reduceWindow`](#reducewindow) · [`wrapped`](#wrapped) · [`crossCorrelate`](#crosscorrelate) ·
[Helpers](#helpers): [`windows`](#windows) · [`roll`](#roll) · [`matmul`](#matmul) · [Patterns](#patterns)

## Core operations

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
def slice(from: Index, size: Shape, step: Shape = Shape.ones): Expr[E]
```

**Computes:** part of the input starting at `from`, re-based so that its coordinates start
at 0: the result's element at `i` is the input's element at `from + i·step`. With the default
step, 1 along every dimension, that is a contiguous part; with a step of 2 along `_X`, every
other element along `_X`, which subsamples.

**Shape:** `size`, which counts the result's elements. A dimension sliced to size 1 leaves the
support, so one row of a matrix is a tensor along `_X` alone. `size` is a concrete `Shape`.

**Errors:** a slice that doesn't fit inside its input, its last element `from + (size − 1)·step`
beyond the input's size, when the node is built for dimensions of known size and when the
program is compiled for dimensions whose size is a size variable:
`slice from {_X: 3} size {_X: 2} does not fit inside its input, which has size 4 along _X`,
or with a step, `slice from {_X: 1} size {_X: 2, _Y: 4} step {_X: 3} does not fit inside its
input, which has size 4 along _X`. A step is a `Shape`, so it can't be less than 1.

**On the CPU:** a view, costing no memory, of any other view: strides multiplied by the step,
a translation's or join's parts that fall on the step, and a broadcast's repeats sampled for
one period, then repeated. A slice of a translate that stays inside the original input is a
plain view of the input, with no mask.

**On PJRT:** `slice`, with the step as its strides, then a `reshape` if the slice's support is
smaller than its input's.

**Example:**

```scala
// [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]]
m.slice(Index(_X := 1, _Y := 1), Shape(_X := 2, _Y := 2))   // [[5, 6], [9, 10]]
m.slice(Index(_Y := 2), Shape(_X := 4))                      // [8, 9, 10, 11], along _X
m.slice(Index(_X := 1), Shape(_X := 2, _Y := 2), step = Shape(_X := 2, _Y := 2))   // [[1, 3], [9, 11]]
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
def map[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], …, R](x1: O1, x2: O2, …)(
    formula: (ArgOf[O1], ArgOf[O2], …) => Scalar[R] | Block[R]
): Expr[R]
```

**Computes:** each element from the operands' elements at the same index, by a formula written
once, for one element: `map(u, prev, lap)((u, p, l) => u * 2.0 - p + l * 0.25)`. The formula is
a function of symbolic [`Scalar`](#the-scalar-function-language)s, one per operand, called once
when the node is built: it builds a tree of scalar operations and computes nothing. A `map`
takes 1 to 10 operands, each with an element type of its own, and its result has the formula's
element type. An operand can also be a [blocked tensor](#blocks), `x.over(_X, _Y)`, whose
parameter is a small tensor at each position; `ArgOf` gives each parameter's type, a `Scalar`
for a tensor and a `Block` for a blocked one, so the formula is written as a lambda, with no
type annotations. (A function value written elsewhere is passed as a lambda too:
`map(x)(a => f(a))`, so that its parameter types are known.)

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
- casts are written as the `cast` operation's;
- `pow` is `power`, with ±1 to an infinite or NaN power selected to NaN, as `StrictMath.pow`
  gives it.

Floating-point functions and fused operations can differ from the CPU executor's results in
their last bits: see [Differences between platforms](guide.md#differences-between-platforms).

**Printing:** `show` and `explain` print a `map` as one node, with the operands named `a`,
`b`, `c`, … in order and the formula as it is written in code; a blocked operand is printed as
written, `%2 over(_X, _Y)`, and its elements as `a(_U := 1, _V := 1)`. `explain` on the CPU
executor adds how many operands the pass reads. A part used more than once is written once,
as a `let`:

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

#### Blocks

An operand `x.over(dims…)` is *blocked*: the `map` iterates over the dimensions named, and at
each position the formula receives, as a `Block`, the small tensor of `x`'s other dimensions
there. A plain operand is the case where nothing is left over: a single value, a `Scalar`. The
usual blocks are each cell's neighbourhood, from [`windows`](#windows):

```scala
val near = u.windows(Shape(_X := 3, _Y := 3), into = Map(_X -> _U, _Y -> _V))
map(near.over(_X, _Y), prev) { (near, prev) =>
  near(_U := 1, _V := 1) * 2 - prev + near.dot(laplacian) * 0.25
}
```

| Operation | Gives |
|---|---|
| `b(_U := 1, _V := 1)` | the element at that index of the block; a dimension not given is at 0 |
| `b.map(f)` | a block of `f` of each element |
| `b.zip(c)(f)` | a block of `f` of corresponding elements of `b` and `c`, a block or a `Const` of the same shape |
| `b.reduce(dims…)(op)` | a block of the other dimensions, each combining its elements along `dims` by `op` |
| `b.sum`, `b.max`, `b.min` | the elements combined, as a `Scalar` |
| `b.dot(w)` | the sum of the products of corresponding elements of `b` and `w`, a block or a `Const` |
| `b.slice(from, size)` | the part of the block starting at `from` |
| `Block(_U)(x, y, z)` | a block of scalars along one dimension, built inside a formula |
| `Block.tabulate(shape)(f)` | a block of `shape`, each element `f` of its index, built inside a formula |

Folds combine elements in layout order, `_X` fastest, from the left, with the scalar
language's operators, so integer sums wrap, and `max` and `min` treat NaN as they do in
formulas. Numeric folds need numbers: `sum` of a `Bool` block doesn't compile.

**Everything about a block is fixed when the formula is built:** its shape, and every index it
is read at. So each operation unrolls into the formula's scalar operations: `near.dot(laplacian)`
becomes nine products and their sum, the constant's values as literals. When the `map` is built,
each block element the formula uses becomes an operand of its own, the blocked tensor at that
element, and executors see only those operands: an element used twice is read once, and one the
formula doesn't use costs nothing. For a block of `windows`, the operand is the element's
translation itself, so the `map` above reads `u` nine times through views, in one pass.

**Shape:** the dimensions iterated over, and their sizes, are those of the result, and must be
the same for every operand that isn't scalar. A block's own dimensions must have known sizes,
at most 1,024 elements in all.

**Errors,** when the node is built:

- `over needs at least one dimension`;
- an index outside the block: `a block index {_U: 3} lies outside the block {_U: 3, _V: 3}`;
- blocks or constants of different shapes: `zip needs blocks of the same shape, but they are {_U: 3, _V: 3} and {_U: 2}`;
- a slice outside the block: `a block slice from {_U: 2} size {_U: 2} does not fit inside the block {_U: 3, _V: 3}`;
- a block too large: `a block of 2048 elements is too large for a formula (at most 1024): iterate over more of its dimensions`;
- a block of unknown size: `a block's sizes must be known, but operand 1 has size n along _Y`;
- a block of a tensor that isn't joined along the block's dimensions, such as an input, and has
  size variables: `a block of this tensor needs its sizes known, but it has size n along _X`.

**Example:**

```scala
// m = [[0, 1, 2], [10, 11, 12], [20, 21, 22], [30, 31, 32]], an I32 matrix
map(m.over(_Y))(row => row(_X := 2) * 100 + row(_X := 0))   // [200, 1210, 2220, 3230], along _Y
```

#### Several results

```scala
def map2[O1 <: Expr[?] | Blocked[?], …, R](x1: O1, …)(
    formula: (ArgOf[O1], …) => (Scalar[R], Scalar[R])
): (Expr[R], Expr[R])
// map3 and map4 likewise, with 3 and 4 results
```

**Computes:** several results at each element, in one pass. A formula may return a `Block` of
results instead of a scalar, and the result then has the block's dimensions too: at each
position of the dimensions iterated over, its elements along the block's dimensions are the
block's. `map2`, `map3` and `map4` take a formula returning a tuple of 2 to 4 scalars and give
a tuple of tensors, each the shape a scalar formula's result would have. All the results have
the one element type.

```scala
// state: f32{_X: 100000, _W: 3}, a vector (x, y, z) along _W for each of 100,000 points
val next = map(state.over(_X)) { v =>
  val (x, y, z) = (v(_W := 0), v(_W := 1), v(_W := 2))
  Block(_W)(x + dt * σ * (y - x), y + dt * (x * (ρ - z) - y), z + dt * (x * y - β * z))
}
```

Nodes the results share are computed once at each element. `map2` and its siblings are
block-valued `map`s along a scratch dimension, the lowest no operand uses, then a `slice` of
the result for each output.

**Shape:** the dimensions iterated over, with the result block's added. A result block's
dimensions must be new to the `map`: not among those iterated over (a blocked operand's own
dimensions can be used again, as `_W` above). It has at most 64 elements. The sizes of a
`map2`, `map3` or `map4` must be known.

**Errors,** when the node is built:

- a result block along a dimension iterated over: `a map's result block needs dimensions of its own, but _X is one the map iterates over`;
- a result block too large: `a map's result block has at most 64 elements, but this one has 65`;
- `map2`'s sizes not known: `map2 needs its sizes known, but the map has size n along _X`.

**Examples:**

```scala
// u = [5, 6, 7, 8], an F32 vector
map(u)(x => Block(_Y)(x * 2, x + 1))          // along _X and _Y: [10, 12, 14, 16, 6, 7, 8, 9]
val (below, above) = map2(u)(x => (x - 1, x + 1))   // [4, 5, 6, 7] and [6, 7, 8, 9]
```

**On the CPU:** the formulas compiled into one program, each shared node computed once, each
result stored at its own offset of the output; `map2`'s outputs are views of it. **On PJRT:**
each result computed over the shape iterated over, shared nodes once, and the results
concatenated along the block's dimensions. XLA's CPU backend folds `map2`'s slices into the
concatenation and computes each output in a loop of its own, reading every operand: the same
work as separate `map`s.

#### Positions

```scala
def position(d: Dim): Scalar[I32]
```

Inside a formula, `position(_X)` is the current element's index along `_X`, from 0; along a
dimension outside the result's support, it's 0. It replaces coordinate grids: walls, masks,
borders and sources can be computed in the formula, with no memory:

```scala
// u = [5, 6, 7, 8], an F32 vector
map(u)(x => (position(_X) < 2).select[F32](0f, x))   // [0, 0, 7, 8]
```

**Errors:** `position needs a map whose result has a shape; this map's operands are all
scalars`, when the node is built; and, when the program is compiled, a dimension too large for
an `I32`: `position along _X needs a size of at most 2147483647, but the result has 3000000000`.

**On the CPU:** consecutive indices along each row, and the row's coordinate along the other
dimensions. **On PJRT:** `iota` along the dimension's axis, or a constant 0.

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
| `position(d)` | a dimension | an `I32`: the current element's index along `d` (see [Positions](#positions)) |

**Plain values** can be given where a scalar is expected, on the right of an operator and as a
`select`'s branches, as in `u * 2.0`. A plain value is the scalar type's host type, or, for
`F32` and `F64`, any `Double`, `Float` or `Int`, rounded to the type, and for `I64` an `Int`.
It is checked when the formula is built. When a `select`'s true branch is a plain value, its
element type is written: `p.select[F32](0.0, x)`.

The functions are `StrictMath`'s on the CPU executor, so that the reference gives the same
results on every machine and JVM. The PJRT executor's are XLA's, which may differ from them in
the last bits: the guide's [Differences between platforms](guide.md#differences-between-platforms)
gives the bounds measured on each platform.

## Composites

A composite is a named composition of core operations ([design principles](design-principles.md#1-a-small-core-and-named-composites)).
Its meaning is its *decomposition*, shown with each composite below, so its shape rules,
edges and errors are its decomposition's. A program keeps a composite as one node, by its name,
and each executor either implements it directly, where it has something faster, or compiles the
decomposition instead: no executor has to recognize a pattern of core operations. Each direct
implementation is tested against the decomposition, so a composite is never slower than writing
its decomposition yourself.

`show` prints a composite by name, with its parameters. `explain` says whether the executor
implements it directly, or expanded it; then the decomposition's nodes are listed before it.
`program.expandingComposites` (and `loop.expandingComposites`) gives the same program, compiled
with every composite expanded even where the executor implements it directly: the same results,
by the core operations alone. It's for testing, and for measuring whether a direct
implementation is faster on a platform.

### `reduceWindow`

```scala
def reduceWindow(size: Shape, step: Shape = Shape.ones, offset: Option[Offset] = None,
                 fill: Option[Host] = None)(op: Reduction): Expr[E]
```

**Computes:** each element combined with its neighbours in a window: the result's element at
`i` combines, with `op`, the input's elements at `i·step + offset + j` for every index `j` of
the window, in the window's layout order. Positions outside the input read `fill`.

- **The size** gives the window's size along each dimension: any dimensions, in the input's
  support or not.
- **The step** is how far apart successive windows start: 1 by default, a window at every
  element. A step greater than 1 gives one result per window, so a 2 × 2 block sum, with step
  2 and offset 0, is one operation.
- **The offset** is where each window starts relative to its position. By default the window
  is centred, `−(size − 1)/2`, which needs an odd size along every windowed dimension; an
  even-sized window needs one given, as for [`crossCorrelate`](#crosscorrelate). It may lie
  outside the window.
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

**Decomposition:** [`windows`](#windows) with the same size, step, offset and fill, along
scratch dimensions, then [`reduce`](#reduce) over them with `op`.

**Shape:** the input's shape, size variables included, with each stepped dimension's size
`⌈n / step⌉`. A window of size 1 everywhere, with no step, gives the input itself.

**Errors**, when the node is built:

- an even size with no offset: `reduceWindow needs an offset for a window of even size 2 along _X`;
- a fill that isn't valid for the element type: `256 is not a valid u8`;
- `Sum` or `Product` on `Bool`;
- a step with size variables: `reduceWindow with a step needs known sizes, but the tensor has size n along _X`.

**Implemented directly on the CPU:** a new tensor. The window is the input's translation by
each window element's shift, strided by the step, joined along a dimension the input doesn't
use and reduced along it: the translations, strides and join are views of the input, costing no
memory, and `explain` says how many.

**Implemented directly on PJRT:** for a window of up to 32 elements, one `pad` of the input
per window element, shifted by its offset and padded with `fill`, stacked with `concatenate`
and combined with a `reduce` over the stack, then strided by the step with a `slice`: XLA fuses
this into one loop, where it compiles `reduce_window` much more slowly for a CPU. A larger
window is one `reduce_window`, with the step as its strides, padded with `fill` by a `pad` first
when `fill` isn't the reduction's identity or the offset lies outside the window.

**Example:**

```scala
// v = [1, 2, 3, 4]
v.reduceWindow(Shape(_X := 3))(Sum)                                     // [3, 6, 9, 7]
v.reduceWindow(Shape(_X := 3))(Max)                                     // [2, 3, 4, 4]
v.reduceWindow(Shape(_X := 3), fill = Some(100))(Sum)                   // [103, 6, 9, 107]
v.reduceWindow(Shape(_X := 2), offset = Some(Offset.zero))(Sum)         // [3, 5, 7, 4]
v.reduceWindow(Shape(_X := 2), step = Shape(_X := 2), offset = Some(Offset.zero))(Sum)   // [3, 7]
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

### `wrapped`

```scala
def wrapped(before: Offset, after: Offset): Expr[E]
def wrapped(margin: Offset): Expr[E]   // the same margin at both ends
```

**Computes:** the input with a border copied from its opposite edges: along each dimension `d`
that the margins name, `before(d)` more elements at the start and `after(d)` more at the end.
Along `d`, for a size `n`, the result's element at `i` is the input's at `(i − before(d)) mod n`,
every other coordinate unchanged: the border holds what lies beyond each edge on a torus.
Windows and convolutions inside it then see the grid as a torus without wrapping each of their
elements; [`windows`](#windows) with `wrap = true` is built on it.

**Shape:** the input's, with `before(d) + n + after(d)` along each bordered dimension. The
margins are `Offset`s, so a dimension they don't name has no margin.

**Errors,** when the node is built:

- a size variable: `wrapped needs known sizes, but the tensor has size n along _X`;
- a negative margin: `wrapped needs margins of at least 0, but the margin before _X is -1`;
- a margin larger than the size:
  `wrapped's margins can be at most the size along each dimension, but the margin after _X is 5 and the size is 4`.

**Decomposition:** for each bordered dimension in turn, three parts joined along it: a `slice`
of the last `before(d)` elements, the tensor so far, and a `slice` of the first `after(d)`; a
margin of 0 leaves its part out.

**CPU executor:** expands it, into views that cost no memory.

**PJRT executor:** the slices and concatenations, then an `optimization_barrier`, an operation
that returns its operand unchanged but that XLA may not rewrite through. Without it, XLA
rewrites each slice taken of the bordered tensor into a concatenation of slices of its own,
writing several full-size tensors where one will do; with it, the border is built once, and
the slices taken of it fuse into their users. In 3c.1, this took 3b's diffusion step on a torus
from 3.6 times the cost of filling beyond the edges to 1.2 times, on XLA's CPU plugin. A GPU
fuses the border into its readers well without the barrier, and the barrier only stops that, so
on a GPU the executor leaves it out: which it does depends on its
[lowering](platforms.md#lowering-for-the-device).

**Example:**

```scala
// v = [1, 2, 3, 4]
v.wrapped(Offset(_X := 1), Offset(_X := 2))   // [4, 1, 2, 3, 4, 1, 2]
v.wrapped(Offset(_X := 1))                    // [4, 1, 2, 3, 4, 1]
```

### `crossCorrelate`

```scala
def crossCorrelate(kernel: Expr[E], offset: Option[Offset] = None, fill: Host = zero, wrap: Boolean = false): Expr[E]
```

**Computes:** at every index `i` of the input `m`,

    c(i) = Σ over kernel indices j:  m(i + offset + j) · kernel(j)

with `m` taken as `fill` outside its bounds or, with `wrap`, wrapping around its edges as on a
torus. The kernel is not flipped (that would be convolution). Products and sums are in the
element type, and the sum is a left fold over the kernel's indices in layout order.

**Shape:** the input's shape. The kernel's support decides which dimensions are correlated,
so 1-D, 2-D and 3-D kernels work alike; along any other dimension each slice of the input is
correlated separately. The kernel's shape must be concrete, but its values may be an
`Input`'s; without `wrap`, the input may have size variables. `offset` is where the kernel
starts relative to each result index: by default centred, `−(size − 1)/2`, which needs an odd
size along every dimension. It may lie outside the kernel. With `wrap`, the input's sizes must
be known, and the kernel may reach at most the input's size beyond each edge.

**Errors**, when the node is built:

- a kernel whose shape involves size variables:
  `crossCorrelate needs a kernel of known size, but its shape is {_X: n}`;
- an even-sized kernel with no offset:
  `crossCorrelate needs an offset for a kernel of even size 2 along _X`;
- `wrap` with a fill other than the zero: `crossCorrelate wraps around or fills beyond the edges, not both`;
- `wrap` with size variables: `crossCorrelate with wrap needs known sizes, but the tensor has size n along _X`;
- `wrap` with a kernel reaching too far:
  `a kernel that wraps around can reach at most the tensor's size beyond an edge, but along _X it reaches 3 cells and the size is 2`.

**Decomposition:** one translation of the input per kernel element (the term at offset 0, if
any, is the input itself), joined along a scratch dimension; the kernel reshaped along that
dimension and broadcast to the input's shape; the two joined along a second scratch dimension,
multiplied by reducing it with `Product`, and summed. With `wrap`, the same of the input
[`wrapped`](#wrapped) by the kernel's reach before and after each correlated dimension, sliced
back to the input's shape. The decomposition's stack of products has the grid's size once per
kernel element, so a large kernel's needs a lot of memory: 3 GB for a 27 × 27 kernel on a
1024 × 1024 `F32` grid.

**On the CPU:** implemented directly, for every element type, as a sum of weighted views: for
each kernel element in layout order, the input translated (filled beyond the edges) or rolled
(with `wrap`) by its offset, weighted by the kernel's value, read when the program runs, and
added to the result, row by row. That is the decomposition's left fold, so the results are
exactly the decomposition's, with no stack of products in memory.

**On PJRT:** for `F32` and `F64`, a `stablehlo.convolution` at the highest precision of both
operands (`precision_config = [#stablehlo<precision HIGHEST>, …]`, which keeps a TPU from
reducing it): the input arranged with the dimensions the kernel lacks folded into the batch,
the kernel's as the spatial dimensions and one feature; bordered by a `pad` with the fill, or
with `wrap` by copies of its opposite edges behind an `optimization_barrier`; convolved with
no padding of the convolution's own, then sliced where the offset puts the result, and
arranged back. XLA sums in an order of its own, so results agree with the decomposition's to
within rounding. Integer element types are expanded, so they wrap exactly as the
decomposition does. On XLA's CPU plugin, the convolution was faster than the decomposition at
every kernel size measured, from 3 × 3 to 27 × 27, by 7 to 12 times at 27 × 27.

**Compared with `reduceWindow`:** `crossCorrelate` weights each window position by its
kernel element and sums; [`reduceWindow`](#reducewindow) combines the window's elements without
weights, with any reduction, `Max` and `Min` included. A 3×3 kernel of ones and a 3×3 `Sum`
window give the same result.

**Example:**

```scala
// [1, 2, 3, 4] with kernel [1, 10, 100]
v.crossCorrelate(k)                              // [210, 321, 432, 43]
v.crossCorrelate(k, offset = Some(Offset.zero))  // [321, 432, 43, 4]
v.crossCorrelate(k, wrap = true)                 // [214, 321, 432, 143]

// [[0, 1, 2], [3, 4, 5], [6, 7, 8]] with kernel [[0, 1, 2], [2, 1, 0], [0, 0, 1]]
m.crossCorrelate(k)   // [[4, 6, 4], [12, 23, 15], [17, 33, 27]]
```

## Helpers

A helper builds several nodes of core operations, and the executors run those nodes as above:
there is no `dot_general` in the PJRT executor's modules. (`matmul` becomes a composite when
an example needs that native operation.) Where its expansion needs
extra dimensions, it uses *scratch dimensions*: the lowest dimensions that none of its operands use (`_Z` and
`_W` for operands along `_X` and `_Y`).

### `windows`

```scala
def windows(size: Shape, into: Map[Dim, Dim], step: Shape = Shape.ones,
            offset: Option[Offset] = None, fill: Host = zero, wrap: Boolean = false): Expr[E]
```

**Computes:** the input's windows, each window's elements along new dimensions: each
element's neighbourhood, or each tile. Each dimension `d` that `into` maps is *windowed*:

- along `d`, the result has one position per window, `⌈n / step(d)⌉` of them for a size `n`;
- along `into(d)`, it has the window's `size(d)` elements;
- the element at position `p` along `d` and index `j` along `into(d)` is the input's element
  at `p·step(d) + offset(d) + j` along `d`, every other coordinate unchanged, or `fill` where
  that lies outside the input. With `wrap`, that position is taken modulo the size along `d`
  instead, so the windows at one edge reach around to the other, as on a torus.

| Part | Meaning | Default |
|---|---|---|
| size | how many elements a window spans along each windowed dimension | 1 where not given |
| step | how far apart successive windows start | 1: a window at every position |
| offset | where a window starts, relative to its position | centred, −(size − 1)/2, which needs odd sizes |
| fill | the value of elements outside the input | the element type's zero |
| wrap | whether windows wrap around at the edges, instead of reaching beyond them | false |

**Shape:** the input's, with each windowed dimension's size `⌈n / step⌉`, plus each `into`
dimension. A windowed dimension may be outside the input's support.

**Errors,** when the node is built:

- `windows needs at least one windowed dimension in into`;
- a size, step or offset along a dimension `into` doesn't map:
  `windows needs an into dimension for every windowed dimension, but size names _Y, which has none`;
- an `into` dimension the input uses, one that is windowed, or one used twice:
  `windows can't put _X's windows along _Y, which the tensor already uses`;
- an even size without an offset: `windows needs an offset for a window of even size 2 along _X`;
- a step with size variables: `windows with a step needs known sizes, but the tensor has size n along _X`;
- wrapping with size variables:
  `windows that wrap around need known sizes, but the tensor has size n along _X`;
- wrapping with a fill other than zero: `windows can't both wrap around and fill beyond the edges`;
- wrapping, a window reaching further beyond an edge than the tensor's size:
  `windows that wrap around can be at most as wide as the tensor, but along _X the window needs 5 cells beyond an edge and the size is 4`.

**Expansion:** one translation of the input per window element, by `−(offset + j)`; a `slice`
with the step, where a step is greater than 1; and `join`s along the `into` dimensions. When
wrapping, the input is first given a border by [`wrapped`](#wrapped), as wide as the windows
reach beyond each edge, and each window element is a `slice` of that one bordered input. On
the CPU all of it is views, costing no memory; on PJRT, pads, slices and concatenations, which
XLA fuses. As the operand of a [blocked `map`](#blocks), each element used is its own
translation, or slice.

**Example:**

```scala
// v = [1, 2, 3, 4], an I32 vector
v.windows(Shape(_X := 3), into = Map(_X -> _U))
// [[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 0]]: a row per window element, along _U
v.windows(Shape(_X := 2), into = Map(_X -> _U), step = Shape(_X := 2), offset = Some(Offset.zero))
// [[1, 3], [2, 4]]: two tiles, their first elements in the first row
v.windows(Shape(_X := 3), into = Map(_X -> _U), wrap = true)
// [[4, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 1]]: the ends wrap around
```

### `roll`

```scala
def roll(offset: Offset): Expr[E]
```

**Computes:** the input shifted cyclically: the element at `i` is the input's element at
`(i − offset) mod n` along each dimension the offset names, for a size `n` along it. What is
shifted off one end comes back at the other. It is NumPy's and JAX's `roll`.

**Shape:** the input's. Offsets may be negative or larger than the size, and are taken modulo
it, so a multiple of the size leaves the input unchanged. Shifting along a dimension outside
the input's support changes nothing.

**Errors,** when the node is built:

- a size variable: `roll needs known sizes, but the tensor has size n along _X`.

**Expansion:** for each shifted dimension, the input's last `offset mod n` elements and the
rest, two `slice`s, joined back in the other order along it. On the CPU they are views, costing
no memory; on PJRT, slices and a concatenation, which XLA fuses.

**Example:**

```scala
// v = [1, 2, 3, 4]
v.roll(Offset(_X := 1))    // [4, 1, 2, 3]
v.roll(Offset(_X := -1))   // [2, 3, 4, 1]
v.roll(Offset(_X := 6))    // [3, 4, 1, 2]
```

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
type can also be written with the core operations that existed before it: join the tensors along a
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
those three cells are alive in the next generation. [Life](examples/life.md) works the same way in two
dimensions.
