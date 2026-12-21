# Design principles

These are the principles tensor-algebra's API is designed by. Each new operation, type or
executor feature is checked against them, and where a design departs from one, its design
document says why.

The first principle is the one the rest of the API is organized around. The others describe how
the library already works; they are written down here so that they stay true.

## 1. A small core, and named composites

**The core defines meaning.** The core is a small set of operations that compose well: views,
element-wise formulas, reductions, gathers and loops. Every program means exactly what its core
operations say, and the core is what every executor must implement.

**Composites are named compositions of core operations.** A composite such as `reduceWindow`
is written as an ordinary Scala function of core operations, its *decomposition*. But the node
it builds keeps the composite's name and parameters, all the way down to the executor, so:

- **An executor may implement a composite directly,** when it has something faster than the
  decomposition: a kernel of its own, or a native operation such as StableHLO's `reduce_window`,
  `convolution` or `dot_general`. An executor that has nothing better expands the
  decomposition, and runs it like any other program.
- **No executor ever has to recognize a pattern.** Deducing that a tree of core operations is
  "really" a windowed reduction is the job of a theorem prover, fragile and incomplete. An
  executor reads a composite's name instead.
- **A composite's meaning is its decomposition.** Its documentation shows the decomposition, so
  its edges, fills, types and errors are those of the core operations it's made of, and
  nothing is defined twice.
- **Every direct implementation is tested against the decomposition,** on random inputs, on
  every executor that has one: the same differential testing that compares the executors.
- **A composite is never slower than its decomposition,** because the decomposition is what
  an executor falls back to. The executor chooses per composite, and even per case: PJRT
  writes small windows as shifted copies that XLA fuses, and large ones as `reduce_window`,
  because measurements showed each to be faster in its range.

The OpenXLA ecosystem settled on the same design for StableHLO: a `stablehlo.composite`
operation carries a name, attributes and a decomposition into StableHLO's own operations,
which compilers use as a fallback when they have no better implementation.

`reduceWindow` is the first composite. Its decomposition is `windows` along scratch
dimensions, then `reduce` over them. The CPU executor implements it directly by folding views of
its input's translations, and PJRT by shifted copies XLA fuses for small windows and a
`reduce_window` for large ones; `program.expandingComposites` compiles the decomposition
instead, which is how the direct implementations are tested.

**What earns composite status.** A derived operation becomes a composite when at least one of
these holds:

- an executor has, or can be expected to have, a materially faster implementation than the
  decomposition;
- it's a common idiom whose decomposition is easy to get wrong, so that naming it prevents
  mistakes.

**Helpers are the third kind.** A derived operation that meets neither condition is a
*helper*: a plain Scala function that builds its decomposition and leaves no trace of its name
in the program. Helpers are conveniences, and cost nothing to add.

So every operation in the API is one of three kinds, and its documentation says which:

| Kind | What it is | What an executor sees |
|---|---|---|
| Core | A node with its own semantics | The node, which every executor implements |
| Composite | A named composition of core operations | The named node, which it implements directly or expands |
| Helper | A plain function of core operations | Only the core operations |

**How to learn and use the API.** The three kinds give a simple answer to "why learn the basic
operations, when there are simpler and faster functions?":

1. **Learn the core: it's the language of meaning.** Every composite and helper is explained
   in terms of it, so knowing the core is knowing what everything else does.
2. **Use a composite whenever one says what you mean.** It's never slower than writing its
   decomposition yourself, and often much faster.
3. **When nothing fits, write in the core.** The core isn't a lower tier to graduate from: it's
   what you write the moment the problem is your own, such as a stencil with sources and walls,
   or a formula no one has named.

## 2. Programs are data

Operations build nodes of a graph; building a program computes nothing. Programs can be
printed, explained, compiled for different sizes and run many times, by any executor. Element-wise
formulas follow the same rule: a `map`'s lambda builds a formula over symbolic scalars, and runs
on no data.

## 3. Errors where they are written

Shapes and types are checked when a node is built, so a mistake is reported at the line that
made it. Checks that need sizes happen at compile time, with the same kind of message. Every
message says what was wrong and, where it can, what to do instead.

## 4. Every dimension, with defaults

A tensor has a size in every dimension, almost all of them 1, and dimensions are named (`_X`,
`_Y`, …), never positional. Operations say which dimensions they act on, by name, and a
dimension that isn't mentioned keeps its meaning. A reduced dimension drops out of the support
and lines up with the original again for a later `broadcast`.

## 5. Views cost nothing

Operations that only rearrange elements, such as translations, slices, broadcasts, reshapes and
pivots, are views of other tensors on the CPU executor, and translations into StableHLO that
XLA fuses on PJRT. Writing a computation with views should never be a performance mistake.
`explain` shows which nodes take memory.

## 6. Sizes at compile time

A program is written against size variables; compiling binds them, checks the sizes and plans
the work. Running only follows the plan. Anything that depends on sizes, including every
choice an executor makes about how to implement a node, is decided at compile time.

## 7. The hardware's arithmetic

Element types behave as the hardware computes them: integers wrap around, floating point is
IEEE 754, and corner cases follow XLA's semantics, such as integer division by zero, so that
the CPU executor and the accelerators agree. Where platforms legitimately differ, as in the
last bits of `exp` or `sin`, the guide says by how much, and the tests check within those bounds.

## 8. One meaning on every executor

Every program means the same on every executor. The CPU executor is the reference: written for
clarity first, and the model the others are tested against. Every feature is implemented by
both executors, and checked between them, exactly where results are exact, and within the
documented floating-point rules where they're not.

## 9. Effects at the edges

Host tensors, device tensors and executors are cats-effect `Resource`s; runs are effects that
can be cancelled; loops produce fs2 streams. The algebra itself is pure: building and composing
programs has no effects.

## Applying the principles

A new feature's design answers these questions:

- **Core, composite or helper?** If it's core, why can't it be written in the existing core?
  If it's a composite, which executors implement it directly, and why is that faster?
- **What does it mean?** For a composite or helper: its decomposition. For a core operation:
  its semantics, shape rules and errors, written as the operations reference writes them.
- **How does each executor implement it,** and how is each implementation tested against the
  reference?
- **Is it a view?** If it only rearranges elements, it should cost nothing.
- **Where are its errors reported,** and do the messages say what to do?
