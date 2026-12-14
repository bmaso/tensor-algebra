# Tensor Algebra

A Scala 3 library for describing tensor computations as programs, then compiling and running
them on different hardware. A program is an inspectable graph of a few primitive operations,
written once for any problem size; an executor binds the sizes, plans the work and runs it,
inside cats-effect.

**Status:** phase 1 is complete: the program model, nine primitive operations, two derived
ones, a single-threaded CPU executor that every other executor will be checked against, and
Conway's Game of Life as a worked example. A GPU executor comes next.

## Quick start

```scala
import cats.effect.IO
import bmaso.tensoralg.*

val N     = Size("n")                                  // a size known when compiling
val cells = Input[U8]("cells", ShapeExpr(_X := N))

// each cell plus its left-hand neighbour (0 beyond the edge)
val pairs = Program("pairs")(cells) { c =>
  c.join(_Z, c.translate(Offset(_X := 1))).reduce(_Z)(Sum)
}

CpuExecutor.resource[IO].use { executor =>
  executor.compile(pairs, Sizing(N := 4)).flatMap { compiled =>
    HostTensor.fromArray[IO, U8](Shape(_X := 4))(Array(1, 2, 3, 4)).use { in =>
      compiled.run(in).use(out => IO.println(out.toArray.toList))   // List(1, 3, 5, 7)
    }
  }
}
```

`compiled.explain` shows how the compiled program will run, and what it costs:

```
compiled pairs for n = 4, on cpu
  %0 = input "cells" : u8{_X: 4}                    caller's tensor, 4 B
  %1 = translate %0 by {_X: 1} fill 0 : u8{_X: 4}   view of %0, no memory
  %2 = join %0, %1 along _Z : u8{_X: 4, _Z: 2}      view of %0, no memory
  %3 = reduce %2 over _Z with sum : u8{_X: 4}       new tensor per run, 4 B
  out "out0" = %3                                   copied into the output tensor, 4 B
  memory per run: 0 B for constants, 4 B for intermediates, 4 B for outputs (run only)
```

The translate and the join are *views*: they describe where their elements are in the input
instead of copying it. Only the sum is computed into a new tensor.

## Core ideas

- **Every dimension, with defaults.** A tensor has a size in every dimension (`_X`, `_Y`,
  `_Z`, `_W`, `_A`, …), almost all of them 1; an index has a coordinate in every dimension,
  almost all of them 0. A shape's *support* is the dimensions where its size is more than 1,
  its *order* is how many there are, and it is *compact* when they are `_X`, `_Y`, … with no
  gaps. Because unmentioned sizes are 1, a reduced dimension simply drops out of the support,
  and lines up with the original for a later `broadcast`.
  [Shapes and indices](docs/guide.md#shapes-and-indices)
- **Typed elements.** `U8`, `I32`, `I64`, `F32` and `F64`, with the arithmetic a GPU uses:
  integers wrap around, floating point is IEEE 754. [Element types](docs/guide.md#element-types)
- **Programs are data.** Operations build nodes of a graph (`translate`, `slice`, `broadcast`,
  `reshape`, `pivot`, `join`, `reduce`, `cast`, `gather`, and the derived `matmul` and
  `crossCorrelate`), checked as they are written. Building a program computes nothing.
  [Programs](docs/guide.md#programs) · [Operations](docs/operations.md)
- **Sizes come in at compile time.** A program is written against size variables; `compile`
  binds them, checks the sizes, and plans the work. `run` only follows the plan, so a program
  compiled once can run many times. [Compiling and running](docs/guide.md#compiling-and-running)
- **Views cost nothing.** On the CPU, every operation that only rearranges elements is a view
  of other tensors, and `explain` says which nodes take memory.
  [`explain` and memory](docs/guide.md#explain-and-memory)
- **Effects at the edges.** Host tensors and executors are cats-effect `Resource`s; runs are
  effects that can be cancelled, and Life's generations are an fs2 stream.

## Documentation

- [Guide](docs/guide.md): a tour of the API, from shapes to running programs.
- [Operations reference](docs/operations.md): every operation, with its rules, errors and an
  example.
- [Life, step by step](docs/life.md): Conway's Game of Life built from scratch, and its
  performance on a 10,000 × 10,000 grid.
- [Measurements](docs/measurements.md): Life's timings on each executor and machine, and
  [the harness](docs/harness.md) that takes them on a new machine.
- [Phase 1 roadmap](docs/roadmap-phase-1.md): how the library was built, slice by slice, and
  the decisions made along the way.
- Scaladoc: `sbt doc`.

## Building

Requirements:

- **JDK 22 or later.** The library uses the Foreign Function & Memory API, final in JDK 22.
  The build stops with a clear message on an older JDK. CI runs on JDK 25.
- **sbt 2.x.** The exact version is pinned in `project/build.properties`.

The build has two subprojects: `core`, the library, and `examples`, programs built on its
public API.

```
sbt compile     # compile both
sbt test        # run all tests
sbt core/test   # run the library's tests alone
sbt doc         # generate Scaladoc
```

## Direction

Where the project is going, beyond phase 1:

- **More executors.** A GPU executor, checked against the CPU executor's results.
- **A planner**, inside each executor's `compile`: fusing operations, reusing buffers,
  choosing loop orders and tiles, and dividing the work between cores or a GPU's threads.
- **More operations:** `reverse`; `map` and `explode`, with a small scalar-function language
  that every executor can translate (which also brings custom reductions); `scatter`.
- **Larger data**, with tiling within a device, and data that doesn't fit on the device
  streamed from host memory or memory-mapped files.
- **Validation through cellular automata**, such as elementary automata, totalistic rules and
  Life, whose results can be checked exactly.

## History

The 2020 prototype (Scala 2.13, Mill, a Free-monad API and a lazy-view JVM interpreter)
is on `master` and tagged `v0-2020-prototype`. Its design notes and test vectors are in
[`docs/2020-design-notes.md`](docs/2020-design-notes.md) and
[`docs/2020-test-vectors.md`](docs/2020-test-vectors.md).
