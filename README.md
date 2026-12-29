# Tensor Algebra

A Scala 3 library for describing tensor computations as programs, then compiling and running
them on different hardware. A program is an inspectable graph of a small core of operations,
written once for any problem size; an executor binds the sizes, plans the work and runs it,
inside cats-effect.

**Status:** phase 2 is complete, and phase 3, a series of worked examples, is under way, with
its first three complete. There are two executors: a single-threaded
CPU executor, the reference every other result is checked against, and a PJRT executor, which
translates programs to StableHLO and runs them through XLA on CPUs, NVIDIA GPUs and Google
TPUs. Twelve core operations, composites and helpers, among them `map` for element-wise
formulas, with windows and blocks for stencils; loops that keep their state on the device;
and four [worked examples](docs/examples/README.md): Conway's Game of Life, waves on a pond,
reaction and diffusion, and Lenia.

| Platform | PJRT plugin | Tested | Life, loop version, 10,000 × 10,000 | Waves, double slit, 8192 × 8192 | Reaction, coral, 8192 × 8192 | Lenia, M limus, 2048 × 2048 |
|---|---|---|---|---|---|---|
| macOS on Apple silicon | XLA's CPU plugin | every slice, by hand | 13.6 ms per generation (M3 Max) | 17.3 ms per step (M3 Max) | 26.9 ms per step (M3 Max) | 5,252 ms per step (M3 Max) |
| Linux on x86-64 | XLA's CPU plugin | every push, in CI | 7.5 ms (EC2 c7i, Intel) | 29.0 ms (EC2 c7i, Intel) | 89.9 ms (EC2 c7i, Intel) | 3,374 ms (EC2 c7i, Intel) |
| NVIDIA GPUs on Linux | JAX's CUDA plugin | by hand | 1.1 ms (RTX 5070 Ti), 3.5 ms (L4) | 3.01 ms (RTX 5070 Ti), 8.55 ms (L4) | 4.99 ms (RTX 5070 Ti), 14.2 ms (L4) | 70.7 ms (RTX 5070 Ti), 135 ms (L4) |
| Google Cloud TPUs | Google's `libtpu` | by hand | 1.8 ms (TPU v5e) | 6.05 ms (TPU v5e) | 13.3 ms (TPU v5e) | 29,743 ms (TPU v5e) |

Every platform computes the same results, with the few exceptions in
[Differences between platforms](docs/guide.md#differences-between-platforms), and all but the
TPU pass the whole test suite. On the TPU two tests fail: one compiles too many
programs to finish in its 10 minutes, and one finds Lenia's rounding just outside a tolerance
chosen for CPUs.
[Platforms](docs/platforms.md) says how to set each one up, and
[Measurements](docs/measurements.md) has the numbers.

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

### On the PJRT executor

The same program runs unchanged on the PJRT executor, given a plugin. From a checkout,
`pjrt/native/fetch-plugin.sh` downloads and checks the CPU plugin for macOS on Apple silicon
or Linux on x86-64, and prints its path:

```
export TENSORALG_PJRT_PLUGIN="$(pjrt/native/fetch-plugin.sh)"
```

```scala
import bmaso.tensoralg.pjrt.PjrtExecutor

PjrtExecutor.fromEnvironment[IO].use { executor =>
  executor.compile(pairs, Sizing(N := 4)).flatMap { compiled =>
    HostTensor.fromArray[IO, U8](Shape(_X := 4))(Array(1, 2, 3, 4)).use { in =>
      compiled.run(in).use(out => IO.println(out.toArray.toList))   // List(1, 3, 5, 7)
    }
  }
}
```

Here `explain` shows the StableHLO module the program became; XLA compiles it, fusing what it
can. [The PJRT executor](docs/guide.md#the-pjrt-executor) in the guide has more, and
[Platforms](docs/platforms.md) covers the GPU and TPU plugins.

## Core ideas

- **Every dimension, with defaults.** A tensor has a size in every dimension (`_X`, `_Y`,
  `_Z`, `_W`, `_A`, …), almost all of them 1; an index has a coordinate in every dimension,
  almost all of them 0. A shape's *support* is the dimensions where its size is more than 1,
  its *order* is how many there are, and it is *compact* when they are `_X`, `_Y`, … with no
  gaps. Because unmentioned sizes are 1, a reduced dimension simply drops out of the support,
  and lines up with the original for a later `broadcast`.
  [Shapes and indices](docs/guide.md#shapes-and-indices)
- **Typed elements.** `U8`, `I32`, `I64`, `F32`, `F64` and `Bool`, with the arithmetic a GPU
  uses: integers wrap around, floating point is IEEE 754.
  [Element types](docs/guide.md#element-types)
- **Programs are data.** Operations build nodes of a graph (the core operations `translate`,
  `slice`, `broadcast`, `reshape`, `pivot`, `join`, `reduce`, `cast`, `gather`, `compare`,
  `select` and `map`; the composites `reduceWindow`, `wrapped` and `crossCorrelate`, which executors implement
  directly; and the helpers `windows`, `roll` and `matmul`), checked as they are
  written. Building a program computes nothing.
- **Formulas, once per element.** `map(u, prev, lap)((u, p, l) => u * 2.0 - p + l * 0.25)`
  writes element-wise arithmetic as a Scala lambda over symbolic scalars, which builds a
  formula rather than computing; executors translate it, the CPU executor into one pass over
  memory and the PJRT executor into StableHLO that XLA fuses into one kernel. A formula can
  also take a *block*, such as each cell's 3 × 3 neighbourhood from `windows`, and read the
  element's `position`, so a stencil with walls and sources is still one pass.
  [Element-wise formulas](docs/guide.md#element-wise-formulas-with-map) ·
  [Windows, blocks and positions](docs/guide.md#windows-blocks-and-positions) · [Programs](docs/guide.md#programs) ·
  [Operations](docs/operations.md)
- **Sizes come in at compile time.** A program is written against size variables; `compile`
  binds them, checks the sizes, and plans the work. `run` only follows the plan, so a program
  compiled once can run many times. [Compiling and running](docs/guide.md#compiling-and-running)
- **Views cost nothing.** On the CPU executor, every operation that only rearranges elements is
  a view of other tensors, and `explain` says which nodes take memory.
  [`explain` and memory](docs/guide.md#explain-and-memory)
- **Tensors stay on the device.** Device tensors pass from one run to the next without
  copies to the host, and a loop runs its iterations on the device, copying back only the
  snapshots you ask for, as an fs2 stream. [Loops](docs/guide.md#loops)
- **Effects at the edges.** Host tensors, device tensors and executors are cats-effect
  `Resource`s, and runs are effects that can be cancelled.

## Documentation

- [Guide](docs/guide.md): a tour of the API, from shapes to running programs and loops, on
  either executor.
- [Operations reference](docs/operations.md): every operation, with its rules, errors, an
  example, and what the PJRT executor translates it into.
- [Examples](docs/examples/README.md): worked examples, each a complete program explained:
  [Life, step by step](docs/examples/life.md), [waves on a pond](docs/examples/wave.md),
  [reaction and diffusion](docs/examples/reaction.md), and [Lenia](docs/examples/lenia.md).
- [Platforms](docs/platforms.md): the PJRT plugin for each platform, where it comes from and
  what it needs.
- [Making videos](docs/video.md): coloring a simulation's grids with tensor programs, and
  writing them as an MP4 with `ffmpeg`.
- [Measurements](docs/measurements.md): every example's timings on each executor and
  machine, a page each, and [the harness](docs/harness.md) that takes them on a new machine.
- [Design principles](docs/design-principles.md): how the API is designed, above all a small
  core that defines meaning, and named composites that executors may implement directly.
- Roadmaps for [phase 1](docs/roadmap-phase-1.md), [phase 2](docs/roadmap-phase-2.md) and
  [phase 3](docs/roadmap-phase-3.md): how the library was built, slice by slice, and the
  decisions made along the way.
- Scaladoc: `sbt doc`.

## Building

Requirements:

- **JDK 22 or later.** The library uses the Foreign Function & Memory API, final in JDK 22.
  The build stops with a clear message on an older JDK. CI runs on JDK 25.
- **sbt 2.x.** The exact version is pinned in `project/build.properties`.

The build has three subprojects: `core`, the library and its CPU executor; `pjrt`, the PJRT
executor and its bindings to the PJRT C API; and `examples`, programs built on their public
APIs, Life among them.

```
sbt compile     # compile all three
sbt test        # run all tests; the PJRT suites are skipped without a plugin
sbt core/test   # run the library's tests alone
sbt doc         # generate Scaladoc
sbt stage       # build the harness bundle (docs/harness.md)
```

To run the PJRT suites too, point them at a plugin:

```
TENSORALG_PJRT_PLUGIN="$(pjrt/native/fetch-plugin.sh)" sbt test
```

With `TENSORALG_REQUIRE_PLUGIN=1` set, as in CI, a missing plugin fails them rather than
skipping them. Building a plugin from XLA's sources, and the details of the bindings, are in
[`pjrt/native/README.md`](pjrt/native/README.md).

## Direction

Where the project could go after phase 2:

- **More operations:** `reverse`; `explode`; custom reductions, with combining functions in
  the scalar-function language; `scatter`; `if` and `case`; and composites that lower to native operations, such as `matmul` to
  `dot_general`.
- **More of the hardware:** several devices at once, and sharding a program across them;
  more element types, such as `BF16` and `I8`, which GPUs and TPUs are built around.
- **A planner for the CPU executor:** fusing operations, reusing buffers, choosing loop
  orders and tiles, and dividing the work between cores. On the PJRT executor, XLA already
  does this.
- **Larger data**, streamed from host memory or memory-mapped files when it doesn't fit on
  the device.
- **Validation through cellular automata**, such as elementary automata, totalistic rules and
  Life, whose results can be checked exactly.

## History

The 2020 prototype (Scala 2.13, Mill, a Free-monad API and a lazy-view JVM interpreter)
is on `master` and tagged `v0-2020-prototype`. Its design notes and test vectors are in
[`docs/2020-design-notes.md`](docs/2020-design-notes.md) and
[`docs/2020-test-vectors.md`](docs/2020-test-vectors.md).

## License

Copyright © 2020–2026 Brian Maso.

tensor-algebra is free software: you can redistribute it and change it under the terms of the
[GNU Affero General Public License, version 3](LICENSE) (`AGPL-3.0-only`), as published by the
Free Software Foundation. It comes with no warranty. In short:

- **Copies you distribute,** changed or not, must carry the same license and their source
  code.
- **Programs that include the library,** when distributed, must be released under the same
  license as a whole.
- **A changed version offered over a network,** as a service, must offer its users its source
  code too.

The license's text decides; this summary doesn't.
