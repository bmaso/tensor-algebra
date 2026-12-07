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
