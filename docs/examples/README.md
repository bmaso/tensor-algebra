# Examples

Worked examples: complete programs, each explained from the problem to the code, with videos
and timings on every platform. Each mini-phase of [phase 3](../roadmap-phase-3.md) adds one.

[![Life](life/life.png)](life.md)

**[Life, step by step](life.md).** Conway's Game of Life, built from scratch twice: first
with only the core operations, encoding each cell's neighbourhood as a number and looking the
rule up in a table; then written naturally, with a window sum, comparisons and a loop that
keeps the grid on the device. Phase 2's example, and the first measured on every platform.

[![Waves on a pond](wave/wave-double-slit.png)](wave.md)

**[Waves on a pond](wave.md).** Ripples from raindrops, two bobbing points and a double slit,
simulated with the wave equation and turned into videos. Each step is one `map` of a 3 × 3
block, with walls and sources computed from positions, and runs unchanged on CPUs, GPUs and a
TPU. Mini-phase 3a's example.
