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

[![Reaction and diffusion](reaction/reaction-spirals.png)](reaction.md)

**[Reaction and diffusion](reaction.md).** Two substances reacting and spreading on a grid that
wraps around: Gray–Scott chemistry growing coral, the same chemistry with its rates varied
across the grid to show all its patterns, and predators chasing prey in spirals. One engine,
with each reaction a pair of formulas plugged in, and each step two `map`s. Mini-phase 3b's
example.

[![Lenia](lenia/lenia-limus.png)](lenia.md)

**[Lenia](lenia.md).** Life made smooth, in which creatures appear that hold their shape and
travel: Orbium, a swarm of them, and M limus, whose three channels are held together by fifteen
kernels. Each step is a large weighted sum for every kernel, and one `map` that writes every
channel. Mini-phase 3c's example.
