# Measurements

Each example is measured on every machine with the [harness](harness.md), and each has a page
of its own: every machine's tables, what they show, and a comparison across the machines.

- **[Game of Life](measurements/life.md):** phase 2's comparison of the classic and loop
  versions on both executors, which every machine runs first.
- **[The wave example](measurements/waves.md),** from 3a.7: the leapfrog step's three
  stencils, and its energy in `F32` and `F64`.
- **[The reaction–diffusion example](measurements/reaction.md),** from 3b.4: the three
  scenarios, coral's step taken apart, and the cost of wrapping around; then the same entry
  again in 3c.6, after 3c's wrapped border and `map` with several results.
- **[The Lenia example](measurements/lenia.md),** from 3c.6: Orbium's rule and M limus, the
  kernel three ways, wrapping three ways, and channels by one `map` or several.

The machines, the same for every example: an Apple M3 Max under macOS; EC2's c7a.4xlarge
(AMD) and c7i.4xlarge (Intel); Google Cloud's TPU v5e and NVIDIA L4; and an NVIDIA GeForce
RTX 5070 Ti under Windows, through WSL2. [Platforms](platforms.md) says how each is set up.
