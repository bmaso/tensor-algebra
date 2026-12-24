# Mini-phase 3c roadmap: Lenia

Part of [phase 3](roadmap-phase-3.md). **Goal:** creatures that look alive, as phase 3's third
example: Lenia, a continuous generalization of Conway's Game of Life, whose large, smooth
kernels and smooth growth rule make self-organizing patterns that glide, rotate, pulse and
divide; written with what 3a and 3b built, and asking for three features they found the need
for: large kernels computed as convolutions, wrapping around the grid cheaply, and a `map`
with several outputs.

## The example

Bert Chan's Lenia, published from 2018 (*Lenia: Biology of Artificial Life*, Complex Systems,
2019), replaces each part of Life with something smooth. Each cell holds a value between 0 and
1 rather than 0 or 1; its neighbourhood is a large ring-shaped kernel, 13 or more cells in
radius, weighted by a smooth bump, rather than eight neighbours; and its rule is a smooth
growth function, a bell curve, rather than a table. Each step:

```
U  = K ∗ A                        the kernel's weighted sum of each cell's neighbourhood
A' = clip(A + dt · G(U), 0, 1)    G(u) = 2·exp(−(u − μ)² / 2σ²) − 1
```

Neighbourhoods near the target density `μ` grow, and everything else decays. With the right
`μ`, `σ` and kernel, self-organizing creatures appear; the best known is Orbium, a glider about
20 cells across. Like 3b's example, Lenia lives on a torus.

Three scenarios, each a video:

1. **Orbium:** a single creature gliding across the grid, Lenia's signature picture.
2. **A soup:** a seeded random start that sorts itself into creatures, which move, collide,
   and die out or persist.
3. **Several channels:** two or three fields with kernels between them, each updated from
   shared neighbourhoods by one `map` with several outputs.

## What it asks of tensor-algebra

- **Large kernels as convolutions.** A kernel of radius 13 has 27 × 27 = 729 elements, and
  `crossCorrelate` today makes one shifted copy of the grid per element. It becomes a
  composite: the PJRT executor implements it as StableHLO's `convolution`, and the CPU
  executor computes it directly.
- **Wrapping around cheaply.** 3b found that windows that wrap around, each element a `roll`
  joining slices of the grid, make diffusion 1.7 to 4.8 times as costly through XLA as windows
  filled beyond the edges, on every PJRT platform measured. A helper builds a wrapped border
  once, a halo as wide as the kernel's reach, copied from the opposite edges, and ordinary
  windows or a convolution run inside it; `windows(wrap = true)` is rebuilt on it.
- **A `map` with several outputs.** One `map` producing several fields from shared operands,
  so that a step updating several channels reads each neighbourhood once. 3b found that its
  two `map`s, one per field, cost about the sum of their parts on every CPU and the TPU.
- **`exp` in formulas,** for the growth function and the kernel's bump: already in the scalar
  language.

## Decisions made

| Decision | Outcome |
|---|---|
| Scenarios | Orbium, a soup, and one scenario of several channels |
| The kernel | `crossCorrelate` as a composite, as StableHLO's `convolution` on PJRT and a direct sum on the CPU executor; the FFT, which StableHLO also has, left for a later phase |
| Wrapping | A helper that builds a wrapped border of a given width once, used by the convolution and by a rebuilt `windows(wrap = true)`, and measured against 3b's variants |
| Several outputs | A `map` with several outputs, designed early in 3c in a slice of its own, since it changes `map`'s signature, `show`, `explain` and both executors |
| Orbium's pattern | Copied from Chan's published patterns if their license allows, with the license's notice kept beside it and the page attributing it; otherwise found from seeded random starts |
| Videos | 1024 × 1024 cells at one cell a pixel, as in 3b: Lenia's creatures are 20 to 40 cells across; the timed runs at 8192 × 8192 |
| Precision on the TPU | Settled early: the PJRT lowering asks for full `F32` precision in convolutions, which a TPU otherwise computes in reduced precision on its matrix units, and a test confirms the TPU agrees with the CPU executor |
| Measurements | The same six machines; the kernel computed three ways (windows and a block, `crossCorrelate`'s expansion, the convolution), wrapping with the new border against `roll`, and one `map` per channel against one `map` with several outputs |
| The post kit | Media sized for posts, captions and alt text, and a handoff for the article, as phase 3 decides for every example |

## Slices

To come, once the plan's order is worked out.
