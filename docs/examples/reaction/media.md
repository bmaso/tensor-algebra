# Reaction–diffusion: the media

Every picture and video of the [reaction–diffusion example](../../roadmap-phase-3b.md), with
its caption and alt text, for the example's page, the pull request and the posts. All three
scenarios run on a grid of 1024 × 1024 cells that wraps around at its edges, shown at one
cell per pixel, for 20 seconds at 30 frames a second.

**Where they live:**
- **The stills** are in this folder.
- **Everything else** is in the release
  [`examples-reaction`](https://github.com/bmaso/tensor-algebra/releases/tag/examples-reaction):
  the full videos, the web copies, the highlight clips and the post images.

**How they were made:**
- **The videos and the coral and map stills:** `ReactionMain` on an M3 Max with the PJRT CPU
  plugin.
- **Everything else:** [`examples/media/reaction-media.sh`](../../../examples/media/reaction-media.sh),
  from those files. It makes the web copies, the clips, the post images, and the spirals' still
  at 10 seconds.

Release files download from
`https://github.com/bmaso/tensor-algebra/releases/download/examples-reaction/<file>`.

## Coral growth

Gray–Scott with feed 0.0545 and kill 0.062: 64 seeded patches grow into branching stripes that
meet and fill the grid, 14,400 steps in all.

| File | Where | Size |
|---|---|---|
| [`reaction-coral.png`](reaction-coral.png) | here | 1024 × 1024, the last frame |
| `reaction-coral.mp4` | release | 1024 × 1024, 20 s, 6.6 MB |
| `reaction-coral-web.mp4` | release | 1024 × 1024, 20 s, CRF 23, 2.5 MB |
| `reaction-coral-clip.mp4` | release | 1024 × 1024, 15 s from 2 s, 2.1 MB |
| `reaction-coral-square.png` | release | 1080 × 1080 |
| `reaction-coral-wide.png` | release | 1200 × 630, rows 243 to 780 |

**Caption:** Coral growth: two chemicals reacting and spreading turn 64 seeded patches into a
maze of branching stripes.

**Alt text:** A dark navy square filling with glowing teal stripes, about a dozen pixels wide,
that wind and branch like coral or a fingerprint, covering the whole frame.

**Video alt text:** Teal blobs appear on navy, each sprouting stripes that grow outward,
branch, and fold around each other until the stripes meet and the whole square is a maze.

## Pearson's map

Gray–Scott with the kill rate rising from 0.050 at the left to 0.068 at the right, and the feed
from 0.01 at the bottom to 0.07 at the top, from patches seeded densely everywhere, 14,975
steps in all. The grid wraps around, so a thin seam shows along the bottom and right edges,
where the rates jump from one end of their range to the other.

| File | Where | Size |
|---|---|---|
| [`reaction-pearson-map.png`](reaction-pearson-map.png) | here | 1024 × 1024, the last frame |
| `reaction-pearson-map.mp4` | release | 1024 × 1024, 20 s, 7.3 MB |
| `reaction-pearson-map-web.mp4` | release | 1024 × 1024, 20 s, CRF 23, 3.7 MB |
| `reaction-pearson-map-clip.mp4` | release | 1024 × 1024, 15 s from the start, 2.9 MB |
| `reaction-pearson-map-square.png` | release | 1080 × 1080 |
| `reaction-pearson-map-axes.png` | release | 1080 × 1080, with the rates marked |
| `reaction-pearson-map-wide.png` | release | 1200 × 630, rows 300 to 837 |

**Caption:** Pearson's map: one equation, with its two rates varying across the frame, makes
stripes, mazes, spots and calm, each region growing its own pattern.

**Alt text:** A square divided diagonally: a smooth teal glow fills the upper left, plain navy
the lower right, and between them a curved band of teal patterns, long stripes and mazes near
the glow turning into evenly spaced dots towards the navy.

**Alt text, with the rates marked:** The same map in a navy frame, with the kill rate k marked
from 0.050 to 0.065 along the bottom and the feed rate F from 0.01 to 0.07 up the left side.

**Video alt text:** Teal squares scattered across navy grow and merge; the upper left floods
with a smooth glow, the lower right goes dark, and the band between them settles into stripes,
mazes and spots.

## Spirals

Predators invading a grid of prey, with the Rosenzweig–MacArthur model and κ = 2, h = 0.4 and
m = 0.7, from 16 seeded segments, 5,990 steps in all. Prey are teal, predators orange, both
together cream, and neither navy.

| File | Where | Size |
|---|---|---|
| [`reaction-spirals.png`](reaction-spirals.png) | here | 1024 × 1024, at 10 s |
| `reaction-spirals.mp4` | release | 1024 × 1024, 20 s, 19.7 MB |
| `reaction-spirals-web.mp4` | release | 1024 × 1024, 20 s, CRF 27, 9.3 MB |
| `reaction-spirals-clip.mp4` | release | 1024 × 1024, 15 s from the start, 6.2 MB |
| `reaction-spirals-square.png` | release | 1080 × 1080 |
| `reaction-spirals-wide.png` | release | 1200 × 630, rows 243 to 780 |

The web copy needs CRF 27 to stay under 10 MB: its fine, ever-changing detail compresses less
well than the other two.

**Caption:** Predators invade a world of prey: the waves of pursuit they leave behind collide,
curl into spirals, and break up into ever-changing patches.

**Alt text:** A tangle of orange and teal curls on dark navy, like hooks and question marks,
where bands of predators chase bands of prey round in spirals.

**Video alt text:** On a plain teal field, small orange-ringed shapes appear and spread as
expanding rings of stripes; where the rings meet, the stripes break and curl into spirals,
which then dissolve into a restless pattern of orange and teal patches.
