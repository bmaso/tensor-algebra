# Lenia: the media

Every picture and video of the [Lenia example](../lenia.md), with its caption and
alt text, for the example's page, the pull request and the posts. Each scenario runs on a grid
that wraps around at its edges, for 20 or 30 seconds at 30 frames a second, in 1024 × 1024
pixels: Orbium and M limus on 256 × 256 cells at 4 pixels a cell, the swarm on 1024 × 1024 at
one pixel a cell.

**Where they live:**
- **The stills**, and the picture of M limus's kernels, are in this folder.
- **Everything else** is in the release
  [`examples-lenia`](https://github.com/bmaso/tensor-algebra/releases/tag/examples-lenia): the
  full videos, the web copies, the highlight clips, the post images and the kernels' pictures.

**How they were made:**
- **The videos and stills:** `LeniaMain` on an M3 Max with the PJRT CPU plugin.
- **Everything else:** [`examples/media/lenia-media.sh`](../../../examples/media/lenia-media.sh),
  from those files.

**Credit:** Orbium and M limus are Bert Chan's creatures, from his
[Lenia](https://github.com/Chakazul/Lenia) repository, used under its MIT license; their cells
and parameters are copied, with the license's notice, in `Orbium.scala` and `Limus.scala`.

Release files download from
`https://github.com/bmaso/tensor-algebra/releases/download/examples-lenia/<file>`. Every web copy
and clip is at CRF 23.

## Orbium

Chan's Orbium unicaudatus, alone on a torus of 256 × 256 cells: a kernel of radius 13, one
ring, stepped 2 steps a frame with dt = 0.1, 1,200 steps in all.

| File | Where | Size |
|---|---|---|
| [`lenia-orbium.png`](lenia-orbium.png) | here | 1024 × 1024, the last frame |
| `lenia-orbium.mp4` | release | 1024 × 1024, 20 s, 190 KB |
| `lenia-orbium-web.mp4` | release | 1024 × 1024, 20 s, CRF 23, 140 KB |
| `lenia-orbium-clip.mp4` | release | 1024 × 1024, 15 s from the start, 110 KB |
| `lenia-orbium-square.png` | release | 1080 × 1080 |
| `lenia-orbium-wide.png` | release | 1200 × 630, rows 0 to 537 |
| `lenia-orbium-kernel.png` | release | 400 × 400, its kernel, a ring |

**Caption:** Orbium, Lenia's best-known creature: a smooth cellular automaton's self-organized
glider, about 20 cells across, crossing a grid that wraps around at its edges.

**Alt text:** A small glowing teal and cream crescent on a dark navy background, its bright
core trailing faint arcs, glides diagonally across the frame and reappears from the opposite
edges.

## The swarm

32 Orbia at seeded random places and orientations on a torus of 1024 × 1024 cells, 2 steps a
frame, 1,800 steps in all: they glide, and where two meet, both usually die.

| File | Where | Size |
|---|---|---|
| [`lenia-swarm.png`](lenia-swarm.png) | here | 1024 × 1024, the last frame |
| `lenia-swarm.mp4` | release | 1024 × 1024, 30 s, 1.1 MB |
| `lenia-swarm-web.mp4` | release | 1024 × 1024, 30 s, CRF 23, 490 KB |
| `lenia-swarm-clip.mp4` | release | 1024 × 1024, 15 s from 10 s, 250 KB |
| `lenia-swarm-square.png` | release | 1080 × 1080 |
| `lenia-swarm-wide.png` | release | 1200 × 630, rows 243 to 780 |
| `lenia-swarm-kernel.png` | release | 400 × 400, the same kernel as Orbium's |

**Caption:** A swarm of 32 Orbia, each gliding its own way across a grid that wraps around:
where two meet, both usually vanish, and the survivors glide on.

**Alt text:** Dozens of small glowing teal crescents scattered over a dark navy field, each
moving in a straight line in one of eight directions; where two touch, they flare and fade,
and fewer remain as the video goes on.

## M limus

Chan's M limus, a creature of three channels and 15 kernels of radius up to 24 cells, on a
torus of 256 × 256 cells, one step a frame with dt = 1, 600 steps in all.

| File | Where | Size |
|---|---|---|
| [`lenia-limus.png`](lenia-limus.png) | here | 1024 × 1024, the last frame |
| `lenia-limus.mp4` | release | 1024 × 1024, 20 s, 490 KB |
| `lenia-limus-web.mp4` | release | 1024 × 1024, 20 s, CRF 23, 300 KB |
| `lenia-limus-clip.mp4` | release | 1024 × 1024, 15 s from the start, 230 KB |
| `lenia-limus-square.png` | release | 1080 × 1080 |
| `lenia-limus-wide.png` | release | 1200 × 630, rows 243 to 780 |
| [`lenia-limus-kernel.png`](lenia-limus-kernel.png) | here and release | 988 × 596, its 15 kernels in Chan's order |

**Caption:** M limus, a Lenia creature of three interacting channels, each shown in its own
color: fifteen ring-shaped kernels hold them together as one body travelling a looping path.

**Alt text:** A rounded blob about 40 cells across, mottled in teal, coral and gold on a dark
navy background, with a dark notch on one side, moves steadily along a curving path across the
frame.
