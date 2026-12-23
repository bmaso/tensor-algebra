# Making videos

The examples make videos of their simulations: each snapshot of a simulation's grid is colored
and scaled by a small tensor program, on the same executor as the simulation, and the frames are
piped into `ffmpeg`, which writes an MP4. The tools are in the `examples` subproject, in
package `bmaso.tensoralg.examples.video`; [Life](examples/life.md)'s video is the first to use them.

```
sbt "examples/runMain bmaso.tensoralg.examples.life.LifeVideo --out life.mp4 --stills stills"
```

Contents: [Frames](#frames) · [Colormaps](#colormaps) · [Scaling](#scaling) ·
[Writing a video](#writing-a-video) · [Stills](#stills) · [Installing ffmpeg](#installing-ffmpeg) ·
[The Life video](#the-life-video)

## Frames

A frame is a `U8` tensor of shape `{_X: 3, _Y: width, _Z: height}`: the color channels (red,
green, blue) along `_X`, the image's columns along `_Y` and its rows along `_Z`. `_X` varies
fastest in layout order, so a frame's bytes are red, green and blue for each pixel, row by row:
exactly the `rgb24` format `ffmpeg` reads, with nothing rearranged on the way. `Frames.shape(w,
h)` is a frame's shape.

Fields are 2-D, `{_X: width, _Y: height}`, as Life's grid and the wave's surface are. The
functions in `Frames` return expressions to put in a program, and need fields of numeric sizes:
a frame program is built, and compiled, for one video's size.

## Colormaps

A `Colormap` is 256 colors for the values of a range, from its low end to its high end, and a
color for NaN, magenta by default so that a NaN in a simulation shows. Six come ready:

- `Colormap.diverging`: deep blue through white to deep red, for signed fields such as a wave's
  height; with a range symmetric about 0, 0 is white;
- `Colormap.sequential`: black through deep purple and orange to pale yellow, for magnitudes;
  its brightness rises steadily, so it reads correctly in gray too;
- `Colormap.grayscale`: black to white;
- `Colormap.dolphin`: dark diverging colors from the author's header image, for the wave
  example: calm water (the middle of the range) exactly the header's navy, crests warming
  through plum, magenta, pink and orange to yellow, troughs cooling through indigo and blue to
  cyan, brighter the further from the middle; NaN is bright green, since magenta is a crest
  color here;
- `Colormap.lagoon`: sequential colors from the same header, for one non-negative field such
  as a chemical's concentration: none exactly the header's navy, rising through deep teal, the
  header's teal and aqua to cream for the most, its brightness never falling; NaN magenta;
- `Colormap.twoColor(off, on)`: two colors, for cells that are 0 or 1, such as Life's.

`Colormap.fromPoints(name, 0.0 -> Rgb(…), …, 1.0 -> Rgb(…))` makes another, interpolating in
straight lines between control points from 0.0 to 1.0.

`Frames.colored(field, colormap, lo, hi)` colors an `F32` field: a `map` divides the range
from `lo` to `hi` into the colormap's 256 equal parts and gives each value its part's number,
clamping values outside the range to its ends; three `gather`s look the numbers up in the
colormap's red, green and blue; and a `join` along `_X` makes the frame. The range is fixed,
not taken from each frame's values: colors then mean the same thing in every frame, and a field
that grows or fades is seen to.

`Frames.colored(field, colormap, lo, hi, overlay = Some((mask, color)))` also draws a mask:
every cell where the `Bool` field `mask` is true takes `color`, the wave example's walls in
`Colormap.Wall`, the header's teal. The mask is one more operand of the same `map`, and its color
one more entry in the tables.

`Frames.discrete(cells, colors)` colors a `U8` field whose values are themselves indices into
a few colors, as Life's are.

## Two fields

Some simulations have two fields worth seeing together, such as prey and the predators
chasing them. A `Blend` colors a pair of values: its `base` color where both are at the bottom
of their ranges, `first` where only the first is at the top, `second` where only the second is,
`both` where both are, and mixtures in between, mixed bilinearly, so that one field alone is a
straight ramp and nothing overshoots. `Blend.pursuit` is the author's predator–prey coloring:
the header's navy, prey in a bright teal, predators in `dolphin`'s orange, and cream where both
are dense.

```scala
val frame = Frames.blended(prey, predators, Blend.pursuit, (0.0, 1.0), (0.0, 0.5))
```

`Frames.blended(first, second, blend, firstRange, secondRange)` divides each field's range into
256 levels, as `colored` divides one, and the pair of levels picks one of 65,536 colors from
`blend.table()`, which is computed in plain Scala; a `map` makes the index, and three `gather`s
look it up. Where either field is NaN, the blend's NaN color; an `overlay` draws a mask on top,
as for `colored`. Since the levels are whole numbers rounded as `colored` rounds them, every
executor gives the same bytes.

`ColorCharts`, in the same package, writes draft pictures of `lagoon` and `pursuit`, ramps and
pattern-like test fields, for judging colors before a simulation uses them.

## Scaling

Grids are scaled to a video's size by whole factors, with tensor programs too:

- `Frames.downscale(field, k)` averages each block of `k × k` cells: an 8192 × 8192 grid
  becomes a 1024 × 1024 video with `k = 8`. It is a `reduceWindow` summing `k × k` windows with
  a step of `k`, and a `map` dividing by `k²`.
- `Frames.upscale(field, k)` makes each cell a block of `k × k` pixels: a 512 × 512 Life grid
  becomes a crisp 1024 × 1024 video with `k = 2`. It is a `reshape`, a `broadcast` along two
  new dimensions, and another `reshape`; on the CPU executor, all views.

A size the factor doesn't divide is rejected when the expression is built.

## Writing a video

`Video.resource(path, width, height, settings)` is a cats-effect `Resource`: acquiring it starts
`ffmpeg`, `write(frame)` sends it a frame, and releasing it finishes the file. Released after
an error or a cancellation, it stops `ffmpeg` and deletes the partial file.

```scala
Video.resource[IO](Path.of("out.mp4"), 1024, 1024).use { video =>
  frames.traverse_(video.write)
}
```

`Video.sink(path, width, height, settings)` does the same for an fs2 stream of frames, finishing
the file when the stream ends. Each frame is written before the next is pulled, so a loop's
snapshots, valid only until then, can be colored and passed straight in:

```scala
loop.stream(start, every = 1, maxIterations = Some(599))
  .flatMap(snapshot => Stream.resource(frameProgram.run(snapshot.state)))
  .through(Video.sink[IO](Path.of("out.mp4"), 1024, 1024))
  .compile
  .drain
```

`Video.Settings` has the encoding's settings, each with a default:

| Setting | Default | |
|---|---|---|
| `fps` | 30 | frames per second |
| `crf` | 18 | quality, `ffmpeg`'s constant rate factor: 0 is lossless, 18 visually lossless, and each 6 more halves the file's size |
| `preset` | `medium` | `ffmpeg`'s trade-off between encoding speed and file size, `ultrafast` to `veryslow` |
| `ffmpeg` | `TENSORALG_FFMPEG`, or `ffmpeg` on the `PATH` | the `ffmpeg` to run |

Videos are H.264, in the pixel format every browser and blog platform plays, and they can start
playing before they have all downloaded. That pixel format needs an even width and height: an
odd one is rejected. If `ffmpeg` fails, the exception, a `VideoException`, ends with the last
lines of its error output.

## Stills

`Png.write(frame, path)` writes a frame as a PNG, with the JDK's own image library: no `ffmpeg`
needed.

## Installing ffmpeg

`ffmpeg` is needed only to make videos: the library builds and its tests run without it, the
video tests being skipped. On macOS, `brew install ffmpeg`; on Ubuntu, `sudo apt install
ffmpeg`. CI installs it, and sets `TENSORALG_REQUIRE_FFMPEG`, which makes the video tests fail
rather than skip if it's missing.

## The Life video

`LifeVideo` runs [Life, written naturally](examples/life.md#life-written-naturally), as a loop, colors
each generation with `Colormap.twoColor()`, scales it up, and writes the video:

```
sbt "examples/runMain bmaso.tensoralg.examples.life.LifeVideo --out life.mp4 --stills stills"
```

| Option | Default | |
|---|---|---|
| `--size N` | 512 | the grid's width and height |
| `--scale K` | 2 | each cell's size in pixels |
| `--seconds S`, `--fps F` | 20, 30 | the video's length and frame rate |
| `--generations-per-frame G` | 1 | generations between frames |
| `--seed`, `--density` | 1, 0.3 | the random starting grid |
| `--executor cpu\|pjrt` | `cpu` | `pjrt` uses the plugin `TENSORALG_PJRT_PLUGIN` names |
| `--out FILE` | `life.mp4` | the video |
| `--stills DIR` | none | also write the first and last frames there, as PNGs |
