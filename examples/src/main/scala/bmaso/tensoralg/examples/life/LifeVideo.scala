package bmaso.tensoralg.examples.life

import bmaso.tensoralg.*
import bmaso.tensoralg.examples.video.{Colormap, Frames, Png, Video}
import bmaso.tensoralg.pjrt.PjrtExecutor
import cats.effect.{ExitCode, IO, IOApp, Resource}
import fs2.Stream

import java.nio.file.{Files, Path}
import java.util.Locale

/** Makes a video of Life on a random grid: the natural version, [[LifeLoop]], run as a loop on
  * either executor, each snapshot colored with [[bmaso.tensoralg.examples.video.Colormap.twoColor]] and scaled up by a frame
  * program on the same executor, and piped into `ffmpeg` with [[bmaso.tensoralg.examples.video.Video.sink]].
  *
  * {{{
  * sbt "examples/runMain bmaso.tensoralg.examples.life.LifeVideo --out life.mp4 --stills stills"
  * }}}
  *
  * Options: `--size N` (512), the grid's width and height; `--scale K` (2), each cell's size
  * in pixels; `--seconds S` (20) and `--fps F` (30); `--generations-per-frame G` (1); `--seed`
  * (1) and `--density` (0.3) of the random start; `--executor cpu|pjrt` (cpu); `--out FILE`
  * (life.mp4); `--stills DIR`, to write the first and last frames as PNGs.
  */
object LifeVideo extends IOApp:

  /** The video's settings. */
  final case class Options(
      size: Int = 512,
      scale: Int = 2,
      seconds: Int = 20,
      fps: Int = 30,
      perFrame: Int = 1,
      seed: Long = 1L,
      density: Double = 0.3,
      executor: String = "cpu",
      out: Path = Path.of("life.mp4"),
      stills: Option[Path] = None
  ):
    /** The frames in the video. */
    def frames: Int = seconds * fps

    /** The video's width and height, in pixels. */
    def pixels: Int = size * scale

  val usage: String =
    """usage: LifeVideo [--size N] [--scale K] [--seconds S] [--fps F] [--generations-per-frame G]
      |                 [--seed N] [--density D] [--executor cpu|pjrt] [--out FILE] [--stills DIR]
      |defaults: a 512 × 512 grid at 2 pixels a cell, 20 seconds at 30 fps, a generation a frame,
      |          seed 1, density 0.3, the cpu executor, life.mp4""".stripMargin

  /** The options in `args`, or a message saying what's wrong with them. */
  def parse(args: List[String]): Either[String, Options] =
    def number[A](flag: String, value: String, read: String => Option[A], ok: A => Boolean): Either[String, A] =
      read(value).filter(ok).toRight(s"$flag needs a valid value, got \"$value\"")
    def loop(rest: List[String], o: Options): Either[String, Options] = rest match
      case Nil => Right(o)
      case flag :: value :: tail =>
        val next: Either[String, Options] = flag match
          case "--size"                  => number(flag, value, _.toIntOption, _ >= 1).map(n => o.copy(size = n))
          case "--scale"                 => number(flag, value, _.toIntOption, _ >= 1).map(n => o.copy(scale = n))
          case "--seconds"               => number(flag, value, _.toIntOption, _ >= 1).map(n => o.copy(seconds = n))
          case "--fps"                   => number(flag, value, _.toIntOption, _ >= 1).map(n => o.copy(fps = n))
          case "--generations-per-frame" => number(flag, value, _.toIntOption, _ >= 1).map(n => o.copy(perFrame = n))
          case "--seed"                  => number(flag, value, _.toLongOption, _ => true).map(n => o.copy(seed = n))
          case "--density"               => number(flag, value, _.toDoubleOption, d => d >= 0 && d <= 1).map(d => o.copy(density = d))
          case "--executor" =>
            if Set("cpu", "pjrt")(value) then Right(o.copy(executor = value)) else Left(s"--executor must be cpu or pjrt, got $value")
          case "--out"    => Right(o.copy(out = Path.of(value)))
          case "--stills" => Right(o.copy(stills = Some(Path.of(value))))
          case _          => Left(s"unknown option $flag")
        next.flatMap(loop(tail, _))
      case flag :: Nil => Left(s"$flag needs a value")
    loop(args, Options()).flatMap { o =>
      if o.pixels % 2 != 0 then Left(s"the video must have an even size, but $o.size × ${o.scale} is ${o.pixels}") else Right(o)
    }

  /** Makes the video with the options in `args`; exits with code 2 if they're wrong. */
  def run(args: List[String]): IO[ExitCode] =
    parse(args) match
      case Left(problem) => IO.println(problem) >> IO.println(usage).as(ExitCode(2))
      case Right(o) if o.executor == "pjrt" && sys.env.get("TENSORALG_PJRT_PLUGIN").forall(_.trim.isEmpty) =>
        IO.println("--executor pjrt needs TENSORALG_PJRT_PLUGIN set to the path of a PJRT plugin").as(ExitCode(2))
      case Right(o) =>
        val executor: Resource[IO, Executor[IO]] = if o.executor == "pjrt" then PjrtExecutor.fromEnvironment[IO] else CpuExecutor.resource[IO]
        for
          _       <- IO.println(s"Life, ${o.size} × ${o.size} at ${o.scale} pixels a cell: ${o.frames} frames at ${o.fps} fps, to ${o.out}")
          t0      <- IO.monotonic
          _       <- executor.use(make(_, o))
          t1      <- IO.monotonic
          seconds  = (t1 - t0).toNanos / 1e9
          _       <- IO.println(String.format(Locale.ROOT, "wrote %s in %.1f s: %.1f frames a second", o.out, seconds, o.frames / seconds))
        yield ExitCode.Success

  /** Makes the video on `ex`. */
  def make(ex: Executor[IO], o: Options): IO[Unit] =
    val grid   = Shape(_X := o.size, _Y := o.size)
    val sizing = Sizing(Life.Width := o.size, Life.Height := o.size)
    val colors = Colormap.twoColor()
    val frameProgram = Program("frame")(Input[U8]("cells", grid))(cells => Frames.discrete(Frames.upscale(cells, o.scale), colors))
    val last = o.frames - 1
    def still(k: Long, frame: HostTensor[U8]): IO[Unit] = o.stills match
      case Some(dir) if k == 0 || k == last =>
        val path = dir.resolve(if k == 0 then "first.png" else "last.png")
        IO.blocking(Files.createDirectories(dir)) >> Png.write[IO](frame, path) >> IO.println(s"  wrote $path")
      case _ => IO.unit
    for
      loop  <- ex.compileLoop(LifeLoop.loop, sizing)
      frame <- ex.compile(frameProgram, Sizing.empty)
      start  = Grid.random(o.size, o.size, o.seed, o.density)
      _ <- HostTensor.fromBytes[IO](grid)(start).use { cells =>
        loop
          .stream(cells, o.perFrame, Some(last.toLong * o.perFrame))
          .zipWithIndex
          .flatMap((snapshot, k) => Stream.resource(frame.run(snapshot.state)).evalTap(still(k, _)))
          .through(Video.sink[IO](o.out, o.pixels, o.pixels, Video.Settings(fps = o.fps)))
          .compile
          .drain
      }
    yield ()

end LifeVideo
