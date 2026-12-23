package bmaso.tensoralg.examples.reaction

import bmaso.tensoralg.*
import bmaso.tensoralg.examples.video.{Png, Video}
import bmaso.tensoralg.pjrt.PjrtExecutor
import cats.effect.{ExitCode, IO, IOApp, Resource}
import cats.syntax.all.*
import fs2.Stream

import java.nio.file.{Files, Path}
import java.util.Locale

/** Makes a video of one of the reaction–diffusion example's scenarios: [[ReactionModel]]'s
  * loop run on either executor, each snapshot made into a frame on the same executor and piped
  * into `ffmpeg` with [[bmaso.tensoralg.examples.video.Video.sink]], the statistics printed as
  * it goes.
  *
  * {{{
  * sbt "examples/runMain bmaso.tensoralg.examples.reaction.ReactionMain --scenario coral --stills stills"
  * }}}
  *
  * Options: `--scenario coral`, required; `--size N` (1024), the grid's width and height in
  * cells; `--scale K` (1), cells per pixel; `--seconds S` (20) and `--fps F` (30);
  * `--steps-per-frame N`, by default the scenario's; `--executor cpu|pjrt` (cpu); `--out FILE`
  * (reaction-<scenario>.mp4); `--stills DIR`, to write a PNG of the frame at `--still-at S`
  * seconds (by default the last); `--stats-every N` frames (50).
  */
object ReactionMain extends IOApp:

  /** The video's settings. */
  final case class Options(
      scenario: String = "",
      size: Int = 1024,
      scale: Int = 1,
      seconds: Int = 20,
      fps: Int = 30,
      stepsPerFrame: Option[Int] = None,
      executor: String = "cpu",
      out: Option[Path] = None,
      stills: Option[Path] = None,
      stillAt: Option[Double] = None,
      statsEvery: Int = 50
  ):
    /** The frames in the video. */
    def frames: Int = seconds * fps

    /** The video's width and height, in pixels. */
    def pixels: Int = size / scale

    /** Where the video goes. */
    def output: Path = out.getOrElse(Path.of(s"reaction-$scenario.mp4"))

    /** The frame written as a still. */
    def stillFrame: Long = stillAt.fold(frames - 1L)(s => math.min(frames - 1L, math.round(s * fps)))

  val usage: String =
    s"""usage: ReactionMain --scenario ${Scenarios.names.mkString("|")} [--size N] [--scale K] [--seconds S]
       |                    [--fps F] [--steps-per-frame N] [--executor cpu|pjrt] [--out FILE]
       |                    [--stills DIR] [--still-at S] [--stats-every N]
       |defaults: a 1024 × 1024 grid at 1 cell a pixel, 20 seconds at 30 fps, the scenario's steps
       |          per frame, the cpu executor, reaction-<scenario>.mp4, statistics every 50 frames""".stripMargin

  /** The options in `args`, or a message saying what's wrong with them. */
  def parse(args: List[String]): Either[String, Options] =
    def number[A](flag: String, value: String, read: String => Option[A], ok: A => Boolean): Either[String, A] =
      read(value).filter(ok).toRight(s"$flag needs a valid value, got \"$value\"")
    def loop(rest: List[String], o: Options): Either[String, Options] = rest match
      case Nil => Right(o)
      case flag :: value :: tail =>
        val next: Either[String, Options] = flag match
          case "--scenario" =>
            if Scenarios.names.contains(value) then Right(o.copy(scenario = value))
            else Left(s"--scenario must be one of ${Scenarios.names.mkString(", ")}, got $value")
          case "--size"            => number(flag, value, _.toIntOption, _ >= 32).map(n => o.copy(size = n))
          case "--scale"           => number(flag, value, _.toIntOption, _ >= 1).map(n => o.copy(scale = n))
          case "--seconds"         => number(flag, value, _.toIntOption, _ >= 1).map(n => o.copy(seconds = n))
          case "--fps"             => number(flag, value, _.toIntOption, _ >= 1).map(n => o.copy(fps = n))
          case "--steps-per-frame" => number(flag, value, _.toIntOption, _ >= 1).map(n => o.copy(stepsPerFrame = Some(n)))
          case "--executor" =>
            if Set("cpu", "pjrt")(value) then Right(o.copy(executor = value)) else Left(s"--executor must be cpu or pjrt, got $value")
          case "--out"         => Right(o.copy(out = Some(Path.of(value))))
          case "--stills"      => Right(o.copy(stills = Some(Path.of(value))))
          case "--still-at"    => number(flag, value, _.toDoubleOption, _ >= 0).map(s => o.copy(stillAt = Some(s)))
          case "--stats-every" => number(flag, value, _.toIntOption, _ >= 1).map(n => o.copy(statsEvery = n))
          case _               => Left(s"unknown option $flag")
        next.flatMap(loop(tail, _))
      case flag :: Nil => Left(s"$flag needs a value")
    loop(args, Options()).flatMap { o =>
      if o.scenario.isEmpty then Left("--scenario is required")
      else if o.size % o.scale != 0 then Left(s"--scale ${o.scale} must divide --size ${o.size}")
      else if o.pixels % 2 != 0 then Left(s"the video must have an even size, but ${o.size} / ${o.scale} is ${o.pixels}")
      else Right(o)
    }

  /** Makes the video with the options in `args`; exits with code 2 if they're wrong. */
  def run(args: List[String]): IO[ExitCode] =
    parse(args) match
      case Left(problem) => IO.println(problem) >> IO.println(usage).as(ExitCode(2))
      case Right(o) if o.executor == "pjrt" && sys.env.get("TENSORALG_PJRT_PLUGIN").forall(_.trim.isEmpty) =>
        IO.println("--executor pjrt needs TENSORALG_PJRT_PLUGIN set to the path of a PJRT plugin").as(ExitCode(2))
      case Right(o) =>
        val executor: Resource[IO, Executor[IO]] = if o.executor == "pjrt" then PjrtExecutor.fromEnvironment[IO] else CpuExecutor.resource[IO]
        val scenario = Scenarios.named(o.scenario, o.size)
        val perFrame = o.stepsPerFrame.getOrElse(scenario.picture.stepsPerFrame)
        for
          _  <- IO.println(
                  s"reaction, ${o.scenario} (${scenario.reaction.name}): a ${o.size} × ${o.size} grid, ${o.pixels} × ${o.pixels} pixels, " +
                    s"${o.frames} frames at ${o.fps} fps, $perFrame steps a frame, to ${o.output}"
                )
          t0 <- IO.monotonic
          _  <- executor.use(make(_, o, scenario))
          t1 <- IO.monotonic
          seconds = (t1 - t0).toNanos / 1e9
          _ <- IO.println(String.format(
                 Locale.ROOT, "wrote %s in %.1f s: %.0f steps a second, %.1f frames a second",
                 o.output, seconds, o.frames.toDouble * perFrame / seconds, o.frames / seconds
               ))
        yield ExitCode.Success

  /** One line of statistics: each field's mean, variance, minimum and maximum. */
  def describe(stats: Array[Double]): String =
    def field(name: String, k: Int) =
      String.format(Locale.ROOT, "%s mean %.5f var %.3e [%.4f, %.4f]", name, stats(k), stats(k + 1), stats(k + 2), stats(k + 3))
    s"${field("u", 0)}; ${field("v", 4)}"

  /** Makes the video of `scenario` on `ex`. */
  def make(ex: Executor[IO], o: Options, scenario: Scenario): IO[Unit] =
    val model    = ReactionModel(scenario)
    val perFrame = o.stepsPerFrame.getOrElse(scenario.picture.stepsPerFrame)
    val last     = o.frames - 1L
    val (u0, v0) = scenario.start.arrays(scenario.medium.width, scenario.medium.height)
    for
      loop  <- ex.compileLoop(model.loop, Sizing.empty)
      stats <- ex.compile(model.statistics, Sizing.empty)
      frame <- ex.compile(model.frame(o.scale, scenario.picture.lo, scenario.picture.hi), Sizing.empty)
      start  = (
                 HostTensor.fromArray[IO, F32](model.grid)(u0),
                 HostTensor.fromArray[IO, F32](model.grid)(v0),
                 HostTensor.fromArray[IO, I32](Shape.scalar)(Array(0))
               ).tupled
      _ <- start.use { s0 =>
        def report(k: Long, state: (HostTensor[F32], HostTensor[F32], HostTensor[I32])): IO[Unit] =
          if k % o.statsEvery != 0 && k != last then IO.unit
          else
            stats.run((state._1, state._2)).use { s =>
              IO.println(String.format(Locale.ROOT, "  frame %5d, step %7d: ", k, k * perFrame) + describe(s.toArray))
            }
        def still(k: Long, image: HostTensor[U8]): IO[Unit] = o.stills match
          case Some(dir) if k == o.stillFrame =>
            val path = dir.resolve(s"reaction-${o.scenario}.png")
            IO.blocking(Files.createDirectories(dir)) >> Png.write[IO](image, path) >> IO.println(s"  wrote $path")
          case _ => IO.unit
        loop
          .stream(s0, perFrame, Some(last * perFrame))
          .zipWithIndex
          .evalTap((snapshot, k) => report(k, snapshot.state))
          .flatMap((snapshot, k) => Stream.resource(frame.run((snapshot.state._1, snapshot.state._2))).evalTap(still(k, _)))
          .through(Video.sink[IO](o.output, o.pixels, o.pixels, Video.Settings(fps = o.fps)))
          .compile
          .drain
      }
    yield ()

end ReactionMain
