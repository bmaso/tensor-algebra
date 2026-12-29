package bmaso.tensoralg.examples.lenia

import bmaso.tensoralg.*
import bmaso.tensoralg.examples.video.{Colormap, Frames, Png, Rgb, Video}
import bmaso.tensoralg.pjrt.PjrtExecutor
import cats.effect.{ExitCode, IO, IOApp, Resource}
import cats.syntax.all.*
import fs2.Stream

import java.nio.file.{Files, Path}
import java.util.Locale

/** Makes a video of one of the Lenia example's scenarios: [[LeniaModel]]'s loop run on either
  * executor, each snapshot made into a frame on the same executor and piped into `ffmpeg` with
  * [[bmaso.tensoralg.examples.video.Video.sink]], the statistics printed as it goes, with the
  * centre of mass and how far it has moved.
  *
  * {{{
  * sbt "examples/runMain bmaso.tensoralg.examples.lenia.LeniaMain --scenario orbium --stills stills"
  * }}}
  *
  * Options: `--scenario orbium|swarm|limus`, required; `--size N`, the grid's width and
  * height in cells, by default the scenario's; `--zoom K`, pixels per cell, by default the
  * scenario's; `--seconds S` (20) and
  * `--fps F` (30); `--steps-per-frame N`, by default the scenario's; `--executor cpu|pjrt`
  * (cpu); `--out FILE` (lenia-<scenario>.mp4); `--stills DIR`, to write a PNG of the frame at
  * `--still-at S` seconds (by default the last), and one of the kernels; `--stats-every N`
  * frames (50).
  */
object LeniaMain extends IOApp:

  /** The video's settings. */
  final case class Options(
      scenario: String = "",
      size: Option[Int] = None,
      zoom: Option[Int] = None,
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

    /** Where the video goes. */
    def output: Path = out.getOrElse(Path.of(s"lenia-$scenario.mp4"))

    /** The frame written as a still. */
    def stillFrame: Long = stillAt.fold(frames - 1L)(s => math.min(frames - 1L, math.round(s * fps)))

  val usage: String =
    s"""usage: LeniaMain --scenario ${Scenarios.names.mkString("|")} [--size N] [--zoom K] [--seconds S]
       |                 [--fps F] [--steps-per-frame N] [--executor cpu|pjrt] [--out FILE]
       |                 [--stills DIR] [--still-at S] [--stats-every N]
       |defaults: the scenario's grid and pixels a cell, 20 seconds at 30 fps, the scenario's steps
       |          per frame, the cpu executor, lenia-<scenario>.mp4, statistics every 50 frames""".stripMargin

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
          case "--size"            => number(flag, value, _.toIntOption, _ >= 32).map(n => o.copy(size = Some(n)))
          case "--zoom"            => number(flag, value, _.toIntOption, _ >= 1).map(n => o.copy(zoom = Some(n)))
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
      else
        val base   = Scenarios.named(o.scenario, Scenarios.defaultSize(o.scenario))
        val pixels = o.size.getOrElse(base.size) * o.zoom.getOrElse(base.zoom)
        if pixels % 2 != 0 then Left(s"the video must have an even size, but it is $pixels pixels") else Right(o)
    }

  /** Makes the video with the options in `args`; exits with code 2 if they're wrong. */
  def run(args: List[String]): IO[ExitCode] =
    parse(args) match
      case Left(problem) => IO.println(problem) >> IO.println(usage).as(ExitCode(2))
      case Right(o) if o.executor == "pjrt" && sys.env.get("TENSORALG_PJRT_PLUGIN").forall(_.trim.isEmpty) =>
        IO.println("--executor pjrt needs TENSORALG_PJRT_PLUGIN set to the path of a PJRT plugin").as(ExitCode(2))
      case Right(o) =>
        val executor: Resource[IO, Executor[IO]] = if o.executor == "pjrt" then PjrtExecutor.fromEnvironment[IO] else CpuExecutor.resource[IO]
        val scenario = Scenarios.named(o.scenario, o.size.getOrElse(Scenarios.defaultSize(o.scenario)))
        val perFrame = o.stepsPerFrame.getOrElse(scenario.stepsPerFrame)
        val pixels   = scenario.size * o.zoom.getOrElse(scenario.zoom)
        for
          _  <- IO.println(
                  s"lenia, ${o.scenario}: a ${scenario.size} × ${scenario.size} torus, $pixels × $pixels pixels, " +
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

  /** One line of statistics: the mass, the range of values, the centre of mass, and with
    * several channels each one's mass. */
  def describe(stats: Array[Double], n: Int): String =
    val (x, y)   = LeniaModel.centre(stats, n)
    val channels = if stats.length > 9 then stats.drop(8).map(m => String.format(Locale.ROOT, "%.2f", m)).mkString(", channels ", ", ", "") else ""
    String.format(Locale.ROOT, "mass %.3f [%.4f, %.4f], centre (%.2f, %.2f)", stats(0), stats(2), stats(3), x, y) + channels

  /** The scenario's kernels as a picture, made on the host: each kernel's values from 0 to its
    * largest through `lagoon`, each cell `zoom × zoom` pixels, in a row of up to 5 per line in
    * the rules' order, each in a square as wide as the largest, on the background. */
  def kernelSheet(scenario: Scenario, zoom: Int): (Int, Int, Array[Byte]) =
    val kernels = scenario.rules.map(_.kernel)
    val cell    = kernels.map(_.side).max * zoom
    val gap     = if kernels.size == 1 then 0 else zoom * 2
    val across  = math.min(5, kernels.size)
    val down    = (kernels.size + across - 1) / across
    val (w, h)  = (across * cell + (across + 1) * gap, down * cell + (down + 1) * gap)
    val image   = new Array[Byte](3 * w * h)
    val colors  = Colormap.lagoon.colors
    def put(x: Int, y: Int, c: Rgb): Unit =
      val k = 3 * (x + w * y)
      image(k) = c.r.toByte; image(k + 1) = c.g.toByte; image(k + 2) = c.b.toByte
    for y <- 0 until h; x <- 0 until w do put(x, y, colors(0))
    kernels.zipWithIndex.foreach { (k, i) =>
      val hi = k.values.max
      val x0 = gap + (i % across) * (cell + gap) + (cell - k.side * zoom) / 2
      val y0 = gap + (i / across) * (cell + gap) + (cell - k.side * zoom) / 2
      for py <- 0 until k.side * zoom; px <- 0 until k.side * zoom do
        val v = k.values(px / zoom + k.side * (py / zoom))
        put(x0 + px, y0 + py, colors(math.min(Colormap.Size - 1, (v / hi * Colormap.Size).toInt)))
    }
    (w, h, image)

  /** Makes the video of `scenario` on `ex`. */
  def make(ex: Executor[IO], o: Options, scenario: Scenario): IO[Unit] =
    val model    = LeniaModel(scenario)
    val n        = scenario.size
    val perFrame = o.stepsPerFrame.getOrElse(scenario.stepsPerFrame)
    val last     = o.frames - 1L
    val a0       = scenario.start.array(n, n, scenario.channels)
    val zoom     = o.zoom.getOrElse(scenario.zoom)
    val writeKernel = o.stills.fold(IO.unit) { dir =>
      val path            = dir.resolve(s"lenia-${o.scenario}-kernel.png")
      val (w, h, image)   = kernelSheet(scenario, if scenario.rules.size == 1 then 16 else 4)
      HostTensor.fromArray[IO, U8](Frames.shape(w, h))(image.map(_ & 0xff)).use { t =>
        IO.blocking(Files.createDirectories(dir)) >> Png.write[IO](t, path) >> IO.println(s"  wrote $path")
      }
    }
    for
      _     <- writeKernel
      loop  <- ex.compileLoop(model.loop, Sizing.empty)
      stats <- ex.compile(model.statistics, Sizing.empty)
      frame <- ex.compile(model.frame(zoom), Sizing.empty)
      start  = (HostTensor.fromArray[IO, F32](model.field)(a0), HostTensor.fromArray[IO, I32](Shape.scalar)(Array(0))).tupled
      _ <- start.use { s0 =>
        var previous: Option[((Double, Double), Long)] = None
        def report(k: Long, state: (HostTensor[F32], HostTensor[I32])): IO[Unit] =
          if k % o.statsEvery != 0 && k != last then IO.unit
          else
            stats.run(state._1).use { s =>
              IO {
                val values = s.toArray
                val c      = LeniaModel.centre(values, n)
                val moved = previous.fold("") { (p, frame) =>
                  val (dx, dy) = LeniaModel.travel(p, c, n)
                  String.format(Locale.ROOT, ", moved %.2f cells in %d steps", math.hypot(dx, dy), (k - frame) * perFrame)
                }
                previous = Some((c, k))
                println(String.format(Locale.ROOT, "  frame %5d, step %7d: ", k, k * perFrame) + describe(values, n) + moved)
              }
            }
        def still(k: Long, image: HostTensor[U8]): IO[Unit] = o.stills match
          case Some(dir) if k == o.stillFrame =>
            val path = dir.resolve(s"lenia-${o.scenario}.png")
            IO.blocking(Files.createDirectories(dir)) >> Png.write[IO](image, path) >> IO.println(s"  wrote $path")
          case _ => IO.unit
        loop
          .stream(s0, perFrame, Some(last * perFrame))
          .zipWithIndex
          .evalTap((snapshot, k) => report(k, snapshot.state))
          .flatMap((snapshot, k) => Stream.resource(frame.run(snapshot.state._1)).evalTap(still(k, _)))
          .through(Video.sink[IO](o.output, n * zoom, n * zoom, Video.Settings(fps = o.fps)))
          .compile
          .drain
      }
    yield ()

end LeniaMain
