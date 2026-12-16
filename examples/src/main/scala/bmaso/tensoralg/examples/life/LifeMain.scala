package bmaso.tensoralg.examples.life

import bmaso.tensoralg.*
import bmaso.tensoralg.examples.harness.FlatJson
import bmaso.tensoralg.pjrt.PjrtExecutor
import cats.effect.{ExitCode, IO, IOApp, Resource}
import fs2.Stream
import fs2.io.file.Path

import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Path as JPath}
import java.security.MessageDigest
import scala.concurrent.duration.*

/** Runs Life on a random grid, printing the compiled program, the time generations take, and
  * the snapshot images written.
  *
  * {{{
  * sbt "examples/runMain bmaso.tensoralg.examples.life.LifeMain --size 10000 --generations 100 --every 25"
  * }}}
  *
  * With `--executor pjrt`, Life runs on the PJRT executor, through the plugin named by the
  * `TENSORALG_PJRT_PLUGIN` environment variable. With `--program loop`, it runs
  * [[LifeLoop]], the natural version, as a loop, instead of phase 1's [[Life.program]]; a
  * loop's generations are timed per interval between snapshots, not one by one.
  */
object LifeMain extends IOApp:

  /** A run's settings: the grid's size, how many generations to compute, how often to take a
    * snapshot, the random grid's seed and density (the share of live cells), where to write
    * the snapshots, the executor to run on (`cpu` or `pjrt`), the program (`classic` or
    * `loop`), how many untimed generations to run first, whether to print a hash of the final
    * grid, and a file to write the run's numbers to, as JSON. */
  final case class Options(
      width: Int = 1000,
      height: Int = 1000,
      generations: Int = 100,
      every: Int = 25,
      seed: Long = 1L,
      density: Double = 0.3,
      out: Path = Path("snapshots"),
      executor: String = "cpu",
      program: String = "classic",
      warmup: Int = 0,
      hash: Boolean = false,
      json: Option[JPath] = None
  )

  /** How to call `LifeMain`, printed when its options are wrong. */
  val usage: String =
    """usage: LifeMain [--size N | --width W --height H] [--generations N] [--every N]
      |                [--seed N] [--density D] [--out DIR] [--executor cpu|pjrt]
      |                [--program classic|loop] [--warmup N] [--hash] [--json FILE]
      |defaults: 1000 × 1000, 100 generations, a snapshot every 25, seed 1, density 0.3, out snapshots,
      |          the cpu executor, the classic program, no warm-up""".stripMargin

  /** The options in `args`, or a message saying what's wrong with them. */
  def parse(args: List[String]): Either[String, Options] =
    def number[A](flag: String, value: String, read: String => Option[A], ok: A => Boolean): Either[String, A] =
      read(value).filter(ok).toRight(s"$flag needs a valid value, got \"$value\"")
    def choice(flag: String, value: String, choices: Set[String]): Either[String, String] =
      if choices(value) then Right(value) else Left(s"$flag must be ${choices.toList.sorted.mkString(" or ")}, got $value")
    def loop(rest: List[String], o: Options): Either[String, Options] = rest match
      case Nil               => Right(o)
      case "--hash" :: tail  => loop(tail, o.copy(hash = true))
      case flag :: value :: tail =>
        val next: Either[String, Options] = flag match
          case "--size"        => number(flag, value, _.toIntOption, _ >= 1).map(n => o.copy(width = n, height = n))
          case "--width"       => number(flag, value, _.toIntOption, _ >= 1).map(n => o.copy(width = n))
          case "--height"      => number(flag, value, _.toIntOption, _ >= 1).map(n => o.copy(height = n))
          case "--generations" => number(flag, value, _.toIntOption, _ >= 0).map(n => o.copy(generations = n))
          case "--every"       => number(flag, value, _.toIntOption, _ >= 1).map(n => o.copy(every = n))
          case "--seed"        => number(flag, value, _.toLongOption, _ => true).map(n => o.copy(seed = n))
          case "--density"     => number(flag, value, _.toDoubleOption, d => d >= 0 && d <= 1).map(d => o.copy(density = d))
          case "--out"         => Right(o.copy(out = Path(value)))
          case "--executor"    => choice(flag, value, Set("cpu", "pjrt")).map(v => o.copy(executor = v))
          case "--program"     => choice(flag, value, Set("classic", "loop")).map(v => o.copy(program = v))
          case "--warmup"      => number(flag, value, _.toIntOption, _ >= 0).map(n => o.copy(warmup = n))
          case "--json"        => Right(o.copy(json = Some(JPath.of(value))))
          case _               => Left(s"unknown option $flag")
        next.flatMap(loop(tail, _))
      case flag :: Nil => Left(s"$flag needs a value")
    loop(args, Options())

  /** The first 16 hex digits of the SHA-256 of `cells`: enough to tell two grids apart. */
  def hash(cells: Array[Byte]): String =
    MessageDigest.getInstance("SHA-256").digest(cells).take(8).map(b => f"${b & 0xff}%02x").mkString

  /** Runs Life with the options in `args`; exits with code 2 if they're wrong. */
  def run(args: List[String]): IO[ExitCode] =
    parse(args) match
      case Left(problem) => IO.println(problem) >> IO.println(usage).as(ExitCode(2))
      case Right(o) if o.executor == "pjrt" && sys.env.get("TENSORALG_PJRT_PLUGIN").forall(_.trim.isEmpty) =>
        IO.println("--executor pjrt needs TENSORALG_PJRT_PLUGIN set to the path of a PJRT plugin").as(ExitCode(2))
      case Right(o) => simulate(o).as(ExitCode.Success)

  private def millis(d: FiniteDuration): String = f"${d.toNanos / 1e6}%.1f ms"

  // `fa`, and how long it took.
  private def timed[A](fa: IO[A]): IO[(A, FiniteDuration)] =
    for
      t0 <- IO.monotonic
      a  <- fa
      t1 <- IO.monotonic
    yield (a, t1 - t0)

  private def write(o: Options, snapshot: Option[Snapshot]): IO[Unit] =
    Stream.emits(snapshot.toList).through(Pbm.write[IO](o.out)).evalMap(path => IO.println(s"  wrote $path")).compile.drain

  private def warmupLine(n: Int, total: FiniteDuration): IO[Unit] =
    if n == 0 then IO.unit
    else IO.println(s"warm-up: $n generation${if n == 1 then "" else "s"}, ${millis(total / n.toLong)} per generation")

  /** A run's numbers: the compile time, the warm-up's and the timed run's total times, and
    * the timed run's last snapshot. */
  final case class Stats(
      compile: FiniteDuration,
      warmup: FiniteDuration,
      total: FiniteDuration,
      last: Option[Snapshot],
      executor: String = ""
  )

  private def ms(d: FiniteDuration): Double = d.toNanos / 1e6

  /** The run's numbers as a flat JSON object, as `--json` writes them. */
  def json(o: Options, stats: Stats): String =
    def perGeneration(total: FiniteDuration, n: Int) = if n == 0 then None else Some(ms(total) / n)
    FlatJson.render(
      FlatJson.Obj(
        "executor"                 -> o.executor,
        "executor_description"     -> Option(stats.executor).filter(_.nonEmpty),
        "program"                  -> o.program,
        "width"                    -> o.width,
        "height"                   -> o.height,
        "generations"              -> o.generations,
        "every"                    -> o.every,
        "warmup"                   -> o.warmup,
        "seed"                     -> o.seed,
        "density"                  -> o.density,
        "compile_ms"               -> ms(stats.compile),
        "warmup_ms_per_generation" -> perGeneration(stats.warmup, o.warmup),
        "steady_ms_per_generation" -> perGeneration(stats.total, o.generations),
        "hash"                     -> stats.last.map(s => hash(s.cells))
      )
    )

  private def summary(o: Options, stats: Stats): IO[Unit] =
    val average =
      if o.generations == 0 then IO.unit
      else
        IO.println(
          s"${o.generations} generations in ${millis(stats.total)}, ${millis(stats.total / o.generations.toLong)} per generation on average, " +
            s"on the ${o.executor} executor, ${o.program} program"
        )
    val hashLine = if o.hash then IO.println(s"final grid: ${stats.last.fold("none")(s => hash(s.cells))}") else IO.unit
    val write = o.json.fold(IO.unit) { file =>
      IO.blocking {
        Option(file.toAbsolutePath.getParent).foreach(Files.createDirectories(_))
        Files.writeString(file, json(o, stats) + "\n", StandardCharsets.UTF_8)
      }.void
    }
    average >> hashLine >> write

  private def simulate(o: Options): IO[Unit] =
    val executor: Resource[IO, Executor[IO]] =
      if o.executor == "pjrt" then PjrtExecutor.fromEnvironment[IO] else CpuExecutor.resource[IO]
    for
      _     <- IO.println(s"Life on ${o.width} × ${o.height}: ${o.generations} generations, a snapshot every ${o.every}")
      start <- IO(Grid.random(o.width, o.height, o.seed, o.density))
      stats <- executor.use { ex =>
        (if o.program == "loop" then runLoop(ex, o, start) else runClassic(ex, o, start)).map(_.copy(executor = ex.toString))
      }
      _     <- summary(o, stats)
    yield ()

  private def runClassic(ex: Executor[IO], o: Options, start: Array[Byte]): IO[Stats] =
    val sizing = Sizing(Life.Width := o.width, Life.Height := o.height)
    for
      timedCompile <- timed(ex.compile(Life.program, sizing))
      compiled      = timedCompile._1
      _            <- IO.println(compiled.explain) >> IO.println(s"compiled in ${millis(timedCompile._2)}")
      warm <- LifeSimulation.stepsOf[IO](compiled, o.width, o.height, start, o.every).take(o.warmup.toLong + 1).map(_.elapsed).compile.toList
      warmTotal = warm.foldLeft(Duration.Zero)(_ + _)
      _    <- warmupLine(o.warmup, warmTotal)
      steps <- LifeSimulation
        .stepsOf[IO](compiled, o.width, o.height, start, o.every, alsoAt = Some(o.generations.toLong))
        .take(o.generations.toLong + 1)
        .evalMap { s =>
          val report = if s.generation == 0 then IO.unit else IO.println(s"generation ${s.generation}: ${millis(s.elapsed)}")
          (report >> write(o, s.snapshot)).as((s.elapsed, s.snapshot))
        }
        .compile
        .toList
    yield Stats(timedCompile._2, warmTotal, steps.map(_._1).foldLeft(Duration.Zero)(_ + _), steps.flatMap(_._2).lastOption)

  private def runLoop(ex: Executor[IO], o: Options, start: Array[Byte]): IO[Stats] =
    val sizing = Sizing(Life.Width := o.width, Life.Height := o.height)
    val shape  = Shape(_X := o.width, _Y := o.height)
    for
      timedCompile <- timed(ex.compileLoop(LifeLoop.loop, sizing))
      compiled      = timedCompile._1
      _            <- IO.println(compiled.explain) >> IO.println(s"compiled in ${millis(timedCompile._2)}")
      result <- HostTensor.fromBytes[IO](shape)(start).use { t =>
        for
          warm <- LifeSimulation.intervals[IO](compiled, t, o.width, o.height, math.max(o.warmup, 1), o.warmup.toLong).map(_.elapsed).compile.toList
          warmTotal = warm.foldLeft(Duration.Zero)(_ + _)
          _    <- warmupLine(o.warmup, warmTotal)
          run <- LifeSimulation
            .intervals[IO](compiled, t, o.width, o.height, o.every, o.generations.toLong)
            .evalMap { i =>
              val count  = i.last - i.first + 1
              val report =
                if i.last == 0 then IO.unit
                else IO.println(s"generations ${i.first}–${i.last}: ${millis(i.elapsed / count)} per generation")
              (report >> write(o, Some(i.snapshot))).as((i.elapsed, i.snapshot))
            }
            .compile
            .toList
        yield (warmTotal, run)
      }
      intervals = result._2
    yield Stats(timedCompile._2, result._1, intervals.map(_._1).foldLeft(Duration.Zero)(_ + _), intervals.lastOption.map(_._2))

end LifeMain
