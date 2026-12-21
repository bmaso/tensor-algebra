package bmaso.tensoralg.examples.wave

import bmaso.tensoralg.*
import bmaso.tensoralg.examples.harness.FlatJson
import bmaso.tensoralg.pjrt.PjrtExecutor
import cats.effect.{ExitCode, IO, IOApp, Resource}
import cats.syntax.all.*
import fs2.Stream

import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Path}
import java.util.Locale
import scala.concurrent.duration.*

/** Times the wave example's loop, the wave counterpart of
  * [[bmaso.tensoralg.examples.life.LifeMain]]: the harness's wave entry runs it (see
  * docs/harness.md).
  *
  * {{{
  * sbt "examples/runMain bmaso.tensoralg.examples.wave.WaveBench --scenario double-slit --size 2048"
  * }}}
  *
  * It runs either a scenario's whole step, [[WaveModel.loop]], from rest, or one of the
  * [[Stencils]], from a round bump. It compiles the loop, runs `--warmup` steps, then times
  * `--steps` more with the state kept on the device, copying it to the host once, at the end,
  * which the time includes. It prints the statistics of the final state, by
  * [[WaveModel.statistics]], and with `--json` writes the run's numbers to a file.
  *
  * Options: `--scenario raindrops|two-sources|double-slit` or `--stencil
  * block|ten-operands|reduced`, one of them required; `--size N` (2048); `--executor cpu|pjrt`
  * (cpu); `--warmup N` (10) and `--steps N` (100), each at least 1; `--json FILE`.
  */
object WaveBench extends IOApp:

  /** A run's settings. */
  final case class Options(
      scenario: Option[String] = None,
      stencil: Option[String] = None,
      size: Int = 2048,
      executor: String = "cpu",
      warmup: Int = 10,
      steps: Int = 100,
      json: Option[Path] = None
  ):
    /** What runs: the scenario's or the stencil's name. */
    def program: String = scenario.orElse(stencil.map(s => s"stencil-$s")).getOrElse("")

  val usage: String =
    """usage: WaveBench (--scenario raindrops|two-sources|double-slit | --stencil block|ten-operands|reduced)
      |                 [--size N] [--executor cpu|pjrt] [--warmup N] [--steps N] [--json FILE]
      |defaults: 2048 × 2048, the cpu executor, 10 warm-up steps, 100 timed steps""".stripMargin

  /** The options in `args`, or a message saying what's wrong with them. */
  def parse(args: List[String]): Either[String, Options] =
    def number(flag: String, value: String, least: Int): Either[String, Int] =
      value.toIntOption.filter(_ >= least).toRight(s"$flag needs a whole number of at least $least, got \"$value\"")
    def one(flag: String, value: String, choices: List[String]): Either[String, String] =
      if choices.contains(value) then Right(value) else Left(s"$flag must be one of ${choices.mkString(", ")}, got $value")
    def loop(rest: List[String], o: Options): Either[String, Options] = rest match
      case Nil => Right(o)
      case flag :: value :: tail =>
        val next: Either[String, Options] = flag match
          case "--scenario" => one(flag, value, Scenarios.names).map(v => o.copy(scenario = Some(v)))
          case "--stencil"  => one(flag, value, Stencils.names).map(v => o.copy(stencil = Some(v)))
          case "--size"     => number(flag, value, 64).map(n => o.copy(size = n))
          case "--executor" => one(flag, value, List("cpu", "pjrt")).map(v => o.copy(executor = v))
          case "--warmup"   => number(flag, value, 1).map(n => o.copy(warmup = n))
          case "--steps"    => number(flag, value, 1).map(n => o.copy(steps = n))
          case "--json"     => Right(o.copy(json = Some(Path.of(value))))
          case _            => Left(s"unknown option $flag")
        next.flatMap(loop(tail, _))
      case flag :: Nil => Left(s"$flag needs a value")
    loop(args, Options()).flatMap { o =>
      if o.scenario.isDefined == o.stencil.isDefined then Left("give one of --scenario and --stencil")
      else Right(o)
    }

  /** The statistics of a state: the energy, the sum of the heights, and the largest height. */
  final case class Statistics(energy: Double, total: Double, peak: Double):
    def describe: String = String.format(Locale.ROOT, "energy %.9e, sum %+.9e, peak %.9f", energy, total, peak)

  /** A run's numbers: the compile time, the warm-up's and the timed run's total times, the
    * final state's statistics, and the executor's description. */
  final case class Result(compile: FiniteDuration, warmup: FiniteDuration, steady: FiniteDuration, statistics: Statistics, executor: String)

  /** Bytes a step reads and writes per cell, nominally: the heights and previous heights
    * read, the next heights written, 4 bytes each. */
  val NominalBytesPerCell: Int = 12

  private def ms(d: FiniteDuration): Double = d.toNanos / 1e6

  /** The run's numbers as a flat JSON object, as `--json` writes them. */
  def json(o: Options, r: Result): String =
    val perStep = ms(r.steady) / o.steps
    val cells   = o.size.toDouble * o.size
    FlatJson.render(
      FlatJson.Obj(
        "executor"              -> o.executor,
        "executor_description"  -> r.executor,
        "program"               -> o.program,
        "size"                  -> o.size,
        "warmup"                -> o.warmup,
        "steps"                 -> o.steps,
        "compile_ms"            -> ms(r.compile),
        "warmup_ms_per_step"    -> ms(r.warmup) / o.warmup,
        "steady_ms_per_step"    -> perStep,
        "cells_per_second"      -> cells / (perStep / 1000),
        "nominal_gb_per_second" -> cells * NominalBytesPerCell / (perStep / 1000) / 1e9,
        "energy"                -> r.statistics.energy,
        "total"                 -> r.statistics.total,
        "peak"                  -> r.statistics.peak
      )
    )

  /** Runs the benchmark with the options in `args`; exits with code 2 if they're wrong. */
  def run(args: List[String]): IO[ExitCode] =
    parse(args) match
      case Left(problem) => IO.println(problem) >> IO.println(usage).as(ExitCode(2))
      case Right(o) if o.executor == "pjrt" && sys.env.get("TENSORALG_PJRT_PLUGIN").forall(_.trim.isEmpty) =>
        IO.println("--executor pjrt needs TENSORALG_PJRT_PLUGIN set to the path of a PJRT plugin").as(ExitCode(2))
      case Right(o) =>
        val executor: Resource[IO, Executor[IO]] = if o.executor == "pjrt" then PjrtExecutor.fromEnvironment[IO] else CpuExecutor.resource[IO]
        for
          _ <- IO.println(s"waves, ${o.program}: ${o.size} × ${o.size} on the ${o.executor} executor, ${o.warmup} warm-up steps, ${o.steps} timed")
          r <- executor.use(bench(_, o))
          _ <- IO.println(String.format(Locale.ROOT, "compiled in %.1f ms", ms(r.compile)))
          _ <- IO.println(String.format(Locale.ROOT, "warm-up: %d steps, %.2f ms per step", o.warmup, ms(r.warmup) / o.warmup))
          _ <- IO.println(String.format(
                 Locale.ROOT, "%d steps in %.1f ms, %.2f ms per step, on the %s", o.steps, ms(r.steady), ms(r.steady) / o.steps, r.executor
               ))
          _ <- IO.println(s"statistics: ${r.statistics.describe}")
          _ <- o.json.fold(IO.unit) { file =>
                 IO.blocking {
                   Option(file.toAbsolutePath.getParent).foreach(Files.createDirectories(_))
                   Files.writeString(file, json(o, r) + "\n", StandardCharsets.UTF_8)
                 }.void
               }
        yield ExitCode.Success

  /** Runs the benchmark on `ex`. */
  def bench(ex: Executor[IO], o: Options): IO[Result] =
    val grid  = Shape(_X := o.size, _Y := o.size)
    val c2    = o.scenario.fold(Stencils.C2)(s => Scenarios.named(s, o.size).pond.c2)
    for
      stats <- ex.compile(WaveModel.statisticsOf("statistics", grid, c2), Sizing.empty)
      measure = (u: HostTensor[F32], prev: HostTensor[F32]) =>
                  stats.run((u, prev)).use((e, t, p) => IO(Statistics(e.toArray.head, t.toArray.head, p.toArray.head)))
      result <- o.scenario match
        case Some(name) =>
          val model = WaveModel(Scenarios.named(name, o.size))
          val zeros = Array.fill(o.size * o.size)(0f)
          val start = (
            HostTensor.fromArray[IO, F32](grid)(zeros),
            HostTensor.fromArray[IO, F32](grid)(zeros),
            HostTensor.fromArray[IO, I32](Shape.scalar)(Array(0))
          ).tupled
          start.use { s0 =>
            timed(ex.compileLoop(model.loop, Sizing.empty)).flatMap { (loop, compile) =>
              runs(o, loop, s0, s => (ex.toDevice(s._1), ex.toDevice(s._2), ex.toDevice(s._3)).tupled, s => measure(s._1, s._2))
                .map((w, t, st) => Result(compile, w, t, st, ex.toString))
            }
          }
        case None =>
          val name  = o.stencil.get
          val start = HostTensor.tabulate[IO, F32](grid)(i => Stencils.bump(o.size)(i(_X), i(_Y)))
          start.use { b =>
            timed(ex.compileLoop(Stencils.loop(name, o.size), Sizing.empty)).flatMap { (loop, compile) =>
              runs(o, loop, (b, b), s => (ex.toDevice(s._1), ex.toDevice(s._2)).tupled, s => measure(s._1, s._2))
                .map((w, t, st) => Result(compile, w, t, st, ex.toString))
            }
          }
    yield result

  private def timed[A](fa: IO[A]): IO[(A, FiniteDuration)] =
    for
      t0 <- IO.monotonic
      a  <- fa
      t1 <- IO.monotonic
    yield (a, t1 - t0)

  // The warm-up from `start`, then the timed run from where it ended, on the device: their
  // times, and the statistics of the final state.
  private def runs[S](
      o: Options,
      loop: CompiledLoop[IO, S],
      start: InputData[S],
      toDevice: InputData[S] => Resource[IO, DeviceInputData[S]],
      measure: InputData[S] => IO[Statistics]
  ): IO[(FiniteDuration, FiniteDuration, Statistics)] =
    phase(loop.stream(start, o.warmup, Some(o.warmup.toLong))) { (warmup, warmed) =>
      toDevice(warmed.state).use { device =>
        phase(loop.streamOnDevice(device, o.steps, Some(o.steps.toLong))) { (steady, last) =>
          measure(last.state).map(st => (warmup, steady, st))
        }
      }
    }

  // Runs `snapshots` to the end, and `use`s the last snapshot, while its state is valid, with
  // the time from the first snapshot to the last.
  private def phase[S, A](snapshots: Stream[IO, LoopSnapshot[S]])(use: (FiniteDuration, LoopSnapshot[S]) => IO[A]): IO[A] =
    snapshots
      .evalMapAccumulate(Option.empty[FiniteDuration]) { (first, snap) =>
        IO.monotonic.flatMap { t =>
          val t0 = first.getOrElse(t)
          if snap.last then use(t - t0, snap).map(a => (Some(t0), Some(a))) else IO.pure((Some(t0), None))
        }
      }
      .map(_._2)
      .unNone
      .compile
      .lastOrError

end WaveBench
