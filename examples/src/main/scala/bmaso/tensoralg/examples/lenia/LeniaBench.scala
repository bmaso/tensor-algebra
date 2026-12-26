package bmaso.tensoralg.examples.lenia

import bmaso.tensoralg.*
import bmaso.tensoralg.examples.harness.FlatJson
import bmaso.tensoralg.examples.Executors
import bmaso.tensoralg.pjrt.Lowering
import cats.effect.{ExitCode, IO, IOApp, Resource}
import cats.syntax.all.*
import fs2.Stream

import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Path}
import java.util.Locale
import scala.concurrent.duration.*

/** Times the Lenia example's loop: the harness's lenia entry runs it (see docs/harness.md).
  *
  * {{{
  * sbt "examples/runMain bmaso.tensoralg.examples.lenia.LeniaBench --scenario orbium-rule --size 1024"
  * }}}
  *
  * It runs a scenario's step from its start at the size, or one of the [[LeniaVariants]]. The
  * scenarios are `orbium`, `swarm` and `limus`, as `LeniaMain` shows them, and `orbium-rule`,
  * Orbium's rule from a swarm as dense as the video's at any size, so that a large grid is
  * full of creatures. It compiles the loop, runs `--warmup` steps, then times `--steps` more
  * with the state kept on the device, copying it to the host once, at the end, which the time
  * includes. It prints the statistics of the start and of the final state, by
  * [[LeniaModel.statistics]], and with `--json` writes the run's numbers to a file, with the
  * kernel weights applied each second: cells times [[Scenario.weightsPerCell]] over the time
  * per step.
  *
  * Options: `--scenario orbium-rule|orbium|swarm|limus` or `--variant` one of
  * [[LeniaVariants.names]], one of them required; `--size N` (1024); `--executor cpu|pjrt`
  * (cpu); `--warmup N` (5) and `--steps N` (20), each at least 1; `--json FILE`; with
  * `--executor pjrt`, `--lowering cpu|gpu|tpu`, to lower as that platform does (the device's own
  * platform's by default).
  */
object LeniaBench extends IOApp:

  /** The scenarios it runs. */
  val scenarios: List[String] = List("orbium-rule", "orbium", "swarm", "limus")

  /** Orbium's rule from a swarm of Orbia as dense as the swarm video's, on an `n × n` torus. */
  def orbiumRule(n: Int): Scenario = Scenarios.swarm(n).copy(name = "orbium-rule")

  /** The scenario called `name` on an `n × n` torus. */
  def scenario(name: String, n: Int): Scenario = if name == "orbium-rule" then orbiumRule(n) else Scenarios.named(name, n)

  /** A run's settings. */
  final case class Options(
      scenario: Option[String] = None,
      variant: Option[String] = None,
      size: Int = 1024,
      executor: String = "cpu",
      warmup: Int = 5,
      steps: Int = 20,
      json: Option[Path] = None,
      lowering: Option[String] = None
  ):
    /** What runs: the scenario's name, or `variant-` and the variant's. */
    def program: String = scenario.orElse(variant.map(v => s"variant-$v")).getOrElse("")

  val usage: String =
    s"""usage: LeniaBench (--scenario ${scenarios.mkString("|")} | --variant ${LeniaVariants.names.mkString("|")})
       |                  [--size N] [--executor cpu|pjrt] [--warmup N] [--steps N] [--json FILE] [--lowering cpu|gpu|tpu]
       |defaults: 1024 × 1024, the cpu executor, 5 warm-up steps, 20 timed steps""".stripMargin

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
          case "--scenario" => one(flag, value, scenarios).map(v => o.copy(scenario = Some(v)))
          case "--variant"  => one(flag, value, LeniaVariants.names).map(v => o.copy(variant = Some(v)))
          case "--size"     => number(flag, value, 64).map(n => o.copy(size = n))
          case "--executor" => one(flag, value, List("cpu", "pjrt")).map(v => o.copy(executor = v))
          case "--warmup"   => number(flag, value, 1).map(n => o.copy(warmup = n))
          case "--steps"    => number(flag, value, 1).map(n => o.copy(steps = n))
          case "--json"     => Right(o.copy(json = Some(Path.of(value))))
          case "--lowering" => one(flag, value, Lowering.names).map(v => o.copy(lowering = Some(v)))
          case _            => Left(s"unknown option $flag")
        next.flatMap(loop(tail, _))
      case flag :: Nil => Left(s"$flag needs a value")
    loop(args, Options()).flatMap { o =>
      if o.scenario.isDefined == o.variant.isDefined then Left("give one of --scenario and --variant")
      else if o.lowering.isDefined && o.executor != "pjrt" then Left("--lowering needs --executor pjrt")
      else Right(o)
    }

  /** The scenario a run steps. */
  def scenarioOf(o: Options): Scenario =
    o.variant.fold(scenario(o.scenario.getOrElse("orbium-rule"), o.size))(v => LeniaVariants.scenario(v, o.size))

  /** A run's numbers: the compile time, the warm-up's and the timed run's total times, the
    * statistics of the start and of the final state, as [[LeniaModel.statistics]] gives them,
    * and the executor's description. */
  final case class Result(
      compile: FiniteDuration,
      warmup: FiniteDuration,
      steady: FiniteDuration,
      start: List[Double],
      statistics: List[Double],
      executor: String
  )

  /** The statistics' keys in the JSON, for a scenario of `channels` channels: `mass`, `mean`,
    * `min`, `max`, `cos_x`, `sin_x`, `cos_y`, `sin_y`, then `mass_0`, `mass_1`, … */
  def statisticKeys(channels: Int): List[String] =
    LeniaModel.StatisticNames.map(_.replace(' ', '_')) ++ (0 until channels).map(c => s"mass_$c")

  private def ms(d: FiniteDuration): Double = d.toNanos / 1e6

  /** The run's numbers as a flat JSON object, as `--json` writes them: the statistics of the
    * final state under their keys, and of the start under `start_` and theirs. */
  def json(o: Options, r: Result): String =
    val s       = scenarioOf(o)
    val perStep = ms(r.steady) / o.steps
    val cells   = o.size.toDouble * o.size
    val keys    = statisticKeys(s.channels)
    val fields = List[(String, Any)](
      "executor"             -> o.executor,
      "executor_description" -> r.executor,
      "device_kind"          -> Executors.deviceAndLowering(r.executor)._1,
      "lowering"             -> Executors.deviceAndLowering(r.executor)._2,
      "program"              -> o.program,
      "size"                 -> o.size,
      "warmup"               -> o.warmup,
      "steps"                -> o.steps,
      "channels"             -> s.channels,
      "weights_per_cell"     -> s.weightsPerCell,
      "compile_ms"           -> ms(r.compile),
      "warmup_ms_per_step"   -> ms(r.warmup) / o.warmup,
      "steady_ms_per_step"   -> perStep,
      "cells_per_second"     -> cells / (perStep / 1000),
      "weights_per_second"   -> cells * s.weightsPerCell / (perStep / 1000)
    ) ++ keys.zip(r.statistics).map((k, v) => k -> v) ++ keys.zip(r.start).map((k, v) => s"start_$k" -> v)
    FlatJson.render(FlatJson.Obj(fields*))

  /** Runs the benchmark with the options in `args`; exits with code 2 if they're wrong. */
  def run(args: List[String]): IO[ExitCode] =
    parse(args) match
      case Left(problem) => IO.println(problem) >> IO.println(usage).as(ExitCode(2))
      case Right(o) if o.executor == "pjrt" && sys.env.get("TENSORALG_PJRT_PLUGIN").forall(_.trim.isEmpty) =>
        IO.println("--executor pjrt needs TENSORALG_PJRT_PLUGIN set to the path of a PJRT plugin").as(ExitCode(2))
      case Right(o) =>
        val executor: Resource[IO, Executor[IO]] = Executors.named(o.executor, o.lowering)
        val s = scenarioOf(o)
        for
          _ <- IO.println(s"lenia, ${o.program}: ${o.size} × ${o.size} on the ${o.executor} executor, ${o.warmup} warm-up steps, ${o.steps} timed")
          r <- executor.use(bench(_, o))
          perStep = ms(r.steady) / o.steps
          _ <- IO.println(String.format(Locale.ROOT, "compiled in %.1f ms", ms(r.compile)))
          _ <- IO.println(String.format(Locale.ROOT, "warm-up: %d steps, %.2f ms per step", o.warmup, ms(r.warmup) / o.warmup))
          _ <- IO.println(String.format(
                 Locale.ROOT, "%d steps in %.1f ms, %.2f ms per step, %.3g kernel weights a second, on the %s",
                 o.steps, ms(r.steady), perStep, o.size.toDouble * o.size * s.weightsPerCell / (perStep / 1000), r.executor
               ))
          _ <- IO.println(s"start: ${describe(r.start, s.channels)}")
          _ <- IO.println(s"statistics: ${describe(r.statistics, s.channels)}")
          _ <- o.json.fold(IO.unit) { file =>
                 IO.blocking {
                   Option(file.toAbsolutePath.getParent).foreach(Files.createDirectories(_))
                   Files.writeString(file, json(o, r) + "\n", StandardCharsets.UTF_8)
                 }.void
               }
        yield ExitCode.Success

  /** The statistics in full: each to ten significant figures. */
  def describe(stats: List[Double], channels: Int): String =
    statisticKeys(channels).zip(stats).map((n, v) => String.format(Locale.ROOT, "%s %.10g", n.replace('_', ' '), v)).mkString(", ")

  /** Runs the benchmark on `ex`. */
  def bench(ex: Executor[IO], o: Options): IO[Result] =
    val s       = scenarioOf(o)
    val model   = LeniaModel(s)
    val program = o.variant.fold(model.loop)(v => LeniaVariants.loop(v, model))
    val start = IO(s.start.array(o.size, o.size, s.channels)).toResource.flatMap { a0 =>
      (HostTensor.fromArray[IO, F32](model.field)(a0), HostTensor.fromArray[IO, I32](Shape.scalar)(Array(0))).tupled
    }
    for
      stats <- ex.compile(model.statistics, Sizing.empty)
      measure = (a: HostTensor[F32]) => stats.run(a).use(t => IO(t.toArray.toList))
      result <- start.use { s0 =>
        measure(s0._1).flatMap { before =>
          timed(ex.compileLoop(program, Sizing.empty)).flatMap { (loop, compile) =>
            runs(o, loop, s0, st => (ex.toDevice(st._1), ex.toDevice(st._2)).tupled, st => measure(st._1))
              .map((w, t, st) => Result(compile, w, t, before, st, ex.toString))
          }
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
      measure: InputData[S] => IO[List[Double]]
  ): IO[(FiniteDuration, FiniteDuration, List[Double])] =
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

end LeniaBench
