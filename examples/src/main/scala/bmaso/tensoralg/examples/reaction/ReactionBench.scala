package bmaso.tensoralg.examples.reaction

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

/** Times the reaction–diffusion example's loop: the harness's reaction entry runs it (see
  * docs/harness.md).
  *
  * {{{
  * sbt "examples/runMain bmaso.tensoralg.examples.reaction.ReactionBench --scenario coral --size 2048"
  * }}}
  *
  * It runs either a scenario's step, [[ReactionModel.loop]], from the scenario's seeded start
  * at the size, or one of coral's [[ReactionVariants]], from the uniform state `u = 1`,
  * `v = 0`. It compiles the loop,
  * runs `--warmup` steps, then times `--steps` more with the state kept on the device, copying
  * it to the host once, at the end, which the time includes. It prints the statistics of the
  * start and of the final state, by [[ReactionModel.statistics]], and with `--json` writes the
  * run's numbers to a file.
  *
  * Options: `--scenario coral|pearson-map|spirals` or `--variant
  * full|only-u|only-v|diffusion-wrapped|diffusion-filled|one-map`, one of them required; `--size N`
  * (2048); `--executor cpu|pjrt` (cpu); `--warmup N` (10) and `--steps N` (100), each at least
  * 1; `--json FILE`; with `--executor pjrt`, `--lowering cpu|gpu|tpu`, to lower as that
  * platform does (the device's own platform's by default).
  */
object ReactionBench extends IOApp:

  /** A run's settings. */
  final case class Options(
      scenario: Option[String] = None,
      variant: Option[String] = None,
      size: Int = 2048,
      executor: String = "cpu",
      warmup: Int = 10,
      steps: Int = 100,
      json: Option[Path] = None,
      lowering: Option[String] = None
  ):
    /** What runs: the scenario's name, or `variant-` and the variant's. */
    def program: String = scenario.orElse(variant.map(v => s"variant-$v")).getOrElse("")

  val usage: String =
    """usage: ReactionBench (--scenario coral|pearson-map|spirals | --variant full|only-u|only-v|diffusion-wrapped|diffusion-filled|one-map)
      |                     [--size N] [--executor cpu|pjrt] [--warmup N] [--steps N] [--json FILE] [--lowering cpu|gpu|tpu]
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
          case "--variant"  => one(flag, value, ReactionVariants.names).map(v => o.copy(variant = Some(v)))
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

  /** A run's numbers: the compile time, the warm-up's and the timed run's total times, the
    * statistics of the start and of the final state, eight each as
    * [[ReactionModel.StatisticNames]] lists them, and the executor's description. */
  final case class Result(
      compile: FiniteDuration,
      warmup: FiniteDuration,
      steady: FiniteDuration,
      start: List[Double],
      statistics: List[Double],
      executor: String
  )

  /** The statistics' keys in the JSON: `u_mean`, `u_variance`, …, `v_max`. */
  val StatisticKeys: List[String] = ReactionModel.StatisticNames.map(_.replace(' ', '_'))

  private def ms(d: FiniteDuration): Double = d.toNanos / 1e6

  /** The run's numbers as a flat JSON object, as `--json` writes them: the statistics of the
    * final state under their keys, and of the start under `start_` and theirs. */
  def json(o: Options, r: Result): String =
    val perStep = ms(r.steady) / o.steps
    val cells   = o.size.toDouble * o.size
    val bytes   = ReactionVariants.nominalBytesPerCell(o.variant.getOrElse("full"))
    val fields = List[(String, Any)](
      "executor"              -> o.executor,
      "executor_description"  -> r.executor,
      "device_kind"           -> Executors.deviceAndLowering(r.executor)._1,
      "lowering"              -> Executors.deviceAndLowering(r.executor)._2,
      "program"               -> o.program,
      "size"                  -> o.size,
      "warmup"                -> o.warmup,
      "steps"                 -> o.steps,
      "compile_ms"            -> ms(r.compile),
      "warmup_ms_per_step"    -> ms(r.warmup) / o.warmup,
      "steady_ms_per_step"    -> perStep,
      "cells_per_second"      -> cells / (perStep / 1000),
      "nominal_gb_per_second" -> cells * bytes / (perStep / 1000) / 1e9
    ) ++ StatisticKeys.zip(r.statistics).map((k, v) => k -> v) ++
      StatisticKeys.zip(r.start).map((k, v) => s"start_$k" -> v)
    FlatJson.render(FlatJson.Obj(fields*))

  /** Runs the benchmark with the options in `args`; exits with code 2 if they're wrong. */
  def run(args: List[String]): IO[ExitCode] =
    parse(args) match
      case Left(problem) => IO.println(problem) >> IO.println(usage).as(ExitCode(2))
      case Right(o) if o.executor == "pjrt" && sys.env.get("TENSORALG_PJRT_PLUGIN").forall(_.trim.isEmpty) =>
        IO.println("--executor pjrt needs TENSORALG_PJRT_PLUGIN set to the path of a PJRT plugin").as(ExitCode(2))
      case Right(o) =>
        val executor: Resource[IO, Executor[IO]] = Executors.named(o.executor, o.lowering)
        for
          _ <- IO.println(s"reaction, ${o.program}: ${o.size} × ${o.size} on the ${o.executor} executor, ${o.warmup} warm-up steps, ${o.steps} timed")
          r <- executor.use(bench(_, o))
          _ <- IO.println(String.format(Locale.ROOT, "compiled in %.1f ms", ms(r.compile)))
          _ <- IO.println(String.format(Locale.ROOT, "warm-up: %d steps, %.2f ms per step", o.warmup, ms(r.warmup) / o.warmup))
          _ <- IO.println(String.format(
                 Locale.ROOT, "%d steps in %.1f ms, %.2f ms per step, on the %s", o.steps, ms(r.steady), ms(r.steady) / o.steps, r.executor
               ))
          _ <- IO.println(s"start: ${ReactionMain.describe(r.start.toArray)}")
          _ <- IO.println(s"statistics: ${describe(r.statistics)}")
          _ <- o.json.fold(IO.unit) { file =>
                 IO.blocking {
                   Option(file.toAbsolutePath.getParent).foreach(Files.createDirectories(_))
                   Files.writeString(file, json(o, r) + "\n", StandardCharsets.UTF_8)
                 }.void
               }
        yield ExitCode.Success

  /** The statistics in full: each to ten significant figures. */
  def describe(stats: List[Double]): String =
    ReactionModel.StatisticNames.zip(stats).map((n, v) => String.format(Locale.ROOT, "%s %.10g", n, v)).mkString(", ")

  /** Runs the benchmark on `ex`. */
  def bench(ex: Executor[IO], o: Options): IO[Result] =
    val scenario = Scenarios.named(o.scenario.getOrElse("coral"), o.size)
    val model    = ReactionModel(scenario)
    val program  = ReactionVariants.loop(o.variant.getOrElse("full"), model)
    // the variants start from the uniform state: with one field held fixed, the other can
    // grow without bound from coral's patches, and a step's cost doesn't depend on the values
    val from  = if o.variant.isDefined then Start.Uniform() else scenario.start
    val start = IO(from.arrays(o.size, o.size)).toResource.flatMap { (u0, v0) =>
      (
        HostTensor.fromArray[IO, F32](model.grid)(u0),
        HostTensor.fromArray[IO, F32](model.grid)(v0),
        HostTensor.fromArray[IO, I32](Shape.scalar)(Array(0))
      ).tupled
    }
    for
      stats <- ex.compile(model.statistics, Sizing.empty)
      measure = (u: HostTensor[F32], v: HostTensor[F32]) => stats.run((u, v)).use(s => IO(s.toArray.toList))
      result <- start.use { s0 =>
        measure(s0._1, s0._2).flatMap { before =>
          timed(ex.compileLoop(program, Sizing.empty)).flatMap { (loop, compile) =>
            runs(o, loop, s0, s => (ex.toDevice(s._1), ex.toDevice(s._2), ex.toDevice(s._3)).tupled, s => measure(s._1, s._2))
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

end ReactionBench
