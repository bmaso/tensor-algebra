package bmaso.tensoralg.examples.life

import bmaso.tensoralg.*
import bmaso.tensoralg.pjrt.PjrtExecutor
import cats.effect.{ExitCode, IO, IOApp, Resource}
import fs2.Stream
import fs2.io.file.Path

import scala.concurrent.duration.*

/** Runs Life on a random grid, printing the compiled program, each generation's time, and the
  * snapshot images written.
  *
  * {{{
  * sbt "examples/runMain bmaso.tensoralg.examples.life.LifeMain --size 10000 --generations 100 --every 25"
  * }}}
  *
  * With `--executor pjrt`, Life runs on the PJRT executor, through the plugin named by the
  * `TENSORALG_PJRT_PLUGIN` environment variable.
  */
object LifeMain extends IOApp:

  /** A run's settings: the grid's size, how many generations to compute, how often to take a
    * snapshot, the random grid's seed and density (the share of live cells), where to write
    * the snapshots, and the executor to run on (`cpu` or `pjrt`). */
  final case class Options(
      width: Int = 1000,
      height: Int = 1000,
      generations: Int = 100,
      every: Int = 25,
      seed: Long = 1L,
      density: Double = 0.3,
      out: Path = Path("snapshots"),
      executor: String = "cpu"
  )

  /** How to call `LifeMain`, printed when its options are wrong. */
  val usage: String =
    """usage: LifeMain [--size N | --width W --height H] [--generations N] [--every N]
      |                [--seed N] [--density D] [--out DIR] [--executor cpu|pjrt]
      |defaults: 1000 × 1000, 100 generations, a snapshot every 25, seed 1, density 0.3, out snapshots""".stripMargin

  /** The options in `args`, or a message saying what's wrong with them. */
  def parse(args: List[String]): Either[String, Options] =
    def number[A](flag: String, value: String, read: String => Option[A], ok: A => Boolean): Either[String, A] =
      read(value).filter(ok).toRight(s"$flag needs a valid value, got \"$value\"")
    def loop(rest: List[String], o: Options): Either[String, Options] = rest match
      case Nil => Right(o)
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
          case "--executor" =>
            if Set("cpu", "pjrt")(value) then Right(o.copy(executor = value))
            else Left(s"--executor must be cpu or pjrt, got $value")
          case _               => Left(s"unknown option $flag")
        next.flatMap(loop(tail, _))
      case flag :: Nil => Left(s"$flag needs a value")
    loop(args, Options())

  /** Runs Life with the options in `args`; exits with code 2 if they're wrong. */
  def run(args: List[String]): IO[ExitCode] =
    parse(args) match
      case Left(problem) => IO.println(problem) >> IO.println(usage).as(ExitCode(2))
      case Right(o) if o.executor == "pjrt" && sys.env.get("TENSORALG_PJRT_PLUGIN").forall(_.trim.isEmpty) =>
        IO.println("--executor pjrt needs TENSORALG_PJRT_PLUGIN set to the path of a PJRT plugin").as(ExitCode(2))
      case Right(o) => simulate(o).as(ExitCode.Success)

  private def millis(d: FiniteDuration): String = f"${d.toNanos / 1e6}%.1f ms"

  private def simulate(o: Options): IO[Unit] =
    val sizing = Sizing(Life.Width := o.width, Life.Height := o.height)
    val executor: Resource[IO, Executor[IO]] =
      if o.executor == "pjrt" then PjrtExecutor.fromEnvironment[IO] else CpuExecutor.resource[IO]
    for
      _     <- IO.println(s"Life on ${o.width} × ${o.height}: ${o.generations} generations, a snapshot every ${o.every}")
      _     <- executor.use(_.compile(Life.program, sizing)).flatMap(c => IO.println(c.explain))
      start <- IO(Grid.random(o.width, o.height, o.seed, o.density))
      times <- LifeSimulation
        .steps[IO](o.width, o.height, start, o.every, executor)
        .take(o.generations.toLong + 1)
        .evalMap { s =>
          val report =
            if s.generation == 0 then IO.unit
            else IO.println(s"generation ${s.generation}: ${millis(s.elapsed)}")
          val write = Stream
            .emits(s.snapshot.toList)
            .through(Pbm.write[IO](o.out))
            .evalMap(path => IO.println(s"  wrote $path"))
            .compile
            .drain
          (report >> write).as(s.elapsed)
        }
        .compile
        .toList
      computed = times.drop(1)
      _ <-
        if computed.isEmpty then IO.unit
        else
          val total = computed.reduce(_ + _)
          IO.println(
            s"${computed.size} generations in ${millis(total)}, ${millis(total / computed.size.toLong)} on average, " +
              s"on the ${o.executor} executor"
          )
    yield ()

end LifeMain
