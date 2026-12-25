package bmaso.tensoralg.examples.timing

import bmaso.tensoralg.*
import bmaso.tensoralg.pjrt.PjrtExecutor
import cats.effect.{ExitCode, IO, IOApp}
import cats.syntax.all.*

import java.util.Locale

/** Times `crossCorrelate` of an `F32` grid with square kernels, as the executor implements it
  * and expanded into translations, joins and reductions, and checks that the two agree. It
  * measured the PJRT executor's threshold for using a `convolution` in 3c.3.
  *
  * {{{
  * sbt "examples/runMain bmaso.tensoralg.examples.timing.CorrelateTiming 1024 5 cpu 3 5 9 27"
  * TENSORALG_PJRT_PLUGIN=… sbt "examples/runMain bmaso.tensoralg.examples.timing.CorrelateTiming 1024 5 pjrt 3 5 7 9 27"
  * }}}
  *
  * The arguments are the grid's size (so 1024 × 1024), the number of timed runs of each, taken
  * after two untimed ones, the executor, `cpu` or `pjrt`, and the kernels' sizes. A kernel of
  * more than 81 elements isn't timed expanded unless `--expanded` comes last: on the CPU
  * executor its stack of products needs the grid's memory once per kernel element. Each run
  * copies the grid to the device and the result back, which on PJRT is part of the time.
  */
object CorrelateTiming extends IOApp:

  /** Times each kernel both ways and prints the times and the largest difference. */
  def run(args: List[String]): IO[ExitCode] =
    val size     = args.headOption.flatMap(_.toIntOption).getOrElse(1024)
    val runs     = args.drop(1).headOption.flatMap(_.toIntOption).getOrElse(5)
    val pjrt     = args.drop(2).headOption.contains("pjrt")
    val all      = args.lastOption.contains("--expanded")
    val kernels  = args.drop(3).flatMap(_.toIntOption) match
      case Nil => List(3, 5, 9, 27)
      case ks  => ks
    val executor = if pjrt then PjrtExecutor.fromEnvironment[IO] else CpuExecutor.resource[IO]
    val shape    = Shape(_X := size, _Y := size)

    def program(n: Int, wrap: Boolean): Program[Input[F32], Expr[F32]] =
      val k = Const.tabulate[F32](Shape(_X := n, _Y := n))(i => (1 + (i(_X) * 3 + i(_Y) * 5) % 7).toFloat / (n * n * 4))
      Program(s"correlate $n")(Input[F32]("g", shape))(_.crossCorrelate(k, wrap = wrap))

    def time(ex: Executor[IO], p: Program[Input[F32], Expr[F32]], g: HostTensor[F32]): IO[(Double, Double, Array[Float])] =
      for
        t0 <- IO.monotonic
        c  <- ex.compile(p, Sizing.empty)
        t1 <- IO.monotonic
        _  <- c.run(g).use(_ => IO.unit).replicateA_(2)
        t2 <- IO.monotonic
        r  <- (1 to runs).toList.traverse(_ => c.run(g).use(o => IO(o.toArray))).map(_.last)
        t3 <- IO.monotonic
      yield ((t1 - t0).toNanos / 1e6, (t3 - t2).toNanos / 1e6 / runs, r)

    executor.use { ex =>
      HostTensor.tabulate[IO, F32](shape)(i => ((i(_X) * 7 + i(_Y) * 13) % 101).toFloat / 10f).use { g =>
        kernels.flatMap(n => List((n, false), (n, true))).traverse_ { (n, wrap) =>
          val p = program(n, wrap)
          for
            direct   <- time(ex, p, g)
            expanded <- if n * n <= 81 || all then time(ex, p.expandingComposites, g).map(Some(_)) else IO.pure(None)
            _ <- IO.println {
              val worst = expanded.fold(Double.NaN)(e => direct._3.indices.map(i => math.abs(direct._3(i) - e._3(i)).toDouble).max)
              val exp   = expanded.fold("not timed")(e => String.format(Locale.ROOT, "%.1f ms (compile %.0f ms)", e._2, e._1))
              String.format(
                Locale.ROOT, "%s %dx%d%s: direct %.1f ms (compile %.0f ms), expanded %s, largest difference %.3g",
                if pjrt then "pjrt" else "cpu", n, n, if wrap then " wrap" else "", direct._2, direct._1, exp, worst
              )
            }
          yield ()
        }
      }
    }.as(ExitCode.Success)
