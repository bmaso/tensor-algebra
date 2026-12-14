package bmaso.tensoralg.examples.life

import bmaso.tensoralg.*
import bmaso.tensoralg.pjrt.PjrtExecutor
import cats.effect.{ExitCode, IO, IOApp}

import java.util.Locale

/** Times Life as a loop on the PJRT executor two ways: one device execution per generation,
  * as every executor can run a loop, and one execution per chunk of generations between
  * snapshots, the PJRT executor's own way. Both take one snapshot, at the end, and must agree.
  *
  * {{{
  * TENSORALG_PJRT_PLUGIN=… sbt "examples/runMain bmaso.tensoralg.examples.life.LoopTiming 2000 1000"
  * }}}
  *
  * The arguments are the grid's size (default 2000) and the number of generations (1000).
  */
object LoopTiming extends IOApp:

  private val grid = Input[U8]("grid", ShapeExpr(_X := Life.Width, _Y := Life.Height))

  private def next(g: Expr[U8]): Expr[U8] =
    val s = g.reduceWindow(Shape(_X := 3, _Y := 3))(Sum)
    (s === 3).select(1, (s === 4).select(g, 0))

  private val life = Loop("life")(grid)(next)

  /** Times both runs and checks that their final grids agree, failing if they don't. */
  def run(args: List[String]): IO[ExitCode] =
    val size        = args.headOption.flatMap(_.toIntOption).getOrElse(2000)
    val generations = args.drop(1).headOption.flatMap(_.toLongOption).getOrElse(1000L)
    val sizing      = Sizing(Life.Width := size, Life.Height := size)
    val start       = Grid.random(size, size, seed = 1L, density = 0.3)

    def timed(label: String, compiled: CompiledLoop[IO, Input[U8]]): IO[Array[Byte]] =
      HostTensor.fromBytes[IO](Shape(_X := size, _Y := size))(start).use { t =>
        for
          t0     <- IO.monotonic
          result <- compiled.stream(t, Int.MaxValue, Some(generations)).map(_.state.toBytes).compile.lastOrError
          t1     <- IO.monotonic
          ms      = (t1 - t0).toNanos / 1e6
          _ <- IO.println(String.format(Locale.ROOT, "%-24s %9.1f ms, %7.3f ms per generation", label, ms, ms / generations))
        yield result
      }

    PjrtExecutor.fromEnvironment[IO].use { ex =>
      for
        _          <- IO.println(s"Life as a loop, $size × $size, $generations generations, on $ex")
        perStep    <- Loops.compile(ex, life, sizing)
        chunked    <- ex.compileLoop(life, sizing)
        _          <- timed("warm-up", chunked).void
        a          <- timed("one run per generation", perStep)
        b          <- timed("one run per chunk", chunked)
        _          <- IO.println(if a.sameElements(b) then "the final grids agree" else "THE FINAL GRIDS DIFFER")
      yield if a.sameElements(b) then ExitCode.Success else ExitCode.Error
    }

end LoopTiming
