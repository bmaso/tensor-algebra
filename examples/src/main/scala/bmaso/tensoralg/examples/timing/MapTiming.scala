package bmaso.tensoralg.examples.timing

import bmaso.tensoralg.*
import cats.effect.{ExitCode, IO, IOApp}
import cats.syntax.all.*

import java.util.Locale

/** Times a formula of the wave step's size, `a * 2 + b + c * 0.25` on `F32` grids, on the CPU
  * executor two ways: as one `map`, computed in one pass, and as primitives (products and sums
  * of joins), each a pass of its own with a tensor of its own. Both must agree.
  *
  * {{{
  * sbt "examples/runMain bmaso.tensoralg.examples.timing.MapTiming 8192 5"
  * }}}
  *
  * The arguments are the grids' size (default 8192, so 8192 × 8192) and the number of timed
  * runs (5), after one untimed run of each.
  */
object MapTiming extends IOApp:

  /** Times both versions and checks that they agree, failing if they don't. */
  def run(args: List[String]): IO[ExitCode] =
    val size  = args.headOption.flatMap(_.toIntOption).getOrElse(8192)
    val runs  = args.drop(1).headOption.flatMap(_.toIntOption).getOrElse(5)
    val shape = Shape(_X := size, _Y := size)
    val (a, b, c) = (Input[F32]("a", shape), Input[F32]("b", shape), Input[F32]("c", shape))

    val asMap = Program("map")((a, b, c))((a, b, c) => map(a, b, c)((a, b, c) => a * 2.0 + b + c * 0.25))
    val asPrimitives = Program("primitives")((a, b, c)) { (a, b, c) =>
      def times(x: Expr[F32], k: Float): Expr[F32] = x.join(_Z, Const.scalar[F32](k).broadcast(_X := size, _Y := size)).reduce(_Z)(Product)
      times(a, 2f).join(_Z, b, times(c, 0.25f)).reduce(_Z)(Sum)
    }

    def time(compiled: Compiled[IO, (Input[F32], Input[F32], Input[F32]), Expr[F32]], ins: (HostTensor[F32], HostTensor[F32], HostTensor[F32]))
        : IO[(Double, Array[Float])] =
      for
        _      <- compiled.run(ins).use(_ => IO.unit)
        t0     <- IO.monotonic
        _      <- (1 until runs).toList.traverse_(_ => compiled.run(ins).use(_ => IO.unit))
        result <- compiled.run(ins).use(out => IO(out.toArray))
        t1     <- IO.monotonic
      yield ((t1 - t0).toNanos / 1e6 / runs, result)

    val tensors = (1 to 3).toList.traverse { k =>
      HostTensor.tabulate[IO, F32](shape)(i => ((i(_X) * 7 + i(_Y) * k) % 101).toFloat / 10f)
    }
    CpuExecutor.resource[IO].use { ex =>
      tensors.use { ts =>
        val ins = (ts(0), ts(1), ts(2))
        for
          m <- ex.compile(asMap, Sizing.empty)
          p <- ex.compile(asPrimitives, Sizing.empty)
          mapped <- time(m, ins)
          prims  <- time(p, ins)
          (mapMs, primMs) = (mapped._1, prims._1)
          same = java.util.Arrays.equals(mapped._2, prims._2)
          _ <- IO.println(String.format(Locale.ROOT, "%d × %d f32, %d runs each", size, size, runs))
          _ <- IO.println(String.format(Locale.ROOT, "  one map:     %8.1f ms per run", mapMs))
          _ <- IO.println(String.format(Locale.ROOT, "  primitives:  %8.1f ms per run", primMs))
          _ <- IO.println(String.format(Locale.ROOT, "  the map takes %.0f%% of the primitives' time; results %s", 100 * mapMs / primMs, if same then "agree" else "DIFFER"))
        yield if same then ExitCode.Success else ExitCode.Error
      }
    }

end MapTiming
