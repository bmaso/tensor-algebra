package bmaso.tensoralg.examples.timing

import bmaso.tensoralg.*
import bmaso.tensoralg.pjrt.PjrtExecutor
import cats.effect.{ExitCode, IO, IOApp}
import cats.syntax.all.*

import java.util.Locale

/** Times a formula of the wave step's size, `a * 2 + b + c * 0.25` on `F32` grids, two ways:
  * as one `map`, and as primitives (products and sums of joins). On the CPU executor the `map`
  * is one pass, and each primitive a pass of its own with a tensor of its own; on the PJRT
  * executor XLA fuses both. The two must agree.
  *
  * {{{
  * sbt "examples/runMain bmaso.tensoralg.examples.timing.MapTiming 8192 5"
  * TENSORALG_PJRT_PLUGIN=… sbt "examples/runMain bmaso.tensoralg.examples.timing.MapTiming 8192 5 pjrt"
  * }}}
  *
  * The arguments are the grids' size (default 8192, so 8192 × 8192), the number of timed runs
  * of each (5), taken in turn after two untimed runs of each, and the executor, `cpu` (the default) or `pjrt`, which
  * uses the plugin named by `TENSORALG_PJRT_PLUGIN`. Each run copies the grids to the device
  * and the result back, which on PJRT is part of the time.
  *
  * With `stencil` first, it times the wave equation's step instead (see [[Stencil]]):
  *
  * {{{
  * sbt "examples/runMain bmaso.tensoralg.examples.timing.MapTiming stencil 8192 20"
  * }}}
  */
object MapTiming extends IOApp:

  /** Times both versions and checks that they agree, failing if they don't. */
  def run(args: List[String]): IO[ExitCode] =
    if args.headOption.contains("stencil") then Stencil.run(args.tail) else formula(args)

  private def formula(args: List[String]): IO[ExitCode] =
    val size  = args.headOption.flatMap(_.toIntOption).getOrElse(8192)
    val runs  = args.drop(1).headOption.flatMap(_.toIntOption).getOrElse(5)
    val pjrt  = args.drop(2).headOption.contains("pjrt")
    val executor = if pjrt then PjrtExecutor.fromEnvironment[IO] else CpuExecutor.resource[IO]
    val shape = Shape(_X := size, _Y := size)
    val (a, b, c) = (Input[F32]("a", shape), Input[F32]("b", shape), Input[F32]("c", shape))

    val asMap = Program("map")((a, b, c))((a, b, c) => map(a, b, c)((a, b, c) => a * 2.0 + b + c * 0.25))
    val asPrimitives = Program("primitives")((a, b, c)) { (a, b, c) =>
      def times(x: Expr[F32], k: Float): Expr[F32] = x.join(_Z, Const.scalar[F32](k).broadcast(_X := size, _Y := size)).reduce(_Z)(Product)
      times(a, 2f).join(_Z, b, times(c, 0.25f)).reduce(_Z)(Sum)
    }

    type Ins = (HostTensor[F32], HostTensor[F32], HostTensor[F32])
    type C   = Compiled[IO, (Input[F32], Input[F32], Input[F32]), Expr[F32]]

    // one timed run, in milliseconds, keeping its result
    def once(c: C, ins: Ins): IO[(Double, Array[Float])] =
      for
        t0     <- IO.monotonic
        result <- c.run(ins).use(out => IO(out.toArray))
        t1     <- IO.monotonic
      yield ((t1 - t0).toNanos / 1e6, result)

    // both warmed up first, then timed in turn, so neither pays for the other's start-up
    def timeBoth(m: C, p: C, ins: Ins): IO[((Double, Array[Float]), (Double, Array[Float]))] =
      val warm = (once(m, ins) *> once(p, ins)).replicateA_(2)
      warm *> (1 to runs).toList.foldLeft(IO.pure(((0.0, Array.emptyFloatArray), (0.0, Array.emptyFloatArray)))) { (acc, _) =>
        for
          sums <- acc
          mrun <- once(m, ins)
          prun <- once(p, ins)
        yield ((sums._1._1 + mrun._1, mrun._2), (sums._2._1 + prun._1, prun._2))
      }.map { case ((mt, mr), (pt, pr)) => ((mt / runs, mr), (pt / runs, pr)) }

    val tensors = (1 to 3).toList.traverse { k =>
      HostTensor.tabulate[IO, F32](shape)(i => ((i(_X) * 7 + i(_Y) * k) % 101).toFloat / 10f)
    }
    executor.use { ex =>
      tensors.use { ts =>
        val ins = (ts(0), ts(1), ts(2))
        for
          m <- ex.compile(asMap, Sizing.empty)
          p <- ex.compile(asPrimitives, Sizing.empty)
          both   <- timeBoth(m, p, ins)
          (mapped, prims) = both
          (mapMs, primMs) = (mapped._1, prims._1)
          // equal, but on a GPU a product and a sum may be fused into one rounding
          same = java.util.Arrays.equals(mapped._2, prims._2) ||
            mapped._2.indices.forall(i => math.abs(mapped._2(i) - prims._2(i)) <= 1e-5f * math.max(1f, math.abs(prims._2(i))))
          _ <- IO.println(String.format(Locale.ROOT, "%d × %d f32, %d runs each, on the %s", size, size, runs, ex.toString))
          _ <- IO.println(String.format(Locale.ROOT, "  one map:     %8.1f ms per run", mapMs))
          _ <- IO.println(String.format(Locale.ROOT, "  primitives:  %8.1f ms per run", primMs))
          _ <- IO.println(String.format(Locale.ROOT, "  the map takes %.0f%% of the primitives' time; results %s", 100 * mapMs / primMs, if same then "agree" else "DIFFER"))
        yield if same then ExitCode.Success else ExitCode.Error
      }
    }

end MapTiming

/** The wave equation's step, `u·2 − prev + c²·∇²u` with the 9-point Laplacian and a wall
  * where `x < 4`, timed three ways, which must agree:
  *
  *  - **one map with a block:** each cell's 3 × 3 window, from `windows`, as a block, weighted
  *    by `dot`; positions for the wall. One pass over memory.
  *  - **ten operands:** a separate window sum (`reduceWindow`), the four nearest neighbours as
  *    translations, and coordinate grids for the wall, all as operands of one `map`.
  *  - **windows reduced, then a map:** the windows multiplied by the weights and reduced over
  *    the window's dimensions, then a `map` of the result.
  *
  * The arguments are the size (8192), the timed runs of each (20, after two untimed ones),
  * and the executor (`cpu` or `pjrt`).
  */
object Stencil:

  private val C2 = 0.25

  private val Laplacian: Const[F32] = Const.tabulate[F32](Shape(_U := 3, _V := 3)) { i =>
    (i(_U) == 1, i(_V) == 1) match
      case (true, true)                  => -20f / 6
      case (true, false) | (false, true) => 4f / 6
      case _                             => 1f / 6
  }

  def run(args: List[String]): IO[ExitCode] =
    val size     = args.headOption.flatMap(_.toIntOption).getOrElse(8192)
    val runs     = args.drop(1).headOption.flatMap(_.toIntOption).getOrElse(20)
    val pjrt     = args.drop(2).headOption.contains("pjrt")
    val executor = if pjrt then PjrtExecutor.fromEnvironment[IO] else CpuExecutor.resource[IO]
    val shape    = Shape(_X := size, _Y := size)
    val (u, prev) = (Input[F32]("u", shape), Input[F32]("prev", shape))

    val block = Program("block")((u, prev)) { (u, prev) =>
      val near = u.windows(Shape(_X := 3, _Y := 3), into = Map(_X -> _U, _Y -> _V))
      map(near.over(_X, _Y), prev) { (n, p) =>
        val here = n(_U := 1, _V := 1)
        (position(_X) < 4).select[F32](0f, here * 2 - p + n.dot(Laplacian) * C2)
      }
    }
    val tenOperands = Program("ten")((u, prev)) { (u, prev) =>
      val window = u.reduceWindow(Shape(_X := 3, _Y := 3))(Reduction.Sum)
      val List(n, s, w, e) = List(Offset(_Y := 1), Offset(_Y := -1), Offset(_X := 1), Offset(_X := -1)).map(u.translate(_))
      val xs = Const.tabulate[I32](Shape(_X := size))(i => i(_X).toInt).broadcast(_Y := size)
      val ys = Const.tabulate[I32](Shape(_Y := size))(i => i(_Y).toInt).broadcast(_X := size)
      map(u, prev, window, n, s, w, e, xs, ys, Const.scalar[F32](C2.toFloat)) { (u, p, win, n, s, w, e, x, y, c2) =>
        val lap = ((n + s + w + e) * 3 + win - u * 21) / 6
        (x < 4 || y < 0).select[F32](0f, u * 2 - p + lap * c2)
      }
    }
    val reduced = Program("reduced")((u, prev)) { (u, prev) =>
      val near    = u.windows(Shape(_X := 3, _Y := 3), into = Map(_X -> _U, _Y -> _V))
      val weights = Laplacian.broadcast(_X := size, _Y := size)
      val lap     = near.join(_Z, weights).reduce(_Z)(Reduction.Product).reduce(_U, _V)(Reduction.Sum)
      map(u, prev, lap)((u, p, l) => (position(_X) < 4).select[F32](0f, u * 2 - p + l * C2))
    }

    type Ins = (HostTensor[F32], HostTensor[F32])
    type C   = Compiled[IO, (Input[F32], Input[F32]), Expr[F32]]

    def result(c: C, ins: Ins): IO[Array[Float]] = c.run(ins).use(out => IO(out.toArray))

    // one timed run, in milliseconds; its result is copied to the host, as in the other mode,
    // but not kept: at 8192 × 8192 each result is 256 MB
    def once(c: C, ins: Ins): IO[Double] =
      for
        t0 <- IO.monotonic
        _  <- result(c, ins)
        t1 <- IO.monotonic
      yield (t1 - t0).toNanos / 1e6

    // all warmed up first, then timed in turn
    def timeAll(cs: List[C], ins: Ins): IO[List[Double]] =
      cs.traverse_(once(_, ins)).replicateA_(2) *>
        (1 to runs).toList.traverse(_ => cs.traverse(once(_, ins))).map { rounds =>
          cs.indices.toList.map(k => rounds.map(_(k)).sum / runs)
        }

    // whether every version agrees with the first, holding two results at a time
    def agreeAll(cs: List[C], ins: Ins): IO[Boolean] =
      result(cs.head, ins).flatMap { base =>
        cs.tail.forallM { c =>
          result(c, ins).map(r => r.indices.forall(i => math.abs(r(i) - base(i)) <= 1e-4f * math.max(1f, math.abs(base(i)))))
        }
      }

    val tensors = (1 to 2).toList.traverse { k =>
      HostTensor.tabulate[IO, F32](shape)(i => ((i(_X) * 7 + i(_Y) * k) % 101).toFloat / 10f)
    }
    executor.use { ex =>
      tensors.use { ts =>
        val ins = (ts(0), ts(1))
        for
          cs    <- List(block, tenOperands, reduced).traverse(ex.compile(_, Sizing.empty))
          times <- timeAll(cs, ins)
          agree <- agreeAll(cs, ins)
          _ <- IO.println(String.format(Locale.ROOT, "the wave step at %d × %d f32, %d runs each, on the %s", size, size, runs, ex.toString))
          _ <- List("one map with a block", "ten operands", "windows reduced, then a map").zip(times).traverse_ { (name, t) =>
                 IO.println(String.format(Locale.ROOT, "  %-28s %8.1f ms per run", name + ":", t))
               }
          _ <- IO.println(s"  results ${if agree then "agree" else "DIFFER"}")
        yield if agree then ExitCode.Success else ExitCode.Error
      }
    }

end Stencil
