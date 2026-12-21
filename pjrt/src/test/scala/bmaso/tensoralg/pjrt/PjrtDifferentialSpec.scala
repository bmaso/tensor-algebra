package bmaso.tensoralg.pjrt

import cats.effect.{IO, Resource}
import cats.effect.unsafe.implicits.global
import munit.ScalaCheckSuite
import org.scalacheck.{Gen, Prop}
import org.scalacheck.Prop.forAll

import bmaso.tensoralg.*
import bmaso.tensoralg.Chains.*
import bmaso.tensoralg.OperationTesting.{bits, close, resultAsSync, resultSync}

/** Random programs run on the CPU and the PJRT executors, compared: exactly, except for
  * floating-point sums and products, which may combine their elements in a different order
  * and are compared within a tolerance (see `OperationTesting.close`). */
class PjrtDifferentialSpec extends ScalaCheckSuite with NeedsPlugin:

  override def scalaCheckTestParameters = super.scalaCheckTestParameters.withMinSuccessfulTests(50)

  private val pjrt = PjrtTesting.executor

  /** A distinctive value for every index of a shape. */
  private def code(s: Shape, i: Index): Long = s.support.foldLeft(11L)((acc, d) => acc * 37 + i(d))

  private def chain[E](s: Shape, steps: List[Step])(using ElemType[E])(e: Expr[E]): Expr[E] =
    steps.foldLeft((e, s)) { case ((acc, shape), step) => (applyExpr(acc, shape, step), nextShape(shape, step)) }._1

  private def floatingSums(steps: List[Step]): Boolean =
    steps.exists {
      case Step.ReduceS(_, Reduction.Sum | Reduction.Product) => true
      case Step.WindowS(_, _, _, _, Reduction.Sum | Reduction.Product) => true
      // a GPU may fuse a product and a sum into one rounding
      case Step.MapS(BinaryOp.Add | BinaryOp.Mul, _)          => true
      case Step.BlockS(_, _, _, _)                            => true
      case _                                                  => false
    }

  property("random chains of every operation (u8) give the same results on both executors"):
    forAll(genStart) { (s, steps) =>
      val values = (i: Index) => (code(s, i) & 0xff).toInt
      val cpu    = resultSync[U8](s)(values)(chain(s, steps))
      val other  = resultSync[U8](s, pjrt)(values)(chain(s, steps))
      Prop(cpu == other) :| s"$s, $steps: cpu $cpu, pjrt $other"
    }

  // Whether `steps` multiply: products of these values can pass float32's range, which emulated
  // F64 (a TPU) has, so such chains are left out there.
  private def products(steps: List[Step]): Boolean =
    steps.exists {
      case Step.ReduceS(_, Reduction.Product) => true
      case Step.WindowS(_, _, _, _, Reduction.Product) => true
      case Step.MapS(BinaryOp.Mul, _)         => true
      case Step.BlockS(_, _, _, _)            => true
      case _                                  => false
    }

  property("random chains of every operation (f64) give the same results on both executors"):
    forAll(genStart.suchThat((_, steps) => PjrtTesting.exactF64 || !products(steps))) { (s, steps) =>
      val values = (i: Index) => code(s, i).toDouble / 7.0
      val cpu    = resultSync[F64](s)(values)(chain(s, steps))
      val other  = resultSync[F64](s, pjrt)(values)(chain(s, steps))
      // emulated F64 (a TPU) is close, not bit for bit
      val same   = if floatingSums(steps) || !PjrtTesting.exactF64 then close(cpu, other) else bits(cpu) == bits(other)
      Prop(same) :| s"$s, $steps: cpu $cpu, pjrt $other"
    }

  private val genF64: Gen[Double] =
    Gen.frequency(
      6 -> Gen.choose(-1e3, 1e3),
      2 -> Gen.choose(-1e20, 1e20),
      2 -> Gen.oneOf(Double.NaN, Double.PositiveInfinity, Double.NegativeInfinity, -0.0, 0.5, -0.5, 255.5, 256.0,
        2147483647.5, 2147483648.0, -2147483648.5, -2147483649.0, 9.223372036854775807e18, -9.223372036854775808e18)
    )

  private def castsAgree[A, B](gen: Gen[Any])(using ea: ElemType[A], eb: ElemType[B]): Prop =
    forAll(Gen.listOfN(8, gen)) { xs =>
      val values = (i: Index) => xs(i(_X).toInt).asInstanceOf[ea.Host]
      val s      = Shape(_X := 8)
      val cpu    = resultAsSync[A, B](s)(values)(_.cast[B])
      val other  = resultAsSync[A, B](s, pjrt)(values)(_.cast[B])
      // emulated F64 (a TPU) is close, not bit for bit
      val same =
        if !PjrtTesting.exactF64 && (ea.kind == ElemKind.F64 || eb.kind == ElemKind.F64) then close(cpu, other)
        else bits(cpu) == bits(other)
      Prop(same) :| s"${ea.name} to ${eb.name}: $xs: cpu $cpu, pjrt $other"
    }

  property("casts from floating point give the same results on both executors"):
    castsAgree[F64, U8](genF64) && castsAgree[F64, I32](genF64) && castsAgree[F64, I64](genF64) &&
      castsAgree[F32, I32](genF64.map(_.toFloat)) && castsAgree[F32, U8](genF64.map(_.toFloat)) &&
      castsAgree[F64, F32](genF64)

  property("casts between integers, and to floating point, give the same results on both executors"):
    val longs = Gen.oneOf(Gen.choose(Long.MinValue, Long.MaxValue), Gen.oneOf(0L, -1L, 255L, 256L, 1L << 53, (1L << 53) + 1))
    castsAgree[I64, U8](longs) && castsAgree[I64, I32](longs) && castsAgree[I64, F32](longs) &&
      castsAgree[I64, F64](longs) && castsAgree[I32, U8](longs.map(_.toInt)) && castsAgree[U8, I64](Gen.choose(0, 255))

  property("comparisons give the same results on both executors, for every comparison"):
    forAll(Gen.listOfN(8, genF64), Gen.listOfN(8, genF64), Gen.oneOf(Comparison.values.toList)) { (xs, ys, op) =>
      val s      = Shape(_X := 8)
      val other  = Const.fromArray[F64](s)(ys.toArray)
      val values = (i: Index) => xs(i(_X).toInt)
      val cpu    = resultAsSync[F64, Bool](s)(values)(_.compare(op, other))
      val pjrt   = resultAsSync[F64, Bool](s, PjrtTesting.executor)(values)(_.compare(op, other))
      Prop(cpu == pjrt) :| s"$xs ${op.name} $ys: cpu $cpu, pjrt $pjrt"
    } && forAll(Gen.listOfN(8, Gen.choose(0, 255)), Gen.oneOf(Comparison.values.toList), Gen.choose(0, 255)) { (xs, op, t) =>
      val s      = Shape(_X := 8)
      val values = (i: Index) => xs(i(_X).toInt)
      val cpu    = resultAsSync[U8, Bool](s)(values)(_.compare(op, t))
      val pjrt   = resultAsSync[U8, Bool](s, PjrtTesting.executor)(values)(_.compare(op, t))
      Prop(cpu == pjrt) :| s"$xs ${op.name} $t: cpu $cpu, pjrt $pjrt"
    }

  property("gathers with stray indices give the same results on both executors, with both policies"):
    val gen =
      for
        n       <- Gen.choose(1, 6)
        table   <- Gen.listOfN(n, Gen.choose(-100, 100))
        indices <- Gen.listOfN(10, Gen.choose(-3L, 9L))
        clamp   <- Gen.oneOf(true, false)
      yield (table, indices, clamp)
    forAll(gen) { (table, indices, clamp) =>
      val t      = Const.fromArray[I32](Shape(_X := table.size))(table.toArray)
      val policy = if clamp then OutOfBounds.Clamp else OutOfBounds.Fill(-1)
      val values = (i: Index) => indices(i(_X).toInt)
      val s      = Shape(_X := 10)
      val cpu    = resultAsSync[I64, I32](s)(values)(ix => t.gather(ix, policy))
      val other  = resultAsSync[I64, I32](s, pjrt)(values)(ix => t.gather(ix, policy))
      Prop(cpu == other) :| s"$table at $indices, clamp $clamp: cpu $cpu, pjrt $other"
    }

  // --- loops ----------------------------------------------------------------------------

  // A body from a random chain: the chain's result if it keeps the state's shape; otherwise
  // its maximum, spread over the state's shape. Either way, combined with the state so that
  // the state keeps changing for a while.
  private def loopBody(s: Shape, steps: List[Step])(e: Expr[U8]): Expr[U8] =
    val c   = chain[U8](s, steps)(e)
    val out = steps.foldLeft(s)(nextShape)
    val fit =
      if out == s then c
      else
        val max = if out.support.isEmpty then c else c.reduce(out.support.toList*)(Reduction.Max)
        if s.support.isEmpty then max else max.broadcast(s.support.toList.map(d => d := s(d))*)
    (fit > e).select(fit, e.translate(Offset(_X := 1)))

  private def snapshots(
      ex: Resource[IO, Executor[IO]], loop: Loop[Input[U8]], s: Shape, values: Index => Int, every: Int, max: Long
  ): List[(Long, List[Int], Option[LoopStop])] =
    ex.use { e =>
      e.compileLoop(loop, Sizing.empty).flatMap { c =>
        HostTensor.tabulate[IO, U8](s)(values).use { t =>
          c.stream(t, every, Some(max)).map(sn => (sn.iteration, sn.state.toArray.toList, sn.stopped)).compile.toList
        }
      }
    }.unsafeRunSync()

  property("loops with random bodies give the same snapshots on both executors"):
    val gen =
      for
        (s, steps) <- genStart
        every      <- Gen.choose(1, 5)
        max        <- Gen.choose(0L, 12L)
        threshold  <- Gen.option(Gen.choose(0, 255))
      yield (s, steps, every, max, threshold)
    forAll(gen) { (s, steps, every, max, threshold) =>
      val state = Input[U8]("state", s)
      val plain = Loop("random")(state)(loopBody(s, steps))
      val loop = threshold.fold(plain) { t =>
        plain.until(x => (if s.support.isEmpty then x else x.reduce(s.support.toList*)(Reduction.Max)) >= t)
      }
      val values = (i: Index) => (code(s, i) & 0xff).toInt
      val cpu    = snapshots(CpuExecutor.resource[IO], loop, s, values, every, max)
      val other  = snapshots(pjrt, loop, s, values, every, max)
      Prop(cpu == other) :| s"$s, $steps, every $every, max $max, threshold $threshold: cpu $cpu, pjrt $other"
    }

end PjrtDifferentialSpec
