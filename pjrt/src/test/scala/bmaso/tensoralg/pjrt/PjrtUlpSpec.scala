package bmaso.tensoralg.pjrt

import cats.effect.IO
import munit.CatsEffectSuite

import java.util.Locale

import bmaso.tensoralg.*

/** Measures how far each floating-point function on the PJRT executor is from the reference,
  * `StrictMath`'s (computed in `F64` and rounded once, for `F32`), over a sweep of its domain,
  * in units in the last place; prints the worst case, and checks it against the platform's bound
  * in [[PlatformRules]]. The printed worst cases are where the bounds come from.
  *
  * Subnormal arguments are left out: some platforms treat them as zero, which the guide
  * documents separately.
  */
class PjrtUlpSpec extends CatsEffectSuite with NeedsPlugin:

  private val rules = PjrtTesting.rules

  private def linear(from: Double, to: Double, step: Double): List[Double] =
    Iterator.iterate(from)(_ + step).takeWhile(_ <= to).toList

  /** 10^e times each of `signs`, for e from `lo` to `hi` in quarter steps. */
  private def decades(lo: Int, hi: Int, signs: List[Double]): List[Double] =
    for e <- linear(lo, hi, 0.25); s <- signs yield s * math.pow(10, e)

  /** On emulated `F64`, the smallest magnitude keeping its full precision: below 2⁻¹⁰⁰, the
    * lower `F32` of the pair underflows. */
  private val EmulatedPrecise: Double = math.pow(2, -100)

  /** Each function's sweep, for `F32` (`f32` true) or `F64`. */
  private def sweep(fn: String, f32: Boolean): List[List[Double]] = fn match
    case "exp"  => List(if f32 then linear(-100, 90, 0.05) else linear(-745, 709, 0.25) ++ linear(-10, 10, 0.003))
    case "log"  => List(decades(if f32 then -37 else -307, if f32 then 38 else 307, List(1.0)) ++ linear(0.01, 10, 0.003))
    case "sin" | "cos" => List(linear(-1000, 1000, 0.1) ++ linear(-7, 7, 0.0007))
    case "tanh" => List(linear(-20, 20, 0.004))
    case "pow" =>
      val bases = decades(-2, 2, List(1.0)) ++ List(-3.0, -2.5, -1.5, -0.5)
      val exps  = linear(-10, 10, 0.25)
      val pairs = for b <- bases; e <- exps if b > 0 || e == math.rint(e) yield (b, e)
      List(pairs.map(_._1), pairs.map(_._2))
    case other => throw new IllegalArgumentException(other)

  private def formula(fn: String, ps: List[Scalar[?]]): Scalar[Any] =
    def p(k: Int) = ps(k).asInstanceOf[Scalar[Any]]
    fn match
      case "exp"  => new ScalarUnary[Any](UnaryOp.Exp, p(0))
      case "log"  => new ScalarUnary[Any](UnaryOp.Log, p(0))
      case "sin"  => new ScalarUnary[Any](UnaryOp.Sin, p(0))
      case "cos"  => new ScalarUnary[Any](UnaryOp.Cos, p(0))
      case "tanh" => new ScalarUnary[Any](UnaryOp.Tanh, p(0))
      case "pow"  => new ScalarBinary[Any](BinaryOp.Pow, p(0), p(1))

  for kind <- List(ElemKind.F32, ElemKind.F64); fn <- List("exp", "log", "sin", "cos", "tanh", "pow") do
    test(s"$fn on ${kind.name} is within the platform's bound"):
      val f32     = kind == ElemKind.F32
      val columns = sweep(fn, f32).map(_.map(x => if f32 then x.toFloat: Any else x: Any).filterNot(FloatRules.isSubnormal).filterNot(rules.outOfRange))
      val n       = columns.map(_.size).min
      val cols    = columns.map(_.take(n))
      val m       = Mapped.build[Any](cols.map(c => MapSuite.constOf(kind, c)), ps => formula(fn, ps.asInstanceOf[List[Scalar[?]]])).asInstanceOf[Mapped[Any]]
      PjrtTesting.executor.use(_.compile(Program("ulps")(EmptyTuple)(_ => m), Sizing.empty).flatMap { c =>
        c.run(EmptyTuple).use { out =>
          val t = out.asInstanceOf[HostTensor[Any]]
          IO(t.toArray(using t.elemType).toList)
        }
      }).map { actual =>
        val distances = actual.indices.map { i =>
          val expected = ScalarReference.eval(m.formula, k => cols(k)(i))
          val d = (expected, actual(i)) match
            case (e: Float, a: Float)   => FloatRules.ulps(e, a)
            // on emulated F64, results so small that the pair's lower half underflows keep
            // only F32's precision: the ulps are measured above them
            case (e: Double, a: Double) =>
              if rules.outOfRange(e) || (!rules.exactF64 && math.abs(e) < EmulatedPrecise) then 0L else FloatRules.ulps(e, a)
            case _                      => 0L
          (d, i, expected, actual(i))
        }
        val (worst, at, expected, got) = distances.maxBy(_._1)
        val bound = rules.bound(fn, kind)
        val args  = cols.map(_(at)).mkString(", ")
        println(String.format(Locale.ROOT, "ulps on %s: %-4s %s worst %d at (%s): reference %s, got %s (bound %d, %d values)",
          PjrtTesting.platform, fn, kind.name, java.lang.Long.valueOf(worst), args, expected, got, Integer.valueOf(bound), Integer.valueOf(n)))
        if f32 || rules.exactF64 then assert(worst <= bound, s"$fn on ${kind.name}: $worst ulps at ($args), over the bound $bound")
        else
          val wrong = distances.filterNot((_, _, e, a) => rules.agrees(kind, e, a, bound))
          assert(wrong.isEmpty, s"$fn on ${kind.name}: ${wrong.take(5).map((_, i, e, a) => s"(${cols.map(_(i)).mkString(", ")}): $e, got $a").mkString("; ")}")
      }

end PjrtUlpSpec
