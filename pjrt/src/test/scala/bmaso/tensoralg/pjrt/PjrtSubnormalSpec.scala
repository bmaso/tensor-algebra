package bmaso.tensoralg.pjrt

import cats.effect.IO
import munit.CatsEffectSuite

import java.util.Locale

import bmaso.tensoralg.*

/** Measures which floating-point operations on the PJRT executor handle subnormal values:
  * for each operation and element type, its results for subnormal arguments, and for normal
  * arguments with subnormal results, against the reference, by the platform's ulp bounds in
  * [[PlatformRules]]. Prints one line per operation, `subnormals on <platform>: <op> <type>
  * handles` or `flushes (k of n differ)`, which the harness collects; the platform's
  * `flushes` rule comes from these lines.
  *
  * It fails only where the platform's rules say an operation handles subnormal values and it
  * doesn't: a platform whose rules flush every operation, not yet measured, only prints.
  */
class PjrtSubnormalSpec extends CatsEffectSuite with NeedsPlugin:

  private val rules = PjrtTesting.rules

  /** Subnormal values of `kind`, and normal ones to pair with them. */
  private def values(kind: ElemKind): (List[Any], List[Any]) = kind match
    case ElemKind.F32 =>
      val n = java.lang.Float.MIN_NORMAL
      (List(Float.MinPositiveValue, -Float.MinPositiveValue, n / 2, -n / 4, n * 0.75f), List(n, 0.5f, 1f, -2f, 3f, 1.5f * n))
    case _ =>
      val n = java.lang.Double.MIN_NORMAL
      (List(Double.MinPositiveValue, -Double.MinPositiveValue, n / 2, -n / 4, n * 0.75), List(n, 0.5, 1.0, -2.0, 3.0, 1.5 * n))

  /** Whether `x` is a subnormal value. */
  private def subnormal(x: Any): Boolean = FloatRules.isSubnormal(x)

  // The formula applying `op` to its parameters.
  private def formula(op: Any, ps: List[Scalar[?]]): Scalar[Any] =
    def p(k: Int) = ps(k).asInstanceOf[Scalar[Any]]
    op match
      case u: UnaryOp  => new ScalarUnary[Any](u, p(0))
      case b: BinaryOp => new ScalarBinary[Any](b, p(0), p(1))

  private def mapped(kind: ElemKind, op: Any, cols: List[List[Any]]): Mapped[Any] =
    Mapped.build[Any](cols.map(c => MapSuite.constOf(kind, c)), ps => formula(op, ps.asInstanceOf[List[Scalar[?]]])).asInstanceOf[Mapped[Any]]

  // The columns of one operation's arguments: unary on the subnormals; binary on every pair
  // with a subnormal, and the pairs of normal values whose result is subnormal.
  private def columns(kind: ElemKind, arity: Int, op: Any): List[List[Any]] =
    val (subs, normals) = values(kind)
    if arity == 1 then List(subs)
    else
      val all     = subs ++ normals
      val pairs   = for a <- all; b <- all if subnormal(a) || subnormal(b) yield (a, b)
      val both    = for a <- normals; b <- normals yield (a, b)
      val f       = mapped(kind, op, List(both.map(_._1), both.map(_._2))).formula
      val small   = both.filter((a, b) => subnormal(ScalarReference.eval(f, k => if k == 0 then a else b)))
      val ps      = pairs ++ small
      List(ps.map(_._1), ps.map(_._2))

  private def name(op: Any): String = op match
    case u: UnaryOp  => u.name
    case b: BinaryOp => b.name

  // The operation's name in messages: negation is `neg`, apart from subtraction.
  private def label(op: Any): String = if op == UnaryOp.Neg then "neg" else name(op)

  for
    kind <- List(ElemKind.F32, ElemKind.F64)
    op   <- ScalarReference.unaryOps(kind).map((_, 1)) ++ ScalarReference.binaryOps(kind).map((_, 2))
  do
    val (o, arity) = op
    test(s"${label(o)} on ${kind.name}, with subnormal values"):
      val cols = columns(kind, arity, o)
      val m    = mapped(kind, o, cols)
      PjrtTesting.executor.use(_.compile(Program("subnormals")(EmptyTuple)(_ => m), Sizing.empty).flatMap { c =>
        c.run(EmptyTuple).use { out =>
          val t = out.asInstanceOf[HostTensor[Any]]
          IO(t.toArray(using t.elemType).toList)
        }
      }).map { actual =>
        val bound = rules.bound(name(o), kind)
        val wrong = actual.indices.filterNot { i =>
          rules.agrees(kind, ScalarReference.eval(m.formula, k => cols(k)(i)), actual(i), bound)
        }
        // F64 subnormal values are outside a narrower F64's limits, which the rules cover
        val covered = kind == ElemKind.F64 && rules.f64Limits.isDefined
        val verdict =
          if covered then "outside the platform's F64 range"
          else if wrong.isEmpty then "handles"
          else s"flushes (${wrong.size} of ${actual.size} differ)"
        println(String.format(Locale.ROOT, "subnormals on %s: %-5s %s %s", PjrtTesting.platform, label(o), kind.name, verdict))
        if !rules.flushesSubnormals(name(o)) && !covered then
          assert(wrong.isEmpty, wrong.take(5).map(i => s"${cols.map(_(i)).mkString("(", ", ", ")")}: got ${actual(i)}").mkString("; "))
      }

  test("F64 values of every size, kept or not"):
    val sizes = List(1e-310, 1e-300, 1e-100, 1e-40, 1e-38, 1.0, 1e38, 1e39, 1e100, 1e300)
    val cols  = List(sizes.flatMap(x => List(x, -x)))
    val m     = mapped(ElemKind.F64, UnaryOp.Abs, cols)
    PjrtTesting.executor.use(_.compile(Program("f64 range")(EmptyTuple)(_ => m), Sizing.empty).flatMap { c =>
      c.run(EmptyTuple).use { out =>
        val t = out.asInstanceOf[HostTensor[Any]]
        IO(t.toArray(using t.elemType).toList)
      }
    }).map { actual =>
      val kept = cols.head.zip(actual).collect { case (x: Double, a: Double) if x > 0 => s"$x → $a" }
      println(s"f64 on ${PjrtTesting.platform}: abs keeps ${kept.mkString(", ")}")
      cols.head.zip(actual).foreach { (x, a) =>
        val expected = math.abs(x.asInstanceOf[Double])
        assert(rules.outOfRange(expected) || rules.agrees(ElemKind.F64, expected, a, 0), s"abs($x): got $a")
      }
    }

end PjrtSubnormalSpec
