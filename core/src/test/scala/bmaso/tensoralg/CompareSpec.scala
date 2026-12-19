package bmaso.tensoralg

import cats.effect.{IO, Resource}
import cats.syntax.all.*

/** The compare tests every executor must pass.
  *
  * @param exactF64 whether the executor computes `F64` as IEEE 754 doubles: not on a TPU, which
  *                 emulates it with float32's range and about 48 bits of precision (see the
  *                 guide's "Differences between platforms"), so its `F64` results are compared
  *                 within a tolerance there, and tests of `F64`'s edge cases are left out
  */
abstract class CompareSuite(executor: Resource[IO, Executor[IO]], bothWays: Boolean = false, exactF64: Boolean = true)
    extends OperationSuite(executor, bothWays):

  /** Every comparison of `a` with the constant `b`, element by element, against the results
    * Scala's own comparisons give: `lt` and `eq` define the order. */
  private def everyComparison[E](using et: ElemType[E])(a: Array[et.Host], b: Array[et.Host])(
      lt: (et.Host, et.Host) => Boolean,
      eq: (et.Host, et.Host) => Boolean
  ): IO[Unit] =
    val s     = Shape(_X := a.length)
    val other = Const.fromArray[E](s)(b)
    def expected(op: Comparison): List[Boolean] =
      a.toList.zip(b.toList).map { (x, y) =>
        op match
          case Comparison.Eq => eq(x, y)
          case Comparison.Ne => !eq(x, y)
          case Comparison.Lt => lt(x, y)
          case Comparison.Le => lt(x, y) || eq(x, y)
          case Comparison.Gt => lt(y, x)
          case Comparison.Ge => lt(y, x) || eq(x, y)
      }
    Comparison.values.toList.traverse_ { op =>
      resultAs[E, Bool](s)(a)(_.compare(op, other)).map(r => assertEquals(r, expected(op), s"${et.name} ${op.name}"))
    }

  test("u8 compares unsigned"):
    everyComparison[U8](Array(0, 100, 200, 255), Array(0, 200, 100, 128))(_ < _, _ == _)

  test("i32 and i64, at the ends of their ranges"):
    everyComparison[I32](Array(Int.MinValue, -1, 0, Int.MaxValue), Array(0, -1, 1, Int.MinValue))(_ < _, _ == _) *>
      everyComparison[I64](Array(Long.MinValue, -1L, 0L, Long.MaxValue), Array(0L, -1L, 1L, Long.MinValue))(_ < _, _ == _)

  test("floating point: NaN is unequal to everything, itself included, and -0.0 equals 0.0"):
    everyComparison[F32](
      Array(Float.NaN, -0.0f, 1f, Float.NegativeInfinity, 3f),
      Array(Float.NaN, 0.0f, 2f, Float.NegativeInfinity, Float.NaN)
    )(_ < _, _ == _) *>
      // emulated F64 (a TPU) doesn't keep IEEE 754's rules for NaN and -0.0, or 1e308's range
      (if exactF64 then
         everyComparison[F64](
           Array(Double.NaN, -0.0, 1.5, Double.PositiveInfinity, 1.0),
           Array(1.0, 0.0, 1.5, 1e308, Double.NaN)
         )(_ < _, _ == _)
       else IO.unit)

  test("bool orders false before true"):
    everyComparison[Bool](Array(false, false, true, true), Array(false, true, false, true))((x, y) => !x && y, _ == _)

  test("the operator forms are the comparisons"):
    val s      = Shape(_X := 4)
    val values = Array(1, 2, 3, 4)
    val forms: List[(Expr[U8] => Expr[Bool], Comparison)] = List(
      (_ === 3, Comparison.Eq), (_ =!= 3, Comparison.Ne), (_ < 3, Comparison.Lt),
      (_ <= 3, Comparison.Le), (_ > 3, Comparison.Gt), (_ >= 3, Comparison.Ge)
    )
    forms.traverse_ { (form, op) =>
      for
        viaOperator <- resultAs[U8, Bool](s)(values)(form)
        viaCompare  <- resultAs[U8, Bool](s)(values)(_.compare(op, 3))
      yield assertEquals(viaOperator, viaCompare, op.name)
    } *> resultAs[U8, Bool](s)(values)(_ <= 2).map(assertEquals(_, List(true, true, false, false)))

  test("a plain value takes the tensor's shape, size variables included"):
    val H = Size("h")
    val p = Program("p")(Input[I32]("x", ShapeExpr(_X := H, _Y := 2)))(_ > 0)
    assertEquals(p.outputs.head._2.shape, ShapeExpr(_X := H, _Y := 2))
    executor.use { ex =>
      ex.compile(p, Sizing(H := 3)).flatMap { c =>
        HostTensor.fromArray[IO, I32](Shape(_X := 3, _Y := 2))(Array(-1, 0, 1, 2, -3, 4)).use { t =>
          c.run(t).use(out => IO(assertEquals(out.toArray.toList, List(false, false, true, true, false, true))))
        }
      }
    }

  test("a plain value that isn't valid for the element type is rejected"):
    val x = Input[U8]("x", Shape(_X := 3))
    assertEquals(intercept[IllegalArgumentException](x === 300).getMessage, "300 is not a valid u8")

  test("operands of different shapes are rejected when the node is built"):
    val x = Input[I32]("x", Shape(_X := 3))
    val e = intercept[IllegalArgumentException](x.compare(Comparison.Lt, Const.fromArray[I32](Shape(_X := 4))(Array(1, 2, 3, 4))))
    assertEquals(e.getMessage, "compare needs its operands to have the same shape, but the left operand has size 3 along _X and the right operand has 4")

  test("operands with different size variables are checked when the program is compiled"):
    val H = Size("h")
    val W = Size("w")
    val p = Program("p")((Input[U8]("a", ShapeExpr(_X := H)), Input[U8]("b", ShapeExpr(_X := W))))((a, b) => a < b)
    executor.use { ex =>
      ex.compile(p, Sizing(H := 3, W := 3)) *>
        ex.compile(p, Sizing(H := 3, W := 4)).intercept[CompileException].map { e =>
          assertEquals(e.getMessage, "compare needs its operands to have the same shape, but the left operand has size 3 along _X and the right operand has 4")
        }
    }

end CompareSuite

/** The compare tests on the CPU executor. */
class CompareSpec extends CompareSuite(CpuExecutor.resource[IO], bothWays = true)
