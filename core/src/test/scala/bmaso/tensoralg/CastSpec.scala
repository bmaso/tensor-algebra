package bmaso.tensoralg

import cats.effect.IO
import munit.CatsEffectSuite

import OperationTesting.{bits, resultAs}

class CastSpec extends CatsEffectSuite:

  private val materializing = CpuExecutor.resourceWith[IO](StoragePolicy.materializeAll)

  /** `values` cast from `A` to `B`, compared bit for bit with `expected`. */
  private def check[A, B](using ea: ElemType[A], eb: ElemType[B])(values: Array[ea.Host], expected: List[eb.Host]): IO[Unit] =
    resultAs[A, B](Shape(_X := values.length))(values)(_.cast[B])
      .map(r => assertEquals(bits(r), bits(expected), s"${ea.name} to ${eb.name}"))

  // --- integers ------------------------------------------------------------------------------

  test("widening integers is exact"):
    check[U8, I32](Array(0, 200, 255), List(0, 200, 255)) *>
      check[U8, I64](Array(0, 255), List(0L, 255L)) *>
      check[I32, I64](Array(-1, Int.MinValue, Int.MaxValue), List(-1L, Int.MinValue.toLong, Int.MaxValue.toLong))

  test("narrowing integers keeps the low bits"):
    check[I32, U8](Array(300, -1, 256, 255), List(44, 255, 0, 255)) *>
      check[I64, U8](Array(300L, -1L), List(44, 255)) *>
      check[I64, I32](Array(1L << 32, (1L << 32) + 5, -1L, Int.MaxValue.toLong + 1), List(0, 5, -1, Int.MinValue))

  test("integers become the nearest floating-point value"):
    check[I32, F32](Array(16777217, -3), List(16777216f, -3f)) *>
      check[I64, F64](Array((1L << 53) + 1, Long.MaxValue), List(9007199254740992.0, 9.223372036854775807e18)) *>
      check[U8, F64](Array(255), List(255.0))

  // --- floating point ------------------------------------------------------------------------

  test("between f32 and f64"):
    check[F32, F64](Array(0.1f, -0.0f, Float.NaN), List(0.1f.toDouble, -0.0, Double.NaN)) *>
      check[F64, F32](Array(0.1, 1e40, -1e40, -0.0), List(0.1f, Float.PositiveInfinity, Float.NegativeInfinity, -0.0f))

  test("floating point to integers truncates towards zero and saturates, with NaN as 0"):
    check[F64, U8](Array(300.7, -3.2, 254.9, Double.NaN, Double.PositiveInfinity), List(255, 0, 254, 0, 255)) *>
      check[F32, I32](Array(2.9f, -2.9f, 3e9f, -3e9f, Float.NaN), List(2, -2, Int.MaxValue, Int.MinValue, 0)) *>
      check[F64, I64](
        Array(-0.5, 1e19, -1e19, Double.NegativeInfinity, Double.NaN),
        List(0L, Long.MaxValue, Long.MinValue, Long.MinValue, 0L)
      )

  // --- nodes ---------------------------------------------------------------------------------

  test("casting to the same type is the tensor itself"):
    val in = Input[F32]("in", Shape(_X := 3))
    assert(in.cast[F32] eq in)

  test("a cast reads through views"):
    val m3x2 = Shape(_X := 3, _Y := 2)
    def op(m: Expr[U8]): Expr[I32] = m.pivot(_X, _Y).join(_Z, m.pivot(_X, _Y)).cast[I32]
    val expected = List(0, 3, 1, 4, 2, 5, 0, 3, 1, 4, 2, 5)
    resultAs[U8, I32](m3x2)((0 until 6).toArray)(op).map(assertEquals(_, expected)) *>
      resultAs[U8, I32](m3x2, materializing)((0 until 6).toArray)(op).map(assertEquals(_, expected))

  test("cast and then reduce: counting past 255"):
    resultAs[U8, I32](Shape(_X := 3))(Array(200, 200, 200))(_.cast[I32].reduce(_X)(Sum)).map(assertEquals(_, List(600)))

  private val N      = Size("n")
  private val counts = Program("counts")(Input[U8]("c", ShapeExpr(_X := N)))(_.cast[I64])

  test("show"):
    assertEquals(
      counts.show,
      """program counts
        |  %0 = input "c" : u8{_X: n}
        |  %1 = cast %0 to i64 : i64{_X: n}
        |  out "out0" = %1""".stripMargin
    )

  test("explain"):
    CpuExecutor.resource[IO].use(_.compile(counts, Sizing(N := 4))).map { c =>
      assertEquals(
        c.explain,
        """compiled counts for n = 4, on cpu
          |  %0 = input "c" : u8{_X: 4}         caller's tensor, 4 B
          |  %1 = cast %0 to i64 : i64{_X: 4}   new tensor per run, 32 B
          |  out "out0" = %1                    copied into the output tensor, 32 B
          |  memory per run: 0 B for constants, 32 B for intermediates, 32 B for outputs (run only)""".stripMargin
      )
    }

end CastSpec
