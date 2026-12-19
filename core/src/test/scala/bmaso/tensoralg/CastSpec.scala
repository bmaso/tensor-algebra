package bmaso.tensoralg

import cats.effect.{IO, Resource}

import OperationTesting.bits

/** The cast tests every executor must pass; the CPU executor's also run its own tests.
  *
  * @param exactF64 whether the executor computes `F64` as IEEE 754 doubles: not on a TPU, which
  *                 emulates it with float32's range and about 48 bits of precision (see the
  *                 guide's "Differences between platforms"), so its `F64` results are compared
  *                 within a tolerance there, and tests of `F64`'s edge cases are left out
  */
abstract class CastSuite(executor: Resource[IO, Executor[IO]], bothWays: Boolean = false, exactF64: Boolean = true)
    extends OperationSuite(executor, bothWays):


  /** `values` cast from `A` to `B`, compared bit for bit with `expected`. */
  private def check[A, B](using ea: ElemType[A], eb: ElemType[B])(values: Array[ea.Host], expected: List[eb.Host]): IO[Unit] =
    resultAs[A, B](Shape(_X := values.length))(values)(_.cast[B])
      .map { r =>
        if !exactF64 && (ea.kind == ElemKind.F64 || eb.kind == ElemKind.F64) then
          assert(OperationTesting.close(r, expected), s"${ea.name} to ${eb.name}: $r, expected $expected")
        else assertEquals(bits(r), bits(expected), s"${ea.name} to ${eb.name}")
      }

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

  cpuTest("explain"):
    executor.use(_.compile(counts, Sizing(N := 4))).map { c =>
      assertEquals(
        c.explain,
        """compiled counts for n = 4, on cpu
          |  %0 = input "c" : u8{_X: 4}         caller's tensor, 4 B
          |  %1 = cast %0 to i64 : i64{_X: 4}   new tensor per run, 32 B
          |  out "out0" = %1                    copied into the output tensor, 32 B
          |  memory per run: 0 B for constants, 32 B for intermediates, 32 B for outputs (run only)""".stripMargin
      )
    }


  // --- the edges, on every executor ---------------------------------------------------------

  test("f32 to i32 at the edges: 2^31 saturates, the largest f32 below it doesn't"):
    check[F32, I32](
      Array(2147483648f, -2147483648f, 2147483520f, -2147483904f, Float.PositiveInfinity, Float.NegativeInfinity, Float.NaN, -0.5f, 0.5f, -2.9f),
      List(Int.MaxValue, Int.MinValue, 2147483520, Int.MinValue, Int.MaxValue, Int.MinValue, 0, 0, 0, -2)
    )

  test("f64 to i32 at the edges: values just past the ends truncate into range"):
    check[F64, I32](
      Array(2147483647.9, 2147483648.0, -2147483648.9, -2147483649.0, 1e300, -1e300, Double.NaN),
      List(Int.MaxValue, Int.MaxValue, Int.MinValue, Int.MinValue, Int.MaxValue, Int.MinValue, 0)
    )

  test("floating point to u8 at the edges"):
    check[F64, U8](Array(-0.5, -1.0, 255.9, 256.0, -0.0, 1e10, Double.NaN), List(0, 0, 255, 255, 0, 255, 0)) *>
      check[F32, U8](Array(255.5f, 256f, -1f, -0.9f, Float.NaN), List(255, 255, 0, 0, 0))

  test("floating point to i64 at the edges"):
    check[F64, I64](
      Array(9.223372036854775807e18, -9.223372036854775808e18, 9.2233720368547748e18, -1e300, Double.NaN),
      List(Long.MaxValue, Long.MinValue, 9223372036854774784L, Long.MinValue, 0L)
    ) *>
      check[F32, I64](Array(9.223372e18f, -9.223372e18f, Float.NaN), List(Long.MaxValue, Long.MinValue, 0L))

  test("narrowing integers at the edges"):
    check[I64, U8](Array(300L, -1L, Long.MinValue, 255L), List(44, 255, 0, 255)) *>
      check[I64, I32](Array(Long.MaxValue, 4294967301L, -2147483649L), List(-1, 5, Int.MaxValue)) *>
      check[I32, U8](Array(256, -255, Int.MinValue), List(0, 1, 0))

  test("integers to floating point: the nearest value"):
    check[I64, F32](Array((1L << 24) + 1, Long.MaxValue), List(16777216f, 9.223372e18f)) *>
      check[I64, F64](Array((1L << 53) + 1, Long.MinValue), List(9007199254740992.0, -9.223372036854775808e18)) *>
      check[U8, F32](Array(255, 0), List(255f, 0f))

  test("f64 to f32: the nearest value, infinite out of range, NaN kept"):
    check[F64, F32](Array(1e40, -1e40, 0.1, Double.NaN), List(Float.PositiveInfinity, Float.NegativeInfinity, 0.1f, Float.NaN))


  // --- bool ---------------------------------------------------------------------------------

  test("to bool: whether the value isn't zero, so NaN is true and -0.0 false"):
    check[U8, Bool](Array(0, 1, 255), List(false, true, true)) *>
      check[I64, Bool](Array(0L, Long.MinValue), List(false, true)) *>
      check[F64, Bool](Array(0.0, -0.0, Double.NaN, 0.5, Double.NegativeInfinity), List(false, false, true, true, true)) *>
      check[F32, Bool](Array(-0.0f, Float.NaN), List(false, true))

  test("from bool: 1 and 0"):
    check[Bool, U8](Array(true, false), List(1, 0)) *>
      check[Bool, I32](Array(true, false), List(1, 0)) *>
      check[Bool, I64](Array(true, false), List(1L, 0L)) *>
      check[Bool, F32](Array(true, false), List(1f, 0f)) *>
      check[Bool, F64](Array(true, false), List(1.0, 0.0))

end CastSuite

/** The cast tests on the CPU executor. */
class CastSpec extends CastSuite(CpuExecutor.resource[IO], bothWays = true)

