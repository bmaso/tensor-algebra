package bmaso.tensoralg

import cats.effect.{IO, Resource}

import OperationTesting.bits

/** The reduce tests every executor must pass; the CPU executor's also run its own tests. */
abstract class ReduceSuite(executor: Resource[IO, Executor[IO]], bothWays: Boolean = false)
    extends OperationSuite(executor, bothWays):


  // a 3×2 matrix with rows [1, 2, 3] and [4, 5, 6]
  private val m3x2   = Shape(_X := 3, _Y := 2)
  private val values = Array(1, 2, 3, 4, 5, 6)

  /** `op` on the 3×2 matrix, with views and with every view materialized. */
  private def onM(op: Expr[I32] => Expr[I32], expected: List[Int]): IO[Unit] =
    result[I32](m3x2)(values)(op).map(assertEquals(_, expected)) *>
      result[I32](m3x2, materializing)(values)(op).map(assertEquals(_, expected))

  // --- each reduction ------------------------------------------------------------------------

  test("sum, product, max and min of a vector"):
    val v = Shape(_X := 4)
    result[I32](v)(Array(3, -1, 4, 2))(_.reduce(_X)(Sum)).map(assertEquals(_, List(8))) *>
      result[I32](v)(Array(3, -1, 4, 2))(_.reduce(_X)(Product)).map(assertEquals(_, List(-24))) *>
      result[I32](v)(Array(3, -1, 4, 2))(_.reduce(_X)(Max)).map(assertEquals(_, List(4))) *>
      result[I32](v)(Array(3, -1, 4, 2))(_.reduce(_X)(Min)).map(assertEquals(_, List(-1)))

  test("reducing a matrix along _X gives a column along _Y"):
    onM(_.reduce(_X)(Sum), List(6, 15)) *> onM(_.reduce(_X)(Max), List(3, 6))

  test("reducing a matrix along _Y gives a row along _X"):
    onM(_.reduce(_Y)(Sum), List(5, 7, 9)) *> onM(_.reduce(_Y)(Product), List(4, 10, 18))

  test("reducing every dimension gives a scalar"):
    onM(_.reduce(_X, _Y)(Sum), List(21)) *> onM(_.reduce(_Y, _X)(Min), List(1))

  test("reducing a dimension of size 1 changes nothing"):
    onM(_.reduce(_Z)(Sum), values.toList)

  test("reducing no dimensions is the tensor itself"):
    val in = Input[U8]("in", Shape(_X := 3))
    assert(in.reduce()(Sum) eq in)

  test("a sparse support"):
    val s = Shape(_X := 2, _P := 3)
    result[I64](s)(Array(1L, 2L, 3L, 4L, 5L, 6L))(_.reduce(_P)(Sum)).map(assertEquals(_, List(9L, 12L)))

  test("a middle dimension of three"):
    val s = Shape(_X := 2, _Y := 2, _Z := 2)
    result[I32](s)((1 to 8).toArray)(_.reduce(_Y)(Sum)).map(assertEquals(_, List(4, 6, 12, 14)))

  // --- element types -------------------------------------------------------------------------

  test("integer sums and products wrap around"):
    result[U8](Shape(_X := 2))(Array(200, 100))(_.reduce(_X)(Sum)).map(assertEquals(_, List(44))) *>
      result[U8](Shape(_X := 2))(Array(16, 16))(_.reduce(_X)(Product)).map(assertEquals(_, List(0))) *>
      result[I32](Shape(_X := 2))(Array(Int.MaxValue, 1))(_.reduce(_X)(Sum)).map(assertEquals(_, List(Int.MinValue)))

  test("floating-point max and min: NaN wins, and -0.0 is smaller than 0.0"):
    result[F64](Shape(_X := 3))(Array(1.0, Double.NaN, 2.0))(_.reduce(_X)(Max))
      .map(r => assertEquals(bits(r), bits(List(Double.NaN)))) *>
      result[F32](Shape(_X := 2))(Array(0.0f, -0.0f))(_.reduce(_X)(Min))
        .map(r => assertEquals(bits(r), bits(List(-0.0f))))

  cpuTest("floating-point sums are a left fold in layout order"):
    val xs = Array(1e16, 1.0, -1e16, 1.0)
    result[F64](Shape(_X := 4))(xs)(_.reduce(_X)(Sum)).map(assertEquals(_, List(((1e16 + 1.0) + -1e16) + 1.0))) *>
      result[F64](Shape(_X := 2, _Y := 2))(xs)(_.reduce(_Y)(Sum)).map(assertEquals(_, List(1e16 + -1e16, 1.0 + 1.0)))

  // --- reading through views -----------------------------------------------------------------

  test("reducing a join, a broadcast and a pivot"):
    onM(m => m.join(_Z, m).reduce(_Z)(Sum), values.toList.map(_ * 2)) *>
      onM(_.broadcast(_Z := 3).reduce(_Z, _X)(Sum), List(18, 45)) *>
      onM(_.pivot(_X, _Y).reduce(_X)(Sum), List(5, 7, 9)) *>
      onM(m => m.slice(Index(_X := 1), Shape(_X := 2, _Y := 2)).join(_X, m).reduce(_X)(Max), List(3, 6))

  cpuTest("the Life neighbour count: nine translations stacked and summed"):
    val s      = Shape(_X := 4, _Y := 4)
    val grid   = Array(0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 1, 1)
    val f      = (i: Index) => grid((i(_X) + 4 * i(_Y)).toInt)
    val offsets = (for dy <- -1 to 1; dx <- -1 to 1 yield Offset(_X := dx, _Y := dy)).toList
    def count(g: Expr[U8]): Expr[U8] =
      val shifted = offsets.map(o => g.translate(o))
      shifted.head.join(_Z, shifted.tail*).reduce(_Z)(Sum)
    val expected = ReferenceModel.toList(s, i => offsets.map(o => ReferenceModel.translate(s, f, o, 0)(i)).sum)
    result[U8](s)(grid)(count).map(assertEquals(_, expected)) *>
      result[U8](s, materializing)(grid)(count).map(assertEquals(_, expected)) *>
      executor.use(_.compile(Program("count")(Input[U8]("g", s))(count), Sizing.empty)).map { c =>
        val lines = c.explain.linesIterator.toList
        assert(lines.exists(l => l.contains(" = join ") && l.endsWith("no memory")), c.explain)
        assert(lines.exists(l => l.contains(" = reduce ") && l.endsWith("new tensor per run, 16 B")), c.explain)
      }

  // --- shapes, errors, printouts -------------------------------------------------------------

  private val H     = Size("h")
  private val W     = Size("w")
  private val grid  = Input[I32]("grid", ShapeExpr(_X := H, _Y := W, _Z := 3))
  private val total = Program("total")(grid)(_.reduce(_Z, _X)(Sum))

  test("size variables along reduced dimensions disappear"):
    assertEquals(grid.reduce(_Z, _X)(Sum).shape, ShapeExpr(_Y := W))
    assertEquals(grid.reduce(_Y)(Max).shape, ShapeExpr(_X := H, _Z := 3))

  test("a dimension named twice is rejected"):
    val e = intercept[IllegalArgumentException](grid.reduce(_X, _Z, _X)(Sum))
    assertEquals(e.getMessage, "reduce names _X twice")

  test("show"):
    assertEquals(
      total.show,
      """program total
        |  %0 = input "grid" : i32{_X: h, _Y: w, _Z: 3}
        |  %1 = reduce %0 over _Z, _X with sum : i32{_Y: w}
        |  out "out0" = %1""".stripMargin
    )

  cpuTest("explain"):
    executor.use(_.compile(total, Sizing(H := 2, W := 4))).map { c =>
      assertEquals(
        c.explain,
        """compiled total for h = 2, w = 4, on cpu
          |  %0 = input "grid" : i32{_X: 2, _Y: 4, _Z: 3}       caller's tensor, 96 B
          |  %1 = reduce %0 over _Z, _X with sum : i32{_Y: 4}   new tensor per run, 16 B
          |  out "out0" = %1                                    copied into the output tensor, 16 B
          |  memory per run: 0 B for constants, 16 B for intermediates, 16 B for outputs (run only)""".stripMargin
      )
    }

  test("values with size variables"):
    executor.use(ex => ex.compile(total, Sizing(H := 2, W := 1)).flatMap { c =>
      HostTensor.fromArray[IO, I32](Shape(_X := 2, _Z := 3))((1 to 6).toArray).use { t =>
        c.run(t).use(out => IO(assertEquals(out.toArray.toList, List(21))))
      }
    })


  // --- the edges, on every executor ---------------------------------------------------------

  test("u8 max and min compare unsigned, and u8 sums wrap"):
    val v = Shape(_X := 4)
    val xs = Array(200, 255, 1, 100)
    result[U8](v)(xs)(_.reduce(_X)(Max)).map(assertEquals(_, List(255))) *>
      result[U8](v)(xs)(_.reduce(_X)(Min)).map(assertEquals(_, List(1))) *>
      result[U8](v)(xs)(_.reduce(_X)(Sum)).map(assertEquals(_, List(44)))

  test("the max of nothing but -inf is -inf, and the min of nothing but +inf is +inf"):
    val v = Shape(_X := 2)
    result[F64](v)(Array(Double.NegativeInfinity, Double.NegativeInfinity))(_.reduce(_X)(Max))
      .map(assertEquals(_, List(Double.NegativeInfinity))) *>
      result[F32](v)(Array(Float.PositiveInfinity, Float.PositiveInfinity))(_.reduce(_X)(Min))
        .map(assertEquals(_, List(Float.PositiveInfinity)))

  test("i64 products and i32 sums wrap; i32 max and min reach the ends"):
    result[I64](Shape(_X := 2))(Array(Long.MaxValue, 2L))(_.reduce(_X)(Product)).map(assertEquals(_, List(-2L))) *>
      result[I32](Shape(_X := 2))(Array(Int.MaxValue, 1))(_.reduce(_X)(Sum)).map(assertEquals(_, List(Int.MinValue))) *>
      result[I32](Shape(_X := 3))(Array(Int.MinValue, 0, Int.MaxValue))(_.reduce(_X)(Max)).map(assertEquals(_, List(Int.MaxValue))) *>
      result[I32](Shape(_X := 3))(Array(Int.MinValue, 0, Int.MaxValue))(_.reduce(_X)(Min)).map(assertEquals(_, List(Int.MinValue)))

  test("f32 max and min with NaN and signed zeros"):
    val v = Shape(_X := 3)
    result[F32](v)(Array(1f, Float.NaN, 2f))(_.reduce(_X)(Max)).map(r => assertEquals(bits(r), bits(List(Float.NaN)))) *>
      result[F32](v)(Array(0f, -0f, 0f))(_.reduce(_X)(Min)).map(r => assertEquals(bits(r), bits(List(-0f))))


  test("bool: Max is any and Min is all; Sum and Product are rejected"):
    val v = Shape(_X := 3)
    result[Bool](v)(Array(false, true, false))(_.reduce(_X)(Max)).map(assertEquals(_, List(true))) *>
      result[Bool](v)(Array(false, true, false))(_.reduce(_X)(Min)).map(assertEquals(_, List(false))) *>
      result[Bool](v)(Array(true, true, true))(_.reduce(_X)(Min)).map(assertEquals(_, List(true))) *>
      IO {
        val x = Input[Bool]("x", v)
        assertEquals(
          intercept[IllegalArgumentException](x.reduce(_X)(Sum)).getMessage,
          "`reduce` with Sum isn't defined for bool: use Max for any, Min for all, or cast to an integer type to count"
        )
        intercept[IllegalArgumentException](x.reduce(_X)(Product))
      }

end ReduceSuite

/** The reduce tests on the CPU executor. */
class ReduceSpec extends ReduceSuite(CpuExecutor.resource[IO], bothWays = true)

