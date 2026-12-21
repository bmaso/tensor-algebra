package bmaso.tensoralg

import cats.effect.{IO, Resource}

import OperationTesting.bits

/** The windowed-reduction tests every executor must pass. */
abstract class WindowSuite(executor: Resource[IO, Executor[IO]], bothWays: Boolean = false)
    extends OperationSuite(executor, bothWays):

  private val v4  = Shape(_X := 4)
  private val w3  = Shape(_X := 3)
  private val sq4 = Shape(_X := 4, _Y := 4)

  // --- each reduction -----------------------------------------------------------------------

  test("a window of 3 along _X, with each reduction; the edges count for nothing"):
    val xs = Array(1, 2, 3, 4)
    result[I32](v4)(xs)(_.reduceWindow(w3)(Sum)).map(assertEquals(_, List(3, 6, 9, 7))) *>
      result[I32](v4)(xs)(_.reduceWindow(w3)(Product)).map(assertEquals(_, List(2, 6, 24, 12))) *>
      result[I32](v4)(xs)(_.reduceWindow(w3)(Max)).map(assertEquals(_, List(2, 3, 4, 4))) *>
      result[I32](v4)(xs)(_.reduceWindow(w3)(Min)).map(assertEquals(_, List(1, 1, 2, 3)))

  test("a 3×3 sum: Life's count of each cell and its neighbours"):
    // a vertical blinker in a 4×4 grid
    val grid = Array(0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0)
    result[U8](sq4)(grid)(_.reduceWindow(Shape(_X := 3, _Y := 3))(Sum))
      .map(assertEquals(_, List(2, 2, 2, 0, 3, 3, 3, 0, 2, 2, 2, 0, 1, 1, 1, 0)))

  test("a 3-D window"):
    val s = Shape(_X := 2, _Y := 2, _Z := 2)
    result[I64](s)((1L to 8L).toArray)(_.reduceWindow(Shape(_X := 3, _Y := 3, _Z := 3))(Sum))
      .map(assertEquals(_, List.fill(8)(36L)))

  test("a window along a dimension the tensor lacks combines each element with the fill"):
    result[I32](v4)(Array(1, 2, 3, 4))(_.reduceWindow(Shape(_Y := 3))(Sum)).map(assertEquals(_, List(1, 2, 3, 4))) *>
      result[I32](v4)(Array(1, 2, 3, 4))(_.reduceWindow(Shape(_Y := 3), fill = Some(10))(Sum))
        .map(assertEquals(_, List(21, 22, 23, 24)))

  // --- offsets, steps and fills --------------------------------------------------------------------

  test("an even window with an offset, an off-centre offset, and one outside the window"):
    val xs = Array(1, 2, 3, 4)
    result[I32](v4)(xs)(_.reduceWindow(Shape(_X := 2), offset = Some(Offset.zero))(Sum)).map(assertEquals(_, List(3, 5, 7, 4))) *>
      result[I32](v4)(xs)(_.reduceWindow(Shape(_X := 2), offset = Some(Offset(_X := -1)))(Sum)).map(assertEquals(_, List(1, 3, 5, 7))) *>
      result[I32](v4)(xs)(_.reduceWindow(w3, offset = Some(Offset.zero))(Sum)).map(assertEquals(_, List(6, 9, 7, 4))) *>
      result[I32](v4)(xs)(_.reduceWindow(Shape(_X := 2), offset = Some(Offset(_X := 2)))(Sum)).map(assertEquals(_, List(7, 4, 0, 0)))

  test("a step: one result per window"):
    val xs = Array(1, 2, 3, 4)
    result[I32](v4)(xs)(_.reduceWindow(Shape(_X := 2), step = Shape(_X := 2), offset = Some(Offset.zero))(Sum))
      .map(assertEquals(_, List(3, 7))) *>
      result[I32](v4)(xs)(_.reduceWindow(w3, step = Shape(_X := 3))(Max)).map(assertEquals(_, List(2, 4))) *>
      result[I32](Shape(_X := 4, _Y := 2))((1 to 8).toArray)(
        _.reduceWindow(Shape(_X := 2, _Y := 2), step = Shape(_X := 2, _Y := 2), offset = Some(Offset.zero))(Sum)
      ).map(assertEquals(_, List(1 + 2 + 5 + 6, 3 + 4 + 7 + 8))) *>
      // a step alone, with a window of size 1: every other element
      result[I32](v4)(xs)(_.reduceWindow(Shape.scalar, step = Shape(_X := 2))(Sum)).map(assertEquals(_, List(1, 3)))

  test("a fill other than the identity"):
    val xs = Array(1, 2, 3, 4)
    result[I32](v4)(xs)(_.reduceWindow(w3, fill = Some(100))(Sum)).map(assertEquals(_, List(103, 6, 9, 107))) *>
      result[I32](v4)(xs)(_.reduceWindow(w3, fill = Some(9))(Max)).map(assertEquals(_, List(9, 3, 4, 9)))

  // --- element types --------------------------------------------------------------------------

  test("u8 sums wrap around"):
    result[U8](Shape(_X := 3))(Array(200, 100, 50))(_.reduceWindow(w3)(Sum)).map(assertEquals(_, List(44, 94, 150)))

  test("floating point: NaN wins for Max and Min, and -0.0 is smaller than 0.0"):
    result[F64](Shape(_X := 3))(Array(1.0, Double.NaN, 2.0))(_.reduceWindow(Shape(_X := 3))(Max))
      .map(r => assertEquals(bits(r), bits(List(Double.NaN, Double.NaN, Double.NaN)))) *>
      result[F32](Shape(_X := 2))(Array(0f, -0f))(_.reduceWindow(Shape(_X := 2), offset = Some(Offset.zero))(Min))
        .map(r => assertEquals(bits(r), bits(List(-0f, -0f))))

  test("f32 and f64 sums of small integers are exact"):
    result[F32](v4)(Array(1f, 2f, 3f, 4f))(_.reduceWindow(w3)(Sum)).map(assertEquals(_, List(3f, 6f, 9f, 7f))) *>
      result[F64](v4)(Array(1.0, 2.0, 3.0, 4.0))(_.reduceWindow(w3)(Sum)).map(assertEquals(_, List(3.0, 6.0, 9.0, 7.0)))

  test("bool: Max is any and Min is all, over the window"):
    val bs = Array(false, true, false, false)
    result[Bool](v4)(bs)(_.reduceWindow(w3)(Max)).map(assertEquals(_, List(true, true, true, false))) *>
      result[Bool](v4)(Array(true, true, true, false))(_.reduceWindow(w3)(Min)).map(assertEquals(_, List(true, true, false, false)))

  // --- shapes and errors --------------------------------------------------------------------

  test("size variables: the result has the input's shape"):
    val H = Size("h")
    val W = Size("w")
    val p = Program("p")(Input[U8]("g", ShapeExpr(_X := W, _Y := H)))(_.reduceWindow(Shape(_X := 3, _Y := 3))(Max))
    assertEquals(p.outputs.head._2.shape, ShapeExpr(_X := W, _Y := H))
    executor.use { ex =>
      ex.compile(p, Sizing(W := 3, H := 1)).flatMap { c =>
        HostTensor.fromArray[IO, U8](Shape(_X := 3))(Array(5, 1, 2)).use { t =>
          c.run(t).use(out => IO(assertEquals(out.toArray.toList, List(5, 5, 2))))
        }
      }
    }

  test("a window of size 1 is the tensor itself"):
    val x = Input[I32]("x", v4)
    assert(x.reduceWindow(Shape.scalar)(Sum) eq x)
    assert(x.reduceWindow(Shape(_X := 1))(Max) eq x)

  test("errors are reported when the node is built"):
    val x = Input[I32]("x", v4)
    assertEquals(
      intercept[IllegalArgumentException](x.reduceWindow(Shape(_X := 2))(Sum)).getMessage,
      "reduceWindow needs an offset for a window of even size 2 along _X"
    )
    assertEquals(
      intercept[IllegalArgumentException](
        Input[I32]("x", ShapeExpr(_X := Size("n"))).reduceWindow(w3, step = Shape(_X := 2))(Sum)
      ).getMessage,
      "reduceWindow with a step needs known sizes, but the tensor has size n along _X"
    )
    assertEquals(
      intercept[IllegalArgumentException](Input[U8]("u", v4).reduceWindow(w3, fill = Some(256))(Sum)).getMessage,
      "256 is not a valid u8"
    )
    assertEquals(
      intercept[IllegalArgumentException](Input[Bool]("b", v4).reduceWindow(w3)(Sum)).getMessage,
      "`reduceWindow` with Sum isn't defined for bool: use Max for any, Min for all, or cast to an integer type to count"
    )

end WindowSuite

/** The windowed-reduction tests on the CPU executor, and those particular to it. */
class WindowSpec extends WindowSuite(CpuExecutor.resource[IO], bothWays = true):

  test("explain: a window is a new tensor, reading views of its input"):
    val p = Program("count")(Input[U8]("g", Shape(_X := 4, _Y := 4)))(_.reduceWindow(Shape(_X := 3, _Y := 3))(Sum))
    CpuExecutor.resource[IO].use(_.compile(p, Sizing.empty)).map { c =>
      val line = c.explain.linesIterator.find(_.contains(" = reduceWindow ")).getOrElse("")
      assert(line.endsWith("new tensor per run, 16 B (implemented directly: a window of 9 views of %0)"), c.explain)
    }

end WindowSpec
