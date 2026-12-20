package bmaso.tensoralg

import cats.effect.{IO, Resource}

/** The slice tests every executor must pass. */
abstract class SliceSuite(executor: Resource[IO, Executor[IO]], bothWays: Boolean = false)
    extends OperationSuite(executor, bothWays):

  private val sq4    = Shape(_X := 4, _Y := 4)
  private val values = (0 until 16).toArray // value = x + 4y

  test("the interior of a 4×4 tensor"):
    result[I32](sq4)(values)(_.slice(from = Index(_X := 1, _Y := 1), size = Shape(_X := 2, _Y := 2)))
      .map(assertEquals(_, List(5, 6, 9, 10)))

  test("one row: the result's support loses _Y"):
    val in = Input[I32]("in", sq4)
    assertEquals(in.slice(Index(_Y := 2), Shape(_X := 4)).shape, ShapeExpr(_X := 4))
    result[I32](sq4)(values)(_.slice(Index(_Y := 2), Shape(_X := 4))).map(assertEquals(_, List(8, 9, 10, 11)))

  test("one column: not contiguous in the input"):
    result[I32](sq4)(values)(_.slice(Index(_X := 1), Shape(_Y := 4))).map(assertEquals(_, List(1, 5, 9, 13)))

  test("a single element"):
    result[I32](sq4)(values)(_.slice(Index(_X := 3, _Y := 2), Shape.scalar)).map(assertEquals(_, List(11)))

  test("a slice of a slice"):
    result[I32](sq4)(values)(
      _.slice(Index(_X := 1, _Y := 1), Shape(_X := 3, _Y := 3))
        .slice(Index(_X := 1), Shape(_X := 2, _Y := 2))
    ).map(assertEquals(_, List(6, 7, 10, 11)))

  test("a sparse input"):
    result[F64](Shape(_X := 2, _P := 3))(Array(0.0, 1.0, 2.0, 3.0, 4.0, 5.0))(
      _.slice(Index(_P := 1), Shape(_X := 2, _P := 2))
    ).map(assertEquals(_, List(2.0, 3.0, 4.0, 5.0)))

  // --- steps -------------------------------------------------------------------------------

  test("every other element, along one dimension and along two"):
    result[I32](sq4)(values)(_.slice(Index.origin, Shape(_X := 2, _Y := 4), step = Shape(_X := 2)))
      .map(assertEquals(_, List(0, 2, 4, 6, 8, 10, 12, 14))) *>
      result[I32](sq4)(values)(_.slice(Index(_X := 1, _Y := 1), Shape(_X := 2, _Y := 2), step = Shape(_X := 2, _Y := 2)))
        .map(assertEquals(_, List(5, 7, 13, 15)))

  test("a step that doesn't divide the size, and a step larger than it"):
    val seven = (0 until 7).toArray
    result[I32](Shape(_X := 7))(seven)(_.slice(Index(_X := 1), Shape(_X := 2), step = Shape(_X := 4)))
      .map(assertEquals(_, List(1, 5))) *>
      result[I32](Shape(_X := 7))(seven)(_.slice(Index(_X := 2), Shape.scalar, step = Shape(_X := 9)))
        .map(assertEquals(_, List(2)))

  test("steps through other views: a translation, a pivot, a broadcast and a join"):
    val eight = (0 until 8).toArray
    val v8    = Shape(_X := 8)
    result[I32](v8)(eight)(_.translate(Offset(_X := 3), fill = -1).slice(Index(_X := 1), Shape(_X := 3), step = Shape(_X := 3)))
      .map(assertEquals(_, List(-1, 1, 4))) *>
      result[I32](sq4)(values)(_.pivot(_X, _Y).slice(Index.origin, Shape(_X := 2, _Y := 2), step = Shape(_X := 3, _Y := 2)))
        .map(assertEquals(_, List(0, 12, 2, 14))) *>
      result[I32](Shape(_X := 3))(Array(0, 1, 2))(_.broadcast(_X := 12).slice(Index(_X := 1), Shape(_X := 5), step = Shape(_X := 2)))
        .map(assertEquals(_, List(1, 0, 2, 1, 0))) *>
      result[I32](Shape(_X := 3))(Array(0, 1, 2))(_.broadcast(_X := 12).slice(Index(_X := 2), Shape(_X := 4), step = Shape(_X := 3)))
        .map(assertEquals(_, List(2, 2, 2, 2))) *>
      result[I32](v8)(eight)(x => x.join(_X, x.translate(Offset(_X := 1), fill = 9)).slice(Index(_X := 5), Shape(_X := 4), step = Shape(_X := 3)))
        .map(assertEquals(_, List(5, 9, 2, 5)))

  test("a strided slice that doesn't fit is rejected, naming its step"):
    val e = intercept[IllegalArgumentException](Input[I32]("in", sq4).slice(Index(_X := 1), Shape(_X := 2, _Y := 4), step = Shape(_X := 3)))
    assertEquals(e.getMessage, "slice from {_X: 1} size {_X: 2, _Y: 4} step {_X: 3} does not fit inside its input, which has size 4 along _X")

  test("show prints a slice's step, when it has one"):
    val in = Input[I32]("in", sq4)
    assertEquals(Program.describe(in.slice(Index.origin, Shape(_X := 2, _Y := 4), step = Shape(_X := 2)), _ => "%0"),
      "slice %0 from {} size {_X: 2, _Y: 4} step {_X: 2}")

  test("a slice that doesn't fit is rejected when the node is built, if sizes are known"):
    val in = Input[I32]("in", sq4)
    val e1 = intercept[IllegalArgumentException](in.slice(Index(_Y := 3), Shape(_X := 4, _Y := 2)))
    assertEquals(
      e1.getMessage,
      "slice from {_Y: 3} size {_X: 4, _Y: 2} does not fit inside its input, which has size 4 along _Y"
    )
    val e2 = intercept[IllegalArgumentException](Input[I32]("v", Shape(_X := 4)).slice(Index(_Y := 1), Shape(_X := 1)))
    assertEquals(
      e2.getMessage,
      "slice from {_Y: 1} size {} does not fit inside its input, which has size 1 along _Y"
    )

  test("with size variables, the slice is checked when the program is compiled"):
    val H    = Size("h")
    val W    = Size("w")
    val grid = Input[I32]("grid", ShapeExpr(_X := H, _Y := W))
    val p    = Program("p")(grid)(g => g.slice(Index(_Y := 3), Shape(_X := 2, _Y := 2)))
    executor.use { executor =>
      executor.compile(p, Sizing(H := 4, W := 5)) *>
        executor
          .compile(p, Sizing(H := 4, W := 4))
          .intercept[CompileException]
          .map { e =>
            assertEquals(
              e.getMessage,
              "slice from {_Y: 3} size {_X: 2, _Y: 2} does not fit inside its input, which has size 4 along _Y"
            )
          }
    }


  test("bool"):
    result[Bool](Shape(_X := 4))(Array(true, false, false, true))(_.slice(Index(_X := 1), Shape(_X := 3)))
      .map(assertEquals(_, List(false, false, true)))

end SliceSuite
