package bmaso.tensoralg

import cats.effect.{IO, Resource}

/** The pivot tests every executor must pass. */
abstract class PivotSuite(executor: Resource[IO, Executor[IO]], bothWays: Boolean = false)
    extends OperationSuite(executor, bothWays):

  private val m3x2   = Shape(_X := 3, _Y := 2)
  private val values = (0 until 6).toArray // value = x + 3y

  test("pivoting _X and _Y transposes a matrix"):
    val in = Input[I32]("in", m3x2)
    assertEquals(in.pivot(_X, _Y).shape, ShapeExpr(_X := 2, _Y := 3))
    result[I32](m3x2)(values)(_.pivot(_X, _Y)).map(assertEquals(_, List(0, 3, 1, 4, 2, 5)))

  test("pivot(d, d) changes nothing"):
    result[I32](m3x2)(values)(_.pivot(_Y, _Y)).map(assertEquals(_, values.toList))

  test("pivoting with a dimension outside the support moves the size"):
    val in = Input[I32]("in", Shape(_X := 3))
    assertEquals(in.pivot(_X, _Z).shape, ShapeExpr(_Z := 3))
    result[I32](Shape(_X := 3))(Array(1, 2, 3))(_.pivot(_X, _Z)).map(assertEquals(_, List(1, 2, 3)))

  test("size variables are swapped too"):
    val H = Size("h")
    assertEquals(Input[I32]("in", ShapeExpr(_X := H, _Y := 2)).pivot(_X, _Y).shape, ShapeExpr(_X := 2, _Y := H))

  test("pivoting twice changes nothing"):
    result[I32](m3x2)(values)(_.pivot(_X, _Y).pivot(_X, _Y)).map(assertEquals(_, values.toList))

end PivotSuite
