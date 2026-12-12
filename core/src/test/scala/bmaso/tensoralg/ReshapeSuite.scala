package bmaso.tensoralg

import cats.effect.{IO, Resource}

/** The reshape tests every executor must pass. */
abstract class ReshapeSuite(executor: Resource[IO, Executor[IO]], bothWays: Boolean = false)
    extends OperationSuite(executor, bothWays):

  test("3×3 to 9 and back"):
    result[I32](Shape(_X := 3, _Y := 3))((1 to 9).toArray)(_.reshape(Shape(_Z := 9)))
      .map(assertEquals(_, (1 to 9).toList)) *>
      result[I32](Shape(_Z := 9))((1 to 9).toArray)(_.reshape(Shape(_X := 3, _Y := 3)))
        .map(assertEquals(_, (1 to 9).toList))

  test("2×6 to 3×4 keeps layout order"):
    result[I32](Shape(_X := 2, _Y := 6))((0 until 12).toArray)(_.reshape(Shape(_X := 3, _Y := 4)))
      .map(assertEquals(_, (0 until 12).toList))

  test("to a sparse shape, and a scalar"):
    result[I32](Shape(_X := 6))((0 until 6).toArray)(_.reshape(Shape(_X := 2, _P := 3)))
      .map(assertEquals(_, (0 until 6).toList)) *>
      result[F64](Shape.scalar)(Array(2.5))(_.reshape(Shape.scalar)).map(assertEquals(_, List(2.5)))

  test("the element counts must match"):
    val in = Input[I32]("in", Shape(_X := 3, _Y := 3))
    val e  = intercept[IllegalArgumentException](in.reshape(Shape(_X := 4, _Y := 2)))
    assertEquals(e.getMessage, "reshape to {_X: 4, _Y: 2} has 8 elements, but its input has 9")

  test("the input's shape must be concrete"):
    val in = Input[I32]("in", ShapeExpr(_X := Size("h")))
    val e  = intercept[IllegalArgumentException](in.reshape(Shape(_X := 4)))
    assertEquals(e.getMessage, "reshape needs an input of concrete shape, got {_X: h}")

end ReshapeSuite
