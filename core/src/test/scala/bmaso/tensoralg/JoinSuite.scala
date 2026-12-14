package bmaso.tensoralg

import cats.effect.{IO, Resource}

/** The join tests every executor must pass. */
abstract class JoinSuite(executor: Resource[IO, Executor[IO]], bothWays: Boolean = false)
    extends OperationSuite(executor, bothWays):

  // --- stacking and concatenating ------------------------------------------------------------

  test("stacking two vectors along _Y"):
    val b = Const.fromArray[U8](Shape(_X := 3))(Array(4, 5, 6))
    result[U8](Shape(_X := 3))(Array(1, 2, 3))(_.join(_Y, b)).map(assertEquals(_, List(1, 2, 3, 4, 5, 6)))

  test("stacking two matrices along _Z"):
    val b = Const.fromArray[U8](Shape(_X := 3, _Y := 2))(Array(7, 8, 9, 10, 11, 12))
    result[U8](Shape(_X := 3, _Y := 2))((1 to 6).toArray)(_.join(_Z, b)).map(assertEquals(_, (1 to 12).toList))

  test("concatenating along _X: each row comes from both parts"):
    val b = Const.fromArray[U8](Shape(_Y := 2))(Array(5, 6))
    result[U8](Shape(_X := 2, _Y := 2))(Array(1, 2, 3, 4))(_.join(_X, b)).map(assertEquals(_, List(1, 2, 5, 3, 4, 6)))

  test("concatenating along _Y"):
    val b = Const.fromArray[U8](Shape(_X := 2))(Array(5, 6))
    result[U8](Shape(_X := 2, _Y := 2))(Array(1, 2, 3, 4))(_.join(_Y, b)).map(assertEquals(_, List(1, 2, 3, 4, 5, 6)))

  test("mixed sizes along the join dimension"):
    val b = Const.fromArray[U8](Shape(_X := 2))(Array(5, 6))
    val c = Const.fromArray[U8](Shape(_X := 2, _Z := 3))((7 to 12).toArray)
    result[U8](Shape(_X := 2, _Z := 2))(Array(1, 2, 3, 4))(_.join(_Z, b, c)).map(assertEquals(_, (1 to 12).toList))

  test("a single part is the part itself"):
    val in = Input[U8]("in", Shape(_X := 3))
    assert(in.join(_Z) eq in)

  test("a sparse support, joined along _P"):
    val b = Const.fromArray[U8](Shape(_X := 2))(Array(5, 6))
    result[U8](Shape(_X := 2, _P := 2))(Array(1, 2, 3, 4))(_.join(_P, b)).map(assertEquals(_, (1 to 6).toList))

  test("f64"):
    val b = Const.fromArray[F64](Shape(_Y := 2))(Array(0.5, 1.5))
    result[F64](Shape(_X := 1, _Y := 2))(Array(2.5, 3.5))(_.join(_X, b)).map(assertEquals(_, List(2.5, 0.5, 3.5, 1.5)))

  test("parts with different size variables are checked when the program is compiled"):
    val H = Size("h")
    val W = Size("w")
    val a = Input[U8]("a", ShapeExpr(_X := H))
    val b = Input[U8]("b", ShapeExpr(_X := W))
    val p = Program("p")((a, b))((x, y) => x.join(_Y, y))
    executor.use { executor =>
      executor.compile(p, Sizing(H := 3, W := 3)) *>
        executor.compile(p, Sizing(H := 3, W := 4)).intercept[CompileException].map { e =>
          assertEquals(
            e.getMessage,
            "join along _Y needs every part to have the same size along _X, but part 1 has h = 3 and part 2 has w = 4"
          )
        }
    }

  test("a size variable along the join dimension is rejected"):
    val a = Input[U8]("a", ShapeExpr(_X := Size("h")))
    val b = Input[U8]("b", Shape(_X := 2))
    val e = intercept[IllegalArgumentException](a.join(_X, b))
    assertEquals(e.getMessage, "join along _X needs a known size along _X, but part 1 has size h")

  test("different sizes along another dimension are rejected"):
    val a = Input[U8]("a", Shape(_X := 3, _Y := 3))
    val b = Input[U8]("b", Shape(_X := 3, _Y := 4))
    val e = intercept[IllegalArgumentException](a.join(_Z, b))
    assertEquals(e.getMessage, "join along _Z needs every part to have the same size along _Y, but part 1 has 3 and part 2 has 4")

  test("roll, built from slice and join"):
    result[U8](Shape(_X := 5))(Array(1, 2, 3, 4, 5))(JoinSuite.roll).map(assertEquals(_, List(4, 5, 1, 2, 3)))


  test("bool"):
    val b = Const.fromArray[Bool](Shape(_X := 2))(Array(false, true))
    result[Bool](Shape(_X := 2))(Array(true, true))(_.join(_Y, b)).map(assertEquals(_, List(true, true, false, true)))

end JoinSuite

object JoinSuite:

  /** Roll by two, from slice and join. */
  def roll(x: Expr[U8]): Expr[U8] =
    x.slice(Index(_X := 3), Shape(_X := 2)).join(_X, x.slice(Index.origin, Shape(_X := 3)))
