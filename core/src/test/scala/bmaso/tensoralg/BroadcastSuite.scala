package bmaso.tensoralg

import cats.effect.{IO, Resource}

/** The broadcast tests every executor must pass. */
abstract class BroadcastSuite(executor: Resource[IO, Executor[IO]], bothWays: Boolean = false)
    extends OperationSuite(executor, bothWays):

  private val line3 = Shape(_X := 3)

  test("along a new dimension"):
    result[U8](line3)(Array(1, 2, 3))(_.broadcast(_Y := 2)).map(assertEquals(_, List(1, 2, 3, 1, 2, 3)))

  test("along _X from size 1"):
    result[U8](Shape(_Y := 3))(Array(1, 2, 3))(_.broadcast(_X := 2))
      .map(assertEquals(_, List(1, 1, 2, 2, 3, 3)))

  test("a scalar along two dimensions at once"):
    result[U8](Shape.scalar)(Array(7))(_.broadcast(_X := 2, _Y := 2)).map(assertEquals(_, List(7, 7, 7, 7)))

  test("repeats along a dimension of size greater than 1"):
    result[U8](line3)(Array(1, 2, 3))(_.broadcast(_X := 6)).map(assertEquals(_, List(1, 2, 3, 1, 2, 3)))

  test("repeats along two dimensions"):
    val row0 = List(1, 2, 1, 2)
    val row1 = List(3, 4, 3, 4)
    result[U8](Shape(_X := 2, _Y := 2))(Array(1, 2, 3, 4))(_.broadcast(_X := 4, _Y := 6))
      .map(assertEquals(_, List.fill(3)(row0 ++ row1).flatten))

  test("repeats combined with broadcasting from size 1"):
    result[U8](Shape(_X := 2))(Array(1, 2))(_.broadcast(_X := 4, _Z := 2))
      .map(assertEquals(_, List(1, 2, 1, 2, 1, 2, 1, 2)))

  test("a target equal to the input's size changes nothing"):
    result[U8](line3)(Array(1, 2, 3))(_.broadcast(_X := 3)).map(assertEquals(_, List(1, 2, 3)))

  test("a sparse support"):
    result[U8](Shape(_X := 2, _P := 2))(Array(1, 2, 3, 4))(_.broadcast(_Y := 2))
      .map(assertEquals(_, List(1, 2, 1, 2, 3, 4, 3, 4)))

  test("f64"):
    result[F64](Shape(_X := 2))(Array(0.5, 1.5))(_.broadcast(_X := 4))
      .map(assertEquals(_, List(0.5, 1.5, 0.5, 1.5)))

  test("a target that is not a multiple is rejected when the node is built"):
    val in = Input[U8]("in", line3)
    val e  = intercept[IllegalArgumentException](in.broadcast(_X := 4))
    assertEquals(e.getMessage, "broadcast to {_X: 4} needs a multiple of the input's size 3 along _X")

  test("invalid targets are rejected"):
    val in = Input[U8]("in", line3)
    assertEquals(
      intercept[IllegalArgumentException](in.broadcast(_Y := 0)).getMessage,
      "broadcast size along _Y must be >= 1, got 0"
    )
    assertEquals(
      intercept[IllegalArgumentException](in.broadcast(_Y := 2, _Y := 4)).getMessage,
      "dimension _Y is given more than once"
    )

  test("size-variable targets are checked when the program is compiled"):
    val H  = Size("h")
    val W  = Size("w")
    val in = Input[U8]("in", Shape(_X := 2))
    val b  = in.broadcast(_X := H, _Y := W)
    assertEquals(b.shape, ShapeExpr(_X := H, _Y := W))
    val p = Program("p")(in)(x => x.broadcast(_X := H, _Y := W))
    executor.use { executor =>
      executor.compile(p, Sizing(H := 4, W := 2)).flatMap { c =>
        HostTensor.fromArray[IO, U8](Shape(_X := 2))(Array(5, 6)).use { t =>
          c.run(t).use(out => IO(assertEquals(out.toArray.toList, List(5, 6, 5, 6, 5, 6, 5, 6))))
        }
      } *>
        executor.compile(p, Sizing(H := 3, W := 2)).intercept[CompileException].map { e =>
          assertEquals(e.getMessage, "broadcast to {_X: h, _Y: w} needs a multiple of the input's size 2 along _X")
        }
    }

end BroadcastSuite
