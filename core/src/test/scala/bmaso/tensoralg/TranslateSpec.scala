package bmaso.tensoralg

import cats.effect.{IO, Resource}


/** The translate tests every executor must pass; the CPU executor's also run its own tests. */
abstract class TranslateSuite(executor: Resource[IO, Executor[IO]], bothWays: Boolean = false)
    extends OperationSuite(executor, bothWays):

  private val line3 = Shape(_X := 3)
  private val sq3   = Shape(_X := 3, _Y := 3)

  test("a positive offset moves data towards higher coordinates"):
    result[U8](line3)(Array(1, 2, 3))(_.translate(Offset(_X := 1))).map(assertEquals(_, List(0, 1, 2)))

  test("a negative offset moves data towards lower coordinates"):
    result[U8](line3)(Array(1, 2, 3))(_.translate(Offset(_X := -1))).map(assertEquals(_, List(2, 3, 0)))

  test("a custom fill value"):
    result[U8](line3)(Array(1, 2, 3))(_.translate(Offset(_X := 1), fill = 9))
      .map(assertEquals(_, List(9, 1, 2)))

  test("translating along two dimensions at once"):
    // out(x, y) = in(x - 1, y + 1)
    result[U8](sq3)(Array(1, 2, 3, 4, 5, 6, 7, 8, 9))(_.translate(Offset(_X := 1, _Y := -1)))
      .map(assertEquals(_, List(0, 4, 5, 0, 7, 8, 0, 0, 0)))

  test("an offset of zero leaves the tensor unchanged"):
    result[I32](sq3)((1 to 9).toArray)(_.translate(Offset.zero)).map(assertEquals(_, (1 to 9).toList)) *>
      result[I32](sq3)((1 to 9).toArray)(_.translate(Offset(_X := 0)))
        .map(assertEquals(_, (1 to 9).toList))

  test("a sparse support"):
    result[U8](Shape(_X := 2, _P := 2))(Array(1, 2, 3, 4))(_.translate(Offset(_P := 1)))
      .map(assertEquals(_, List(0, 0, 1, 2)))

  test("an offset at least as large as the size gives nothing but fill"):
    result[U8](line3)(Array(1, 2, 3))(_.translate(Offset(_X := 3), fill = 5))
      .map(assertEquals(_, List(5, 5, 5))) *>
      result[U8](line3)(Array(1, 2, 3))(_.translate(Offset(_X := Long.MinValue), fill = 5))
        .map(assertEquals(_, List(5, 5, 5)))

  test("a non-zero offset along a dimension of size 1 gives nothing but fill"):
    result[U8](line3)(Array(1, 2, 3))(_.translate(Offset(_Y := 1), fill = 7))
      .map(assertEquals(_, List(7, 7, 7)))

  test("a scalar"):
    result[F64](Shape.scalar)(Array(2.5))(_.translate(Offset.zero)).map(assertEquals(_, List(2.5))) *>
      result[F64](Shape.scalar)(Array(2.5))(_.translate(Offset(_X := 1), fill = -1.0))
        .map(assertEquals(_, List(-1.0)))

  test("every element type"):
    result[I64](line3)(Array(1L, 2L, 3L))(_.translate(Offset(_X := 1), fill = Long.MinValue))
      .map(assertEquals(_, List(Long.MinValue, 1L, 2L))) *>
      result[F32](line3)(Array(1f, 2f, 3f))(_.translate(Offset(_X := -2), fill = Float.NaN)).map { r =>
        assertEquals(r.head, 3f)
        assert(r.tail.forall(_.isNaN))
      } *>
      result[F64](line3)(Array(0.5, 1.5, 2.5))(_.translate(Offset(_X := 1)))
        .map(assertEquals(_, List(0.0, 0.5, 1.5)))

  test("an invalid fill value is rejected when the node is built"):
    val in = Input[U8]("in", line3)
    val e  = intercept[IllegalArgumentException](in.translate(Offset(_X := 1), fill = 256))
    assertEquals(e.getMessage, "256 is not a valid u8")

  test("the result has the input's shape, symbolic sizes included"):
    val H  = Size("h")
    val in = Input[U8]("in", ShapeExpr(_X := H, _Y := 4))
    val t  = in.translate(Offset(_X := 1))
    assertEquals(t.shape, ShapeExpr(_X := H, _Y := 4))
    val p = Program("p")(in)(x => x.translate(Offset(_Y := 1)))
    executor.use(ex => ex.compile(p, Sizing(H := 2)).flatMap { c =>
      HostTensor.tabulate[IO, U8](Shape(_X := 2, _Y := 4))(i => (i(_X) + 2 * i(_Y)).toInt).use { in =>
        c.run(in).use(out => IO(assertEquals(out.toArray.toList, List(0, 0, 0, 1, 2, 3, 4, 5))))
      }
    })


  test("bool: false is the default fill"):
    result[Bool](Shape(_X := 3))(Array(true, false, true))(_.translate(Offset(_X := 1)))
      .map(assertEquals(_, List(false, true, false))) *>
      result[Bool](Shape(_X := 3))(Array(true, false, true))(_.translate(Offset(_X := -1), fill = true))
        .map(assertEquals(_, List(false, true, true)))

end TranslateSuite

/** The translate tests on the CPU executor. */
class TranslateSpec extends TranslateSuite(CpuExecutor.resource[IO], bothWays = true)

