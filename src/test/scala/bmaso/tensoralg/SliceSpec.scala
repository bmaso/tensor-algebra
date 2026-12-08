package bmaso.tensoralg

import cats.effect.IO
import munit.CatsEffectSuite

import OperationTesting.result

class SliceSpec extends CatsEffectSuite:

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
    CpuExecutor.resource[IO].use { executor =>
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

  // --- translate and slice together --------------------------------------------------------

  private val H     = Size("h")
  private val W     = Size("w")
  private val grid  = Input[U8]("grid", ShapeExpr(_X := H, _Y := W))
  private val shifted =
    Program("shifted")(grid)(g => g.translate(Offset(_X := 1)).slice(Index(_X := 1), Shape(_X := 2, _Y := 3)))

  test("translate then slice: values"):
    CpuExecutor.resource[IO].use(_.compile(shifted, Sizing(H := 3, W := 3))).flatMap { c =>
      HostTensor.fromArray[IO, U8](Shape(_X := 3, _Y := 3))(Array(1, 2, 3, 4, 5, 6, 7, 8, 9)).use { in =>
        c.run(in).use(out => IO(assertEquals(out.toArray.toList, List(1, 2, 4, 5, 7, 8))))
      }
    }

  test("translate then slice: show"):
    assertEquals(
      shifted.show,
      """program shifted
        |  %0 = input "grid" : u8{_X: h, _Y: w}
        |  %1 = translate %0 by {_X: 1} fill 0 : u8{_X: h, _Y: w}
        |  %2 = slice %1 from {_X: 1} size {_X: 2, _Y: 3} : u8{_X: 2, _Y: 3}
        |  out "out0" = %2""".stripMargin
    )

  test("translate then slice: explain"):
    CpuExecutor.resource[IO].use(_.compile(shifted, Sizing(H := 3, W := 3))).map { c =>
      assertEquals(
        c.explain,
        """compiled shifted for h = 3, w = 3, on cpu
          |  %0 = input "grid" : u8{_X: 3, _Y: 3}                                caller's tensor, 9 B
          |  %1 = translate %0 by {_X: 1} fill 0 : u8{_X: 3, _Y: 3}              new tensor per run, 9 B
          |  %2 = slice %1 from {_X: 1} size {_X: 2, _Y: 3} : u8{_X: 2, _Y: 3}   new tensor per run, 6 B
          |  out "out0" = %2                                                     copied into the output tensor, 6 B
          |  memory per run: 0 B for constants, 15 B for intermediates, 6 B for outputs (run only)""".stripMargin
      )
    }

end SliceSpec
