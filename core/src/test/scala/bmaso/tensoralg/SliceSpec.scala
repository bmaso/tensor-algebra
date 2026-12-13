package bmaso.tensoralg

import cats.effect.IO

/** The slice tests on the CPU executor, with views and with views materialized, and
  * the tests particular to it. */
class SliceSpec extends SliceSuite(CpuExecutor.resource[IO], bothWays = true):
  // --- translate and slice together --------------------------------------------------------

  private val H     = Size("h")
  private val W     = Size("w")
  private val grid  = Input[U8]("grid", ShapeExpr(_X := H, _Y := W))
  private val shifted =
    Program("shifted")(grid)(g => g.translate(Offset(_X := 1)).slice(Index(_X := 1), Shape(_X := 2, _Y := 3)))

  test("translate then slice: values"):
    CpuExecutor.resource[IO].use(ex => ex.compile(shifted, Sizing(H := 3, W := 3)).flatMap { c =>
      HostTensor.fromArray[IO, U8](Shape(_X := 3, _Y := 3))(Array(1, 2, 3, 4, 5, 6, 7, 8, 9)).use { in =>
        c.run(in).use(out => IO(assertEquals(out.toArray.toList, List(1, 2, 4, 5, 7, 8))))
      }
    })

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
          |  %1 = translate %0 by {_X: 1} fill 0 : u8{_X: 3, _Y: 3}              view of %0, no memory
          |  %2 = slice %1 from {_X: 1} size {_X: 2, _Y: 3} : u8{_X: 2, _Y: 3}   view of %0, no memory
          |  out "out0" = %2                                                     copied into the output tensor, 6 B
          |  memory per run: 0 B for constants, 0 B for intermediates, 6 B for outputs (run only)""".stripMargin
      )
    }

end SliceSpec
