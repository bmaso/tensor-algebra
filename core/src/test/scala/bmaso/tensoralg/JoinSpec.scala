package bmaso.tensoralg

import cats.effect.IO

/** The join tests on the CPU executor, with views and with views materialized, and the tests
  * particular to it. */
class JoinSpec extends JoinSuite(CpuExecutor.resource[IO], bothWays = true):

  private val materializing = CpuExecutor.resourceWith[IO](StoragePolicy.materializeAll)

  // --- shapes and checks ---------------------------------------------------------------------

  test("parts sharing size variables"):
    val H    = Size("h")
    val W    = Size("w")
    val grid = Input[U8]("grid", ShapeExpr(_X := H, _Y := W))
    val j    = grid.join(_Z, grid.translate(Offset(_X := 1)))
    assertEquals(j.shape, ShapeExpr(_X := H, _Y := W, _Z := 2))

  test("parts of different element types don't compile"):
    assert(compileErrors("JoinSpec.u8in.join(_Z, JoinSpec.f64in)").nonEmpty)

  // --- the Life pattern ----------------------------------------------------------------------

  test("nine translations stacked along _Z, all views of the grid"):
    val s      = Shape(_X := 4, _Y := 5)
    val values = (0 until 20).toArray
    val offsets = for dy <- -1 to 1; dx <- -1 to 1 yield Offset(_X := dx, _Y := dy)
    def stack(g: Expr[U8]): Expr[U8] =
      val shifted = offsets.map(o => g.translate(o)).toList
      shifted.head.join(_Z, shifted.tail*)
    val f: Index => Int = i => values((i(_X) + 4 * i(_Y)).toInt)
    val expected = ReferenceModel.toList(
      Shape(_X := 4, _Y := 5, _Z := 9),
      ReferenceModel.join(_Z, offsets.toList.map(o => (s, ReferenceModel.translate(s, f, o, 0))))
    )
    result[U8](s)(values)(stack).map(assertEquals(_, expected)) *>
      OperationTesting.result[U8](s, materializing)(values)(stack).map(assertEquals(_, expected)) *>
      CpuExecutor.resource[IO].use(_.compile(Program("stack")(Input[U8]("g", s))(stack), Sizing.empty)).map { c =>
        val joinLine = c.explain.linesIterator.find(_.contains(" = join ")).getOrElse("")
        assert(joinLine.endsWith("view of %0, no memory"), joinLine) // the translations are views of %0 too
      }

  // --- printout ------------------------------------------------------------------------------

  private val H     = Size("h")
  private val W     = Size("w")
  private val grid  = Input[U8]("grid", ShapeExpr(_X := H, _Y := W))
  private val three = Program("three")(grid)(g => g.translate(Offset(_X := 1)).join(_Z, g, g.translate(Offset(_X := -1))))

  test("show"):
    assertEquals(
      three.show,
      """program three
        |  %0 = input "grid" : u8{_X: h, _Y: w}
        |  %1 = translate %0 by {_X: 1} fill 0 : u8{_X: h, _Y: w}
        |  %2 = translate %0 by {_X: -1} fill 0 : u8{_X: h, _Y: w}
        |  %3 = join %1, %0, %2 along _Z : u8{_X: h, _Y: w, _Z: 3}
        |  out "out0" = %3""".stripMargin
    )

  test("explain: the join is a view"):
    CpuExecutor.resource[IO].use(_.compile(three, Sizing(H := 3, W := 3))).map { c =>
      assertEquals(
        c.explain,
        """compiled three for h = 3, w = 3, on cpu
          |  %0 = input "grid" : u8{_X: 3, _Y: 3}                      caller's tensor, 9 B
          |  %1 = translate %0 by {_X: 1} fill 0 : u8{_X: 3, _Y: 3}    view of %0, no memory
          |  %2 = translate %0 by {_X: -1} fill 0 : u8{_X: 3, _Y: 3}   view of %0, no memory
          |  %3 = join %1, %0, %2 along _Z : u8{_X: 3, _Y: 3, _Z: 3}   view of %0, no memory
          |  out "out0" = %3                                           copied into the output tensor, 27 B
          |  memory per run: 0 B for constants, 0 B for intermediates, 27 B for outputs (run only)""".stripMargin
      )
    }

  test("explain: the join materialized"):
    materializing.use(_.compile(three, Sizing(H := 3, W := 3))).map { c =>
      assertEquals(
        c.explain,
        """compiled three for h = 3, w = 3, on cpu
          |  %0 = input "grid" : u8{_X: 3, _Y: 3}                      caller's tensor, 9 B
          |  %1 = translate %0 by {_X: 1} fill 0 : u8{_X: 3, _Y: 3}    materialized view, new tensor per run, 9 B
          |  %2 = translate %0 by {_X: -1} fill 0 : u8{_X: 3, _Y: 3}   materialized view, new tensor per run, 9 B
          |  %3 = join %1, %0, %2 along _Z : u8{_X: 3, _Y: 3, _Z: 3}   materialized view, new tensor per run, 27 B
          |  out "out0" = %3                                           copied into the output tensor, 27 B
          |  memory per run: 0 B for constants, 45 B for intermediates, 27 B for outputs (run only)""".stripMargin
      )
    }

  test("values are the same with the join viewed and materialized"):
    val expected = List(0, 1, 2, 0, 4, 5, 0, 7, 8) ++ (1 to 9).toList ++ List(2, 3, 0, 5, 6, 0, 8, 9, 0)
    def run(executor: cats.effect.Resource[IO, Executor[IO]]) =
      executor.use(_.compile(three, Sizing(H := 3, W := 3))).flatMap { c =>
        HostTensor.fromArray[IO, U8](Shape(_X := 3, _Y := 3))((1 to 9).toArray).use { in =>
          c.run(in).use(out => IO(assertEquals(out.toArray.toList, expected)))
        }
      }
    run(CpuExecutor.resource[IO]) *> run(materializing)

  // --- roll from slice and join -------------------------------------------------------------

  test("roll, built from slice and join, is a view"):
    CpuExecutor.resource[IO].use(_.compile(Program("roll")(Input[U8]("x", Shape(_X := 5)))(JoinSuite.roll), Sizing.empty)).map { c =>
      val joinLine = c.explain.linesIterator.find(_.contains(" = join ")).getOrElse("")
      assert(joinLine.endsWith("view of %0, no memory"), joinLine)
    }

end JoinSpec

object JoinSpec:
  // Only for compile-time checks.
  val u8in: Input[U8]   = Input[U8]("u8", Shape(_X := 2))
  val f64in: Input[F64] = Input[F64]("f64", Shape(_X := 2))
