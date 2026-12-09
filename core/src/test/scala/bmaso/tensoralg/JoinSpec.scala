package bmaso.tensoralg

import cats.effect.IO
import munit.CatsEffectSuite

import OperationTesting.result

class JoinSpec extends CatsEffectSuite:

  private val materializing = CpuExecutor.resourceWith[IO](StoragePolicy.materializeAll)

  // --- stacking and concatenating ------------------------------------------------------------

  test("stacking two vectors along _Y"):
    val b = Const.fromArray[U8](Shape(_X := 3))(Array(4, 5, 6))
    result[U8](Shape(_X := 3))(Array(1, 2, 3))(_.join(_Y, b)).map(assertEquals(_, List(1, 2, 3, 4, 5, 6)))

  test("stacking two matrices along _Z"):
    val b = Const.fromArray[U8](Shape(_X := 3, _Y := 2))(Array(7, 8, 9, 10, 11, 12))
    result[U8](Shape(_X := 3, _Y := 2))((1 to 6).toArray)(_.join(_Z, b)).map(assertEquals(_, (1 to 12).toList))

  test("concatenating along _X: each row comes from both parts"):
    val b = Const.fromArray[U8](Shape(_Y := 2))(Array(5, 6))
    result[U8](Shape(_X := 2, _Y := 2))(Array(1, 2, 3, 4))(_.join(_X, b)).map(assertEquals(_, List(1, 2, 5, 3, 4, 6))) *>
      result[U8](Shape(_X := 2, _Y := 2), materializing)(Array(1, 2, 3, 4))(_.join(_X, b))
        .map(assertEquals(_, List(1, 2, 5, 3, 4, 6)))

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

  // --- shapes and checks ---------------------------------------------------------------------

  test("parts sharing size variables"):
    val H    = Size("h")
    val W    = Size("w")
    val grid = Input[U8]("grid", ShapeExpr(_X := H, _Y := W))
    val j    = grid.join(_Z, grid.translate(Offset(_X := 1)))
    assertEquals(j.shape, ShapeExpr(_X := H, _Y := W, _Z := 2))

  test("parts with different size variables are checked when the program is compiled"):
    val H = Size("h")
    val W = Size("w")
    val a = Input[U8]("a", ShapeExpr(_X := H))
    val b = Input[U8]("b", ShapeExpr(_X := W))
    val p = Program("p")((a, b))((x, y) => x.join(_Y, y))
    CpuExecutor.resource[IO].use { executor =>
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
      result[U8](s, materializing)(values)(stack).map(assertEquals(_, expected)) *>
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
    def roll(x: Expr[U8]): Expr[U8] =
      x.slice(Index(_X := 3), Shape(_X := 2)).join(_X, x.slice(Index.origin, Shape(_X := 3)))
    result[U8](Shape(_X := 5))(Array(1, 2, 3, 4, 5))(roll).map(assertEquals(_, List(4, 5, 1, 2, 3))) *>
      CpuExecutor.resource[IO].use(_.compile(Program("roll")(Input[U8]("x", Shape(_X := 5)))(roll), Sizing.empty)).map { c =>
        val joinLine = c.explain.linesIterator.find(_.contains(" = join ")).getOrElse("")
        assert(joinLine.endsWith("view of %0, no memory"), joinLine)
      }

end JoinSpec

object JoinSpec:
  // Only for compile-time checks.
  val u8in: Input[U8]   = Input[U8]("u8", Shape(_X := 2))
  val f64in: Input[F64] = Input[F64]("f64", Shape(_X := 2))
