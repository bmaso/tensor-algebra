package bmaso.tensoralg

import munit.FunSuite

class ProgramSpec extends FunSuite:
  import ProgramSpec.*

  // --- typed ports ------------------------------------------------------------------------

  test("a single-input, single-output program"):
    val p: Program[Input[U8], Input[U8]] = Program("identity")(grid)(g => g)
    assertEquals(p.name, "identity")
    assertEquals(p.inputs, List(grid))
    assertEquals(p.outputs, List(("out0", grid)))

  test("tuple inputs and outputs keep their exact types"):
    val p: Program[(Input[U8], Input[F32]), (Input[F32], Input[U8])] =
      Program("swap")((a, b)) { (x, y) => (y, x) }
    assertEquals(p.inputs, List(a, b))
    assertEquals(p.outputs, List(("out0", b), ("out1", a)))

  test("named outputs"):
    val p = Program("labelled")(grid)(g => (g.named("next"), weights))
    assertEquals(p.outputs.map(_._1), List("next", "out1"))

  test("a program can have no inputs"):
    val p = Program("constant")(EmptyTuple)(_ => weights)
    assertEquals(p.inputs, Nil)
    assertEquals(p.nodes.toList, List(weights))

  test("an unused input is allowed and listed"):
    val p = Program("unused")((a, b))((x, _) => x)
    assertEquals(p.nodes.toList, List(a, b))

  test("outputs must be expressions, and inputs must be Inputs"):
    assert(compileErrors("Program(\"bad\")(ProgramSpec.grid)(_ => \"text\")").nonEmpty)
    assert(compileErrors("Program(\"bad\")(ProgramSpec.weights)(w => w)").nonEmpty)

  // --- the graph --------------------------------------------------------------------------

  test("a node used twice appears once"):
    val p = Program("twice")(grid)(g => (g, g, weights, weights))
    assertEquals(p.nodes.toList, List(grid, weights))
    assertEquals(p.outputs.map(_._2), List(grid, grid, weights, weights))

  test("sizes collects the size variables of every node"):
    val p = Program("sizes")((grid, a))((g, x) => (g, x))
    assertEquals(p.sizes, Set(H, W))

  // --- validation -------------------------------------------------------------------------

  test("the same input declared twice is rejected"):
    val e = intercept[IllegalArgumentException](Program("p")((a, a))((x, _) => x))
    assertEquals(e.getMessage, "program p declares input \"a\" more than once")

  test("two inputs with the same name are rejected"):
    val other = Input[U8]("a", Shape.scalar)
    val e     = intercept[IllegalArgumentException](Program("p")((a, other))((x, _) => x))
    assertEquals(e.getMessage, "program p has two inputs named \"a\"")

  test("an undeclared input is rejected"):
    val stray = Input[U8]("stray", Shape.scalar)
    val e     = intercept[IllegalArgumentException](Program("p")(grid)(_ => stray))
    assertEquals(e.getMessage, "program p uses input \"stray\", which is not one of its inputs")

  test("two different size variables with the same name are rejected"):
    val other = Input[U8]("other", ShapeExpr(_X := Size("h")))
    val e     = intercept[IllegalArgumentException](Program("p")((grid, other))((g, o) => (g, o)))
    assertEquals(e.getMessage, "program p uses two different size variables named \"h\"")

  test("duplicate output labels are rejected"):
    val e = intercept[IllegalArgumentException](
      Program("p")(grid)(g => (g.named("x"), weights.named("x")))
    )
    assertEquals(e.getMessage, "program p has two outputs labelled \"x\"")

  test("a program needs outputs and a name"):
    intercept[IllegalArgumentException](Program("p")(grid)(_ => EmptyTuple))
    intercept[IllegalArgumentException](Program("")(grid)(g => g))

  // --- printout ---------------------------------------------------------------------------

  test("show lists nodes in dependency order"):
    val p = Program("demo")(grid)(g => (g.named("next"), weights))
    assertEquals(
      p.show,
      """program demo
        |  %0 = input "grid" : u8{_X: h, _Y: w}
        |  %1 = const : u8{_X: 3, _Y: 3} = [2, 2, 2, 2, 1, 2, 2, 2, 2]
        |  out "next" = %0
        |  out "out1" = %1""".stripMargin
    )

  test("show shortens long constants"):
    val big = Const.tabulate[I32](Shape(_X := 9, _Y := 9))(_ => 7)
    val p   = Program("big")(EmptyTuple)(_ => big)
    assertEquals(
      p.show,
      """program big
        |  %0 = const : i32{_X: 9, _Y: 9} = [7, 7, 7, …] (81 values)
        |  out "out0" = %0""".stripMargin
    )

  test("toString is short"):
    assertEquals(Program("identity")(grid)(g => g).toString, "Program(identity)")

end ProgramSpec

object ProgramSpec:
  val H = Size("h")
  val W = Size("w")

  val grid: Input[U8] = Input[U8]("grid", ShapeExpr(_X := H, _Y := W))
  val a: Input[U8]    = Input[U8]("a", Shape.scalar)
  val b: Input[F32]   = Input[F32]("b", Shape(_X := 4))

  val weights: Const[U8] =
    Const.tabulate[U8](Shape(_X := 3, _Y := 3))(i => if i(_X) == 1 && i(_Y) == 1 then 1 else 2)
