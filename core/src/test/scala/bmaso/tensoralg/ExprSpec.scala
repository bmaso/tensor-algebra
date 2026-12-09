package bmaso.tensoralg

import munit.FunSuite

class ExprSpec extends FunSuite:

  private val H = Size("h")
  private val W = Size("w")

  // --- inputs -----------------------------------------------------------------------------

  test("an input has a name, element type and shape"):
    val grid = Input[U8]("grid", ShapeExpr(_X := H, _Y := W))
    assertEquals(grid.name, "grid")
    assertEquals(grid.elemType.kind, ElemKind.U8)
    assertEquals(grid.shape, ShapeExpr(_X := H, _Y := W))
    assertEquals(grid.children, Nil)
    assertEquals(grid.toString, "Input(\"grid\": u8{_X: h, _Y: w})")

  test("an input can have a concrete shape"):
    assertEquals(Input[F32]("v", Shape(_X := 4)).shape, ShapeExpr(_X := 4))

  test("an input needs a name"):
    intercept[IllegalArgumentException](Input[U8]("", Shape.scalar))

  // --- constants --------------------------------------------------------------------------

  test("Const.tabulate"):
    val c = Const.tabulate[U8](Shape(_X := 3, _Y := 3))(i => if i(_X) == 1 && i(_Y) == 1 then 1 else 2)
    assertEquals(c.value(Index(_X := 1, _Y := 1)), 1)
    assertEquals(c.value(Index.origin), 2)
    assertEquals(c.shape, ShapeExpr(_X := 3, _Y := 3))
    assertEquals(c.concreteShape, Shape(_X := 3, _Y := 3))
    assertEquals(c.valuesInLayoutOrder.toList, List(2, 2, 2, 2, 1, 2, 2, 2, 2))
    assertEquals(c.toString, "Const(u8{_X: 3, _Y: 3})")

  test("the host type is visible when reading a constant"):
    val c = Const.scalar[F64](2.5)
    val v: Double = c.value(Index.origin)
    assertEquals(v, 2.5)

  test("Const.fromArray uses layout order"):
    val c = Const.fromArray[I64](Shape(_X := 2, _Y := 2))(Array(1L, 2L, 3L, 4L))
    assertEquals(c.value(Index(_X := 1)), 2L)
    assertEquals(c.value(Index(_Y := 1)), 3L)

  test("constant values are range-checked"):
    intercept[IllegalArgumentException](Const.tabulate[U8](Shape(_X := 2))(_ => 300))
    intercept[IllegalArgumentException](Const.fromArray[U8](Shape(_X := 2))(Array(1, 256)))
    intercept[IllegalArgumentException](Const.scalar[U8](-1))

  test("Const.fromArray rejects the wrong number of values"):
    intercept[IllegalArgumentException](Const.fromArray[I32](Shape(_X := 3))(Array(1, 2)))

  test("reading outside a constant's shape is rejected"):
    intercept[IndexOutOfBoundsException](Const.scalar[I32](1).value(Index(_X := 1)))

  // --- identity and labels ----------------------------------------------------------------

  test("every node has a unique id"):
    val a = Input[U8]("a", Shape.scalar)
    val b = Input[U8]("a", Shape.scalar)
    val c = Const.scalar[U8](1)
    assertEquals(Set(a.id, b.id, c.id).size, 3)
    assertNotEquals(a, b)

  test("named labels a node"):
    val a = Input[U8]("a", Shape.scalar)
    assertEquals(a.named("next"), Named("next", a))
    intercept[IllegalArgumentException](a.named(""))

end ExprSpec
