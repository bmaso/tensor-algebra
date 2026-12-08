package bmaso.tensoralg

import munit.FunSuite

class ShapeExprSpec extends FunSuite:

  private val H = Size("h")
  private val W = Size("w")

  test("size variables are distinct objects, even with the same name"):
    assertNotEquals(Size("h"), Size("h"))
    assertEquals(H, H)
    assertEquals(H.toString, "h")
    intercept[IllegalArgumentException](Size(""))

  test(":= pairs a dimension with a size variable"):
    assertEquals(_X := H, SizeEntry(_X, H))
    assertEquals((_X := H).toString, "_X := h")

  test("a shape can mix numbers and size variables"):
    val s = ShapeExpr(_X := H, _Y := 3)
    assertEquals(s(_X), SizeTerm.Variable(H))
    assertEquals(s(_Y), SizeTerm.Fixed(3))
    assertEquals(s(_Z), SizeTerm.Fixed(1))
    assertEquals(s.declaredSupport.toList, List(_X, _Y))
    assertEquals(s.sizes, Set(H))
    assert(!s.isConcrete)

  test("a literal size of 1 is dropped; a size variable is kept"):
    assertEquals(ShapeExpr(_X := H, _Y := 1), ShapeExpr(_X := H))
    assertEquals(ShapeExpr(_Y := H).declaredSupport.toList, List(_Y))

  test("equality does not depend on entry order, and distinguishes variables"):
    assertEquals(ShapeExpr(_Y := W, _X := H), ShapeExpr(_X := H, _Y := W))
    assertEquals(ShapeExpr(_Y := W, _X := H).hashCode, ShapeExpr(_X := H, _Y := W).hashCode)
    assertNotEquals(ShapeExpr(_X := H), ShapeExpr(_X := Size("h")))

  test("construction checks"):
    intercept[IllegalArgumentException](ShapeExpr(_X := 0))
    intercept[IllegalArgumentException](ShapeExpr(_X := H, _X := 3))
    intercept[IllegalArgumentException](ShapeExpr(_X := H, _X := W))

  test("a concrete Shape converts to a ShapeExpr with no variables"):
    val shape = Shape(_X := 3, _P := 4)
    val expr  = shape.toExpr
    assert(expr.isConcrete)
    assertEquals(expr, ShapeExpr(_X := 3, _P := 4))
    assertEquals(expr, ShapeExpr.of(shape))
    assertEquals(expr.bind(Map.empty), Right(shape))
    assertEquals(Shape.scalar.toExpr, ShapeExpr.scalar)

  test("bind gives each variable its value"):
    assertEquals(
      ShapeExpr(_X := H, _Y := W, _Z := 2).bind(Map(H -> 10L, W -> 20L)),
      Right(Shape(_X := 10, _Y := 20, _Z := 2))
    )

  test("a variable bound to 1 drops out of the support"):
    val bound = ShapeExpr(_X := H, _Y := W).bind(Map(H -> 1L, W -> 5L))
    assertEquals(bound, Right(Shape(_Y := 5)))
    assertEquals(bound.map(_.support.toList), Right(List(_Y)))

  test("bind reports a missing variable and a value below 1"):
    assertEquals(ShapeExpr(_X := H).bind(Map.empty), Left("no value for size h"))
    assertEquals(ShapeExpr(_X := H).bind(Map(H -> 0L)), Left("size h must be >= 1, got 0"))

  test("toString"):
    assertEquals(ShapeExpr(_Y := 3, _X := H).toString, "ShapeExpr{_X: h, _Y: 3}")
    assertEquals(ShapeExpr.scalar.toString, "ShapeExpr{}")

end ShapeExprSpec
