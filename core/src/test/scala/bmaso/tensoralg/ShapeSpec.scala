package bmaso.tensoralg

import munit.FunSuite

class ShapeSpec extends FunSuite:

  private val square = Shape(_X := 3, _Y := 3)
  private val sparse = Shape(_X := 10, _P := 4)

  // --- construction ---------------------------------------------------------------------

  test("sizes default to 1"):
    assertEquals(square(_X), 3L)
    assertEquals(square(_Z), 1L)
    assertEquals(square(Dim(1_000_000)), 1L)

  test("canonical equality: sizes of 1 are not stored"):
    assertEquals(Shape(_X := 3), Shape(_X := 3, _Y := 1))
    assertEquals(Shape(_X := 3).hashCode, Shape(_X := 3, _Y := 1).hashCode)
    assertEquals(Shape(), Shape.scalar)
    assertEquals(Shape(_X := 1, _Y := 1), Shape.scalar)

  test("equality does not depend on entry order"):
    assertEquals(Shape(_Y := 5, _X := 3), Shape(_X := 3, _Y := 5))

  test("different sizes in the same dimensions are different shapes"):
    assertNotEquals(Shape(_X := 3, _Y := 5), Shape(_X := 5, _Y := 3))

  test("sizes less than 1 are rejected"):
    intercept[IllegalArgumentException](Shape(_X := 0))
    intercept[IllegalArgumentException](Shape(_X := -3))

  test("a dimension given twice is rejected"):
    intercept[IllegalArgumentException](Shape(_X := 3, _X := 4))

  // --- vocabulary -----------------------------------------------------------------------

  test("scalar: empty support, order 0, dimensionality 0, compact"):
    val s = Shape.scalar
    assertEquals(s.support.toList, Nil)
    assertEquals(s.order, 0)
    assertEquals(s.dimensionality, 0L)
    assert(s.isCompact)
    assertEquals(s.elementCount, 1L)

  test("3x3: support {_X, _Y}, order 2, dimensionality 2, compact"):
    assertEquals(square.support.toList, List(_X, _Y))
    assertEquals(square.order, 2)
    assertEquals(square.dimensionality, 2L)
    assert(square.isCompact)
    assertEquals(square.elementCount, 9L)

  test("{_X: 10, _P: 4}: support {_X, _P}, order 2, dimensionality 20, not compact"):
    assertEquals(sparse.support.toList, List(_X, _P))
    assertEquals(sparse.order, 2)
    assertEquals(sparse.dimensionality, 20L)
    assert(!sparse.isCompact)
    assertEquals(sparse.elementCount, 40L)

  test("a support skipping _X is not compact"):
    assert(!Shape(_Y := 3).isCompact)

  test("very high dimensions are cheap"):
    val s = Shape(Dim(1_000_000) := 4)
    assertEquals(s.support.toList, List(Dim(1_000_000)))
    assertEquals(s.order, 1)
    assertEquals(s.dimensionality, 1_000_001L)
    assertEquals(s.elementCount, 4L)
    assertEquals(s.compacted, Shape(_X := 4))

  test("the highest dimension does not overflow dimensionality"):
    assertEquals(Shape(Dim(Dim.MaxOrdinal) := 2).dimensionality, Long.MaxValue)

  test("elementCount throws on overflow"):
    intercept[ArithmeticException](Shape(_X := Long.MaxValue, _Y := 2).elementCount)

  // --- contains -------------------------------------------------------------------------

  test("contains"):
    assert(square.contains(Index.origin))
    assert(square.contains(Index(_X := 2, _Y := 2)))
    assert(!square.contains(Index(_X := 3)))
    assert(!square.contains(Index(_Z := 1)), "a coordinate outside the support must be 0")
    assert(Shape.scalar.contains(Index.origin))
    assert(!Shape.scalar.contains(Index(_X := 1)))

  // --- compacted ------------------------------------------------------------------------

  test("compacted moves sizes down to the lowest dimensions"):
    assertEquals(sparse.compacted, Shape(_X := 10, _Y := 4))
    assertEquals(Shape(_Z := 2, _Y := 7).compacted, Shape(_X := 7, _Y := 2))
    assertEquals(square.compacted, square)
    assertEquals(Shape.scalar.compacted, Shape.scalar)

  // --- indices --------------------------------------------------------------------------

  test("indices visits every index with the lowest dimension varying fastest"):
    assertEquals(
      Shape(_X := 2, _Y := 3).indices.toList,
      List(
        Index.origin,
        Index(_X := 1),
        Index(_Y := 1),
        Index(_X := 1, _Y := 1),
        Index(_Y := 2),
        Index(_X := 1, _Y := 2)
      )
    )

  test("indices over a sparse support"):
    assertEquals(
      Shape(_X := 2, _P := 2).indices.toList,
      List(Index.origin, Index(_X := 1), Index(_P := 1), Index(_X := 1, _P := 1))
    )

  test("a scalar has exactly one index, the origin"):
    assertEquals(Shape.scalar.indices.toList, List(Index.origin))

  test("an exhausted iterator throws"):
    val it = Shape(_X := 1).indices
    it.next()
    intercept[NoSuchElementException](it.next())

  // --- toString -------------------------------------------------------------------------

  test("toString"):
    assertEquals(Shape(_Y := 5, _X := 3).toString, "Shape{_X: 3, _Y: 5}")
    assertEquals(Shape.scalar.toString, "Shape{}")
    assertEquals(Shape(Dim(60) := 2).toString, "Shape{Dim(60): 2}")

end ShapeSpec
