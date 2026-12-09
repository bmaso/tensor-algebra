package bmaso.tensoralg

import munit.ScalaCheckSuite
import org.scalacheck.Prop.forAll

class LayoutSpec extends ScalaCheckSuite:

  test("strides: _X is 1, each later dimension is the product of the sizes before it"):
    val l = Layout(Shape(_X := 2, _Y := 3, _Z := 4), 1)
    assertEquals(l.stride(_X), 1L)
    assertEquals(l.stride(_Y), 2L)
    assertEquals(l.stride(_Z), 6L)
    assertEquals(l.stride(_W), 0L)

  test("a sparse support is laid out like the compacted shape"):
    val sparse  = Layout(Shape(_X := 2, _P := 3), 1)
    val compact = Layout(Shape(_X := 2, _Y := 3), 1)
    assertEquals(sparse.stride(_P), 2L)
    assertEquals(sparse.stride(_Y), 0L)
    assertEquals(sparse.elementOffset(Index(_X := 1, _P := 2)), 5L)
    assertEquals(
      Shape(_X := 2, _P := 3).indices.map(sparse.elementOffset).toList,
      Shape(_X := 2, _Y := 3).indices.map(compact.elementOffset).toList
    )

  test("a scalar has one element, at offset 0"):
    val l = Layout(Shape.scalar, 8)
    assertEquals(l.elementCount, 1L)
    assertEquals(l.byteSize, 8L)
    assertEquals(l.elementOffset(Index.origin), 0L)

  test("byte offsets are element offsets times the element size"):
    val l = Layout(Shape(_X := 3, _Y := 2), 8)
    assertEquals(l.byteSize, 48L)
    assertEquals(l.byteOffset(Index(_X := 2, _Y := 1)), 40L)

  test("an index outside the shape is rejected"):
    val l = Layout(Shape(_X := 3, _Y := 2), 1)
    val e = intercept[IndexOutOfBoundsException](l.elementOffset(Index(_X := 3)))
    assertEquals(e.getMessage, "Index{_X: 3} is outside Shape{_X: 3, _Y: 2}")
    intercept[IndexOutOfBoundsException](l.elementOffset(Index(_Z := 1)))

  test("offsets beyond Int range are computed without allocating"):
    val big = 1L << 32
    val l   = Layout(Shape(_X := big, _Y := 3), 8)
    assertEquals(l.elementCount, 3 * big)
    assertEquals(l.byteSize, 24 * big)
    assertEquals(l.elementOffset(Index(_X := big - 1, _Y := 2)), 2 * big + big - 1)

  test("a size in bytes that overflows a Long is rejected"):
    intercept[ArithmeticException](Layout(Shape(_X := Long.MaxValue / 2), 8))

  property("offsets follow Shape.indices order: 0, 1, 2, ..."):
    forAll(Generators.genShape) { s =>
      val l = Layout(s, 4)
      assertEquals(s.indices.map(l.elementOffset).toList, (0L until s.elementCount).toList)
    }

end LayoutSpec
