package bmaso.tensoralg

import munit.FunSuite

class SizingSpec extends FunSuite:

  private val H = Size("h")
  private val W = Size("w")

  test(":= gives a size variable a value"):
    assertEquals(H := 100, SizeBinding(H, 100L))
    assertEquals((H := 100).toString, "h = 100")

  test("a Sizing holds the values by Size object"):
    val s = Sizing(H := 100, W := 200)
    assertEquals(s.values, Map(H -> 100L, W -> 200L))
    assertEquals(Sizing.empty.values, Map.empty[Size, Long])

  test("values must be at least 1"):
    val e = intercept[IllegalArgumentException](Sizing(H := 0))
    assertEquals(e.getMessage, "size h must be >= 1, got 0")

  test("a size given twice is rejected"):
    val e = intercept[IllegalArgumentException](Sizing(H := 1, H := 2))
    assertEquals(e.getMessage, "size h is given more than once")

  test("toString lists values in name order"):
    assertEquals(Sizing(W := 200, H := 100).toString, "Sizing(h = 100, w = 200)")
    assertEquals(Sizing.empty.toString, "Sizing()")

end SizingSpec
