package bmaso.tensoralg

import munit.FunSuite

class OffsetSpec extends FunSuite:

  test("offsets default to 0 and may be negative"):
    val o = Offset(_X := 1, _Y := -2)
    assertEquals(o(_X), 1L)
    assertEquals(o(_Y), -2L)
    assertEquals(o(_Z), 0L)
    assertEquals(o.support.toList, List(_X, _Y))

  test("any Long is allowed"):
    assertEquals(Offset(_X := Long.MinValue)(_X), Long.MinValue)

  test("canonical equality"):
    assertEquals(Offset(_Y := -2, _X := 1, _Z := 0), Offset(_X := 1, _Y := -2))
    assertEquals(Offset(), Offset.zero)
    assertEquals(Offset(_X := 0), Offset.zero)

  test("a dimension given twice is rejected"):
    intercept[IllegalArgumentException](Offset(_X := 1, _X := 2))

  test("toString"):
    assertEquals(Offset(_Y := -1, _X := 1).toString, "Offset{_X: 1, _Y: -1}")
    assertEquals(Offset.zero.toString, "Offset{}")

end OffsetSpec
