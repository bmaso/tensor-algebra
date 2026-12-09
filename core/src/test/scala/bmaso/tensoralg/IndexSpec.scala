package bmaso.tensoralg

import munit.FunSuite

class IndexSpec extends FunSuite:

  test("coordinates default to 0"):
    val i = Index(_X := 2, _W := 1)
    assertEquals(i(_X), 2L)
    assertEquals(i(_W), 1L)
    assertEquals(i(_Y), 0L)
    assertEquals(i(Dim(1_000_000)), 0L)

  test("zero coordinates are not part of the support"):
    assertEquals(Index(_X := 2, _Y := 0, _W := 1).support.toList, List(_X, _W))

  test("canonical equality"):
    assertEquals(Index(_X := 2), Index(_X := 2, _P := 0))
    assertEquals(Index(), Index.origin)
    assertNotEquals(Index(_X := 2), Index(_Y := 2))

  test("negative coordinates are rejected"):
    intercept[IllegalArgumentException](Index(_X := -1))

  test("a dimension given twice is rejected"):
    intercept[IllegalArgumentException](Index(_X := 1, _X := 2))

  test("toString"):
    assertEquals(Index(_W := 1, _X := 2).toString, "Index{_X: 2, _W: 1}")
    assertEquals(Index.origin.toString, "Index{}")

end IndexSpec
