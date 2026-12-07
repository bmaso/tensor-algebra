package bmaso.tensoralg

import munit.FunSuite

class DimMapSpec extends FunSuite:

  test("entries equal to the default are not stored"):
    val m = DimMap(1L, Seq(_X := 3, _Y := 1, _Z := 4))
    assertEquals(m.support.toList, List(_X, _Z))
    assertEquals(m.supportValues.toList, List(3L, 4L))

  test("lookup returns the stored value in the support and the default outside it"):
    val m = DimMap(1L, Seq(_X := 3, _P := 4))
    assertEquals(m(_X), 3L)
    assertEquals(m(_P), 4L)
    assertEquals(m(_Y), 1L)
    assertEquals(m(Dim(1_000_000)), 1L)

  test("support is ascending whatever order entries are given in"):
    val m = DimMap(0L, Seq(_P := 1, _X := 2, _Z := 3))
    assertEquals(m.support.toList, List(_X, _Z, _P))
    assertEquals(m.lastDim, Some(_P))

  test("an empty map has no support"):
    val m = DimMap(0L, Nil)
    assertEquals(m.support.toList, Nil)
    assertEquals(m.lastDim, None)
    assertEquals(m.render, "{}")

  test("a dimension given more than once is rejected"):
    intercept[IllegalArgumentException](DimMap(0L, Seq(_X := 1, _X := 2)))
    // even when one of the entries equals the default
    intercept[IllegalArgumentException](DimMap(0L, Seq(_X := 0, _X := 2)))

  test("equality and hash code do not depend on entry order or on default entries"):
    val a = DimMap(0L, Seq(_Y := 2, _X := 1))
    val b = DimMap(0L, Seq(_X := 1, _Z := 0, _Y := 2))
    assertEquals(a, b)
    assertEquals(a.hashCode, b.hashCode)

  test("maps with different defaults are not equal"):
    assertNotEquals(DimMap(0L, Nil), DimMap(1L, Nil))

  test("render"):
    assertEquals(DimMap(1L, Seq(_Y := 5, _X := 3)).render, "{_X: 3, _Y: 5}")

end DimMapSpec
