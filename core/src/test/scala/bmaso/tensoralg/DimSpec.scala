package bmaso.tensoralg

import munit.FunSuite

class DimSpec extends FunSuite:

  test("named dimensions: _X, _Y, _Z, _W, then _A to _V, then the doubled letters"):
    assertEquals(_X.ordinal, 0L)
    assertEquals(_Y.ordinal, 1L)
    assertEquals(_Z.ordinal, 2L)
    assertEquals(_W.ordinal, 3L)
    assertEquals(_A.ordinal, 4L)
    assertEquals(_P.ordinal, 19L)
    assertEquals(_V.ordinal, 25L)
    assertEquals(_XX.ordinal, 26L)
    assertEquals(_WW.ordinal, 29L)
    assertEquals(_AA.ordinal, 30L)
    assertEquals(_VV.ordinal, 51L)

  test("names"):
    assertEquals(_X.name, "_X")
    assertEquals(_P.name, "_P")
    assertEquals(_A.name, "_A")
    assertEquals(_XX.name, "_XX")
    assertEquals(_AA.name, "_AA")
    assertEquals(_VV.name, "_VV")
    assertEquals(Dim(52).name, "Dim(52)")
    assertEquals(Dim(1_000_000).name, "Dim(1000000)")

  test("Dim(n) equals the named constant with the same number"):
    assertEquals(Dim(0), _X)
    assertEquals(Dim(19), _P)

  test("valid range is 0 to MaxOrdinal"):
    assertEquals(Dim(Dim.MaxOrdinal).ordinal, Long.MaxValue - 1)
    intercept[IllegalArgumentException](Dim(-1))
    intercept[IllegalArgumentException](Dim(Dim.MaxOrdinal + 1))

  test("dimensions are ordered by number"):
    assertEquals(List(_Z, _P, _X, Dim(100), _Y).sorted, List(_X, _Y, _Z, _P, Dim(100)))

  test(":= pairs a dimension with a value"):
    assertEquals(_W := 7, DimEntry(_W, 7L))
    assertEquals((_W := 7).toString, "_W := 7")

end DimSpec
