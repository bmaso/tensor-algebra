package bmaso.tensoralg

import munit.FunSuite

class ElemTypeSpec extends FunSuite:
  import ElemTypeSpec.make

  // --- metadata ---------------------------------------------------------------------------

  test("name, byteSize, kind and toString"):
    assertEquals(ElemType[U8].name, "u8")
    assertEquals(ElemType[I32].name, "i32")
    assertEquals(ElemType[I64].name, "i64")
    assertEquals(ElemType[F32].name, "f32")
    assertEquals(ElemType[F64].name, "f64")

    assertEquals(ElemType[U8].byteSize, 1)
    assertEquals(ElemType[I32].byteSize, 4)
    assertEquals(ElemType[I64].byteSize, 8)
    assertEquals(ElemType[F32].byteSize, 4)
    assertEquals(ElemType[F64].byteSize, 8)

    assertEquals(ElemType[U8].kind, ElemKind.U8)
    assertEquals(ElemType[F64].kind, ElemKind.F64)
    assertEquals(ElemType[I64].toString, "i64")

  test("ElemType.of returns the instance for every kind"):
    ElemKind.values.foreach(k => assertEquals(ElemType.of(k).kind, k))
    assert(ElemType.of(ElemKind.U8) eq ElemType[U8])

  test("integer and float kinds"):
    assertEquals(ElemKind.values.filter(_.isInteger).toList, List(ElemKind.U8, ElemKind.I32, ElemKind.I64, ElemKind.Bool))

  // --- range checks -----------------------------------------------------------------------

  test("u8 accepts 0 to 255"):
    assertEquals(ElemType[U8].check(0), 0)
    assertEquals(ElemType[U8].check(255), 255)

  test("u8 rejects values outside 0 to 255, naming the value and the type"):
    val e = intercept[IllegalArgumentException](ElemType[U8].check(256))
    assertEquals(e.getMessage, "256 is not a valid u8")
    intercept[IllegalArgumentException](ElemType[U8].check(-1))

  test("other element types accept every host value"):
    assertEquals(ElemType[I32].check(Int.MinValue), Int.MinValue)
    assertEquals(ElemType[I64].check(Long.MaxValue), Long.MaxValue)
    assert(ElemType[F32].check(Float.NaN).isNaN)
    assertEquals(ElemType[F64].check(Double.NegativeInfinity), Double.NegativeInfinity)

  // --- wrapping ---------------------------------------------------------------------------

  test("u8 arithmetic wraps around"):
    assertEquals(ElemType[U8].add(200, 100), 44)
    assertEquals(ElemType[U8].add(255, 1), 0)
    assertEquals(ElemType[U8].mul(16, 16), 0)
    assertEquals(ElemType[U8].mul(255, 255), 1)

  test("i32 and i64 arithmetic wraps around"):
    assertEquals(ElemType[I32].add(Int.MaxValue, 1), Int.MinValue)
    assertEquals(ElemType[I64].add(Long.MaxValue, 1L), Long.MinValue)
    assertEquals(ElemType[I32].mul(Int.MaxValue, 2), -2)

  // --- identities -------------------------------------------------------------------------

  test("zero and one"):
    assertEquals(ElemType[U8].zero, 0)
    assertEquals(ElemType[U8].one, 1)
    assertEquals(ElemType[I64].zero, 0L)
    assertEquals(ElemType[F32].one, 1f)
    assertEquals(ElemType[F64].zero, 0.0)

  // --- floating-point edge cases ----------------------------------------------------------

  test("float min and max return NaN when either operand is NaN"):
    assert(ElemType[F64].min(Double.NaN, 1.0).isNaN)
    assert(ElemType[F64].max(1.0, Double.NaN).isNaN)
    assert(ElemType[F32].min(Float.NaN, 1f).isNaN)

  test("float min treats -0.0 as smaller than +0.0"):
    val m = ElemType[F64].min(0.0, -0.0)
    assertEquals(java.lang.Double.doubleToRawLongBits(m), java.lang.Double.doubleToRawLongBits(-0.0))

  test("float ordering is total, with NaN last"):
    val sorted = List(Double.NaN, 1.0, Double.PositiveInfinity, -1.0).sorted(using ElemType[F64].ordering)
    assertEquals(sorted.take(3), List(-1.0, 1.0, Double.PositiveInfinity))
    assert(sorted.last.isNaN)

  // --- storage ----------------------------------------------------------------------------

  test("write then read returns the same value, for every element type"):
    val arena = java.lang.foreign.Arena.ofConfined()
    try
      val seg = arena.allocate(16L, 8L)

      ElemType[U8].write(seg, 0L, 255)
      assertEquals(ElemType[U8].read(seg, 0L), 255, "u8 255 must not read back as -1")
      ElemType[U8].write(seg, 8L, 0)
      assertEquals(ElemType[U8].read(seg, 8L), 0)

      ElemType[I32].write(seg, 8L, Int.MinValue)
      assertEquals(ElemType[I32].read(seg, 8L), Int.MinValue)

      ElemType[I64].write(seg, 8L, Long.MinValue)
      assertEquals(ElemType[I64].read(seg, 8L), Long.MinValue)

      ElemType[F32].write(seg, 0L, Float.NaN)
      assert(ElemType[F32].read(seg, 0L).isNaN)
      ElemType[F32].write(seg, 8L, 1.5f)
      assertEquals(ElemType[F32].read(seg, 8L), 1.5f)

      ElemType[F64].write(seg, 8L, -0.0)
      assertEquals(
        java.lang.Double.doubleToRawLongBits(ElemType[F64].read(seg, 8L)),
        java.lang.Double.doubleToRawLongBits(-0.0)
      )
    finally arena.close()

  test("hostClassTag matches the host type"):
    assertEquals(ElemType[U8].hostClassTag, scala.reflect.ClassTag.Int)
    assertEquals(ElemType[I64].hostClassTag, scala.reflect.ClassTag.Long)
    assertEquals(ElemType[F32].hostClassTag, scala.reflect.ClassTag.Float)

  // --- host types at compile time ---------------------------------------------------------

  test("host types are visible where the element type is known"):
    val a: Int    = ElemType[U8].check(7)
    val b: Long   = ElemType[I64].zero
    val c: Float  = ElemType[F32].one
    val d: Double = ElemType[F64].add(1.5, 2.0)
    assertEquals((a, b, c, d), (7, 0L, 1f, 3.5))

  test("a function taking `using et: ElemType[E]` accepts host-typed lambdas"):
    val xs: List[Int] = make[U8](3)(i => if i == 0 then 1 else 0)
    assertEquals(xs, List(1, 0, 0))
    val ys: List[Double] = make[F64](2)(i => i * 0.5)
    assertEquals(ys, List(0.0, 0.5))

  test("there is no ElemType for other types"):
    assert(compileErrors("ElemType[String]").nonEmpty)

  test("a lambda returning the wrong host type does not compile"):
    assert(compileErrors("ElemTypeSpec.make[U8](1)(_ => 1.5)").nonEmpty)

end ElemTypeSpec

object ElemTypeSpec:

  /** A stand-in for later APIs like `Const.tabulate`: builds `n` host values from a function
    * whose result type depends on the element type. */
  def make[E](n: Int)(using et: ElemType[E])(f: Long => et.Host): List[et.Host] =
    (0L until n.toLong).map(f).toList
