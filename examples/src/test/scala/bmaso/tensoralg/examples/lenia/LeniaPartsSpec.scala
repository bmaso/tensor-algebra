package bmaso.tensoralg.examples.lenia

/** The kernel, the growth function, Orbium's cells and `LeniaMain`'s options, on the host. */
class LeniaPartsSpec extends munit.FunSuite:

  private val orbium = Kernel(13)

  test("Orbium's kernel: 25 × 25, summing to 1, symmetric, 0 at the centre and from the radius out"):
    assertEquals(orbium.side, 25)
    assertEqualsDouble(orbium.values.sum, 1.0, 1e-12)
    val f32 = (0 until 625).map(k => orbium.values(k).toFloat.toDouble).sum
    assertEqualsDouble(f32, 1.0, 1e-6)
    for x <- -12 to 12; y <- -12 to 12 do
      val v = orbium(x, y)
      for (a, b) <- List((-x, y), (x, -y), (y, x), (-y, -x), (-x, -y), (y, -x), (-y, x)) do
        assertEquals(orbium(a, b), v, s"($x, $y) against ($a, $b)")
      if math.hypot(x, y) >= 13 then assertEquals(v, 0.0, s"($x, $y)")
    assertEquals(orbium(0, 0), 0.0)
    assertEquals(orbium(13, 0), 0.0)

  test("the kernel peaks on its ring, at half the radius; two peaks make two rings"):
    val along = (0 to 12).map(orbium(_, 0))
    // 6/13 and 7/13 lie either side of 1/2, equally far: the bump is symmetric about it
    assert(Set(6, 7)(along.indexOf(along.max)), along.toString)
    assertEqualsDouble(Kernel.core(0.5), 1.0, 1e-15)
    val two   = Kernel(13, List(1.0, 0.5))
    val line  = (0 to 12).map(two(_, 0))
    val peaks = (1 until 12).filter(i => line(i) > line(i - 1) && line(i) >= line(i + 1))
    assertEquals(peaks.size, 2, line.toString)

  test("the growth function: 1 at the target, about -1 far from it; the formula agrees with the Double one"):
    val g = Growth(0.15, 0.015)
    assertEqualsDouble(g.of(0.15), 1.0, 1e-15)
    assert(g.of(0.0) < -0.9999 && g.of(0.5) < -0.9999)
    assertEqualsDouble(g.of(0.165), 2 * math.exp(-0.5) - 1, 1e-12)

  test("Orbium's cells: 20 × 20, as decoded from Chan's encoding"):
    assertEquals(Orbium.cells255.length, 400)
    assertEquals(Orbium.cells255.sum, 19600)
    assertEquals((Orbium(10, 11), Orbium(7, 0), Orbium(0, 6)), (1.0, 13 / 255.0, 60 / 255.0))
    val a = Start.OrbiumAt().array(64, 64)
    assertEqualsDouble(a.map(_.toDouble).sum, 19600 / 255.0, 1e-4)
    assertEquals(a(22 + 64 * 22 + 10 + 64 * 11), 1f)

  test("the centre of mass and travel around the torus"):
    // one cell of mass 1 at (3, 60) on a 64 × 64 torus
    def stats(x: Double, y: Double, n: Int) =
      Array(1.0, 0, 0, 1, math.cos(2 * math.Pi * x / n), math.sin(2 * math.Pi * x / n), math.cos(2 * math.Pi * y / n), math.sin(2 * math.Pi * y / n))
    val (x, y) = LeniaModel.centre(stats(3, 60, 64), 64)
    assertEqualsDouble(x, 3.0, 1e-9)
    assertEqualsDouble(y, 60.0, 1e-9)
    assertEquals(LeniaModel.travel((62.0, 1.0), (2.0, 63.0), 64), (4.0, -2.0))
    assert(LeniaModel.centre(new Array[Double](8), 64)._1.isNaN)

  test("LeniaMain's options: defaults, and what's wrong"):
    val o = LeniaMain.parse(List("--scenario", "orbium")).toOption.get
    assertEquals((o.size, o.zoom, o.frames, o.executor, o.output.toString), (None, 4, 600, "cpu", "lenia-orbium.mp4"))
    assertEquals(LeniaMain.parse(Nil), Left("--scenario is required"))
    assertEquals(LeniaMain.parse(List("--scenario", "glider")), Left("--scenario must be one of orbium, got glider"))
    assertEquals(LeniaMain.parse(List("--scenario", "orbium", "--size", "33", "--zoom", "1")), Left("the video must have an even size, but it is 33 pixels"))
    assertEquals(LeniaMain.parse(List("--scenario", "orbium", "--zoom", "0")), Left("--zoom needs a valid value, got \"0\""))
    assertEquals(LeniaMain.parse(List("--scenario")), Left("--scenario needs a value"))

end LeniaPartsSpec
