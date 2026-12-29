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
    assertEqualsDouble(Kernel.Core.Polynomial(0.5), 1.0, 1e-15)
    assertEqualsDouble(Kernel.Core.Exponential(0.5), 1.0, 1e-15)
    val two   = Kernel(13, List(1.0, 0.5))
    val line  = (0 to 12).map(two(_, 0))
    val peaks = (1 until 12).filter(i => line(i) > line(i - 1) && line(i) >= line(i + 1))
    assertEquals(peaks.size, 2, line.toString)

  test("a kernel reaching a fraction of the radius, with fractional rings, as Chan's code computes it"):
    // Chan's kernel_shell, from his LeniaNDKC.py, run on R = 24, r = 0.58, b = [1, 1/4], kn = 1,
    // at offsets (5, 0), (9, 4), (12, 6), (0, 13) and (14, 0), before normalizing
    val chan = List(0.428815377747217, 0.22236979966059406, 0.0012989296900093284, 0.011081667646458524, 0.0)
    val k    = Kernel(24, List(1.0, 1.0 / 4), 0.58)
    assertEquals((k.reach, k.side), (13, 27))
    for ((x, y), v) <- List((5, 0), (9, 4), (12, 6), (0, 13), (14, 0)).zip(chan) do assertEqualsDouble(k.raw(x, y), v, 1e-12)
    assertEquals(Kernel(24, List(1.0), 1.0).side, 47)

  test("M limus's tables and kernels, as decoded from Chan's encoding"):
    assertEquals((Limus.Width, Limus.Height, Limus.Radius, Limus.Dt), (42, 38, 24, 1.0))
    assertEquals(Limus.channels.map(_.length), List.fill(3)(42 * 38))
    assertEquals(Limus.channels.map(_.sum), List(120714, 89235, 146201))
    assertEquals(Limus.specs.size, 15)
    assertEquals(Limus.specs.map(s => (s.source, s.destination)).groupBy(_._2).view.mapValues(_.size).toMap, Map(0 -> 5, 1 -> 5, 2 -> 5))
    val s = Scenarios.limus(64)
    assertEqualsDouble(s.weights.zip(s.rules).filter(_._2.destination == 1).map(_._1).sum, 1.0, 1e-12)
    val a = Start.LimusAt().array(64, 64, 3)
    assertEqualsDouble(a.slice(4096, 8192).map(_.toDouble).sum, 89235 / 255.0, 1e-3)

  test("a swarm: seeded, as many as asked, apart, in all 8 orientations"):
    val swarm  = Start.Swarm(16, seed = 3)
    val placed = swarm.placed(512, 512)
    assertEquals(placed.size, 16)
    assertEquals(placed, Start.Swarm(16, seed = 3).placed(512, 512))
    assert(swarm.array(512, 512).sameElements(Start.Swarm(16, seed = 3).array(512, 512)))
    assertNotEquals(placed, Start.Swarm(16, seed = 4).placed(512, 512))
    // the 40-cell boxes around them don't overlap, on the torus
    for (a, i) <- placed.zipWithIndex; b <- placed.drop(i + 1) do
      def apart(p: Int, q: Int) = { val d = Math.floorMod(p - q, 512); math.min(d, 512 - d) >= 40 }
      assert(apart(a._1, b._1) || apart(a._2, b._2), s"$a and $b overlap")
    assertEquals((1 to 6).flatMap(seed => Start.Swarm(16, seed).placed(512, 512).map(_._3)).toSet, (0 until 8).toSet)
    assertEquals(Start.swarmCount(1024), 32)
    assertEqualsDouble(swarm.array(512, 512).map(_.toDouble).sum, 16 * 19600 / 255.0, 1e-2)

  test("the 8 orientations are the rotations and reflections of a pattern"):
    val all = (0 until 8).map(o => (0 until 9).map(k => Start.oriented(o, k % 3, k / 3, 3)))
    assertEquals(all.distinct.size, 8)
    assert(all.forall(_.toSet == (for y <- 0 until 3; x <- 0 until 3 yield (x, y)).toSet))

  test("the growth functions: 1 at the target, -1 far from it, as Chan's formulas give"):
    val g = Growth(0.15, 0.015)
    assertEqualsDouble(g.of(0.15), 1.0, 1e-15)
    assertEquals((g.of(0.0), g.of(0.5), g.of(0.15 + 3 * 0.015)), (-1.0, -1.0, -1.0))
    assertEqualsDouble(g.of(0.165), 2 * math.pow(8.0 / 9, 4) - 1, 1e-12)
    val gaus = Growth(0.15, 0.015, Growth.Shape.Gaussian)
    assertEqualsDouble(gaus.of(0.165), 2 * math.exp(-0.5) - 1, 1e-12)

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
    assertEquals((o.size, o.zoom, o.frames, o.executor, o.output.toString), (Option.empty[Int], Option.empty[Int], 600, "cpu", "lenia-orbium.mp4"))
    assertEquals(LeniaMain.parse(Nil), Left("--scenario is required"))
    assertEquals(LeniaMain.parse(List("--scenario", "glider")), Left("--scenario must be one of orbium, swarm, limus, got glider"))
    assertEquals(LeniaMain.parse(List("--scenario", "orbium", "--size", "33", "--zoom", "1")), Left("the video must have an even size, but it is 33 pixels"))
    assertEquals(LeniaMain.parse(List("--scenario", "orbium", "--zoom", "0")), Left("--zoom needs a valid value, got \"0\""))
    assertEquals(LeniaMain.parse(List("--scenario")), Left("--scenario needs a value"))

end LeniaPartsSpec
