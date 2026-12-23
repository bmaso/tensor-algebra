package bmaso.tensoralg.examples.reaction

/** The checks made when a scenario is built, the seeded starts, and `ReactionMain`'s options:
  * none of them needs an executor. */
class ReactionChecksSpec extends munit.FunSuite:

  def message(f: => Any): String = intercept[IllegalArgumentException](f).getMessage

  test("a medium's checks, with their messages"):
    assertEquals(message(Medium(0, 8, 0.1, 0.1)), "requirement failed: a medium needs a positive width and height, but it is 0 × 8")
    assertEquals(message(Medium(8, 8, -0.1, 0.1)), "requirement failed: a medium needs diffusion rates of at least 0, but Du is -0.1 and Dv 0.1")
    assertEquals(message(Medium(8, 8, 0.1, 0.1, dt = 0)), "requirement failed: a medium needs a positive time step, but dt is 0")

  test("forward Euler's stability: D · dt at most 3/8, with the largest stable time step"):
    assertEquals(
      message(Medium(8, 8, 0.5, 0.1)),
      "requirement failed: u's diffusion is unstable: Du · dt is 0.5, but forward Euler needs at most 0.375 with this Laplacian; use dt ≤ 0.75"
    )
    assertEquals(
      message(Medium(8, 8, 0.1, 0.2, dt = 2)),
      "requirement failed: v's diffusion is unstable: Dv · dt is 0.4, but forward Euler needs at most 0.375 with this Laplacian; use dt ≤ 1.875"
    )
    Medium(8, 8, 0.375, 0.375)
    Medium(8, 8, 0.2, 0.1, dt = 1.875)

  test("the same seed gives the same start, and another seed a different one"):
    val a = Start.Patches(seed = 1).arrays(256, 256)
    val b = Start.Patches(seed = 1).arrays(256, 256)
    val c = Start.Patches(seed = 2).arrays(256, 256)
    assert(a._1.sameElements(b._1) && a._2.sameElements(b._2))
    assert(!a._2.sameElements(c._2))

  test("patches: their number grows with the area; their amounts, with noise; the rest uniform"):
    val p = Start.Patches(seed = 3)
    assertEquals((p.count(64, 64), p.count(256, 256), p.count(1024, 1024)), (1, 4, 64))
    val (u, v) = p.arrays(256, 256)
    val inside = v.indices.filter(k => v(k) != 0f)
    assert(inside.nonEmpty && inside.size <= 4 * 16 * 16, s"${inside.size} cells in patches")
    assert(inside.forall(k => math.abs(v(k) - 0.25f) <= 0.01f + 1e-6f && math.abs(u(k) - 0.5f) <= 0.01f + 1e-6f))
    assert(v.indices.filterNot(inside.toSet).forall(k => u(k) == 1f))
    assert(v.forall(_ >= 0f))

  test("a patch near an edge wraps around it"):
    val (_, v) = Start.Patches(seed = 11, perArea = 64 * 64, side = 16, noise = 0).arrays(20, 20)
    // one patch of 16 × 16 on a 20 × 20 torus covers 256 cells wherever it lands
    assertEquals(v.count(_ == 0.25f), 256)

  test("starts' checks"):
    assertEquals(message(Start.Patches(seed = 1, side = 0)), "requirement failed: patches need a positive side, but it is 0")
    assertEquals(message(Start.Patches(seed = 1, side = 40).arrays(32, 32)), "requirement failed: patches of side 40 don't fit a 32 × 32 grid")
    assertEquals(message(Start.Centre(side = 9).arrays(8, 8)), "requirement failed: a patch of side 9 doesn't fit a 8 × 8 grid")

  test("a centred patch is symmetric"):
    val (_, v) = Start.Centre(side = 9).arrays(65, 65)
    for y <- 0 until 65; x <- 0 until 65 do assertEquals(v(x + 65 * y), v(64 - x + 65 * (64 - y)))

  test("the scenarios by name"):
    assertEquals(Scenarios.named("coral", 128).medium, Medium(128, 128, 0.2, 0.1))
    assertEquals(message(Scenarios.named("reef", 128)), "no reaction scenario called reef; there are coral")

  test("ReactionMain's options: defaults, and what's wrong"):
    val o = ReactionMain.parse(List("--scenario", "coral")).toOption.get
    assertEquals((o.size, o.scale, o.frames, o.pixels, o.executor, o.output.toString), (1024, 1, 600, 1024, "cpu", "reaction-coral.mp4"))
    assertEquals(ReactionMain.parse(Nil), Left("--scenario is required"))
    assertEquals(ReactionMain.parse(List("--scenario", "reef")), Left("--scenario must be one of coral, got reef"))
    assertEquals(ReactionMain.parse(List("--scenario", "coral", "--size", "100", "--scale", "3")), Left("--scale 3 must divide --size 100"))
    assertEquals(ReactionMain.parse(List("--scenario", "coral", "--size", "66", "--scale", "2")), Left("the video must have an even size, but 66 / 2 is 33"))
    assertEquals(ReactionMain.parse(List("--scenario", "coral", "--executor", "gpu")), Left("--executor must be cpu or pjrt, got gpu"))
    assertEquals(ReactionMain.parse(List("--scenario")), Left("--scenario needs a value"))

  test("a line of statistics"):
    assertEquals(
      ReactionMain.describe(Array(0.5, 0.01, 0.25, 1.0, 0.2, 0.002, 0.0, 0.4)),
      "u mean 0.50000 var 1.000e-02 [0.2500, 1.0000]; v mean 0.20000 var 2.000e-03 [0.0000, 0.4000]"
    )

end ReactionChecksSpec
