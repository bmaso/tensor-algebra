package bmaso.tensoralg.examples.reaction

import bmaso.tensoralg.*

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
    assertEquals(message(Scenarios.named("reef", 128)), "no reaction scenario called reef; there are coral, pearson-map, spirals")
    assertEquals(Scenarios.names.map(Scenarios.named(_, 128).name), Scenarios.names)

  test("ReactionMain's options: defaults, and what's wrong"):
    val o = ReactionMain.parse(List("--scenario", "coral")).toOption.get
    assertEquals((o.size, o.scale, o.frames, o.pixels, o.executor, o.output.toString), (1024, 1, 600, 1024, "cpu", "reaction-coral.mp4"))
    assertEquals(ReactionMain.parse(Nil), Left("--scenario is required"))
    assertEquals(ReactionMain.parse(List("--scenario", "reef")), Left("--scenario must be one of coral, pearson-map, spirals, got reef"))
    assertEquals(ReactionMain.parse(List("--scenario", "coral", "--size", "100", "--scale", "3")), Left("--scale 3 must divide --size 100"))
    assertEquals(ReactionMain.parse(List("--scenario", "coral", "--size", "66", "--scale", "2")), Left("the video must have an even size, but 66 / 2 is 33"))
    assertEquals(ReactionMain.parse(List("--scenario", "coral", "--executor", "gpu")), Left("--executor must be cpu or pjrt, got gpu"))
    assertEquals(ReactionMain.parse(List("--scenario")), Left("--scenario needs a value"))

  test("a line of statistics"):
    assertEquals(
      ReactionMain.describe(Array(0.5, 0.01, 0.25, 1.0, 0.2, 0.002, 0.0, 0.4)),
      "u mean 0.50000 var 1.000e-02 [0.2500, 1.0000]; v mean 0.20000 var 2.000e-03 [0.0000, 0.4000]"
    )

  test("coefficients: a constant, and ramps along each axis"):
    assertEquals(Coefficient.Constant(0.3).at(5, 7), 0.3)
    val r = Coefficient.Ramp(_X, 0.1, 0.5, 5)
    assertEquals((0 until 5).map(r.at(_, 9)).map(a => math.round(a * 1000) / 1000.0).toList, List(0.1, 0.2, 0.3, 0.4, 0.5))
    assertEquals(Coefficient.Ramp(_Y, 1.0, 0.0, 3).at(9, 1), 0.5)
    assertEquals(message(Coefficient.Ramp(_Z, 0, 1, 4)), "requirement failed: a ramp runs along _X or _Y, not _Z")
    assertEquals(message(Coefficient.Ramp(_X, 0, 1, 1)), "requirement failed: a ramp needs at least two cells, but it has 1")

  test("predator–prey's equilibrium: both rates vanish there, and it oscillates with the spirals' parameters"):
    val p      = Scenarios.Pursuit
    val (u, v) = p.equilibrium
    val (du, dv) = ReferenceReaction.rates(p, u, v, 0, 0)
    assert(math.abs(du) < 1e-15 && math.abs(dv) < 1e-15, s"rates $du and $dv at ($u, $v)")
    assertEquals((math.round(u * 1000), math.round(v * 1000)), (215L, 483L))
    assert(p.oscillates)
    assert(!Reaction.PredatorPrey(2.0, 0.4, 1.5).oscillates)

  test("predator–prey's checks"):
    assertEquals(message(Reaction.PredatorPrey(2, 0, 0.6)), "requirement failed: predator–prey needs positive κ, h and m, but they are 2, 0 and 0.6")
    assertEquals(message(Reaction.PredatorPrey(0.5, 0.4, 0.6)), "requirement failed: predator–prey needs κ greater than m for the predators to grow, but κ is 0.5 and m 0.6")

  test("segments: the same seed gives the same start, their number grows with the area, and they wrap around"):
    val s = Start.Segments(seed = 5, u = 0f, v = 1f, base = Start.Uniform(0.2f, 0.4f))
    assert(s.arrays(256, 256)._2.sameElements(s.arrays(256, 256)._2))
    assert(!s.arrays(256, 256)._2.sameElements(s.copy(seed = 6).arrays(256, 256)._2))
    assertEquals((s.count(256, 256), s.count(1024, 1024)), (1, 16))
    val (u, v) = s.arrays(256, 256)
    val inside = v.count(_ == 1f)
    // about length × thickness cells
    assert(inside > 96 * 6 * 0.8 && inside < 96 * 6 * 1.2, s"$inside cells in the segment")
    assert(u.zip(v).forall((a, b) => (a, b) == (0f, 1f) || (a, b) == (0.2f, 0.4f)))
    // on a grid narrower than a segment, it wraps around instead of being cut off
    val (_, small) = s.copy(length = 60, thickness = 4).arrays(40, 40)
    assert(small.count(_ == 1f) > 60 * 4 * 0.8, s"${small.count(_ == 1f)} cells")
    assertEquals(message(Start.Segments(seed = 1, u = 0f, v = 0f, base = Start.Uniform(), length = 0)),
      "requirement failed: segments need a positive length and thickness, but they are 0 and 6")

  test("pictures' checks"):
    assertEquals(message(Picture(Shown.One(Field.V, bmaso.tensoralg.examples.video.Colormap.lagoon, 0.5, 0.5), 1)),
      "requirement failed: a picture needs a range from low to high, but it is 0.5 to 0.5")
    assertEquals(message(Picture(Shown.Both(bmaso.tensoralg.examples.video.Blend.pursuit, (0.0, 1.0), (1.0, 0.0)), 1)),
      "requirement failed: a picture needs v's range from low to high, but it is 1 to 0")

end ReactionChecksSpec
