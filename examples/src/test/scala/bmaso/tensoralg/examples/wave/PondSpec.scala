package bmaso.tensoralg.examples.wave

/** The model's configuration: what it checks, and its messages. */
class PondSpec extends munit.FunSuite:

  private def message(f: => Any): String = intercept[IllegalArgumentException](f).getMessage

  test("a pond's settings are checked"):
    assertEquals(message(Pond(4, 100)), "a pond needs at least 8 × 8 cells, but this one is 4 × 100")
    assertEquals(
      message(Pond(64, 64, courant = 0.9)),
      "a Courant number of 0.900 is unstable: waves would grow without bound; it must be more than 0 and at most 0.866"
    )
    assertEquals(message(Pond(64, 64, damping = 1.0)), "a damping must be at least 0 and less than 1, but it is 1.0")
    assertEquals(message(Pond(64, 64, borderDamping = -0.1)), "a border damping must be at least 0 and less than 1, but it is -0.1")
    assertEquals(
      message(Pond(64, 64, absorbing = Set(Edge.Left), border = 32)),
      "an absorbing border must be at least 1 cell and less than half the pond wide, but it is 32 cells in a 64 × 64 pond"
    )
    assertEquals(message(Pond(64, 64, walls = List(Rect(60, 0, 70, 4)))), "a wall from (60, 0) to (70, 4) lies outside the 64 × 64 pond")
    assertEquals(message(Rect(3, 3, 3, 9)), "a rectangle must have a positive size, but (3, 3) to (3, 9) hasn't")

  test("sources are checked, alone and in their pond"):
    val walled = Pond(64, 64, walls = List(Rect(10, 10, 20, 20)))
    assertEquals(message(Source.Point(5, 5, 0, 1, 10)), "a point source needs a positive radius and a period of at least 2 steps")
    assertEquals(message(Scenario("s", walled, List(Source.Point(70, 5, 1, 1, 10)), Picture(1, 1))), "a point source at (70, 5) lies outside the pond")
    assertEquals(message(Scenario("s", walled, List(Source.Point(15, 15, 1, 1, 10)), Picture(1, 1))), "a point source at (15, 15) lies in a wall")
    assertEquals(message(Scenario("s", walled, List(Source.PlaneWave(64, 1, 1, 10)), Picture(1, 1))), "a plane wave at x = 64 lies outside the pond")
    assertEquals(message(Source.Raindrops(10, 20, 1, 1, 0)), "raindrops need a positive interval, a duration of 2 to 10 steps and a positive radius")
    assertEquals(message(Source.Raindrops(10, 5, 1, 1, -1)), "a raindrops seed must be from 0 to 99999, not -1")
    assertEquals(message(Scenario("s", Pond(16, 16), List(Source.Raindrops(10, 5, 3, 1, 0)), Picture(1, 1))), "raindrops of radius 3.0 need a pond wider than 20 cells")

  test("scenarios are found by name, for ponds of 64 cells and more"):
    assertEquals(Scenarios.names.map(Scenarios.named(_, 64).name), Scenarios.names)
    assertEquals(message(Scenarios.named("ripples", 128)), "there is no scenario \"ripples\": choose one of raindrops, two-sources, double-slit")
    assertEquals(message(Scenarios.named("raindrops", 32)), "the scenarios need a pond of at least 64 × 64 cells, not 32 × 32")

  test("raindrops land inside their margin, the same way each time"):
    val drops = Source.Raindrops(40, 12, 2, 1, 7)
    val spots = (0 until 1000).map(drops.drop(256, 256, _))
    assert(spots.forall((x, y) => x >= drops.margin && x < 256 - drops.margin && y >= drops.margin && y < 256 - drops.margin))
    assert(spots.distinct.size > 900, "they spread out")
    assertEquals(spots, (0 until 1000).map(drops.drop(256, 256, _)))

  test("raindrops scatter evenly over the pond, not along a few lines"):
    val drops = Source.Raindrops(40, 12, 13.65, 1, 7)
    val span  = 2048 - 2 * drops.margin
    val spots = (0 until 4000).map(drops.drop(2048, 2048, _)).map((x, y) => (x - drops.margin, y - drops.margin))
    // 8 × 8 bins, each with about 62 drops: a chi-squared near its 63 degrees of freedom
    val counts   = spots.groupBy((x, y) => (x * 8 / span, y * 8 / span)).view.mapValues(_.size).toMap
    val expected = spots.size / 64.0
    val chi2     = (for i <- 0 until 8; j <- 0 until 8 yield math.pow(counts.getOrElse((i, j), 0) - expected, 2) / expected).sum
    assert(chi2 < 120, s"chi-squared $chi2")
    // a linear hash moves each drop from the last by one of a few fixed steps, so runs of drops
    // land at nearly the same height: here the steps all differ
    val first = spots.take(150)
    val steps = first.zip(first.tail).map((a, b) => (Math.floorMod(b._1 - a._1, span), Math.floorMod(b._2 - a._2, span)))
    assert(steps.map(_._1).distinct.size > 140 && steps.map(_._2).distinct.size > 140, "consecutive drops move by varied steps")
    // and the first 150 drops land at many different heights: at least 45 of the 62 bands of
    // 32 cells (the old linear hash used 21)
    assert(first.map(_._2 / 32).distinct.size >= 45, s"${first.map(_._2 / 32).distinct.size} bands")

end PondSpec
