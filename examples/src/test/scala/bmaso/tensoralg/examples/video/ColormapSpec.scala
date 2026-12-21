package bmaso.tensoralg.examples.video

class ColormapSpec extends munit.FunSuite:

  test("control points come out exactly, and colors halfway between them are halfway"):
    val m = Colormap.fromPoints("test", 0.0 -> Rgb(0, 0, 0), 1.0 -> Rgb(255, 102, 0))
    assertEquals(m.colors.head, Rgb(0, 0, 0))
    assertEquals(m.colors.last, Rgb(255, 102, 0))
    assertEquals(m.colors(51), Rgb(51, 20, 0)) // position 0.2: 255 × 0.2 and 102 × 0.2, rounded
    val three = Colormap.fromPoints("three", 0.0 -> Rgb(0, 0, 0), 0.6 -> Rgb(150, 150, 150), 1.0 -> Rgb(250, 50, 250))
    assertEquals(three.colors(153), Rgb(150, 150, 150)) // position 0.6 exactly
    assertEquals(three.colors(255), Rgb(250, 50, 250))

  test("the four colormaps"):
    for m <- List(Colormap.diverging, Colormap.sequential, Colormap.grayscale) do
      assertEquals(m.colors.length, 256, m.name)
      assertEquals(m.nan, Colormap.Magenta, m.name)
    assertEquals(Colormap.diverging.colors.head, Rgb(30, 80, 170))
    assertEquals(Colormap.diverging.colors.last, Rgb(180, 30, 40))
    assert(Colormap.diverging.colors(127).r >= 250 && Colormap.diverging.colors(128).b >= 250, "white in the middle")
    assertEquals(Colormap.grayscale.colors(100), Rgb(100, 100, 100))
    val brightness = Colormap.sequential.colors.map(c => 0.299 * c.r + 0.587 * c.g + 0.114 * c.b)
    assert(brightness.zip(brightness.tail).forall(_ <= _), "the sequential map's brightness rises steadily")
    assertEquals(Colormap.twoColor().toList, List(Rgb(18, 18, 28), Rgb(240, 225, 180)))
    assertEquals(Colormap.grayscale.withNaN(Rgb(1, 2, 3)).nan, Rgb(1, 2, 3))

  test("dolphin: calm water exactly navy, brighter out to both ends, NaN green"):
    val m = Colormap.dolphin
    assertEquals(m.colors(127), Colormap.Navy)
    assertEquals(m.colors(128), Colormap.Navy)
    assertEquals(m.colors.head, Rgb(150, 225, 240))
    assertEquals(m.colors.last, Rgb(250, 225, 90))
    assertEquals(m.nan, Rgb(0, 255, 80))
    val brightness = m.colors.map(c => 0.299 * c.r + 0.587 * c.g + 0.114 * c.b)
    assert((128 until 255).forall(k => brightness(k) <= brightness(k + 1) + 0.5), "crests brighten towards the top")
    assert((0 until 127).forall(k => brightness(k) + 0.5 >= brightness(k + 1)), "troughs brighten towards the bottom")
    assert(!m.colors.contains(m.nan) && !m.colors.contains(Colormap.Wall), "NaN and walls stand out")

  test("bad control points and colors are rejected"):
    intercept[IllegalArgumentException](Colormap.fromPoints("x", 0.0 -> Rgb(0, 0, 0)))
    intercept[IllegalArgumentException](Colormap.fromPoints("x", 0.1 -> Rgb(0, 0, 0), 1.0 -> Rgb(0, 0, 0)))
    intercept[IllegalArgumentException](Colormap.fromPoints("x", 0.0 -> Rgb(0, 0, 0), 0.5 -> Rgb(0, 0, 0), 0.5 -> Rgb(0, 0, 0), 1.0 -> Rgb(0, 0, 0)))
    assertEquals(intercept[IllegalArgumentException](Rgb(0, 256, 0)).getMessage, "requirement failed: a color's channels are 0 to 255, not (0, 256, 0)")

end ColormapSpec
