package bmaso.tensoralg.examples.wave

/** How a scenario is shown: the heights from `-range` to `range` across the colormap, and
  * `stepsPerFrame` steps of the simulation between frames. */
final case class Picture(range: Double, stepsPerFrame: Int):
  Pond.check(range > 0 && stepsPerFrame >= 1, s"a picture needs a positive range and at least one step per frame")

/** A pond, what disturbs it, and how to show it.
  * @throws IllegalArgumentException if a source doesn't fit the pond
  */
final case class Scenario(name: String, pond: Pond, sources: List[Source], picture: Picture):
  sources.foreach(_.checkIn(pond))

/** The three scenarios of the wave example, each for a square pond of any size `n` from 64
  * cells up. Sizes and wavelengths scale with `n`, and the sources move the water by the same
  * height at any size, so a scenario looks the same at any resolution, only finer.
  */
object Scenarios:

  /** The scenarios' names, as `WaveMain` takes them. */
  val names: List[String] = List("raindrops", "two-sources", "double-slit")

  /** The scenario called `name`, for a pond of `n × n` cells.
    * @throws IllegalArgumentException if there is no such scenario, or `n` is less than 64
    */
  def named(name: String, n: Int): Scenario =
    Pond.check(n >= 64, s"the scenarios need a pond of at least 64 × 64 cells, not $n × $n")
    name match
      case "raindrops"   => raindrops(n)
      case "two-sources" => twoSources(n)
      case "double-slit" => doubleSlit(n)
      case other         => throw new IllegalArgumentException(s"there is no scenario \"$other\": choose one of ${names.mkString(", ")}")

  /** The wavelength of the steady scenarios, in cells: about 50 across the pond. */
  def wavelength(n: Int): Double = math.max(8.0, n / 50.0)

  /** The period giving that wavelength at a Courant number of 0.5, in whole steps. */
  def period(n: Int): Int = math.round(wavelength(n) / 0.5).toInt

  /** Raindrops on a walled pond: rings cross, interfere and reflect off the banks. */
  def raindrops(n: Int): Scenario =
    Scenario(
      "raindrops",
      Pond(n, n, damping = 0.002),
      List(Source.Raindrops(every = 40, duration = 12, radius = math.max(2.0, n / 150.0), amplitude = 0.1, seed = 7)),
      Picture(range = 0.2, stepsPerFrame = 6)
    )

  /** Two points in step: a steady pattern of calm lines fanning out between bands of waves. */
  def twoSources(n: Int): Scenario =
    val border = n / 16
    Scenario(
      "two-sources",
      Pond(n, n, absorbing = Edge.values.toSet, border = border, borderDamping = 0.15),
      List(n / 2 - n / 16, n / 2 + n / 16).map(cx =>
        Source.Point(cx, n / 2, radius = wavelength(n) / 4, amplitude = 0.8, period = period(n))
      ),
      Picture(range = 0.25, stepsPerFrame = 8)
    )

  /** A straight wave front through a barrier with two gaps: each gap sends out rings, which
    * interfere into the double-slit fringes. */
  def doubleSlit(n: Int): Scenario =
    val border = n / 16
    val lambda = wavelength(n)
    val x0     = n / 4
    val slit   = math.round(1.5 * lambda).toInt
    val apart  = math.round(6 * lambda).toInt
    val (a, b) = (n / 2 - apart / 2, n / 2 + apart / 2) // the slits' centres
    val walls = List(
      Rect(x0, 0, x0 + 4, a - slit / 2),
      Rect(x0, a + slit / 2, x0 + 4, b - slit / 2),
      Rect(x0, b + slit / 2, x0 + 4, n)
    )
    Scenario(
      "double-slit",
      Pond(n, n, walls = walls, absorbing = Edge.values.toSet, border = border, borderDamping = 0.15),
      List(Source.PlaneWave(x0 = border + 2, width = lambda / 4, amplitude = 0.4, period = period(n))),
      Picture(range = 0.3, stepsPerFrame = 8)
    )

end Scenarios
