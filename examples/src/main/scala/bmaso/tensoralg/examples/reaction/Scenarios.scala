package bmaso.tensoralg.examples.reaction

import bmaso.tensoralg.*
import bmaso.tensoralg.examples.video.{Blend, Colormap}

/** Which field a video shows. */
enum Field:
  case U, V

/** What a frame shows. */
enum Shown:

  /** One field, colored with `colormap` from `lo` to `hi`. */
  case One(field: Field, colormap: Colormap, lo: Double, hi: Double)

  /** Both fields colored together by `blend`: `u` over `uRange` as its first field, `v` over
    * `vRange` as its second. */
  case Both(blend: Blend, uRange: (Double, Double), vRange: (Double, Double))

/** How a scenario is pictured: what a frame shows, and how many steps the simulation takes per
  * frame.
  *
  * @throws IllegalArgumentException if a range doesn't run upwards, or there are no steps a
  *   frame
  */
final case class Picture(shown: Shown, stepsPerFrame: Int):
  private def upwards(what: String, lo: Double, hi: Double): Unit =
    require(hi > lo, s"a picture needs $what from low to high, but it is ${Medium.show(lo)} to ${Medium.show(hi)}")
  shown match
    case Shown.One(_, _, lo, hi) => upwards("a range", lo, hi)
    case Shown.Both(_, (ul, uh), (vl, vh)) =>
      upwards("u's range", ul, uh)
      upwards("v's range", vl, vh)
  require(stepsPerFrame >= 1, s"a picture needs at least one step a frame, but it has $stepsPerFrame")

/** One reaction–diffusion run: where, which reaction, from what start, and how it is pictured. */
final case class Scenario(name: String, medium: Medium, reaction: Reaction, start: Start, picture: Picture)

/** The example's scenarios, each for an `n × n` grid. */
object Scenarios:

  /** The scenarios' names, as `--scenario` takes them. */
  val names: List[String] = List("coral", "pearson-map", "spirals")

  /** The scenario called `name`, on an `n × n` grid.
    * @throws IllegalArgumentException if there is no such scenario
    */
  def named(name: String, n: Int): Scenario = name match
    case "coral"       => coral(n)
    case "pearson-map" => pearsonMap(n)
    case "spirals"     => spirals(n)
    case _             => throw new IllegalArgumentException(s"no reaction scenario called $name; there are ${names.mkString(", ")}")

  /** Gray–Scott's diffusion rates for this Laplacian: `U` spreads twice as fast as `V`. They
    * are Pearson's, 2 × 10⁻⁵ and 10⁻⁵ on his grid of 256 cells across 2.5 units, in cells. */
  val Du: Double = 0.2
  val Dv: Double = 0.1

  /** Coral growth: Gray–Scott with feed 0.0545 and kill 0.062, from a few seeded patches that
    * grow into branching stripes until they fill the grid, with `v` shown in lagoon's colors. */
  def coral(n: Int): Scenario =
    Scenario(
      "coral",
      Medium(n, n, Du, Dv),
      Reaction.GrayScott(feed = 0.0545, kill = 0.062),
      Start.Patches(seed = 2026),
      Picture(Shown.One(Field.V, Colormap.lagoon, 0.0, 0.45), stepsPerFrame = 24)
    )

  /** The kill rates across Pearson's map, along `_X`. */
  val MapKill: (Double, Double) = (0.05, 0.068)

  /** The feed rates across Pearson's map, along `_Y`: the lowest in the last row, the highest in the first. */
  val MapFeed: (Double, Double) = (0.01, 0.07)

  /** Pearson's map: Gray–Scott with the kill rate rising to the right, along `_X`, and the
    * feed rising upwards, from the last row to the first, as in Pearson's figures, so that each
    * region grows the pattern its own rates make, from patches seeded densely everywhere, with
    * `v` shown in lagoon's colors.
    *
    * On the torus the first and last rows, and columns, are neighbours, so a thin seam runs
    * along the edges where the rates jump from one end of their range to the other. */
  def pearsonMap(n: Int): Scenario =
    Scenario(
      "pearson-map",
      Medium(n, n, Du, Dv),
      Reaction.GrayScott(
        feed = Coefficient.Ramp(_Y, MapFeed._2, MapFeed._1, n),
        kill = Coefficient.Ramp(_X, MapKill._1, MapKill._2, n)
      ),
      Start.Patches(seed = 1993, perArea = 64 * 64),
      Picture(Shown.One(Field.V, Colormap.lagoon, 0.0, 0.45), stepsPerFrame = 25)
    )

  /** The predator–prey parameters of the spirals: an unstable equilibrium, so that the
    * populations cycle. */
  val Pursuit: Reaction.PredatorPrey = Reaction.PredatorPrey(kappa = 2.0, h = 0.4, m = 0.7)

  /** The species' diffusion rate, the same for both, and the time step: diffusion spreads a
    * species about 1.4 cells in one unit of time, so fronts and waves span several cells. */
  val PursuitD: Double  = 2.0
  val PursuitDt: Double = 0.125

  /** Spirals: predators invading a grid of prey from a few seeded segments. Each invasion
    * front leaves the populations cycling behind it, as travelling waves; where the waves
    * from different fronts meet, they break, and the broken ends curl into spirals, which in
    * turn break up into ever-changing patches of pursuit. Prey in teal, predators in orange.
    */
  def spirals(n: Int): Scenario =
    Scenario(
      "spirals",
      Medium(n, n, PursuitD, PursuitD, dt = PursuitDt),
      Pursuit,
      Start.Segments(seed = 1997, u = 1f, v = 0.2f, base = Start.Uniform(1f, 0f)),
      Picture(Shown.Both(Blend.pursuit, (0.0, 0.8), (0.0, 1.0)), stepsPerFrame = 10)
    )

end Scenarios
