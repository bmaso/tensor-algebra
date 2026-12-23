package bmaso.tensoralg.examples.reaction

import bmaso.tensoralg.examples.video.Colormap

/** Which field a video shows. */
enum Field:
  case U, V

/** How a scenario is pictured: `field` colored with `colormap` from `lo` to `hi`, and how many
  * steps the simulation takes per frame. */
final case class Picture(field: Field, lo: Double, hi: Double, stepsPerFrame: Int, colormap: Colormap = Colormap.lagoon):
  require(hi > lo, s"a picture needs a range from low to high, but it is ${Medium.show(lo)} to ${Medium.show(hi)}")
  require(stepsPerFrame >= 1, s"a picture needs at least one step a frame, but it has $stepsPerFrame")

/** One reaction–diffusion run: where, which reaction, from what start, and how it is pictured. */
final case class Scenario(name: String, medium: Medium, reaction: Reaction, start: Start, picture: Picture)

/** The example's scenarios, each for an `n × n` grid. */
object Scenarios:

  /** The scenarios' names, as `--scenario` takes them. */
  val names: List[String] = List("coral")

  /** The scenario called `name`, on an `n × n` grid.
    * @throws IllegalArgumentException if there is no such scenario
    */
  def named(name: String, n: Int): Scenario = name match
    case "coral" => coral(n)
    case _       => throw new IllegalArgumentException(s"no reaction scenario called $name; there are ${names.mkString(", ")}")

  /** Gray–Scott's diffusion rates for this Laplacian: `U` spreads twice as fast as `V`. */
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
      Picture(Field.V, 0.0, 0.45, stepsPerFrame = 24)
    )

end Scenarios
