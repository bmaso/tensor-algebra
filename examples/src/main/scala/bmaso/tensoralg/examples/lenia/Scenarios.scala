package bmaso.tensoralg.examples.lenia

import bmaso.tensoralg.examples.video.Colormap

/** One of the Lenia example's scenarios: the rule, its grid, its start, and how it's shown.
  *
  * @param name          its name, as `LeniaMain` takes it
  * @param kernel        the neighbourhood's weights
  * @param growth        the growth function
  * @param dt            the time step: `1 / T`, in Chan's terms
  * @param size          the grid's width and height, in cells
  * @param start         the starting field
  * @param colormap      the colors, for values from 0 to 1
  * @param stepsPerFrame the steps between a video's frames
  */
final case class Scenario(
    name: String,
    kernel: Kernel,
    growth: Growth,
    dt: Double,
    size: Int,
    start: Start,
    colormap: Colormap,
    stepsPerFrame: Int
)

object Scenarios:

  /** The scenarios' names. */
  val names: List[String] = List("orbium")

  /** The scenario called `name`, on an `n × n` grid.
    * @throws IllegalArgumentException if there is none
    */
  def named(name: String, n: Int): Scenario = name match
    case "orbium" => orbium(n)
    case _        => throw new IllegalArgumentException(s"no scenario called $name; there are ${names.mkString(", ")}")

  /** Orbium, gliding alone across an `n × n` torus, by default 256 × 256: Chan's parameters for
    * it, radius 13, one ring, μ = 0.15, σ = 0.015 and dt = 0.1. */
  def orbium(n: Int = 256): Scenario =
    Scenario("orbium", Kernel(13), Growth(0.15, 0.015), 0.1, n, Start.OrbiumAt(), Colormap.lagoon, stepsPerFrame = 2)

end Scenarios
