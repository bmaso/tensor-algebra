package bmaso.tensoralg.examples.lenia

import bmaso.tensoralg.examples.video.{Colormap, Rgb}

/** One kernel's part in a Lenia rule: the neighbourhood sum of channel `source` by `kernel`,
  * whose growth by `growth` goes into channel `destination` with `weight` among the rules
  * writing it.
  */
final case class Rule(source: Int, destination: Int, weight: Double, kernel: Kernel, growth: Growth)

/** How a scenario's field is shown. */
enum Picture:

  /** One channel, through a colormap, from 0 to 1. */
  case Single(colormap: Colormap)

  /** Several channels, each adding its color over `background` in proportion to its value. */
  case Mixed(colors: List[Rgb], background: Rgb)

/** One of the Lenia example's scenarios: the rule, its grid, its start, and how it's shown.
  *
  * @param name          its name, as `LeniaMain` takes it
  * @param channels      how many fields it has, stacked along `_C` when more than one
  * @param rules         its kernels, each with its channels, weight and growth function
  * @param dt            the time step
  * @param size          the grid's width and height, in cells
  * @param start         the starting field
  * @param picture       how it's shown
  * @param stepsPerFrame the steps between a video's frames
  * @param zoom          a video's pixels per cell
  */
final case class Scenario(
    name: String,
    channels: Int,
    rules: List[Rule],
    dt: Double,
    size: Int,
    start: Start,
    picture: Picture,
    stepsPerFrame: Int,
    zoom: Int
):
  require(channels >= 1 && rules.nonEmpty, s"a scenario needs a channel and a rule")
  require(rules.forall(r => r.source < channels && r.destination < channels), s"$name's rules name channels it doesn't have")

  /** Rule `k`'s kernel. */
  def kernelOf(k: Int): Kernel = rules(k).kernel

  /** The kernels' weights per cell: the cells of all the rules' kernel tables, so that cells
    * times this is the multiplications a step makes. */
  def weightsPerCell: Long = rules.map(r => r.kernel.side.toLong * r.kernel.side).sum

  /** Each rule's weight among those writing its channel: Chan's weighted mean. */
  val weights: List[Double] = rules.map(r => r.weight / rules.filter(_.destination == r.destination).map(_.weight).sum)

end Scenario

object Scenarios:

  /** The scenarios' names. */
  val names: List[String] = List("orbium", "swarm", "limus")

  /** The scenario called `name`, on an `n × n` grid.
    * @throws IllegalArgumentException if there is none
    */
  def named(name: String, n: Int): Scenario = name match
    case "orbium" => orbium(n)
    case "swarm"  => swarm(n)
    case "limus"  => limus(n)
    case _        => throw new IllegalArgumentException(s"no scenario called $name; there are ${names.mkString(", ")}")

  /** The grid a scenario has by default. */
  def defaultSize(name: String): Int = name match
    case "swarm" => 1024
    case _       => 256

  /** Orbium's rule: Chan's parameters for it, radius 13, one ring, μ = 0.15 and σ = 0.015. */
  val orbiumRule: Rule = Rule(0, 0, 1.0, Kernel(13), Growth(0.15, 0.015))

  /** Orbium, gliding alone across an `n × n` torus, by default 256 × 256, with dt = 0.1. */
  def orbium(n: Int = 256): Scenario =
    Scenario("orbium", 1, List(orbiumRule), 0.1, n, Start.OrbiumAt(), Picture.Single(Colormap.lagoon), stepsPerFrame = 2, zoom = 4)

  /** A swarm of Orbia at seeded random places and orientations on an `n × n` torus, by default
    * 1024 × 1024: they glide, and collide, and most collisions kill both. */
  def swarm(n: Int = 1024): Scenario =
    Scenario("swarm", 1, List(orbiumRule), 0.1, n, Start.Swarm(Start.swarmCount(n), seed = 1), Picture.Single(Colormap.lagoon),
      stepsPerFrame = 2, zoom = 1)

  /** [[Limus]], three channels and 15 kernels, travelling on an `n × n` torus, by default
    * 256 × 256, with Chan's dt of 1. */
  def limus(n: Int = 256): Scenario =
    val rules = Limus.specs.map { s =>
      Rule(s.source, s.destination, s.weight, Kernel(Limus.Radius, s.peaks, s.fraction), Growth(s.mu, s.sigma))
    }
    Scenario("limus", 3, rules, Limus.Dt, n, Start.LimusAt(), Picture.Mixed(LimusColors, Colormap.Navy), stepsPerFrame = 1, zoom = 4)

  /** M limus's channels' colors, over the header's navy: the header's teal, a warm coral and a
    * pale gold. */
  val LimusColors: List[Rgb] = List(Rgb(60, 200, 215), Rgb(235, 105, 90), Rgb(245, 220, 130))

end Scenarios
