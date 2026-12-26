package bmaso.tensoralg.examples.reaction

import bmaso.tensoralg.*

/** What a cell's reaction formulas can use: its two amounts and its position. */
final case class Cell(u: Scalar[F32], v: Scalar[F32], x: Scalar[I32], y: Scalar[I32])

/** How two fields react at each cell: each field's rate of change apart from diffusion, as a
  * formula of the [[Cell]]. The engine adds diffusion and takes forward Euler steps, so a
  * reaction is all that differs between models.
  */
trait Reaction:

  /** A short name, for printing. */
  def name: String

  /** The rate of change of `u` at the cell, apart from diffusion. */
  def du(c: Cell): Scalar[F32]

  /** The rate of change of `v` at the cell, apart from diffusion. */
  def dv(c: Cell): Scalar[F32]

end Reaction

object Reaction:

  /** No reaction: the fields only diffuse. */
  case object Inert extends Reaction:
    val name: String               = "inert"
    def du(c: Cell): Scalar[F32] = c.u * 0
    def dv(c: Cell): Scalar[F32] = c.v * 0

  /** Gray–Scott's reaction, `U + 2V → 3V`, with `U` fed in at rate `feed` and `V` removed at
    * rate `feed + kill`:
    *
    * {{{
    * du = −u·v² + feed·(1 − u)
    * dv =  u·v² − (feed + kill)·v
    * }}}
    *
    * Where there is no `V`, `u` settles at 1. Where some is, it feeds on `U` and grows, and
    * `U` diffusing in faster than `V` diffuses out is what makes spots and stripes form. The
    * feed and kill rates are [[Coefficient]]s, so they may vary across the grid, as in
    * Pearson's map.
    */
  final case class GrayScott(feed: Coefficient, kill: Coefficient) extends Reaction:
    val name: String = "Gray–Scott"
    // constants go into the formulas as literals; varying rates as formulas of position
    def du(c: Cell): Scalar[F32] =
      val fed = feed match
        case Coefficient.Constant(f) => c.u * -f + f
        case _ =>
          val f = feed.scalar(c.x, c.y)
          f - c.u * f
      c.u * c.v * c.v * -1 + fed
    def dv(c: Cell): Scalar[F32] =
      val removed = (feed, kill) match
        case (Coefficient.Constant(f), Coefficient.Constant(k)) => c.v * (f + k)
        case _                                                  => c.v * (feed.scalar(c.x, c.y) + kill.scalar(c.x, c.y))
      c.u * c.v * c.v - removed

  object GrayScott:
    /** Gray–Scott with the same feed and kill rates everywhere. */
    def apply(feed: Double, kill: Double): GrayScott = GrayScott(Coefficient.Constant(feed), Coefficient.Constant(kill))

  /** The Rosenzweig–MacArthur model of prey `u` and predators `v`, in its dimensionless form:
    *
    * {{{
    * du = u·(1 − u) − u·v / (u + h)     prey grow logistically, and are eaten
    * dv = κ·u·v / (u + h) − m·v         predators grow by eating, and die
    * }}}
    *
    * Predators eat at a rate that saturates, `u / (u + h)`, as a predator can only eat so fast.
    * Its equilibrium, [[equilibrium]], is unstable when `u* < (1 − h)/2`: the local populations
    * then cycle, the *paradox of enrichment*, and diffusion couples neighbouring cycles into
    * travelling waves of pursuit.
    *
    * @throws IllegalArgumentException if a parameter isn't positive, or `κ ≤ m`, when the
    *   predators can't grow and there is no equilibrium with both species
    */
  final case class PredatorPrey(kappa: Double, h: Double, m: Double) extends Reaction:
    require(kappa > 0 && h > 0 && m > 0, s"predator–prey needs positive κ, h and m, but they are ${Medium.show(kappa)}, ${Medium.show(h)} and ${Medium.show(m)}")
    require(kappa > m, s"predator–prey needs κ greater than m for the predators to grow, but κ is ${Medium.show(kappa)} and m ${Medium.show(m)}")

    val name: String = "predator–prey"

    /** The state where both rates vanish with both species present: `u* = m·h / (κ − m)` and
      * `v* = (1 − u*)·(u* + h)`. */
    val equilibrium: (Double, Double) =
      val u = m * h / (kappa - m)
      (u, (1 - u) * (u + h))

    /** Whether the equilibrium is unstable, so that the populations cycle. */
    def oscillates: Boolean = equilibrium._1 < (1 - h) / 2

    def du(c: Cell): Scalar[F32] = c.u - c.u * c.u - c.u * c.v / (c.u + h)
    def dv(c: Cell): Scalar[F32] = c.u * c.v / (c.u + h) * kappa - c.v * m

end Reaction
