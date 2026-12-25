package bmaso.tensoralg.examples.lenia

import bmaso.tensoralg.*

/** Lenia's growth function: how each cell's value changes, by its neighbourhood's weighted sum
  * `u`, as Bert Chan defines it, 1 where `u = μ`, the target density, and falling to −1 away
  * from it. Two of his shapes, numbered as his Python versions number them (`gn`, from 1):
  *
  * {{{
  * Polynomial (gn = 1, quad4):  G(u) = 2·max(0, 1 − (u − μ)² / 9σ²)⁴ − 1
  * Gaussian   (gn = 2, gaus):   G(u) = 2·exp(−(u − μ)² / 2σ²) − 1
  * }}}
  *
  * @param mu    the target density, Chan's `m`
  * @param sigma the width, Chan's `s`
  * @param shape the shape: [[Growth.Shape.Polynomial]], his Python versions' first
  */
final case class Growth(mu: Double, sigma: Double, shape: Growth.Shape = Growth.Shape.Polynomial):
  require(sigma > 0, s"a growth function needs a width above 0, but it is $sigma")

  /** `G(u)` in a formula. */
  def apply(u: Scalar[F32]): Scalar[F32] =
    val d = u - mu
    shape match
      case Growth.Shape.Polynomial =>
        val q  = (d * d * (-1.0 / (9 * sigma * sigma)) + 1.0).max(0.0)
        val q2 = q * q
        q2 * q2 * 2.0 - 1.0
      case Growth.Shape.Gaussian => (d * d * (-1.0 / (2 * sigma * sigma))).exp * 2.0 - 1.0

  /** `G(u)` in `Double`, for the plain model. */
  def of(u: Double): Double = shape match
    case Growth.Shape.Polynomial => 2 * math.pow(math.max(0.0, 1 - (u - mu) * (u - mu) / (9 * sigma * sigma)), 4) - 1
    case Growth.Shape.Gaussian   => 2 * math.exp(-(u - mu) * (u - mu) / (2 * sigma * sigma)) - 1

end Growth

object Growth:

  /** Chan's growth functions' shapes. */
  enum Shape:
    case Polynomial, Gaussian

end Growth
