package bmaso.tensoralg.examples.lenia

import bmaso.tensoralg.*

/** Lenia's growth function: how each cell's value changes, by its neighbourhood's
  * weighted sum `u`, Chan's Gaussian,
  *
  * {{{
  * G(u) = 2·exp(−(u − μ)² / 2σ²) − 1
  * }}}
  *
  * which is 1 where `u = μ`, the target density, and falls to −1 away from it.
  *
  * @param mu    the target density, Chan's `m`
  * @param sigma the width, Chan's `s`
  */
final case class Growth(mu: Double, sigma: Double):
  require(sigma > 0, s"a growth function needs a width above 0, but it is $sigma")

  /** `G(u)` in a formula. */
  def apply(u: Scalar[F32]): Scalar[F32] =
    val d = u - mu
    (d * d * (-1.0 / (2 * sigma * sigma))).exp * 2.0 - 1.0

  /** `G(u)` in `Double`, for the plain model. */
  def of(u: Double): Double = 2 * math.exp(-(u - mu) * (u - mu) / (2 * sigma * sigma)) - 1

end Growth
