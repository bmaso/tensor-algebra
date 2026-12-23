package bmaso.tensoralg.examples.reaction

import bmaso.tensoralg.examples.Laplacian

import java.math.MathContext

/** Where a reaction happens: a grid of `width × height` cells on a torus, the two fields'
  * diffusion rates `du` and `dv`, and the time step `dt` of forward Euler.
  *
  * The grid wraps around at its edges, so the cells along one edge are neighbours of those
  * along the other: patterns tile without edge effects, and diffusion conserves each field's
  * total exactly, apart from rounding.
  *
  * @throws IllegalArgumentException if a size isn't positive, a rate is negative, the time
  *   step isn't positive, or a field's diffusion is unstable: forward Euler with the
  *   9-point [[bmaso.tensoralg.examples.Laplacian]] needs `D · dt ≤ 3/8`
  */
final case class Medium(width: Int, height: Int, du: Double, dv: Double, dt: Double = 1.0):

  require(width > 0 && height > 0, s"a medium needs a positive width and height, but it is $width × $height")
  require(du >= 0 && dv >= 0, s"a medium needs diffusion rates of at least 0, but Du is ${Medium.show(du)} and Dv ${Medium.show(dv)}")
  require(dt > 0, s"a medium needs a positive time step, but dt is ${Medium.show(dt)}")
  for (field, d) <- List(("u", du), ("v", dv)) do
    require(
      d * dt <= Laplacian.StableDiffusion,
      s"$field's diffusion is unstable: D${field} · dt is ${Medium.show(d * dt)}, but forward Euler needs at most " +
        s"${Medium.show(Laplacian.StableDiffusion)} with this Laplacian; use dt ≤ ${Medium.show(Laplacian.StableDiffusion / d)}"
    )

  /** The number of cells. */
  def cells: Int = width * height

end Medium

object Medium:

  /** `x` to four significant figures, without trailing zeros: 0.375, 1.875, 0.5. */
  def show(x: Double): String =
    BigDecimal(x).round(new MathContext(4)).bigDecimal.stripTrailingZeros.toPlainString

end Medium
