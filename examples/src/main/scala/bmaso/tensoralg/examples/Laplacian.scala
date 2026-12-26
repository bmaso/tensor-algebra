package bmaso.tensoralg.examples

import bmaso.tensoralg.*

/** The 9-point isotropic Laplacian that the examples' grids share: the waves' and the
  * reactions'.
  *
  * The Laplacian of a cell is its 3 × 3 neighbourhood, from [[neighbourhood]], weighted by
  * [[weights]] (1 4 1 / 4 −20 4 / 1 4 1) and divided by [[Divisor]], 6. These weights make
  * ripples and spots come out round, where the 5-point Laplacian's come out slightly square.
  * They are kept as whole numbers, with the division after the weighted sum, so that they add
  * up to exactly 0 in `F32`: as sixths, rounded, they would add up to 1.8e-7, a small extra
  * term that makes a uniform field drift.
  */
object Laplacian:

  /** The weights along `_U` and `_V`, times 6: 1 4 1 / 4 −20 4 / 1 4 1, whole numbers, so that
    * they add up to exactly 0. Divide by [[Divisor]] after the weighted sum. */
  val weights: Const[F32] = Const.tabulate[F32](Shape(_U := 3, _V := 3)) { i =>
    (i(_U) == 1, i(_V) == 1) match
      case (true, true)                  => -20f
      case (true, false) | (false, true) => 4f
      case _                             => 1f
  }

  /** What [[weights]]' weighted sums are divided by. */
  val Divisor: Double = 6.0

  /** The same weights, for plain computations: `weight(u)(v)`, times 6. */
  val weight: Array[Array[Double]] = Array.tabulate(3, 3)((u, v) => weights.value(Index(_U := u.toLong, _V := v.toLong)).toDouble)

  /** The largest `D · dt` for which forward Euler on `∂f/∂t = D·∇²f` is stable with this
    * Laplacian: 3/8.
    *
    * Forward Euler multiplies each Fourier mode of the field by `1 + D·dt·λ`, where `λ` is the
    * Laplacian's eigenvalue for that mode, and is stable while that stays within −1 and 1. For
    * the mode `(a, b)` this Laplacian's eigenvalue is
    * `(−20 + 8·(cos a + cos b) + 4·cos a·cos b) / 6`, which is most negative, −16/3, for the
    * checkerboard, `a = b = π`. So `D·dt·16/3 ≤ 2`, that is `D·dt ≤ 3/8`.
    */
  val StableDiffusion: Double = 3.0 / 8.0

  /** Each cell's 3 × 3 neighbourhood, along `_U` and `_V`: with 0 outside the grid, or, with
    * `wrap`, wrapping around its edges, as on a torus. */
  def neighbourhood(u: Expr[F32], wrap: Boolean = false): Expr[F32] =
    u.windows(Shape(_X := 3, _Y := 3), into = Map(_X -> _U, _Y -> _V), wrap = wrap)

end Laplacian
