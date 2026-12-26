package bmaso.tensoralg.examples.reaction

import bmaso.tensoralg.*

/** A reaction's parameter, constant or varying across the grid, given the same way to the
  * tensor programs, as a formula of the cell's position, and to plain computations, as a
  * number. */
sealed trait Coefficient:

  /** The value at the cell `(x, y)`, as a formula for a `map`. */
  def scalar(x: Scalar[I32], y: Scalar[I32]): Scalar[F32]

  /** The value at the cell `(x, y)`, as a number. */
  def at(x: Int, y: Int): Double

end Coefficient

object Coefficient:

  /** The same value everywhere. */
  final case class Constant(value: Double) extends Coefficient:
    def scalar(x: Scalar[I32], y: Scalar[I32]): Scalar[F32] = x.cast[F32] * 0 + value
    def at(x: Int, y: Int): Double                         = value

  /** A value rising, or falling, linearly along `axis`, `_X` or `_Y`, from `from` at the first
    * of its `cells` cells to `to` at the last.
    *
    * @throws IllegalArgumentException if `axis` is neither `_X` nor `_Y`, or there are fewer
    *   than two cells
    */
  final case class Ramp(axis: Dim, from: Double, to: Double, cells: Int) extends Coefficient:
    require(axis == _X || axis == _Y, s"a ramp runs along _X or _Y, not ${axis.name}")
    require(cells >= 2, s"a ramp needs at least two cells, but it has $cells")

    /** How much the value changes from one cell to the next. */
    val slope: Double = (to - from) / (cells - 1)

    def scalar(x: Scalar[I32], y: Scalar[I32]): Scalar[F32] = (if axis == _X then x else y).cast[F32] * slope + from
    def at(x: Int, y: Int): Double                         = (if axis == _X then x else y) * slope + from

end Coefficient
