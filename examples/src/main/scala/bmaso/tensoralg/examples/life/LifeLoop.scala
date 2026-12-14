package bmaso.tensoralg.examples.life

import bmaso.tensoralg.*

/** Conway's Game of Life written the natural way: a window sum, a rule of comparisons and
  * selects, and a loop that keeps the grid on the device between generations.
  *
  * Cells are `U8` values, 1 for alive and 0 for dead, and cells beyond the edges of the grid
  * count as dead, as in [[Life]]. Each cell's 3 × 3 window sum `s` counts the cell itself and
  * its eight neighbours, so a cell is alive next exactly when `s == 3` (a birth, or a
  * survival with 2 neighbours) or when `s == 4` and it is alive now (a survival with 3).
  *
  * It gives the same generations as [[Life.program]], which reaches the same rule through
  * an encoding and a lookup table, because phase 1 had no window, comparisons or loops.
  */
object LifeLoop:

  /** The grid, with the same size variables as [[Life.program]]'s: compile either with
    * `Life.Width` and `Life.Height` bound. */
  val grid: Input[U8] = Input[U8]("grid", ShapeExpr(_X := Life.Width, _Y := Life.Height))

  /** The next generation of `grid`. */
  def rule(grid: Expr[U8]): Expr[U8] =
    val s = grid.reduceWindow(Shape(_X := 3, _Y := 3))(Sum)
    (s === 3).select(1, (s === 4).select(grid, 0))

  /** Generation after generation, for as long as a run's limit allows. */
  val loop: Loop[Input[U8]] = Loop("life")(grid)(rule)

end LifeLoop
