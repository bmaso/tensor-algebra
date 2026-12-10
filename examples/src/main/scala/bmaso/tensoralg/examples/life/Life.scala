package bmaso.tensoralg.examples.life

import bmaso.tensoralg.*

/** Conway's Game of Life as a tensor program: one generation, compiled once and run as often
  * as needed.
  *
  * Cells are `U8` values, 1 for alive and 0 for dead, and cells beyond the edges of the grid
  * count as dead. A generation is computed in two steps:
  *
  *  1. *Encode* each cell's neighbourhood as one number, `9·alive + live neighbours`, from 0
  *     to 17. A live cell with 2 neighbours gets 11; a dead cell with 3 gets 3.
  *  1. *Look up* that number in [[rule]], an 18-entry table that is 1 at codes 3 (a birth),
  *     11 and 12 (survivals), and 0 elsewhere.
  */
object Life:

  /** The grid's width (along `_X`), bound when the program is compiled. */
  val Width: Size = Size("w")

  /** The grid's height (along `_Y`), bound when the program is compiled. */
  val Height: Size = Size("h")

  /** Entry `k` is 1 when a cell with code `k = 9·alive + live neighbours` is alive next. */
  val rule: Const[U8] =
    Const.tabulate[U8](Shape(_X := 18))(i => if Set(3L, 11L, 12L)(i(_X)) then 1 else 0)

  /** The eight directions to a neighbour. */
  private val neighbours: List[Offset] =
    for dy <- List(-1L, 0L, 1L); dx <- List(-1L, 0L, 1L) if dx != 0L || dy != 0L
    yield Offset(_X := dx, _Y := dy)

  /** Each cell's code, `9·alive + live neighbours`: the eight translations of the grid and the
    * grid itself nine times, joined along `_Z` and summed. A join can repeat a node, so the
    * grid's nine parts are nine views of one tensor, costing no memory. */
  def codes(grid: Expr[U8]): Expr[U8] =
    val parts = neighbours.map(o => grid.translate(o)) ++ List.fill(9)(grid)
    parts.head.join(_Z, parts.tail*).reduce(_Z)(Sum)

  /** The same codes as [[codes]], by cross-correlation with a 3×3 kernel weighted 9 at the
    * centre. Easier to read, but it computes nine products per cell. */
  def codesByCorrelation(grid: Expr[U8]): Expr[U8] =
    grid.crossCorrelate(Const.fromArray[U8](Shape(_X := 3, _Y := 3))(Array(1, 1, 1, 1, 9, 1, 1, 1, 1)))

  /** The next generation of `grid`. */
  def generation(grid: Expr[U8]): Expr[U8] = rule.gather(codes(grid))

  /** One generation, for a grid of any size: compile it with `Width` and `Height` bound. */
  val program: Program[Input[U8], Expr[U8]] =
    Program("life")(Input[U8]("grid", ShapeExpr(_X := Width, _Y := Height)))(generation)

end Life
