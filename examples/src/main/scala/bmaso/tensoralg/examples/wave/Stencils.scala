package bmaso.tensoralg.examples.wave

import bmaso.tensoralg.*
import bmaso.tensoralg.examples.Laplacian

/** The wave equation's stencil, the step `u·2 − prev + c²·∇²u` with the 9-point Laplacian, no
  * damping or sources, and a wall where `x < 4`, written three ways that must agree:
  *
  *  - **`block`, one map with a block:** each cell's 3 × 3 window, from `windows`, as a block,
  *    weighted by `dot`; positions for the wall. One pass over memory.
  *  - **`ten-operands`:** a separate window sum (`reduceWindow`), the four nearest neighbours
  *    as translations, and coordinate grids for the wall, all as operands of one `map`.
  *  - **`reduced`, windows reduced, then a map:** the windows multiplied by the weights and
  *    reduced over the window's dimensions, then a `map` of the result.
  *
  * [[bmaso.tensoralg.examples.timing.MapTiming]] times them as programs, copies included, and
  * [[WaveBench]] as loops, with the state kept on the device.
  */
object Stencils:

  /** The Courant number squared. */
  val C2: Double = 0.25

  /** The formulations' names. */
  val names: List[String] = List("block", "ten-operands", "reduced")

  /** How each formulation is described in tables. */
  val descriptions: Map[String, String] =
    Map("block" -> "one map with a block", "ten-operands" -> "ten operands", "reduced" -> "windows reduced, then a map")

  /** The next heights from `u` and `prev`, both `size × size` along `_X` and `_Y`, by the
    * formulation called `name`.
    * @throws IllegalArgumentException if there is no such formulation
    */
  def step(name: String, size: Int)(u: Expr[F32], prev: Expr[F32]): Expr[F32] = name match
    case "block" =>
      map(Laplacian.neighbourhood(u).over(_X, _Y), prev) { (n, p) =>
        val here = n(_U := 1, _V := 1)
        (position(_X) < 4).select[F32](0f, here * 2 - p + n.dot(Laplacian.weights) * (C2 / Laplacian.Divisor))
      }
    case "ten-operands" =>
      val window = u.reduceWindow(Shape(_X := 3, _Y := 3))(Reduction.Sum)
      val List(n, s, w, e) = List(Offset(_Y := 1), Offset(_Y := -1), Offset(_X := 1), Offset(_X := -1)).map(u.translate(_))
      val xs = Const.tabulate[I32](Shape(_X := size))(i => i(_X).toInt).broadcast(_Y := size)
      val ys = Const.tabulate[I32](Shape(_Y := size))(i => i(_Y).toInt).broadcast(_X := size)
      map(u, prev, window, n, s, w, e, xs, ys, Const.scalar[F32](C2.toFloat)) { (u, p, win, n, s, w, e, x, y, c2) =>
        val lap = ((n + s + w + e) * 3 + win - u * 21) / 6
        (x < 4 || y < 0).select[F32](0f, u * 2 - p + lap * c2)
      }
    case "reduced" =>
      val weights = Laplacian.weights.broadcast(_X := size, _Y := size)
      val lap     = Laplacian.neighbourhood(u).join(_Z, weights).reduce(_Z)(Reduction.Product).reduce(_U, _V)(Reduction.Sum)
      map(u, prev, lap)((u, p, l) => (position(_X) < 4).select[F32](0f, u * 2 - p + l * (C2 / Laplacian.Divisor)))
    case other =>
      throw new IllegalArgumentException(s"there is no stencil \"$other\": choose one of ${names.mkString(", ")}")

  /** The loop's state: the heights and the previous heights. */
  type State = (Input[F32], Input[F32])

  /** The formulation called `name` as a loop on a `size × size` grid: one step per iteration. */
  def loop(name: String, size: Int): Loop[State] =
    val grid = Shape(_X := size, _Y := size)
    Loop(s"stencil $name")((Input[F32]("u", grid), Input[F32]("prev", grid))) { (u, prev) =>
      (step(name, size)(u, prev), u)
    }

  /** The starting heights: a round bump in the middle of the grid, `size / 64` cells across,
    * at rest, so that a ring spreads from it. */
  def bump(size: Int)(x: Long, y: Long): Float =
    val (dx, dy) = (x - size / 2.0, y - size / 2.0)
    val sigma    = math.max(2.0, size / 64.0)
    math.exp(-(dx * dx + dy * dy) / (2 * sigma * sigma)).toFloat

end Stencils
