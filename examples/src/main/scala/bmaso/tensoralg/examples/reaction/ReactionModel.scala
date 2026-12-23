package bmaso.tensoralg.examples.reaction

import bmaso.tensoralg.*
import bmaso.tensoralg.examples.Laplacian
import bmaso.tensoralg.examples.video.Frames

/** A reaction–diffusion scenario as tensor programs: the simulation's loop, the statistics of
  * its state, and a frame of it.
  *
  * Each cell holds two amounts, `u` and `v`. Each step, by forward Euler,
  *
  * {{{
  * u' = u + dt · (Du·∇²u + du(u, v, x, y))
  * v' = v + dt · (Dv·∇²v + dv(u, v, x, y))
  * }}}
  *
  * where `∇²` is the shared 9-point [[bmaso.tensoralg.examples.Laplacian]] on a torus and `du`
  * and `dv` are the [[Reaction]]'s formulas. The step is two `map`s, one per field: each takes
  * its own field's neighbourhoods, wrapping around the grid's edges, as blocks, and the other
  * field at the cell.
  */
final class ReactionModel(val scenario: Scenario):

  val medium: Medium = scenario.medium

  /** The grid's shape. */
  val grid: Shape = Shape(_X := medium.width, _Y := medium.height)

  /** The loop's state: the two fields and the step number. */
  type State = (Input[F32], Input[F32], Input[I32])

  /** The simulation: one forward Euler step per iteration. */
  val loop: Loop[State] =
    val state  = (Input[F32]("u", grid), Input[F32]("v", grid), Input[I32]("step", Shape.scalar))
    val dt     = medium.dt
    val spread = (medium.du * dt / Laplacian.Divisor, medium.dv * dt / Laplacian.Divisor)
    val r      = scenario.reaction
    Loop(s"reaction ${scenario.name}")(state) { (u, v, step) =>
      val nextU = map(Laplacian.neighbourhood(u, wrap = true).over(_X, _Y), v) { (near, v) =>
        val u = near(_U := 1, _V := 1)
        u + near.dot(Laplacian.weights) * spread._1 + r.du(Cell(u, v, position(_X), position(_Y))) * dt
      }
      val nextV = map(Laplacian.neighbourhood(v, wrap = true).over(_X, _Y), u) { (near, u) =>
        val v = near(_U := 1, _V := 1)
        v + near.dot(Laplacian.weights) * spread._2 + r.dv(Cell(u, v, position(_X), position(_Y))) * dt
      }
      (nextU, nextV, map(step)(_ + 1))
    }

  /** The statistics of a state, in `F64`: for `u` and then `v`, the mean, the variance, the
    * minimum and the maximum, eight numbers along `_X`. */
  val statistics: Program[(Input[F32], Input[F32]), Expr[F64]] =
    Program(s"statistics ${scenario.name}")((Input[F32]("u", grid), Input[F32]("v", grid))) { (u, v) =>
      val List(a, b) = List(u, v).map(ReactionModel.summary(_, medium.cells))
      a.join(_X, b)
    }

  /** A frame of the scenario's picture: its field, or both fields, averaged over
    * `scale × scale` blocks and colored as the picture says. */
  def frame(scale: Int): Program[(Input[F32], Input[F32]), Expr[U8]] =
    Program(s"frame ${scenario.name}")((Input[F32]("u", grid), Input[F32]("v", grid))) { (u, v) =>
      scenario.picture.shown match
        case Shown.One(field, colormap, lo, hi) =>
          val f = if field == Field.U then u else v
          Frames.colored(Frames.downscale(f, scale), colormap, lo, hi)
        case Shown.Both(blend, uRange, vRange) =>
          Frames.blended(Frames.downscale(u, scale), Frames.downscale(v, scale), blend, uRange, vRange)
    }

end ReactionModel

object ReactionModel:

  /** The names of the statistics, in order. */
  val StatisticNames: List[String] =
    for f <- List("u", "v"); s <- List("mean", "variance", "min", "max") yield s"$f $s"

  /** A field's mean, variance, minimum and maximum, in `F64`, along `_X`. The variance is the
    * mean square difference from the mean, computed in a second pass so that it doesn't lose
    * precision when it's small. */
  def summary(f: Expr[F32], cells: Int): Expr[F64] =
    val wide     = map(f)(_.cast[F64])
    val mean     = map(wide.reduce(_X, _Y)(Reduction.Sum))(_ * (1.0 / cells))
    val variance = map(map(wide, mean) { (a, m) => (a - m) * (a - m) }.reduce(_X, _Y)(Reduction.Sum))(_ * (1.0 / cells))
    val lo       = wide.reduce(_X, _Y)(Reduction.Min)
    val hi       = wide.reduce(_X, _Y)(Reduction.Max)
    mean.join(_X, variance, lo, hi)

end ReactionModel
