package bmaso.tensoralg.examples.wave

import bmaso.tensoralg.*
import bmaso.tensoralg.examples.video.{Colormap, Frames}

/** The wave equation for one scenario, as tensor programs: the simulation's loop, the
  * statistics of its state, and a frame of it.
  *
  * The water's surface is a grid of heights `u`. The scheme is the standard *leapfrog*:
  *
  * {{{
  * next = u + (1 − γ)·(u − prev) + c²·∇²u + sources
  * }}}
  *
  * where `prev` is the previous step's heights, `γ` the damping, `c` the Courant number (how
  * far a wave travels per step, in cells) and `∇²u` the 9-point isotropic Laplacian of each
  * cell's 3 × 3 neighbourhood, whose weights (1 4 1 / 4 −20 4 / 1 4 1, over 6) make ripples
  * come out round. Cells in walls are held at 0, as is the water just outside the grid.
  *
  * The whole step is one `map`: each cell's neighbourhood from `windows`, as a block, weighted
  * by `dot`; the previous heights; and the step number, a scalar, for the sources. Walls,
  * borders and sources come from `position`s, so no grid of coordinates or masks is stored.
  */
final class WaveModel(val scenario: Scenario):

  val pond: Pond = scenario.pond

  /** The grid's shape. */
  val grid: Shape = Shape(_X := pond.width, _Y := pond.height)

  /** The loop's state: the heights, the previous heights, and the step number. */
  type State = (Input[F32], Input[F32], Input[I32])

  /** The simulation: one leapfrog step per iteration. */
  val loop: Loop[State] =
    val state = (Input[F32]("u", grid), Input[F32]("prev", grid), Input[I32]("step", Shape.scalar))
    Loop(s"wave ${scenario.name}")(state) { (u, prev, step) =>
      val near = WaveModel.neighbourhood(u)
      val next = map(near.over(_X, _Y), prev, step) { (near, prev, step) =>
        val x     = position(_X)
        val y     = position(_Y)
        val here  = near(_U := 1, _V := 1)
        val keep  = pond.dampingAt(x, y) * -1 + 1
        val src   = scenario.sources.map(_.height(pond)(x, y, step)).reduceOption(_ + _).getOrElse(here * 0)
        val moved = here + (here - prev) * keep + near.dot(WaveModel.Laplacian) * pond.c2 + src
        pond.inWall(x, y).select[F32](0f, moved)
      }
      (next, u, map(step)(_ + 1))
    }

  /** The statistics of a state, all in `F64`: the energy, the sum of the heights, and the
    * largest height, up or down.
    *
    * The energy is `Σ (u − prev)² − c²·Σ u·∇²prev`, which the leapfrog scheme conserves
    * exactly, apart from rounding, when nothing damps or drives the water: a kinetic part, and
    * a potential part from how far each cell sits from its neighbours.
    */
  val statistics: Program[(Input[F32], Input[F32]), (Expr[F64], Expr[F64], Expr[F64])] =
    Program(s"statistics ${scenario.name}")((Input[F32]("u", grid), Input[F32]("prev", grid))) { (u, prev) =>
      val kinetic = map(u, prev) { (a, b) =>
        val d = a.cast[F64] - b.cast[F64]
        d * d
      }.reduce(_X, _Y)(Reduction.Sum)
      val potential = map(WaveModel.neighbourhood(prev).over(_X, _Y), u) { (near, a) =>
        a.cast[F64] * near.dot(WaveModel.Laplacian).cast[F64]
      }.reduce(_X, _Y)(Reduction.Sum)
      val energy = map(kinetic, potential)((k, p) => k - p * pond.c2)
      val total  = map(u)(_.cast[F64]).reduce(_X, _Y)(Reduction.Sum)
      val peak   = map(u)(_.abs.cast[F64]).reduce(_X, _Y)(Reduction.Max)
      (energy, total, peak)
    }

  /** A frame of the heights: averaged over `scale × scale` blocks, colored with
    * [[bmaso.tensoralg.examples.video.Colormap.dolphin]] from `-range` to `range`, and the walls drawn in [[bmaso.tensoralg.examples.video.Colormap.Wall]].
    */
  def frame(scale: Int, range: Double): Program[Input[F32], Expr[U8]] =
    Program(s"frame ${scenario.name}")(Input[F32]("u", grid)) { u =>
      val field = Frames.downscale(u, scale)
      val overlay =
        if pond.walls.isEmpty then None
        else
          // each block's centre, in the pond's cells, tested against the walls
          val walls = map(field) { _ =>
            pond.inWall(position(_X) * scale + scale / 2, position(_Y) * scale + scale / 2)
          }
          Some((walls, Colormap.Wall))
      Frames.colored(field, Colormap.dolphin, -range, range, overlay)
    }

end WaveModel

object WaveModel:

  /** The weights of the 9-point isotropic Laplacian, along `_U` and `_V`. */
  val Laplacian: Const[F32] = Const.tabulate[F32](Shape(_U := 3, _V := 3)) { i =>
    (i(_U) == 1, i(_V) == 1) match
      case (true, true)                  => -20f / 6
      case (true, false) | (false, true) => 4f / 6
      case _                             => 1f / 6
  }

  /** The same weights, for plain computations: `weight(u)(v)`. */
  val weight: Array[Array[Double]] = Array.tabulate(3, 3)((u, v) => Laplacian.value(Index(_U := u.toLong, _V := v.toLong)).toDouble)

  /** Each cell's 3 × 3 neighbourhood, along `_U` and `_V`, with 0 outside the grid. */
  def neighbourhood(u: Expr[F32]): Expr[F32] =
    u.windows(Shape(_X := 3, _Y := 3), into = Map(_X -> _U, _Y -> _V))

end WaveModel
