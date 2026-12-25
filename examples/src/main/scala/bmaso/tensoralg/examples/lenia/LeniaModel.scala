package bmaso.tensoralg.examples.lenia

import bmaso.tensoralg.*
import bmaso.tensoralg.examples.video.Frames

/** A Lenia scenario as tensor programs: the simulation's loop, the statistics of its field,
  * and a frame of it.
  *
  * Each cell holds a value from 0 to 1. Each step,
  *
  * {{{
  * U  = K ∗ A                       the kernel's weighted sum of each cell's neighbourhood
  * A' = clip(A + dt · G(U), 0, 1)
  * }}}
  *
  * where `K` is the [[Kernel]] and `G` the [[Growth]] function, on a torus: the weighted sum is
  * one `crossCorrelate` that wraps around (the kernel is symmetric, so it's also the
  * convolution), and the rest one `map`.
  */
final class LeniaModel(val scenario: Scenario):

  /** The grid's shape. */
  val grid: Shape = Shape(_X := scenario.size, _Y := scenario.size)

  /** The loop's state: the field and the step number. */
  type State = (Input[F32], Input[I32])

  private val kernel: Const[F32] = scenario.kernel.asConst

  /** `a` a step on. */
  def next(a: Expr[F32]): Expr[F32] =
    val dt = scenario.dt
    val u  = a.crossCorrelate(kernel, wrap = true)
    map(a, u)((a, u) => (a + scenario.growth(u) * dt).max(0.0).min(1.0))

  /** The simulation: one step per iteration. */
  val loop: Loop[State] =
    Loop(s"lenia ${scenario.name}")(LeniaModel.state(grid))((a, step) => (next(a), map(step)(_ + 1)))

  /** The statistics of a field, in `F64`, eight numbers along `_X`: its mass (the sum of its
    * values), mean, minimum and maximum, then the sums of each value times the cosine and sine
    * of its angle around the torus along `_X`, and along `_Y`, from which [[LeniaModel.centre]]
    * finds the centre of mass. */
  val statistics: Program[Input[F32], Expr[F64]] =
    Program(s"statistics ${scenario.name}")(Input[F32]("a", grid)) { a =>
      val n    = scenario.size
      val wide = map(a)(_.cast[F64])
      def sum(e: Expr[F64]): Expr[F64] = e.reduce(_X, _Y)(Reduction.Sum)
      val mass = sum(wide)
      def turned(d: Dim, f: Scalar[F64] => Scalar[F64]): Expr[F64] =
        sum(map(wide)(w => w * f(position(d).cast[F64] * (2 * math.Pi / n))))
      mass.join(
        _X,
        map(mass)(_ * (1.0 / (n.toDouble * n))),
        wide.reduce(_X, _Y)(Reduction.Min),
        wide.reduce(_X, _Y)(Reduction.Max),
        turned(_X, _.cos), turned(_X, _.sin), turned(_Y, _.cos), turned(_Y, _.sin)
      )
    }

  /** A frame: the field, colored by the scenario's colormap from 0 to 1, each cell
    * `zoom × zoom` pixels. */
  def frame(zoom: Int): Program[Input[F32], Expr[U8]] =
    Program(s"frame ${scenario.name}")(Input[F32]("a", grid)) { a =>
      Frames.colored(Frames.upscale(a, zoom), scenario.colormap, 0, 1)
    }

end LeniaModel

object LeniaModel:

  /** The loop's inputs on a grid: the field and the step number. */
  def state(grid: Shape): (Input[F32], Input[I32]) = (Input[F32]("a", grid), Input[I32]("step", Shape.scalar))

  /** The names of the statistics, in order. */
  val StatisticNames: List[String] = List("mass", "mean", "min", "max", "cos x", "sin x", "cos y", "sin y")

  /** The centre of mass, `(x, y)`, of a field with statistics `stats` on an `n × n` torus: along
    * each dimension the circular mean, the angle of the mass-weighted sum of each cell's
    * direction around the torus, as a coordinate from 0 to `n`. NaN for an empty field. */
  def centre(stats: Array[Double], n: Int): (Double, Double) =
    def along(cos: Double, sin: Double): Double =
      if cos == 0 && sin == 0 then Double.NaN
      else
        val angle = math.atan2(sin, cos)
        (if angle < 0 then angle + 2 * math.Pi else angle) * n / (2 * math.Pi)
    (along(stats(4), stats(5)), along(stats(6), stats(7)))

  /** The shortest displacement from `from` to `to` on an `n × n` torus. */
  def travel(from: (Double, Double), to: (Double, Double), n: Int): (Double, Double) =
    def shortest(d: Double): Double = d - n * math.rint(d / n)
    (shortest(to._1 - from._1), shortest(to._2 - from._2))

end LeniaModel
