package bmaso.tensoralg.examples.lenia

import bmaso.tensoralg.*
import bmaso.tensoralg.examples.video.Frames

/** A Lenia scenario as tensor programs: the simulation's loop, the statistics of its field,
  * and a frame of it.
  *
  * Each cell holds a value from 0 to 1 in each channel; a scenario of several channels keeps
  * them stacked along `_C`. Each step, for each rule `k`, of kernel `Kₖ`, growth function `Gₖ`,
  * source channel `sₖ`, destination `dₖ` and weight `wₖ` among the rules writing `dₖ`,
  *
  * {{{
  * Uₖ  = Kₖ ∗ A[sₖ]                              its kernel's weighted sum of each cell's neighbourhood
  * A'[c] = clip(A[c] + dt · Σ_{dₖ = c} wₖ·Gₖ(Uₖ), 0, 1)
  * }}}
  *
  * on a torus, as Bert Chan's Lenia defines it: each weighted sum is one `crossCorrelate` that
  * wraps around (each kernel is symmetric, so it's also the convolution), and the rest one
  * `map`. With several channels or rules, the sums are joined along `_U` and given to the `map`
  * as a block, the channels as another, and the formula returns a block of every channel's new
  * value: one pass writes them all. A single rule of weight 1 on one channel, such as Orbium's,
  * is the plain `clip(A + dt · G(U), 0, 1)`.
  */
final class LeniaModel(val scenario: Scenario):

  private val n = scenario.size

  /** One channel's shape. */
  val grid: Shape = Shape(_X := n, _Y := n)

  /** The field's shape: the channels stacked along `_C` (which a single channel doesn't have). */
  val field: Shape = Shape(_X := n, _Y := n, _C := scenario.channels)

  /** The loop's state: the field and the step number. */
  type State = (Input[F32], Input[I32])

  private val kernels: List[Const[F32]] = scenario.rules.map(_.kernel.asConst)

  /** Channel `c` of `a`. */
  def channel(a: Expr[F32], c: Int): Expr[F32] =
    if scenario.channels == 1 then a else a.slice(Index(_C := c), grid)

  /** Channel `c`'s new value, from its value `a` and the rules' sums `u`. */
  private def updated(c: Int, a: Int => Scalar[F32], u: Int => Scalar[F32]): Scalar[F32] =
    val writing = scenario.rules.indices.filter(scenario.rules(_).destination == c)
    if writing.isEmpty then a(c)
    else
      val growth = writing.map { k =>
        val g = scenario.rules(k).growth(u(k))
        if scenario.weights(k) == 1.0 then g else g * scenario.weights(k)
      }.reduceLeft(_ + _)
      (a(c) + growth * scenario.dt).max(0.0).min(1.0)

  /** `a` a step on. */
  def next(a: Expr[F32]): Expr[F32] =
    val sums = scenario.rules.zip(kernels).map((r, k) => channel(a, r.source).crossCorrelate(k, wrap = true))
    val many = scenario.channels > 1
    def all(av: Int => Scalar[F32], uv: Int => Scalar[F32]): Scalar[F32] | Block[F32] =
      if many then Block(_C)((0 until scenario.channels).map(updated(_, av, uv))*) else updated(0, av, uv)
    if sums.size == 1 then
      if many then map(a.over(_X, _Y), sums.head)((ab, u) => all(c => ab(_C := c), _ => u))
      else map(a, sums.head)((a, u) => all(_ => a, _ => u))
    else
      val us = sums.head.join(_U, sums.tail*)
      if many then map(a.over(_X, _Y), us.over(_X, _Y))((ab, ub) => all(c => ab(_C := c), k => ub(_U := k)))
      else map(a, us.over(_X, _Y))((a, ub) => all(_ => a, k => ub(_U := k)))

  /** `a` a step on as one `map` per channel, each writing one channel, joined along `_C`: the
    * same formulas as [[next]], for comparing one pass writing every channel with a pass per
    * channel. */
  def nextByChannel(a: Expr[F32]): Expr[F32] =
    if scenario.channels == 1 then next(a)
    else
      val sums = scenario.rules.zip(kernels).map((r, k) => channel(a, r.source).crossCorrelate(k, wrap = true))
      val us   = if sums.size == 1 then sums.head else sums.head.join(_U, sums.tail*)
      val one  = sums.size == 1
      val channels = (0 until scenario.channels).toList.map { c =>
        if one then map(a.over(_X, _Y), us)((ab, u) => updated(c, d => ab(_C := d), _ => u))
        else map(a.over(_X, _Y), us.over(_X, _Y))((ab, ub) => updated(c, d => ab(_C := d), k => ub(_U := k)))
      }
      channels.head.join(_C, channels.tail*)

  /** The simulation: one step per iteration. */
  val loop: Loop[State] =
    Loop(s"lenia ${scenario.name}")(LeniaModel.state(field))((a, step) => (next(a), map(step)(_ + 1)))

  /** The statistics of a field, in `F64`, along `_X`: of the channels' sum, its mass (the sum of
    * its values), mean, minimum and maximum, then the sums of each value times the cosine and
    * sine of its angle around the torus along `_X`, and along `_Y`, from which
    * [[LeniaModel.centre]] finds the centre of mass; then each channel's mass. */
  val statistics: Program[Input[F32], Expr[F64]] =
    Program(s"statistics ${scenario.name}")(Input[F32]("a", field)) { a =>
      val wide  = map(a)(_.cast[F64])
      val total = if scenario.channels == 1 then wide else wide.reduce(_C)(Reduction.Sum)
      def sum(e: Expr[F64]): Expr[F64] = e.reduce(_X, _Y)(Reduction.Sum)
      val mass = sum(total)
      def turned(d: Dim, f: Scalar[F64] => Scalar[F64]): Expr[F64] =
        sum(map(total)(w => w * f(position(d).cast[F64] * (2 * math.Pi / n))))
      val masses = if scenario.channels == 1 then mass else sum(wide).pivot(_C, _X)
      mass.join(
        _X,
        map(mass)(_ * (1.0 / (n.toDouble * n))),
        total.reduce(_X, _Y)(Reduction.Min),
        total.reduce(_X, _Y)(Reduction.Max),
        turned(_X, _.cos), turned(_X, _.sin), turned(_Y, _.cos), turned(_Y, _.sin),
        masses
      )
    }

  /** A frame: the field shown as the scenario's picture says, each cell `zoom × zoom` pixels. */
  def frame(zoom: Int): Program[Input[F32], Expr[U8]] =
    Program(s"frame ${scenario.name}")(Input[F32]("a", field)) { a =>
      scenario.picture match
        case Picture.Single(colormap)         => Frames.colored(Frames.upscale(a, zoom), colormap, 0, 1)
        case Picture.Mixed(colors, background) => Frames.mixed(a, _C, colors, background, zoom)
    }

end LeniaModel

object LeniaModel:

  /** The loop's inputs for a field of shape `field`: the field and the step number. */
  def state(field: Shape): (Input[F32], Input[I32]) = (Input[F32]("a", field), Input[I32]("step", Shape.scalar))

  /** The names of the statistics before the channels' masses, in order. */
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
