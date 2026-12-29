package bmaso.tensoralg.examples.lenia

import bmaso.tensoralg.*

/** A Lenia kernel: concentric rings of smooth bumps around each cell, as Bert Chan defines it
  * (*Lenia: Biology of Artificial Life*, 2019, and his Python versions, `LeniaND.py` and
  * `LeniaNDKC.py`).
  *
  * At distance `d` from the centre, with `D = d / radius`, a reach `fraction` of the radius,
  * and `B` rings of heights `peaks` across it,
  *
  * {{{
  * K = peaks(⌊b⌋) · core(b mod 1)    where b = B·D / fraction, for 0 < D < fraction, and 0 otherwise
  * }}}
  *
  * with one of Chan's [[Kernel.Core]]s, bumps 0 at both ends and 1 at the middle.
  *
  * normalized so that its values sum to 1. Every cell at distance `radius · fraction` or more is
  * 0, so the kernel is the smallest odd square table holding the rest, centred, along `_X` and
  * `_Y`: `(2·radius − 1) × (2·radius − 1)` for a fraction of 1.
  *
  * @param radius   cells per kernel radius, Chan's `R`
  * @param peaks    each ring's height, Chan's `β`, from the inside out
  * @param fraction the kernel's reach as a fraction of the radius, Chan's `r` in his kernels for
  *   several channels: 1 for a single channel's
  * @param core     the bump, Chan's `kn`: [[Kernel.Core.Polynomial]], his Python versions' first
  */
final case class Kernel(radius: Int, peaks: List[Double] = List(1.0), fraction: Double = 1.0, core: Kernel.Core = Kernel.Core.Polynomial):
  require(radius >= 2, s"a kernel needs a radius of at least 2, but it is $radius")
  require(peaks.nonEmpty && peaks.forall(_ >= 0), s"a kernel needs one or more peaks of at least 0, but they are $peaks")
  require(fraction > 0 && fraction <= 1, s"a kernel's reach is a fraction of its radius from above 0 to 1, but it is $fraction")

  /** The largest offset from the centre with a value: the last whole cell nearer than the reach. */
  val reach: Int = math.ceil(radius * fraction).toInt - 1

  /** The table's width and height: `2·reach + 1`. */
  val side: Int = 2 * reach + 1

  /** The kernel's value before normalizing, at offset `(x, y)` from the centre. */
  def raw(x: Int, y: Int): Double =
    val d = math.sqrt(x.toDouble * x + y.toDouble * y) / radius
    if d <= 0 || d >= fraction then 0.0
    else
      val b = peaks.size * d / fraction
      val t = b - math.floor(b)
      if t <= 0 then 0.0 else peaks(math.min(b.toInt, peaks.size - 1)) * core(t)

  /** The normalized values, in `Double`, in layout order (`_X` fastest), offsets from
    * `−reach`. */
  val values: IArray[Double] =
    val c   = reach
    val raw = IArray.tabulate(side * side)(k => this.raw(k % side - c, k / side - c))
    val sum = raw.sum
    require(sum > 0, "a kernel needs some weight")
    raw.map(_ / sum)

  /** The value at offset `(x, y)` from the centre, normalized: 0 outside the table. */
  def apply(x: Int, y: Int): Double =
    val c = reach
    if math.abs(x) > c || math.abs(y) > c then 0.0 else values(x + c + side * (y + c))

  /** The values rounded once to `F32`, as a constant `{_X: side, _Y: side}`. */
  def asConst: Const[F32] = Const.fromArray[F32](Shape(_X := side, _Y := side))(Array.tabulate(side * side)(k => values(k).toFloat))

end Kernel

object Kernel:

  /** Chan's kernel cores, as his Python versions number them (`kn`, from 1): the bump that each
    * ring is, for `0 < t < 1`. */
  enum Core:

    /** `kn = 1`, *quad4*: `(4t(1 − t))⁴`. */
    case Polynomial

    /** `kn = 2`, *bump4*: `exp(4 − 1/(t(1 − t)))`, the first of his paper's and his JavaScript
      * version's. */
    case Exponential

    /** The core at `t`. */
    def apply(t: Double): Double = this match
      case Polynomial  => math.pow(4 * t * (1 - t), 4)
      case Exponential => math.exp(4 - 1 / (t * (1 - t)))

end Kernel
