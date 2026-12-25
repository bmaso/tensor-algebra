package bmaso.tensoralg.examples.lenia

import bmaso.tensoralg.*

/** A Lenia kernel: concentric rings of smooth bumps around each cell, as Bert Chan defines it
  * (*Lenia: Biology of Artificial Life*, 2019, and his `LeniaND.py`).
  *
  * At distance `d` from the centre, with `r = d / radius` and `B` rings of heights `peaks`,
  *
  * {{{
  * K(r) = peaks(⌊B·r⌋) · core(B·r mod 1)    for 0 < r < 1, and 0 otherwise
  * core(t) = exp(4 − 1 / (t·(1 − t)))         a bump, 0 at both ends and 1 at t = 1/2
  * }}}
  *
  * normalized so that its values sum to 1. Every cell at distance `radius` or more is 0, so the
  * kernel is a `(2·radius − 1) × (2·radius − 1)` table, centred, along `_X` and `_Y`.
  *
  * @param radius cells per kernel radius, Chan's `R`
  * @param peaks  each ring's height, Chan's `β`, from the inside out
  */
final case class Kernel(radius: Int, peaks: List[Double] = List(1.0)):
  require(radius >= 2, s"a kernel needs a radius of at least 2, but it is $radius")
  require(peaks.nonEmpty && peaks.forall(_ >= 0), s"a kernel needs one or more peaks of at least 0, but they are $peaks")

  /** The table's width and height: `2·radius − 1`. */
  val side: Int = 2 * radius - 1

  /** The kernel's value before normalizing, at offset `(x, y)` from the centre. */
  def raw(x: Int, y: Int): Double =
    val r = math.sqrt(x.toDouble * x + y.toDouble * y) / radius
    if r <= 0 || r >= 1 then 0.0
    else
      val b = peaks.size * r
      val t = b - math.floor(b)
      if t <= 0 then 0.0 else peaks(math.min(b.toInt, peaks.size - 1)) * Kernel.core(t)

  /** The normalized values, in `Double`, in layout order (`_X` fastest), offsets from
    * `−(radius − 1)`. */
  val values: IArray[Double] =
    val c   = radius - 1
    val raw = IArray.tabulate(side * side)(k => this.raw(k % side - c, k / side - c))
    val sum = raw.sum
    require(sum > 0, "a kernel needs some weight")
    raw.map(_ / sum)

  /** The value at offset `(x, y)` from the centre, normalized: 0 outside the table. */
  def apply(x: Int, y: Int): Double =
    val c = radius - 1
    if math.abs(x) > c || math.abs(y) > c then 0.0 else values(x + c + side * (y + c))

  /** The values rounded once to `F32`, as a constant `{_X: side, _Y: side}`. */
  def asConst: Const[F32] = Const.fromArray[F32](Shape(_X := side, _Y := side))(Array.tabulate(side * side)(k => values(k).toFloat))

end Kernel

object Kernel:

  /** The bump `exp(4 − 1/(t(1 − t)))`, Chan's exponential core, for `0 < t < 1`. */
  def core(t: Double): Double = math.exp(4 - 1 / (t * (1 - t)))

end Kernel
