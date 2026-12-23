package bmaso.tensoralg.examples.reaction

import java.util.SplittableRandom

/** A scenario's starting state: the two fields' amounts, made on the host so that every
  * executor and machine starts from the same arrays. */
trait Start:

  /** The two fields, `u` then `v`, on a `width × height` grid, in layout order (`_X` fastest). */
  def arrays(width: Int, height: Int): (Array[Float], Array[Float])

end Start

object Start:

  /** Everywhere `u = 1` and `v = 0`, the state with no reaction: Gray–Scott's uniform steady
    * state. */
  case object Uniform extends Start:
    def arrays(width: Int, height: Int): (Array[Float], Array[Float]) =
      (Array.fill(width * height)(1f), Array.fill(width * height)(0f))

  /** The uniform state with square patches of `side` cells set to `u` and `v`, about one patch
    * per `perArea` cells, at places chosen by a generator seeded with `seed`, with `noise` added
    * to each of their cells' amounts: uniform between `−noise` and `noise`, as in Pearson's
    * paper. Outside the patches the state is exactly uniform, so no amount starts negative. On
    * the torus a patch near an edge wraps around it.
    *
    * The number of patches grows with the grid's area, so a larger grid fills in about as many
    * steps as a smaller one.
    *
    * @throws IllegalArgumentException if `side` or `perArea` isn't positive, or `noise` is
    *   negative
    */
  final case class Patches(
      seed: Long,
      perArea: Int = 128 * 128,
      side: Int = 16,
      u: Float = 0.5f,
      v: Float = 0.25f,
      noise: Float = 0.01f
  ) extends Start:
    require(side > 0, s"patches need a positive side, but it is $side")
    require(perArea > 0, s"patches need a positive area each, but it is $perArea")
    require(noise >= 0, s"patches need noise of at least 0, but it is $noise")

    /** How many patches a `width × height` grid gets: at least one. */
    def count(width: Int, height: Int): Int = math.max(1, math.round(width.toDouble * height / perArea).toInt)

    def arrays(width: Int, height: Int): (Array[Float], Array[Float]) =
      require(side <= width && side <= height, s"patches of side $side don't fit a $width × $height grid")
      val (us, vs) = Uniform.arrays(width, height)
      val random   = new SplittableRandom(seed)
      def jitter(): Float = noise * (random.nextDouble() * 2 - 1).toFloat
      for _ <- 0 until count(width, height) do
        val x0 = random.nextInt(width)
        val y0 = random.nextInt(height)
        for dy <- 0 until side; dx <- 0 until side do
          val k = (x0 + dx) % width + width * ((y0 + dy) % height)
          us(k) = u + jitter()
          vs(k) = v + jitter()
      (us, vs)

  /** The uniform state with one square patch of `side` cells set to `u` and `v`, centred on the
    * grid, and no noise: a start that is mirror-symmetric when the grid's sizes and `side` are
    * both odd or both even.
    */
  final case class Centre(side: Int, u: Float = 0.5f, v: Float = 0.25f) extends Start:
    require(side > 0, s"a patch needs a positive side, but it is $side")
    def arrays(width: Int, height: Int): (Array[Float], Array[Float]) =
      require(side <= width && side <= height, s"a patch of side $side doesn't fit a $width × $height grid")
      val (us, vs) = Uniform.arrays(width, height)
      val x0       = (width - side) / 2
      val y0       = (height - side) / 2
      for dy <- 0 until side; dx <- 0 until side do
        val k = x0 + dx + width * (y0 + dy)
        us(k) = u
        vs(k) = v
      (us, vs)

end Start
