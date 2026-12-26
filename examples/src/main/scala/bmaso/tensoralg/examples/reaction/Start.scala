package bmaso.tensoralg.examples.reaction

import java.util.SplittableRandom

/** A scenario's starting state: the two fields' amounts, made on the host so that every
  * executor and machine starts from the same arrays. */
trait Start:

  /** The two fields, `u` then `v`, on a `width × height` grid, in layout order (`_X` fastest). */
  def arrays(width: Int, height: Int): (Array[Float], Array[Float])

end Start

object Start:

  /** The same amounts `u` and `v` everywhere. By default `u = 1` and `v = 0`, Gray–Scott's
    * uniform steady state, where nothing reacts. */
  final case class Uniform(u: Float = 1f, v: Float = 0f) extends Start:
    def arrays(width: Int, height: Int): (Array[Float], Array[Float]) =
      (Array.fill(width * height)(u), Array.fill(width * height)(v))

  /** The uniform state `base` with square patches of `side` cells set to `u` and `v`, about
    * one patch per `perArea` cells, at places chosen by a generator seeded with `seed`, with
    * `noise` added to each of their cells' amounts: uniform between `−noise` and `noise`, as in
    * Pearson's paper. Outside the patches the state is exactly uniform, so no amount starts
    * negative. On the torus a patch near an edge wraps around it.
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
      noise: Float = 0.01f,
      base: Uniform = Uniform()
  ) extends Start:
    require(side > 0, s"patches need a positive side, but it is $side")
    require(perArea > 0, s"patches need a positive area each, but it is $perArea")
    require(noise >= 0, s"patches need noise of at least 0, but it is $noise")

    /** How many patches a `width × height` grid gets: at least one. */
    def count(width: Int, height: Int): Int = Start.count(width, height, perArea)

    def arrays(width: Int, height: Int): (Array[Float], Array[Float]) =
      require(side <= width && side <= height, s"patches of side $side don't fit a $width × $height grid")
      val (us, vs) = base.arrays(width, height)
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

  /** The uniform state `base` with one square patch of `side` cells set to `u` and `v`,
    * centred on the grid, and no noise: a start that is mirror-symmetric when the grid's sizes
    * and `side` are both odd or both even.
    */
  final case class Centre(side: Int, u: Float = 0.5f, v: Float = 0.25f, base: Uniform = Uniform()) extends Start:
    require(side > 0, s"a patch needs a positive side, but it is $side")
    def arrays(width: Int, height: Int): (Array[Float], Array[Float]) =
      require(side <= width && side <= height, s"a patch of side $side doesn't fit a $width × $height grid")
      val (us, vs) = base.arrays(width, height)
      val x0       = (width - side) / 2
      val y0       = (height - side) / 2
      for dy <- 0 until side; dx <- 0 until side do
        val k = x0 + dx + width * (y0 + dy)
        us(k) = u
        vs(k) = v
      (us, vs)

  /** The uniform state `base` with line segments set to `u` and `v`: about one segment per
    * `perArea` cells, each `length` cells long and `thickness` cells thick, at places and angles
    * chosen by a generator seeded with `seed`. On the torus a segment near an edge wraps
    * around it.
    *
    * For predator–prey, a segment is a disturbance whose two ends lie in the open: the wave
    * it sends out is a broken front, which curls round each end into a spiral.
    *
    * @throws IllegalArgumentException if `perArea`, `length` or `thickness` isn't positive
    */
  final case class Segments(
      seed: Long,
      u: Float,
      v: Float,
      base: Uniform,
      perArea: Int = 256 * 256,
      length: Int = 96,
      thickness: Int = 6
  ) extends Start:
    require(perArea > 0, s"segments need a positive area each, but it is $perArea")
    require(length > 0 && thickness > 0, s"segments need a positive length and thickness, but they are $length and $thickness")

    /** How many segments a `width × height` grid gets: at least one. */
    def count(width: Int, height: Int): Int = Start.count(width, height, perArea)

    def arrays(width: Int, height: Int): (Array[Float], Array[Float]) =
      val (us, vs) = base.arrays(width, height)
      val random   = new SplittableRandom(seed)
      val half     = thickness / 2.0
      for _ <- 0 until count(width, height) do
        val cx    = random.nextDouble() * width
        val cy    = random.nextDouble() * height
        val angle = random.nextDouble() * math.Pi
        val (dx, dy) = (math.cos(angle), math.sin(angle))
        // every cell within half the thickness of the segment, found around its bounding box
        val reach = length / 2.0 + half
        for
          oy <- math.floor(-reach).toInt to math.ceil(reach).toInt
          ox <- math.floor(-reach).toInt to math.ceil(reach).toInt
        do
          val (x, y)  = (math.floor(cx).toInt + ox, math.floor(cy).toInt + oy)
          val (px, py) = (x + 0.5 - cx, y + 0.5 - cy)
          val along   = px * dx + py * dy
          val across  = -px * dy + py * dx
          if math.abs(along) <= length / 2.0 && math.abs(across) <= half then
            val k = Math.floorMod(x, width) + width * Math.floorMod(y, height)
            us(k) = u
            vs(k) = v
      (us, vs)

  /** About one per `perArea` cells of a `width × height` grid: at least one. */
  private def count(width: Int, height: Int, perArea: Int): Int =
    math.max(1, math.round(width.toDouble * height / perArea).toInt)

end Start
