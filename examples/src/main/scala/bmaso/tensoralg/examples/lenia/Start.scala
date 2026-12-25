package bmaso.tensoralg.examples.lenia

import java.util.SplittableRandom

/** A scenario's starting field, made on the host so that every executor and machine starts
  * from the same array. */
trait Start:

  /** The field on a `width × height` grid of `channels` channels, in layout order: `_X`
    * fastest, then `_Y`, then the channel. */
  def array(width: Int, height: Int, channels: Int = 1): Array[Float]

end Start

object Start:

  /** Every cell 0. */
  case object Empty extends Start:
    def array(width: Int, height: Int, channels: Int = 1): Array[Float] = new Array[Float](width * height * channels)

  /** [[Orbium]]'s cells, with their top-left corner at `(x0, y0)`, or by default centred,
    * on an empty grid.
    * @throws IllegalArgumentException if the creature doesn't fit
    */
  final case class OrbiumAt(at: Option[(Int, Int)] = None) extends Start:
    def array(width: Int, height: Int, channels: Int = 1): Array[Float] =
      require(width >= Orbium.Size && height >= Orbium.Size, s"Orbium needs at least ${Orbium.Size} × ${Orbium.Size} cells")
      val (x0, y0) = at.getOrElse(((width - Orbium.Size) / 2, (height - Orbium.Size) / 2))
      val a        = new Array[Float](width * height * channels)
      for y <- 0 until Orbium.Size; x <- 0 until Orbium.Size do
        a((x0 + x) % width + width * ((y0 + y) % height)) = Orbium(x, y).toFloat
      a

  /** [[Limus]]'s three channels, centred on an empty grid.
    * @throws IllegalArgumentException if the creature doesn't fit, or there aren't 3 channels
    */
  final case class LimusAt() extends Start:
    def array(width: Int, height: Int, channels: Int = 3): Array[Float] =
      require(channels == 3, s"M limus has 3 channels, not $channels")
      require(width >= Limus.Width && height >= Limus.Height, s"M limus needs at least ${Limus.Width} × ${Limus.Height} cells")
      val (x0, y0) = ((width - Limus.Width) / 2, (height - Limus.Height) / 2)
      val a        = new Array[Float](width * height * 3)
      for c <- 0 until 3; y <- 0 until Limus.Height; x <- 0 until Limus.Width do
        a(x0 + x + width * (y0 + y) + width * height * c) = Limus.channels(c)(x + Limus.Width * y) / 255f
      a

  /** How many Orbia a swarm puts on an `n × n` grid: one per 128 × 256 cells, 32 on 1024 ×
    * 1024. Twice as many collide often enough that one collision soon sets off the chaos that
    * Orbium's rule falls into, which then fills the grid. */
  def swarmCount(n: Int): Int = math.max(1, n * n / (128 * 256))

  /** Orbia at random places and orientations, by a generator seeded with `seed`: each of the 8
    * rotations and reflections of [[Orbium]]'s cells, with a margin of 10 cells kept clear around
    * each, so none starts overlapping another; on the torus one near an edge wraps around it.
    * A place that would overlap is passed over, up to 10,000 tries in all, so a crowded grid can
    * get fewer than `count`.
    */
  final case class Swarm(count: Int, seed: Long) extends Start:
    require(count >= 1, s"a swarm needs at least one creature, but it is $count")

    /** The creatures placed on a `width × height` grid: each one's top-left corner and
      * orientation, 0 to 7. */
    def placed(width: Int, height: Int): List[(Int, Int, Int)] =
      val box    = Orbium.Size + 2 * Start.Margin
      require(box <= width && box <= height, s"a swarm needs at least $box × $box cells")
      val random = new SplittableRandom(seed)
      val taken  = new Array[Boolean](width * height)
      val out    = scala.collection.mutable.ListBuffer.empty[(Int, Int, Int)]
      var tries  = 0
      while out.size < count && tries < 10000 do
        tries += 1
        val (x0, y0, o) = (random.nextInt(width), random.nextInt(height), random.nextInt(8))
        def cells = for dy <- -Start.Margin until Orbium.Size + Start.Margin; dx <- -Start.Margin until Orbium.Size + Start.Margin
          yield Math.floorMod(x0 + dx, width) + width * Math.floorMod(y0 + dy, height)
        if !cells.exists(taken(_)) then
          cells.foreach(taken(_) = true)
          out += ((x0, y0, o))
      out.toList

    def array(width: Int, height: Int, channels: Int = 1): Array[Float] =
      val a = new Array[Float](width * height * channels)
      for (x0, y0, o) <- placed(width, height); y <- 0 until Orbium.Size; x <- 0 until Orbium.Size do
        val (sx, sy) = Start.oriented(o, x, y, Orbium.Size)
        a((x0 + x) % width + width * ((y0 + y) % height)) = Orbium(sx, sy).toFloat
      a

  /** The clear margin around each creature of a swarm, in cells. */
  val Margin = 10

  /** The cell of an `n × n` pattern shown at `(x, y)` in orientation `o`, 0 to 7: a rotation by
    * `o mod 4` quarter turns, then a reflection across the diagonal for `o ≥ 4`. */
  def oriented(o: Int, x: Int, y: Int, n: Int): (Int, Int) =
    val (a, b) = if o >= 4 then (y, x) else (x, y)
    (o % 4) match
      case 0 => (a, b)
      case 1 => (b, n - 1 - a)
      case 2 => (n - 1 - a, n - 1 - b)
      case _ => (n - 1 - b, a)

end Start
