package bmaso.tensoralg.examples.lenia

/** A scenario's starting field, made on the host so that every executor and machine starts
  * from the same array. */
trait Start:

  /** The field on a `width × height` grid, in layout order (`_X` fastest). */
  def array(width: Int, height: Int): Array[Float]

end Start

object Start:

  /** Every cell 0. */
  case object Empty extends Start:
    def array(width: Int, height: Int): Array[Float] = new Array[Float](width * height)

  /** [[Orbium]]'s cells, with their top-left corner at `(x0, y0)`, or by default centred,
    * on an empty grid.
    * @throws IllegalArgumentException if the creature doesn't fit
    */
  final case class OrbiumAt(at: Option[(Int, Int)] = None) extends Start:
    def array(width: Int, height: Int): Array[Float] =
      require(width >= Orbium.Size && height >= Orbium.Size, s"Orbium needs at least ${Orbium.Size} × ${Orbium.Size} cells")
      val (x0, y0) = at.getOrElse(((width - Orbium.Size) / 2, (height - Orbium.Size) / 2))
      val a        = new Array[Float](width * height)
      for y <- 0 until Orbium.Size; x <- 0 until Orbium.Size do
        a((x0 + x) % width + width * ((y0 + y) % height)) = Orbium(x, y).toFloat
      a

end Start
