package bmaso.tensoralg.examples.life

import java.util.SplittableRandom

/** A few well-known Life patterns, as the coordinates of their live cells (`x` to the right,
  * `y` downwards) from their top-left corner. */
enum Pattern(val cells: List[(Int, Int)]):
  /** A still life: never changes. */
  case Block extends Pattern(List((0, 0), (1, 0), (0, 1), (1, 1)))

  /** An oscillator: horizontal and vertical in turn, period 2. */
  case Blinker extends Pattern(List((0, 0), (1, 0), (2, 0)))

  /** A spaceship: after 4 generations it is itself again, one cell down and to the right. */
  case Glider extends Pattern(List((1, 0), (2, 1), (0, 2), (1, 2), (2, 2)))

  /** A methuselah: five cells that take 1,103 generations to settle. */
  case RPentomino extends Pattern(List((1, 0), (2, 0), (0, 1), (1, 1), (1, 2)))

  /** The pattern's width and height. */
  def width: Int  = cells.map(_._1).max + 1
  def height: Int = cells.map(_._2).max + 1

/** Starting grids, as bytes in layout order: cell `(x, y)` is at `x + width·y`, 1 for alive. */
object Grid:

  /** A grid with each cell alive with probability `density`; the same `seed` gives the same grid. */
  def random(width: Int, height: Int, seed: Long, density: Double): Array[Byte] =
    val rng = new SplittableRandom(seed)
    Array.fill(width * height)(if rng.nextDouble() < density then 1.toByte else 0.toByte)

  /** A dead grid with each pattern placed with its top-left corner at the given `(x, y)`.
    * @throws IllegalArgumentException if a pattern doesn't fit
    */
  def place(width: Int, height: Int, placements: (Pattern, Int, Int)*): Array[Byte] =
    val grid = new Array[Byte](width * height)
    placements.foreach { (p, x0, y0) =>
      if x0 < 0 || y0 < 0 || x0 + p.width > width || y0 + p.height > height then
        throw new IllegalArgumentException(s"$p at ($x0, $y0) doesn't fit in a $width × $height grid")
      p.cells.foreach((x, y) => grid(x0 + x + width * (y0 + y)) = 1)
    }
    grid

end Grid
