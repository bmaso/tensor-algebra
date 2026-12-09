package bmaso.tensoralg.examples.life

/** Life computed directly, with nested loops, for checking the tensor program against. Cells
  * beyond the edges are dead. */
object LifeReference:

  def step(width: Int, height: Int, cells: Array[Byte]): Array[Byte] =
    def alive(x: Int, y: Int): Int =
      if x >= 0 && x < width && y >= 0 && y < height && cells(x + width * y) != 0 then 1 else 0
    Array.tabulate(width * height) { k =>
      val x = k % width
      val y = k / width
      val n = (for dy <- -1 to 1; dx <- -1 to 1 if dx != 0 || dy != 0 yield alive(x + dx, y + dy)).sum
      if n == 3 || (n == 2 && alive(x, y) == 1) then 1.toByte else 0.toByte
    }

  /** Generations 0 to `generations`. */
  def run(width: Int, height: Int, start: Array[Byte], generations: Int): List[Array[Byte]] =
    Iterator.iterate(start)(step(width, height, _)).take(generations + 1).toList

end LifeReference
