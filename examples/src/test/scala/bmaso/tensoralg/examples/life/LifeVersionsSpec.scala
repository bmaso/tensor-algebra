package bmaso.tensoralg.examples.life

import bmaso.tensoralg.*
import cats.effect.{IO, Resource}
import munit.CatsEffectSuite

/** Phase 1's Life and the natural version give the same generations, and both match the
  * reference: tests every executor must pass.
  *
  * @param executor the executor the tests run on
  */
abstract class LifeVersionsSuite(executor: Resource[IO, Executor[IO]]) extends CatsEffectSuite:

  // Both versions' snapshots for `generations` generations, every `every`, checked against
  // each other and against the reference.
  private def agree(width: Int, height: Int, start: Array[Byte], every: Int, generations: Int = 100): IO[Unit] =
    val classic = LifeSimulation
      .snapshots[IO](width, height, start, every, executor)
      .take(generations / every + 1L)
      .map(s => (s.generation, s.cells.toList))
      .compile
      .toList
    val loop = LifeSimulation
      .loopSnapshots[IO](width, height, start, every, generations.toLong, executor)
      .map(s => (s.generation, s.cells.toList))
      .compile
      .toList
    val reference = LifeReference.run(width, height, start, generations).map(_.toList)
    for
      c <- classic
      l <- loop
    yield
      assertEquals(l.map(_._1), (0L to generations.toLong by every.toLong).toList)
      assertEquals(l, c, s"$width × $height: the versions differ")
      l.foreach((g, cells) => assertEquals(cells, reference(g.toInt), s"$width × $height, generation $g"))

  private def random(width: Int, height: Int, density: Double, seed: Long = 3L) =
    Grid.random(width, height, seed, density)

  test("a random 64 × 64 grid"):
    agree(64, 64, random(64, 64, 0.35), every = 1)

  test("a random 37 × 23 grid"):
    agree(37, 23, random(37, 23, 0.5), every = 1)

  test("grids one cell wide or high"):
    agree(1, 40, random(1, 40, 0.6), every = 1) *> agree(40, 1, random(40, 1, 0.6), every = 1)

  test("a full 2 × 2 grid"):
    agree(2, 2, Array.fill[Byte](4)(1), every = 1)

  test("narrow grids: 3 × 17 and 5 × 3"):
    agree(3, 17, random(3, 17, 0.5), every = 1) *> agree(5, 3, random(5, 3, 0.4), every = 1)

  test("a random 200 × 120 grid, every tenth generation"):
    agree(200, 120, random(200, 120, 0.3), every = 10)

  test("gliders into the corners, and an R-pentomino against an edge"):
    agree(16, 16, Grid.place(16, 16, (Pattern.Glider, 0, 0)), every = 1) *>
      agree(16, 16, Grid.place(16, 16, (Pattern.Glider, 13, 13)), every = 1) *>
      agree(64, 64, Grid.place(64, 64, (Pattern.RPentomino, 0, 30)), every = 1)

end LifeVersionsSuite

/** On the CPU executor. */
class LifeVersionsSpec extends LifeVersionsSuite(CpuExecutor.resource[IO])
