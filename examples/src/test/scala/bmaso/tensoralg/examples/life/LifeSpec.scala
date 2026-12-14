package bmaso.tensoralg.examples.life

import bmaso.tensoralg.*
import cats.effect.{IO, Resource}

/** Life tests every executor must pass. */
abstract class LifeRulesSuite(executor: Resource[IO, Executor[IO]], cpu: Boolean = false)
    extends LifeTesting(executor, cpu):

  /** Generations 0 to `n` of the tensor program, as lists of cells. */
  private def generations(width: Int, height: Int, start: Array[Byte], n: Int): IO[List[List[Byte]]] =
    snapshots(width, height, start, every = 1).take(n.toLong + 1).map(_.cells.toList).compile.toList

  private def reference(width: Int, height: Int, start: Array[Byte], n: Int): List[List[Byte]] =
    LifeReference.run(width, height, start, n).map(_.toList)

  test("a block is unchanged"):
    val start = Grid.place(4, 4, (Pattern.Block, 1, 1))
    generations(4, 4, start, 3).map(gs => gs.foreach(g => assertEquals(g, start.toList)))

  test("a blinker has period 2"):
    val start = Grid.place(5, 5, (Pattern.Blinker, 1, 2))
    generations(5, 5, start, 4).map { gs =>
      assertNotEquals(gs(1), gs(0))
      assertEquals(gs(2), gs(0))
      assertEquals(gs(3), gs(1))
      assertEquals(gs(4), gs(0))
    }

  test("after 4 generations a glider is the original moved by (1, 1)"):
    val start = Grid.place(16, 16, (Pattern.Glider, 2, 2))
    generations(16, 16, start, 4).map(gs => assertEquals(gs(4), Grid.place(16, 16, (Pattern.Glider, 3, 3)).toList))

  test("an R-pentomino matches the reference for 50 generations"):
    val start = Grid.place(64, 64, (Pattern.RPentomino, 30, 30))
    generations(64, 64, start, 50).map(assertEquals(_, reference(64, 64, start, 50)))

  test("a random 64×64 grid matches the reference for 100 generations, edges included"):
    val start = Grid.random(64, 64, seed = 42L, density = 0.35)
    generations(64, 64, start, 100).map(assertEquals(_, reference(64, 64, start, 100)))

  cpuTest("explain: the translations and the join are views of the grid; the codes and result are tensors"):
    lifeExecutor.use(_.compile(Life.program, Sizing(Life.Width := 64, Life.Height := 64))).map { c =>
      val lines = c.explain.linesIterator.toList
      def nodes(op: String) = lines.filter(_.contains(s" = $op "))
      assertEquals(nodes("translate").size, 8)
      (nodes("translate") ++ nodes("join")).foreach(l => assert(l.endsWith("view of %0, no memory"), l))
      (nodes("reduce") ++ nodes("gather")).foreach(l => assert(l.endsWith("new tensor per run, 4.0 KiB"), l))
      assert(lines.last.contains("8.0 KiB for intermediates"), lines.last)
    }

  test("compare and select express the rule: one generation from the neighbour count equals the reference"):
    // The neighbour count is the eight translations summed: phase 1's codes without the nine
    // copies of the grid (slice 7's windowed sum will give it directly).
    val offsets = for dy <- List(-1L, 0L, 1L); dx <- List(-1L, 0L, 1L) if dx != 0L || dy != 0L yield Offset(_X := dx, _Y := dy)
    def next(grid: Expr[U8]): Expr[U8] =
      val parts = offsets.map(o => grid.translate(o))
      val n     = parts.head.join(_Z, parts.tail*).reduce(_Z)(Sum)
      (n === 3).select(1, (n === 2).select(grid, 0))
    val (w, h) = (48, 40)
    val shape  = Shape(_X := w, _Y := h)
    val p      = Program("rule")(Input[U8]("grid", shape))(next)
    lifeExecutor.use { ex =>
      ex.compile(p, Sizing.empty).flatMap { c =>
        (1L to 5L).toList.foldLeft(IO.unit) { (acc, seed) =>
          val cells = Grid.random(w, h, seed, density = 0.4)
          acc *> HostTensor.fromBytes[IO](shape)(cells).use { t =>
            c.run(t).use(out => IO(assertEquals(out.toBytes.toList, LifeReference.step(w, h, cells).toList, s"seed $seed")))
          }
        }
      }
    }

end LifeRulesSuite

/** On the CPU executor. */
class LifeSpec extends LifeRulesSuite(CpuExecutor.resource[IO], cpu = true)

