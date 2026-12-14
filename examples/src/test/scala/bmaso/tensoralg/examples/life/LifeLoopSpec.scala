package bmaso.tensoralg.examples.life

import bmaso.tensoralg.*
import cats.effect.{IO, Resource}
import munit.CatsEffectSuite

/** Life as a loop, with the rule written with a window, compare and select: tests every
  * executor must pass.
  *
  * @param executor the executor the tests run on
  */
abstract class LifeLoopSuite(executor: Resource[IO, Executor[IO]]) extends CatsEffectSuite:

  private val grid = Input[U8]("grid", ShapeExpr(_X := Life.Width, _Y := Life.Height))

  // Each cell plus its eight neighbours, s: alive next if s == 3, or s == 4 and alive now.
  private def next(g: Expr[U8]): Expr[U8] =
    val s = g.reduceWindow(Shape(_X := 3, _Y := 3))(Sum)
    (s === 3).select(1, (s === 4).select(g, 0))

  private val life      = Loop("life")(grid)(next)
  private val untilDead = life.until(g => g.reduce(_X, _Y)(Max) === 0)

  // (generation, cells, why it stopped) for each snapshot.
  private def run(loop: Loop[Input[U8]], width: Int, height: Int, start: Array[Byte], every: Int, max: Option[Long]) =
    executor.use { ex =>
      ex.compileLoop(loop, Sizing(Life.Width := width, Life.Height := height)).flatMap { c =>
        HostTensor.fromBytes[IO](Shape(_X := width, _Y := height))(start).use { t =>
          c.stream(t, every, max).map(s => (s.iteration, s.state.toBytes.toList, s.stopped)).compile.toList
        }
      }
    }

  test("100 generations of a random 64×64 grid, every tenth, match the reference"):
    val start = Grid.random(64, 64, seed = 8L, density = 0.35)
    run(life, 64, 64, start, 10, Some(100L)).map { snaps =>
      val reference = LifeReference.run(64, 64, start, 100)
      assertEquals(snaps.map(_._1), (0L to 100L by 10L).toList)
      assertEquals(snaps.last._3, Some(LoopStop.LimitReached))
      snaps.foreach((g, cells, _) => assertEquals(cells, reference(g.toInt).toList, s"generation $g"))
    }

  test("a lone cell dies in one generation, and the loop stops there"):
    val start = new Array[Byte](16 * 16)
    start(5 + 16 * 5) = 1
    run(untilDead, 16, 16, start, 1, None).map { snaps =>
      assertEquals(snaps.map(s => (s._1, s._3)), List((0L, None), (1L, Some(LoopStop.ConditionHeld))))
      assertEquals(snaps.last._2, List.fill(256)(0.toByte))
    }

end LifeLoopSuite

/** On the CPU executor. */
class LifeLoopSpec extends LifeLoopSuite(CpuExecutor.resource[IO])
