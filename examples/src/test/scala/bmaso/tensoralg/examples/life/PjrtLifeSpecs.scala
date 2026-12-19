package bmaso.tensoralg.examples.life

import bmaso.tensoralg.pjrt.{NeedsPlugin, PjrtTesting}
import cats.effect.IO

// Life's suites on the PJRT executor: phase 1's program, unchanged.

class PjrtLifeSpec           extends LifeRulesSuite(PjrtTesting.executor) with NeedsPlugin
class PjrtLifeSimulationSpec extends LifeSimulationSuite(PjrtTesting.executor) with NeedsPlugin
class PjrtLifeDocSpec        extends LifeDocSuite(PjrtTesting.executor) with NeedsPlugin
class PjrtLifeOnDeviceSpec   extends LifeOnDeviceSuite(PjrtTesting.executor) with NeedsPlugin

/** The milestone: phase 1's Life on the PJRT executor matches the reference on a larger grid. */
class PjrtLifeMilestoneSpec extends munit.CatsEffectSuite with NeedsPlugin:

  test("200 generations of a random 256×256 grid match the reference"):
    val start = Grid.random(256, 256, seed = 2026L, density = 0.35)
    LifeSimulation.snapshots[IO](256, 256, start, 50, PjrtTesting.executor).take(5).compile.toList.map { snaps =>
      val reference = LifeReference.run(256, 256, start, 200)
      assertEquals(snaps.map(_.generation), List(0L, 50L, 100L, 150L, 200L))
      snaps.foreach(s => assertEquals(s.cells.toList, reference(s.generation.toInt).toList, s"generation ${s.generation}"))
    }

end PjrtLifeMilestoneSpec
class PjrtLifeLoopSpec      extends LifeLoopSuite(PjrtTesting.executor) with NeedsPlugin
class PjrtLifeVersionsSpec  extends LifeVersionsSuite(PjrtTesting.executor) with NeedsPlugin

/** The natural version against phase 1's, on the PJRT executor, over a longer run. */
class PjrtLifeLoopMilestoneSpec extends munit.CatsEffectSuite with NeedsPlugin:

  test("200 generations of a random 512×512 grid: the loop's snapshots equal the classic program's"):
    val start = Grid.random(512, 512, seed = 2027L, density = 0.35)
    val classic = LifeSimulation.snapshots[IO](512, 512, start, 50, PjrtTesting.executor).take(5).map(s => (s.generation, s.cells.toList))
    val loop    = LifeSimulation.loopSnapshots[IO](512, 512, start, 50, 200L, PjrtTesting.executor).map(s => (s.generation, s.cells.toList))
    for
      c <- classic.compile.toList
      l <- loop.compile.toList
    yield
      assertEquals(l.map(_._1), List(0L, 50L, 100L, 150L, 200L))
      assertEquals(l, c)

end PjrtLifeLoopMilestoneSpec
