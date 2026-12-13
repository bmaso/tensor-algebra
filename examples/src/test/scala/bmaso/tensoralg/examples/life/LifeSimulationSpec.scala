package bmaso.tensoralg.examples.life

import bmaso.tensoralg.*
import cats.effect.{IO, Ref, Resource}

import scala.concurrent.duration.*

/** Life tests every executor must pass. */
abstract class LifeSimulationSuite(executor: Resource[IO, Executor[IO]], cpu: Boolean = false)
    extends LifeTesting(executor, cpu):

  private val start = Grid.random(20, 12, seed = 7L, density = 0.4)

  test("snapshots come every `every` generations, starting with generation 0"):
    snapshots(20, 12, start, every = 3).take(4).compile.toList.map { snaps =>
      assertEquals(snaps.map(_.generation), List(0L, 3L, 6L, 9L))
      assertEquals(snaps.last.cells.toList, LifeReference.run(20, 12, start, 9).last.toList)
      assertEquals(snaps.head.cells.toList, start.toList)
    }

  test("every step is timed; generation 0 took no time"):
    steps(20, 12, start, every = 2).take(5).compile.toList.map { steps =>
      assertEquals(steps.map(_.generation), List(0L, 1L, 2L, 3L, 4L))
      assertEquals(steps.head.elapsed, Duration.Zero)
      steps.foreach(s => assert(s.elapsed >= Duration.Zero, s))
      assertEquals(steps.map(_.snapshot.isDefined), List(true, false, true, false, true))
    }

  test("stopping the stream releases the executor"):
    Ref[IO].of(false).flatMap { released =>
      val tracked = lifeExecutor.onFinalize(released.set(true))
      steps(20, 12, start, 1, tracked).take(3).compile.drain *>
        released.get.map(assert(_))
    }

  test("a starting grid of the wrong size is rejected"):
    steps(3, 2, new Array[Byte](5), 1).compile.drain.intercept[IllegalArgumentException].map { e =>
      assertEquals(e.getMessage, "fromBytes needs 6 bytes for {_X: 3, _Y: 2}, got 5")
    }

  test("every must be at least 1"):
    steps(3, 2, new Array[Byte](6), 0).compile.drain.intercept[IllegalArgumentException].map { e =>
      assertEquals(e.getMessage, "every must be >= 1, got 0")
    }

end LifeSimulationSuite

/** On the CPU executor. */
class LifeSimulationSpec extends LifeSimulationSuite(CpuExecutor.resource[IO], cpu = true)

