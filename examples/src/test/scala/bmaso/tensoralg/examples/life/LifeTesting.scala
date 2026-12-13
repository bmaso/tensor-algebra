package bmaso.tensoralg.examples.life

import bmaso.tensoralg.*
import cats.effect.{IO, Resource}
import fs2.Stream
import munit.{CatsEffectSuite, Location}

/** A suite of Life tests that every executor must pass: each executor has a subclass giving
  * the executor to test.
  *
  * @param executor the executor the tests run on
  * @param cpu      whether it is the CPU executor, whose own tests (see [[cpuTest]]) also run
  */
abstract class LifeTesting(executor: Resource[IO, Executor[IO]], cpu: Boolean) extends CatsEffectSuite:

  /** The suite's executor, for tests that need it by name. */
  def lifeExecutor: Resource[IO, Executor[IO]] = executor

  /** Life's snapshots on the suite's executor. */
  def snapshots(width: Int, height: Int, start: Array[Byte], every: Int): Stream[IO, Snapshot] =
    LifeSimulation.snapshots[IO](width, height, start, every, executor)

  /** Life's steps on `ex`, the suite's executor unless given. */
  def steps(width: Int, height: Int, start: Array[Byte], every: Int, ex: Resource[IO, Executor[IO]] = executor): Stream[IO, Step] =
    LifeSimulation.steps[IO](width, height, start, every, ex)

  /** A test of something particular to the CPU executor, such as `explain`'s text. */
  def cpuTest(name: String)(body: => Any)(using Location): Unit =
    if cpu then test(name)(body)

end LifeTesting
