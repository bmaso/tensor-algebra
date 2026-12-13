package bmaso.tensoralg

import cats.effect.{IO, Resource}
import munit.{CatsEffectSuite, Location}

/** A suite of operation tests that every executor must pass: each executor has a subclass
  * giving the executor to test.
  *
  * @param executor the executor the tests run on
  * @param bothWays for the CPU executor: run each test with views and with every view
  *                 materialized, failing unless both give the same values; and run the tests
  *                 particular to the CPU executor (see [[cpuTest]])
  */
abstract class OperationSuite(executor: Resource[IO, Executor[IO]], bothWays: Boolean = false)
    extends CatsEffectSuite:

  /** The executor with every view materialized, on the CPU; the suite's executor otherwise. */
  val materializing: Resource[IO, Executor[IO]] =
    if bothWays then CpuExecutor.resourceWith[IO](StoragePolicy.materializeAll) else executor

  /** Runs `op` on a tensor of `inShape` holding `values`, returning the output in layout
    * order, with `run` and with `runOnDevice` (see [[OperationTesting.result]]). On the
    * suite's own CPU executor, also with every view materialized. */
  def result[E](inShape: Shape, ex: Resource[IO, Executor[IO]] = executor)(using et: ElemType[E])(
      values: Array[et.Host]
  )(op: Expr[E] => Expr[E]): IO[List[et.Host]] =
    if bothWays && (ex eq executor) then OperationTesting.resultBoth[E](inShape)(using et)(values)(op)
    else OperationTesting.result[E](inShape, ex)(using et)(values)(op)

  /** Like [[result]], for an operation whose output element type `B` differs from its input's. */
  def resultAs[A, B](inShape: Shape, ex: Resource[IO, Executor[IO]] = executor)(using
      ea: ElemType[A],
      eb: ElemType[B]
  )(values: Array[ea.Host])(op: Expr[A] => Expr[B]): IO[List[eb.Host]] =
    OperationTesting.resultAs[A, B](inShape, ex)(using ea, eb)(values)(op)

  /** A test of something particular to the CPU executor, such as `explain`'s text or the
    * order it combines floating-point values in: registered only in the CPU executor's suite. */
  def cpuTest(name: String)(body: => Any)(using Location): Unit =
    if bothWays then test(name)(body)

end OperationSuite
