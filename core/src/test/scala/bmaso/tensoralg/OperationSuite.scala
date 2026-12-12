package bmaso.tensoralg

import cats.effect.{IO, Resource}
import munit.CatsEffectSuite

/** A suite of operation tests that every executor must pass: each executor has a subclass
  * giving the executor to test.
  *
  * @param executor the executor the tests run on
  * @param bothWays for the CPU executor: run each test with views and with every view
  *                 materialized, failing unless both give the same values
  */
abstract class OperationSuite(executor: Resource[IO, Executor[IO]], bothWays: Boolean = false)
    extends CatsEffectSuite:

  /** Runs `op` on a tensor of `inShape` holding `values`, returning the output in layout
    * order, with `run` and with `runOnDevice` (see [[OperationTesting.result]]). */
  def result[E](inShape: Shape)(using et: ElemType[E])(values: Array[et.Host])(
      op: Expr[E] => Expr[E]
  ): IO[List[et.Host]] =
    if bothWays then OperationTesting.resultBoth[E](inShape)(using et)(values)(op)
    else OperationTesting.result[E](inShape, executor)(using et)(values)(op)

end OperationSuite
