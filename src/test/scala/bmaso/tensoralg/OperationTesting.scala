package bmaso.tensoralg

import cats.effect.{IO, Resource, SyncIO}

/** Helpers for running a one-input program through an executor in tests.
  *
  * Each helper takes the executor to use, defaulting to the CPU executor.
  *
  * NOTE for when a second executor (e.g. a GPU executor) is implemented:
  *  - turn the operation specs (TranslateSpec, SliceSpec, …) into abstract suites taking an
  *    executor, with one small subclass per executor, so every executor passes the same tests;
  *  - add differential tests comparing the new executor's results with the CPU executor's on
  *    random programs, alongside the comparisons with ReferenceModel;
  *  - compare F32/F64 results with a tolerance (or document the differences: fused
  *    multiply-add, NaN handling in min/max); integer results must match exactly;
  *  - make the GPU suites skip themselves when no device is available, so CI without a GPU
  *    still passes.
  */
object OperationTesting:

  /** Runs `op` on a tensor of `inShape` holding `values`, returning the output in layout order. */
  def result[E](inShape: Shape, executor: Resource[IO, Executor[IO]] = CpuExecutor.resource[IO])(
      using et: ElemType[E]
  )(values: Array[et.Host])(
      op: Expr[E] => Expr[E]
  ): IO[List[et.Host]] =
    val in = Input[E]("in", inShape)
    val p  = Program("p")(in)(x => op(x))
    executor.use { ex =>
      ex.compile(p, Sizing.empty).flatMap { c =>
        HostTensor.fromArray[IO, E](inShape)(values).use { t =>
          c.run(t).use(out => IO(out.toArray.toList))
        }
      }
    }

  /** Like [[result]], synchronously, with input values given by a function of the index. */
  def resultSync[E](
      inShape: Shape,
      executor: Resource[SyncIO, Executor[SyncIO]] = CpuExecutor.resource[SyncIO]
  )(using et: ElemType[E])(values: Index => et.Host)(
      op: Expr[E] => Expr[E]
  ): List[et.Host] =
    val in = Input[E]("in", inShape)
    val p  = Program("p")(in)(x => op(x))
    executor
      .use { ex =>
        ex.compile(p, Sizing.empty).flatMap { c =>
          HostTensor.tabulate[SyncIO, E](inShape)(values).use { t =>
            c.run(t).use(out => SyncIO(out.toArray.toList))
          }
        }
      }
      .unsafeRunSync()

end OperationTesting
