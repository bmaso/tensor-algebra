package bmaso.tensoralg

import cats.effect.{IO, Resource}
import cats.effect.unsafe.implicits.global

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

  /** Runs `op` on a tensor of `inShape` holding `values`, returning the output in layout order.
    *
    * The program is run twice, with `run` on host tensors and with `runOnDevice` on device
    * tensors, and fails unless both give the same values (bit for bit). */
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
          val onHost = c.run(t).use(out => IO(out.toArray.toList))
          val onDevice =
            ex.toDevice(t).use(d => c.runOnDevice(d).use(out => ex.toHost(out).use(h => IO(h.toArray.toList))))
          for
            host   <- onHost
            device <- onDevice
          yield
            if bits(host) != bits(device) then
              throw new AssertionError(s"run gave $host, but runOnDevice gave $device")
            host
        }
      }
    }

  /** Like [[result]] with the CPU executor, run twice: with views wherever possible and with
    * every view materialized. Fails unless both give the same values (bit for bit). */
  def resultBoth[E](inShape: Shape)(using et: ElemType[E])(values: Array[et.Host])(
      op: Expr[E] => Expr[E]
  ): IO[List[et.Host]] =
    for
      viewed       <- result[E](inShape)(values)(op)
      materialized <- result[E](inShape, CpuExecutor.resourceWith[IO](StoragePolicy.materializeAll))(values)(op)
    yield
      if bits(viewed) != bits(materialized) then
        throw new AssertionError(s"viewed $viewed, but materialized $materialized")
      viewed

  /** Like [[result]], synchronously (for ScalaCheck properties), with input values given by a function of the index. */
  def resultSync[E](
      inShape: Shape,
      executor: Resource[IO, Executor[IO]] = CpuExecutor.resource[IO]
  )(using et: ElemType[E])(values: Index => et.Host)(
      op: Expr[E] => Expr[E]
  ): List[et.Host] =
    val in = Input[E]("in", inShape)
    val p  = Program("p")(in)(x => op(x))
    executor
      .use { ex =>
        ex.compile(p, Sizing.empty).flatMap { c =>
          HostTensor.tabulate[IO, E](inShape)(values).use { t =>
            c.run(t).use(out => IO(out.toArray.toList))
          }
        }
      }
      .unsafeRunSync()

  /** Like [[result]], for an operation whose output element type `B` differs from its input's. */
  def resultAs[A, B](inShape: Shape, executor: Resource[IO, Executor[IO]] = CpuExecutor.resource[IO])(
      using ea: ElemType[A],
      eb: ElemType[B]
  )(values: Array[ea.Host])(
      op: Expr[A] => Expr[B]
  ): IO[List[eb.Host]] =
    val in = Input[A]("in", inShape)
    val p  = Program("p")(in)(x => op(x))
    executor.use { ex =>
      ex.compile(p, Sizing.empty).flatMap { c =>
        HostTensor.fromArray[IO, A](inShape)(values).use { t =>
          c.run(t).use(out => IO(out.toArray.toList))
        }
      }
    }

  /** Like [[resultAs]], synchronously (for ScalaCheck properties), with input values given by a function of the index. */
  def resultAsSync[A, B](
      inShape: Shape,
      executor: Resource[IO, Executor[IO]] = CpuExecutor.resource[IO]
  )(using ea: ElemType[A], eb: ElemType[B])(values: Index => ea.Host)(
      op: Expr[A] => Expr[B]
  ): List[eb.Host] =
    val in = Input[A]("in", inShape)
    val p  = Program("p")(in)(x => op(x))
    executor
      .use { ex =>
        ex.compile(p, Sizing.empty).flatMap { c =>
          HostTensor.tabulate[IO, A](inShape)(values).use { t =>
            c.run(t).use(out => IO(out.toArray.toList))
          }
        }
      }
      .unsafeRunSync()

  /** Floating-point values as their bits, so that NaN equals NaN and -0.0 differs from 0.0. */
  def bits(values: List[Any]): List[Any] = values.map {
    case f: Float  => java.lang.Float.floatToIntBits(f)
    case d: Double => java.lang.Double.doubleToLongBits(d)
    case other     => other
  }


  /** Whether `a` and `b` agree element by element: integers exactly; floating-point values
    * within a relative 1e-5 (`F32`) or 1e-12 (`F64`), with NaN and the infinities matching
    * exactly. For floating-point sums and products, whose order of combination executors may
    * choose. */
  def close(a: List[Any], b: List[Any]): Boolean =
    def near(x: Double, y: Double, tolerance: Double): Boolean =
      if x.isNaN || y.isNaN then x.isNaN && y.isNaN
      else if x.isInfinite || y.isInfinite then x == y
      else math.abs(x - y) <= tolerance * math.max(1.0, math.max(math.abs(x), math.abs(y)))
    a.size == b.size && a.zip(b).forall {
      case (x: Float, y: Float)   => near(x.toDouble, y.toDouble, 1e-5)
      case (x: Double, y: Double) => near(x, y, 1e-12)
      case (x, y)                 => x == y
    }

end OperationTesting
