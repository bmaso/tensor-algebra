package bmaso.tensoralg.examples.life

import bmaso.tensoralg.*
import cats.effect.{Async, Resource}
import cats.syntax.all.*
import fs2.Stream

import scala.concurrent.duration.*

/** A generation's cells, as bytes in layout order (see [[Grid]]). */
final case class Snapshot(generation: Long, width: Int, height: Int, cells: Array[Byte])

/** One generation of a simulation: its number, how long computing it took, and a snapshot if
  * one was due. Generation 0 is the starting grid, and took no time. */
final case class Step(generation: Long, elapsed: FiniteDuration, snapshot: Option[Snapshot])

/** Life simulations as fs2 streams.
  *
  * [[Life.program]] is compiled once for the grid's size. Two grid tensors take turns as the
  * current and the next generation: each step runs the program with `runInto`, reading one
  * and writing the other, then swaps them. Nothing is computed until the stream is pulled,
  * one generation per element, and stopping the stream (with `take`, an error or
  * cancellation) releases the tensors and the executor.
  */
object LifeSimulation:

  /** Every generation from `start` on, starting with generation 0, with a snapshot of each
    * generation that is a multiple of `every`. The stream is infinite: use `take`.
    *
    * @param start the starting cells, `width × height` bytes in layout order
    * @throws IllegalArgumentException (raised in the stream) if `every` is less than 1, or
    *   `start` has the wrong length
    */
  def steps[F[_]](
      width: Int,
      height: Int,
      start: Array[Byte],
      every: Int,
      executor: Resource[F, Executor[F]]
  )(using F: Async[F]): Stream[F, Step] =
    val shape  = Shape(_X := width, _Y := height)
    val sizing = Sizing(Life.Width := width, Life.Height := height)
    def snapshotAt(n: Long, t: HostTensor[U8]): F[Option[Snapshot]] =
      if n % every == 0 then F.delay(Some(Snapshot(n, width, height, t.toBytes))) else F.pure(None)
    for
      _        <- Stream.eval(F.delay(if every < 1 then throw new IllegalArgumentException(s"every must be >= 1, got $every")))
      ex       <- Stream.resource(executor)
      compiled <- Stream.eval(ex.compile(Life.program, sizing))
      first    <- Stream.resource(HostTensor.fromBytes[F](shape)(start))
      second   <- Stream.resource(HostTensor.allocate[F, U8](shape))
      step <- Stream.emit(Step(0L, Duration.Zero, Some(Snapshot(0L, width, height, start.clone())))) ++
        Stream.unfoldEval((first, second, 0L)) { (current, next, generation) =>
          for
            t0   <- F.monotonic
            _    <- compiled.runInto(current)(next)
            t1   <- F.monotonic
            n     = generation + 1
            snap <- snapshotAt(n, next)
          yield Some((Step(n, t1 - t0, snap), (next, current, n)))
        }
    yield step

  /** [[steps]] with the CPU executor. */
  def steps[F[_]: Async](width: Int, height: Int, start: Array[Byte], every: Int): Stream[F, Step] =
    steps[F](width, height, start, every, CpuExecutor.resource[F])

  /** Just the snapshots of [[steps]], with the CPU executor. */
  def snapshots[F[_]: Async](width: Int, height: Int, start: Array[Byte], every: Int): Stream[F, Snapshot] =
    steps[F](width, height, start, every).map(_.snapshot).unNone

  /** Just the snapshots of [[steps]], with the executor given. */
  def snapshots[F[_]: Async](
      width: Int,
      height: Int,
      start: Array[Byte],
      every: Int,
      executor: Resource[F, Executor[F]]
  ): Stream[F, Snapshot] =
    steps[F](width, height, start, every, executor).map(_.snapshot).unNone

end LifeSimulation
