package bmaso.tensoralg.examples.life

import bmaso.tensoralg.*
import cats.effect.{Async, Resource}
import cats.syntax.all.*
import fs2.{Pull, Stream}

import scala.concurrent.duration.*

/** A generation's cells, as bytes in layout order (see [[Grid]]). */
final case class Snapshot(generation: Long, width: Int, height: Int, cells: Array[Byte])

/** One generation of a simulation: its number, how long computing it took, and a snapshot if
  * one was due. Generation 0 is the starting grid, and took no time. */
final case class Step(generation: Long, elapsed: FiniteDuration, snapshot: Option[Snapshot])

/** The generations `first` to `last` of a loop run, computed in `elapsed`, ending with a
  * snapshot of generation `last`. The initial grid's interval is generation 0 alone, and took
  * no time. */
final case class Interval(first: Long, last: Long, elapsed: FiniteDuration, snapshot: Snapshot)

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
    * @param start  the starting cells, `width × height` bytes in layout order
    * @param alsoAt a generation to take a snapshot of even if it isn't a multiple of `every`,
    *               such as the last of a run
    * @throws IllegalArgumentException (raised in the stream) if `every` is less than 1, or
    *   `start` has the wrong length
    */
  def steps[F[_]](
      width: Int,
      height: Int,
      start: Array[Byte],
      every: Int,
      executor: Resource[F, Executor[F]],
      alsoAt: Option[Long] = None
  )(using F: Async[F]): Stream[F, Step] =
    val sizing = Sizing(Life.Width := width, Life.Height := height)
    for
      _        <- Stream.eval(F.delay(if every < 1 then throw new IllegalArgumentException(s"every must be >= 1, got $every")))
      ex       <- Stream.resource(executor)
      compiled <- Stream.eval(ex.compile(Life.program, sizing))
      step     <- stepsOf(compiled, width, height, start, every, alsoAt)
    yield step

  /** [[steps]] with `compiled`, [[Life.program]] compiled for a `width × height` grid. */
  def stepsOf[F[_]](
      compiled: Compiled[F, Input[U8], Expr[U8]],
      width: Int,
      height: Int,
      start: Array[Byte],
      every: Int,
      alsoAt: Option[Long] = None
  )(using F: Async[F]): Stream[F, Step] =
    val shape = Shape(_X := width, _Y := height)
    def snapshotAt(n: Long, t: HostTensor[U8]): F[Option[Snapshot]] =
      if n % every == 0 || alsoAt.contains(n) then F.delay(Some(Snapshot(n, width, height, t.toBytes))) else F.pure(None)
    for
      _      <- Stream.eval(F.delay(if every < 1 then throw new IllegalArgumentException(s"every must be >= 1, got $every")))
      first  <- Stream.resource(HostTensor.fromBytes[F](shape)(start))
      second <- Stream.resource(HostTensor.allocate[F, U8](shape))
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

  /** [[LifeLoop.loop]] from `start`, for `generations` generations: an interval for
    * generation 0, then one for each `every` generations, and one ending at the last
    * generation if `generations` isn't a multiple of `every`.
    *
    * Each interval's time runs from asking for it to receiving it: the device executions of
    * its generations and the copy of its snapshot to the host, but nothing done downstream,
    * such as writing the snapshot to a file.
    *
    * @param start the starting cells, `width × height` bytes in layout order
    * @throws IllegalArgumentException (raised in the stream) if `every` is less than 1,
    *   `generations` is negative, or `start` has the wrong length
    */
  def loopIntervals[F[_]](
      width: Int,
      height: Int,
      start: Array[Byte],
      every: Int,
      generations: Long,
      executor: Resource[F, Executor[F]]
  )(using F: Async[F]): Stream[F, Interval] =
    val shape  = Shape(_X := width, _Y := height)
    val sizing = Sizing(Life.Width := width, Life.Height := height)
    for
      _ <- Stream.eval(F.delay {
        if every < 1 then throw new IllegalArgumentException(s"every must be >= 1, got $every")
        if generations < 0 then throw new IllegalArgumentException(s"generations must be >= 0, got $generations")
      })
      ex       <- Stream.resource(executor)
      compiled <- Stream.eval(ex.compileLoop(LifeLoop.loop, sizing))
      t        <- Stream.resource(HostTensor.fromBytes[F](shape)(start))
      interval <- intervals(compiled, t, width, height, every, generations)
    yield interval

  /** The intervals of a run of `compiled`, a compiled [[LifeLoop.loop]], from `start`. */
  def intervals[F[_]](
      compiled: CompiledLoop[F, Input[U8]],
      start: HostTensor[U8],
      width: Int,
      height: Int,
      every: Int,
      generations: Long
  )(using F: Async[F]): Stream[F, Interval] =
    val snapshots = compiled
      .stream(start, every, Some(generations))
      .map(s => Snapshot(s.iteration, width, height, s.state.toBytes))
    def go(rest: Stream[F, Snapshot], previous: Long): Pull[F, Interval, Unit] =
      Pull.eval(F.monotonic).flatMap { t0 =>
        rest.pull.uncons1.flatMap {
          case None => Pull.done
          case Some((snap, tail)) =>
            Pull.eval(F.monotonic).flatMap { t1 =>
              val (first, elapsed) = if snap.generation == 0 then (0L, Duration.Zero) else (previous + 1, t1 - t0)
              Pull.output1(Interval(first, snap.generation, elapsed, snap)) >> go(tail, snap.generation)
            }
        }
      }
    go(snapshots, 0L).stream

  /** [[loopIntervals]] with the CPU executor. */
  def loopIntervals[F[_]: Async](width: Int, height: Int, start: Array[Byte], every: Int, generations: Long): Stream[F, Interval] =
    loopIntervals[F](width, height, start, every, generations, CpuExecutor.resource[F])

  /** Just the snapshots of [[loopIntervals]], with the executor given. */
  def loopSnapshots[F[_]: Async](
      width: Int,
      height: Int,
      start: Array[Byte],
      every: Int,
      generations: Long,
      executor: Resource[F, Executor[F]]
  ): Stream[F, Snapshot] =
    loopIntervals[F](width, height, start, every, generations, executor).map(_.snapshot)

end LifeSimulation
