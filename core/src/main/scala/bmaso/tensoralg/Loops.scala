package bmaso.tensoralg

import cats.effect.{Async, Ref}
import cats.syntax.all.*
import fs2.Stream

/** A [[Loop]] compiled for particular sizes, ready to run.
  *
  * Each run is a stream of [[LoopSnapshot]]s: the state at iteration 0, then every `every`
  * iterations, and finally the state at which the loop stopped. The stream runs the loop as
  * it is pulled, so taking a few snapshots, or interrupting the stream, stops the loop.
  * A `CompiledLoop` holds no mutable state, so several runs can go on at once.
  *
  * See the "Loops" section of the guide.
  */
trait CompiledLoop[F[_], S]:

  /** The loop that was compiled. */
  def loop: Loop[S]

  /** The sizes it was compiled for. */
  def sizing: Sizing

  /** Runs the loop from host tensors, which are copied to the device first and not changed.
    *
    * @param initial       the starting state: a [[HostTensor]] for each state input, or a
    *                      tuple of them
    * @param every         snapshots are emitted at the iterations divisible by `every`, and
    *                      at the last
    * @param maxIterations the most iterations to run; unlimited if `None`
    * @note raises `IllegalArgumentException` in the stream if `every < 1` or
    *   `maxIterations < 0`, and [[RunException]] if a state tensor has the wrong shape or has
    *   been released
    */
  def stream(initial: InputData[S], every: Int, maxIterations: Option[Long] = None): Stream[F, LoopSnapshot[S]]

  /** Runs the loop from device tensors of this executor.
    *
    * The initial tensors are borrowed, not consumed: the loop never releases them, so they
    * can start other runs, at the same time or later, or be inputs to programs. Each
    * iteration's new state is released once the next one has been computed, and the last
    * when the stream ends.
    *
    * @note raises `IllegalArgumentException` in the stream if `every < 1` or
    *   `maxIterations < 0`, and [[RunException]] if a state tensor belongs to another
    *   executor, has been released, or has the wrong shape
    */
  def streamOnDevice(initial: DeviceInputData[S], every: Int, maxIterations: Option[Long] = None): Stream[F, LoopSnapshot[S]]

end CompiledLoop

/** The state of a loop at an iteration, copied to the host.
  *
  * The state's host tensors are valid until the next element of the stream is pulled, after
  * which they are released: copy what you need to keep.
  *
  * @param iteration the number of iterations run so far: 0 for the initial state
  * @param state     a [[HostTensor]] for each state input, or a tuple of them
  * @param stopped   why the loop stopped, for the last snapshot; `None` for the others
  */
final case class LoopSnapshot[S](iteration: Long, state: InputData[S], stopped: Option[LoopStop]):

  /** Whether this is the last snapshot of the run. */
  def last: Boolean = stopped.isDefined

/** Why a loop stopped. */
enum LoopStop:

  /** The loop's condition held for the state. */
  case ConditionHeld

  /** The run's iteration limit was reached. */
  case LimitReached

/** Compiling and running loops in terms of an executor's programs and device tensors: what
  * every executor does unless it has a better way. */
private[tensoralg] object Loops:

  /** Compiles the loop's body and condition with `executor`, and checks the body's shapes. */
  def compile[F[_], S](executor: Executor[F], loop: Loop[S], sizing: Sizing)(using F: Async[F]): F[CompiledLoop[F, S]] =
    for
      body      <- executor.compile(loop.body, sizing)
      condition <- loop.condition.traverse(executor.compile(_, sizing))
      _ <- F.delay {
        loop.body.inputs.zip(loop.body.outputs).foreach { case (in, (_, out)) =>
          val has   = body.shapeOf(in)
          val gives = body.shapeOf(out)
          if has != gives then
            throw new CompileException(
              Loop.mismatch(loop.name, in.name, ShapeExpr.of(gives).render, ShapeExpr.of(has).render)
            )
        }
      }
    yield new GenericCompiledLoop[F, S](executor, loop, sizing, body, condition)

end Loops

/** A loop run one iteration at a time: one run of the body per iteration, and one of the
  * condition before each, if there is one. */
private final class GenericCompiledLoop[F[_], S](
    executor: Executor[F],
    val loop: Loop[S],
    val sizing: Sizing,
    body: Compiled[F, S, InputsOf[Expr, S]],
    condition: Option[Compiled[F, S, Expr[Bool]]]
)(using F: Async[F])
    extends CompiledLoop[F, S]:

  /** The current state's device tensors, and how to release them: nothing, when they were
    * borrowed. */
  private final case class Current(tensors: List[DeviceTensor[?]], release: F[Unit])

  /** An iteration to snapshot: its number, its state, and why the loop stops there, if it does. */
  private type Emitted = (Long, List[DeviceTensor[?]], Option[LoopStop])

  private def checkArguments(every: Int, maxIterations: Option[Long]): F[Unit] =
    F.delay {
      if every < 1 then throw new IllegalArgumentException(s"every must be at least 1, got $every")
      maxIterations.filter(_ < 0).foreach { n =>
        throw new IllegalArgumentException(s"maxIterations must be at least 0, got $n")
      }
    }

  def stream(initial: InputData[S], every: Int, maxIterations: Option[Long]): Stream[F, LoopSnapshot[S]] =
    Stream.eval(checkArguments(every, maxIterations)) >>
      Stream
        .resource(loop.statePorts.elements(initial).traverse { h =>
          executor.toDevice(h.asInstanceOf[HostTensor[Any]]).map(d => d: Any)
        })
        .flatMap(ds => streamOnDevice(loop.statePorts.assemble(ds).asInstanceOf[DeviceInputData[S]], every, maxIterations))

  def streamOnDevice(initial: DeviceInputData[S], every: Int, maxIterations: Option[Long]): Stream[F, LoopSnapshot[S]] =
    Stream.eval(checkArguments(every, maxIterations) *> F.delay(checkInitial(initial))).flatMap { tensors =>
      Stream.bracket(Ref.of[F, Current](Current(tensors, F.unit)))(_.get.flatMap(_.release)).flatMap { ref =>
        Stream
          .unfoldLoopEval[F, Long, Option[Emitted]](0L) { i =>
            // The state for iteration i: iteration i - 1's is released only now, once its
            // snapshot, if it had one, has been processed downstream.
            val advanced = if i == 0 then F.unit else advance(ref)
            advanced *> ref.get.flatMap { current =>
              stopReason(current.tensors, i, maxIterations).map { reason =>
                val emitted: Option[Emitted] =
                  if reason.isDefined || i % every == 0 then Some((i, current.tensors, reason)) else None
                val next: Option[Long] = if reason.isDefined then None else Some(i + 1)
                (emitted, next)
              }
            }
          }
          .unNone
          .flatMap((i, state, stopped) => snapshot(i, state, stopped))
      }
    }

  /** The initial state's tensors, checked. */
  private def checkInitial(initial: DeviceInputData[S]): List[DeviceTensor[?]] =
    val tensors = loop.statePorts.elements(initial).map(_.asInstanceOf[DeviceTensor[?]])
    loop.state.zip(tensors).foreach { (in, d) =>
      val what = s"loop ${loop.name}'s state \"${in.name}\""
      if d.owner ne executor then throw new RunException(s"$what is $d, which belongs to another executor than $executor")
      if !d.isAlive then throw new RunException(s"$what has already been released")
      val shape = body.shapeOf(in)
      if d.shape != shape then throw new RunException(s"$what should be $shape, got ${d.shape}")
    }
    tensors

  private def deviceState(tensors: List[DeviceTensor[?]]): DeviceInputData[S] =
    loop.statePorts.assemble(tensors).asInstanceOf[DeviceInputData[S]]

  /** Why the loop stops at iteration `i` with state `tensors`, if it does. */
  private def stopReason(tensors: List[DeviceTensor[?]], i: Long, maxIterations: Option[Long]): F[Option[LoopStop]] =
    val held = condition match
      case None => F.pure(false)
      case Some(c) =>
        c.runOnDevice(deviceState(tensors)).use { d =>
          executor.toHost(d.asInstanceOf[DeviceTensor[Bool]]).use(h => F.delay(h(Index.origin): Boolean))
        }
    held.map { h =>
      if h then Some(LoopStop.ConditionHeld)
      else if maxIterations.contains(i) then Some(LoopStop.LimitReached)
      else None
    }

  /** Runs one iteration: the new state replaces the current one, which is released if the
    * loop owns it. Uncancelable, so that no state is lost track of. */
  private def advance(ref: Ref[F, Current]): F[Unit] =
    F.uncancelable { _ =>
      ref.get.flatMap { current =>
        body.runOnDevice(deviceState(current.tensors)).allocated.flatMap { (out, release) =>
          val next = loop.body.outputPorts.elements(out).map(_.asInstanceOf[DeviceTensor[?]])
          ref.set(Current(next, release)) *> current.release
        }
      }
    }

  /** A snapshot of `tensors`, copied to the host, released when the next element is pulled. */
  private def snapshot(i: Long, tensors: List[DeviceTensor[?]], stopped: Option[LoopStop]): Stream[F, LoopSnapshot[S]] =
    Stream
      .resource(tensors.traverse(d => executor.toHost(d.asInstanceOf[DeviceTensor[Any]]).map(h => h: Any)))
      .map(hosts => LoopSnapshot[S](i, loop.statePorts.assemble(hosts).asInstanceOf[InputData[S]], stopped))

end GenericCompiledLoop
