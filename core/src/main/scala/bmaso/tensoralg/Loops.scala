package bmaso.tensoralg

import cats.effect.{Async, Ref}
import cats.syntax.all.*
import fs2.Stream

/** A [[Loop]] compiled for particular sizes, ready to run.
  *
  * Each run is a stream of [[LoopSnapshot]]s: the state at iteration 0, then every `every`
  * iterations, and finally the state at which the loop stopped. The stream runs the loop as
  * it is pulled, so taking a few snapshots, or interrupting the stream, stops the loop.
  * Executors run the iterations between two snapshots as a chunk, which they may not be able
  * to interrupt: on the PJRT executor, a chunk is one device execution.
  * A `CompiledLoop` holds no mutable state, so several runs can go on at once.
  *
  * See the "Loops" section of the guide.
  */
trait CompiledLoop[F[_], S]:

  /** The loop that was compiled. */
  def loop: Loop[S]

  /** The sizes it was compiled for. */
  def sizing: Sizing

  /** A readable description of how the loop will run: on the CPU executor, the body's and
    * condition's programs, each run once per iteration; on the PJRT executor, the StableHLO
    * module that runs each chunk of iterations as one `while`. */
  def explain: String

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
  * every executor does unless it has a better way, and the run machinery every executor
  * shares. */
private[tensoralg] object Loops:

  /** Compiles the loop's body and condition with `executor` as programs, run one iteration at
    * a time. */
  def compile[F[_], S](executor: Executor[F], loop: Loop[S], sizing: Sizing)(using F: Async[F]): F[CompiledLoop[F, S]] =
    for
      body      <- executor.compile(loop.body, sizing)
      condition <- loop.condition.traverse(executor.compile(_, sizing))
      _         <- F.delay(checkShapes(loop, body.shapeOf))
    yield
      val header = s"compiled loop ${loop.name}${Loops.boundSizes(sizing)}: each iteration runs the body, then the condition, as programs"
      val parts  = List("body:", indent(body.explain)) ++ condition.toList.flatMap(c => List("condition:", indent(c.explain)))
      new SteppedCompiledLoop[F, S](
        executor,
        loop,
        sizing,
        loop.state.map(body.shapeOf),
        new ProgramStepper[F, S](executor, loop, body, condition),
        (header :: parts).mkString("\n")
      )

  /** Raises [[CompileException]] if the body gives a state tensor a different shape than it
    * has, with the concrete shapes in `shapeOf`. */
  def checkShapes(loop: Loop[?], shapeOf: Expr[?] => Shape): Unit =
    loop.body.inputs.zip(loop.body.outputs).foreach { case (in, (_, out)) =>
      val has   = shapeOf(in)
      val gives = shapeOf(out)
      if has != gives then
        throw new CompileException(Loop.mismatch(loop.name, in.name, ShapeExpr.of(gives).render, ShapeExpr.of(has).render))
    }

  /** ` for h = 64, w = 64`, or nothing for no sizes. */
  def boundSizes(sizing: Sizing): String =
    if sizing.values.isEmpty then ""
    else " for " + sizing.values.toList.sortBy(_._1.name).map((s, v) => s"${s.name} = $v").mkString(", ")

  private def indent(text: String): String = text.linesIterator.map("  " + _).mkString("\n")

end Loops

/** One chunk of a loop's iterations, as an executor runs it.
  *
  * @param next the new state's device tensors and how to release them; `None` if the state
  *             is unchanged, for a chunk of no iterations
  * @param ran  how many iterations ran
  * @param held whether the loop's condition holds for the new state (or the unchanged one)
  */
private[tensoralg] final case class LoopChunk[F[_]](next: Option[(List[DeviceTensor[?]], F[Unit])], ran: Long, held: Boolean)

/** How an executor runs a chunk of a loop's iterations. */
private[tensoralg] trait LoopStepper[F[_]]:

  /** The most iterations one chunk may run, if there is a limit. */
  def maxChunk: Option[Long]

  /** Runs up to `steps` iterations from `state`, checking the condition before each one and
    * stopping if it holds. With `steps > 0`, the condition is known not to hold for `state`.
    * The new state belongs to the caller, who releases it; `state` is not released. */
  def run(state: List[DeviceTensor[?]], steps: Long): F[LoopChunk[F]]

/** The generic stepper: one iteration per chunk, the body and the condition run as programs. */
private final class ProgramStepper[F[_], S](
    executor: Executor[F],
    loop: Loop[S],
    body: Compiled[F, S, InputsOf[Expr, S]],
    condition: Option[Compiled[F, S, Expr[Bool]]]
)(using F: Async[F])
    extends LoopStepper[F]:

  val maxChunk: Option[Long] = Some(1L)

  private def deviceState(tensors: List[DeviceTensor[?]]): DeviceInputData[S] =
    loop.statePorts.assemble(tensors).asInstanceOf[DeviceInputData[S]]

  private def holds(tensors: List[DeviceTensor[?]]): F[Boolean] =
    condition match
      case None => F.pure(false)
      case Some(c) =>
        c.runOnDevice(deviceState(tensors)).use { d =>
          executor.toHost(d.asInstanceOf[DeviceTensor[Bool]]).use(h => F.delay(h(Index.origin): Boolean))
        }

  def run(state: List[DeviceTensor[?]], steps: Long): F[LoopChunk[F]] =
    if steps == 0 then holds(state).map(h => LoopChunk[F](None, 0L, h))
    else
      body.runOnDevice(deviceState(state)).allocated.flatMap { (out, release) =>
        val next = loop.body.outputPorts.elements(out).map(_.asInstanceOf[DeviceTensor[?]])
        holds(next).attempt.flatMap {
          case Right(h) => F.pure(LoopChunk[F](Some((next, release)), 1L, h))
          case Left(e)  => release *> F.raiseError[LoopChunk[F]](e)
        }
      }

end ProgramStepper

/** A compiled loop run in chunks by a [[LoopStepper]]: the snapshots, their timing and
  * lifetime, borrowing and releasing, shared by every executor.
  *
  * @param stateShapes each state tensor's concrete shape, in port order
  */
private[tensoralg] final class SteppedCompiledLoop[F[_], S](
    executor: Executor[F],
    val loop: Loop[S],
    val sizing: Sizing,
    stateShapes: List[Shape],
    stepper: LoopStepper[F],
    val explain: String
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
        // Each step runs one chunk: none of the iterations at first, to check the condition
        // on the initial state; then up to the next snapshot, the limit, or the stepper's
        // most per chunk. The state before a chunk is released only once it has run, after
        // its snapshot, if it had one, has been processed downstream.
        Stream
          .unfoldLoopEval[F, Option[Long], Option[Emitted]](None) { previous =>
            val i     = previous.getOrElse(0L)
            val steps =
              if previous.isEmpty then 0L
              else List(Some(every - i % every), maxIterations.map(_ - i), stepper.maxChunk).flatten.min
            advance(ref, steps).flatMap { (ran, held) =>
              ref.get.map { current =>
                val at     = i + ran
                val reason =
                  if held then Some(LoopStop.ConditionHeld)
                  else if maxIterations.contains(at) then Some(LoopStop.LimitReached)
                  else None
                val emitted: Option[Emitted] =
                  if reason.isDefined || at % every == 0 && (previous.isEmpty || ran > 0) then Some((at, current.tensors, reason))
                  else None
                (emitted, if reason.isDefined then None else Some(Some(at)))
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
    loop.state.zip(tensors).zip(stateShapes).foreach { case ((in, d), shape) =>
      val what = s"loop ${loop.name}'s state \"${in.name}\""
      if d.owner ne executor then throw new RunException(s"$what is $d, which belongs to another executor than $executor")
      if !d.isAlive then throw new RunException(s"$what has already been released")
      if d.shape != shape then throw new RunException(s"$what should be $shape, got ${d.shape}")
    }
    tensors

  /** Runs a chunk of up to `steps` iterations: its new state, if any, replaces the current
    * one, which is released if the loop owns it. Uncancelable, so that no state is lost track
    * of. Gives how many iterations ran, and whether the condition holds. */
  private def advance(ref: Ref[F, Current], steps: Long): F[(Long, Boolean)] =
    F.uncancelable { _ =>
      ref.get.flatMap { current =>
        stepper.run(current.tensors, steps).flatMap { chunk =>
          chunk.next match
            case None                  => F.pure((chunk.ran, chunk.held))
            case Some((next, release)) => ref.set(Current(next, release)) *> current.release.as((chunk.ran, chunk.held))
        }
      }
    }

  /** A snapshot of `tensors`, copied to the host, released when the next element is pulled. */
  private def snapshot(i: Long, tensors: List[DeviceTensor[?]], stopped: Option[LoopStop]): Stream[F, LoopSnapshot[S]] =
    Stream
      .resource(tensors.traverse(d => executor.toHost(d.asInstanceOf[DeviceTensor[Any]]).map(h => h: Any)))
      .map(hosts => LoopSnapshot[S](i, loop.statePorts.assemble(hosts).asInstanceOf[InputData[S]], stopped))

end SteppedCompiledLoop
