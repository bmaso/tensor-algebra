package bmaso.tensoralg.pjrt

import java.lang.foreign.{Arena, FunctionDescriptor, Linker, MemorySegment}
import java.lang.foreign.ValueLayout.ADDRESS
import java.lang.invoke.{MethodHandles, MethodType}
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicLong

import cats.effect.Async

import Layout.*

/** Waiting for a plugin's events without blocking a thread.
  *
  * A `PJRT_Event` completes when the work behind it (a copy, an execution) does. To wait for one,
  * a callback is registered with `PJRT_Event_OnReady`; the plugin calls it, on a thread of its
  * own, when the event completes, and the callback resumes the waiting fiber.
  *
  * The callback is one upcall stub for the plugin's lifetime. Its `user_arg` is a numeric key
  * into the table of waiting fibers, not a pointer to anything on the JVM's heap.
  */
private[pjrt] final class Events(api: Api):

  private final case class Waiting(function: String, resume: Either[Throwable, Unit] => Unit)

  private val waiting = new ConcurrentHashMap[java.lang.Long, Waiting]()
  private val nextKey = new AtomicLong(1L)

  private val callback: MemorySegment =
    val target = MethodHandles
      .lookup()
      .findVirtual(
        classOf[Events],
        "onReady",
        MethodType.methodType(Void.TYPE, classOf[MemorySegment], classOf[MemorySegment])
      )
      .bindTo(this)
    // the global arena: the plugin may call back at any time until the JVM exits
    Linker.nativeLinker().upcallStub(target, FunctionDescriptor.ofVoid(ADDRESS, ADDRESS), Arena.global())

  /** Waits for `event`, then destroys it. Completes at once if there is no event.
    *
    * The wait can't be cancelled: the work behind the event can't be stopped once started, and
    * may still be writing to memory the caller would otherwise free. A cancelled fiber stops
    * when the event completes.
    *
    * @param function the PJRT function that returned the event, named in any error
    * @throws PjrtException if the event completes with an error
    */
  def await[F[_]](function: String, event: MemorySegment)(using F: Async[F]): F[Unit] =
    if event.address == 0L then F.unit
    else F.guarantee(F.async_[Unit](resume => register(function, event, resume)), F.delay(api.destroyEvent(event)))

  private def register(function: String, event: MemorySegment, resume: Either[Throwable, Unit] => Unit): Unit =
    val key = nextKey.getAndIncrement()
    waiting.put(key, Waiting(function, resume))
    try
      api.withArgs(PJRT_Event_OnReady_Args_SIZE): a =>
        a.ptr(PJRT_Event_OnReady_Args_event, event)
        a.ptr(PJRT_Event_OnReady_Args_callback, callback)
        a.ptr(PJRT_Event_OnReady_Args_user_arg, MemorySegment.ofAddress(key))
        api.invoke("PJRT_Event_OnReady", api_PJRT_Event_OnReady, a)
    catch
      case e: Throwable =>
        // the callback was never registered, so resume here, unless it already ran
        if waiting.remove(key) != null then resume(Left(e))

  /** The upcall: `event` with key `userArg` has completed, with `error` (null for success),
    * which this callback owns and frees. Runs on a plugin thread, and must never throw. */
  def onReady(error: MemorySegment, userArg: MemorySegment): Unit =
    try
      val w = waiting.remove(userArg.address)
      val outcome: Either[Throwable, Unit] =
        if error.address == 0L then Right(())
        else
          try Left(api.toException(if w == null then "PJRT_Event_OnReady" else w.function, error))
          catch case t: Throwable => Left(t)
      if w != null then w.resume(outcome)
    catch case _: Throwable => ()

end Events
