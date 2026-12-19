package bmaso.tensoralg.pjrt

import cats.effect.{Async, Resource}
import cats.syntax.all.*

import bmaso.tensoralg.*

/** Runs a chunk of a loop's iterations as one execution of its module (see
  * `StableHlo.loopModule`): the state stays on the device, and only the number of
  * iterations run and whether the condition holds, a few bytes, are copied back.
  *
  * @param stateShapes each state tensor's concrete shape, in port order
  */
private[pjrt] final class PjrtLoopStepper[F[_]](
    executor: PjrtExecutor[F],
    loop: Loop[?],
    stateShapes: List[Shape],
    executable: Executable
)(using F: Async[F])
    extends LoopStepper[F]:

  val maxChunk: Option[Long] = None

  // Runs the executable on `args`, giving its output buffers, destroyed when released.
  private def execute(args: List[Buffer]): Resource[F, Vector[Buffer]] =
    Resource
      .make(executable.execute[F](args).allocated)((_, release) => F.defer(if executor.isAlive then release else F.unit))
      .map(_._1)

  // The single element of a scalar buffer of element type `E`.
  private def scalar[E](buffer: Buffer)(using et: ElemType[E]): F[et.Host] =
    HostTensor.allocate[F, E](Shape.scalar).use(t => buffer.toHost[F](t.segment, 0) *> F.delay(t(Index.origin)))

  def run(state: List[DeviceTensor[?]], steps: Long): F[LoopChunk[F]] =
    if steps == 0 && loop.condition.isEmpty then F.pure(LoopChunk[F](None, 0L, false))
    else
      val n = stateShapes.size
      F.delay {
        executor.checkAlive(new RunException(_))
        state.map(d => executor.own(d).buffer)
      }.flatMap { buffers =>
        HostTensor
          .fromArray[F, I64](Shape.scalar)(Array(steps))
          .flatMap(executor.upload)
          .use(count => execute(buffers :+ count).allocated)
      }.flatMap { (outputs, releaseOutputs) =>
        val wrapped = loop.state.zip(stateShapes).zipWithIndex.traverse { case ((in, shape), k) =>
          executor.wrap(outputs(k), shape, in.elemType).map(t => t: DeviceTensor[?])
        }
        val chunk =
          for
            ran  <- scalar[I64](outputs(n))
            held <- scalar[Bool](outputs(n + 1))
            next <- wrapped.allocated
          yield
            val (tensors, releaseWrapped) = next
            LoopChunk[F](Some((tensors, releaseWrapped *> releaseOutputs)), ran, held)
        chunk.onError { case _ => releaseOutputs }
      }

end PjrtLoopStepper
