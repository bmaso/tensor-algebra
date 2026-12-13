package bmaso.tensoralg

/** A tensor held by an executor, in its device's memory: a GPU's or a TPU's, or host memory
  * for the CPU executor.
  *
  * Device tensors let a sequence of runs pass tensors from one run to the next without copying
  * them to the host and back: [[Executor.toDevice]] copies a host tensor to the device,
  * [[Compiled.runOnDevice]] runs a program on device tensors, giving new device tensors, and
  * `Executor.toHost` copies a result back.
  *
  * {{{
  * executor.toDevice(start).use { grid =>
  *   compiled.runOnDevice(grid).use { next =>
  *     executor.toHost(next).use(t => IO(t.toBytes))
  *   }
  * }
  * }}}
  *
  * A device tensor's elements can't be read or written directly, and never change: a run
  * gives new tensors rather than writing into existing ones. Each device tensor belongs to the
  * executor that made it, and lives until its `Resource` is released, which must happen before
  * the executor's own `Resource` is. Using a released device tensor, or one with an executor
  * it doesn't belong to, raises [[RunException]].
  */
abstract class DeviceTensor[E] private[tensoralg] ():

  /** The tensor's shape. */
  def shape: Shape

  /** The tensor's element type. */
  def elemType: ElemType[E]

  /** Total size of the tensor's data, in bytes. */
  final def byteSize: Long = shape.elementCount * elemType.byteSize

  /** The executor the tensor belongs to. */
  private[tensoralg] def owner: Executor[?]

  /** Whether the tensor's memory is still allocated (its `Resource` has not been released). */
  private[tensoralg] def isAlive: Boolean

  /** `DeviceTensor[u8](Shape{_X: 3, _Y: 3}) on CPU executor`: element type, shape and owner. */
  override def toString: String = s"DeviceTensor[${elemType.name}]($shape) on $owner"

end DeviceTensor
