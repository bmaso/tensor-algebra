package bmaso.tensoralg.pjrt

import java.nio.file.Path
import java.util.Locale
import java.util.concurrent.ConcurrentLinkedDeque
import java.util.concurrent.atomic.AtomicBoolean

import cats.effect.{Async, Resource}
import cats.syntax.all.*

import bmaso.tensoralg.*

/** The PJRT executor: compiles programs to StableHLO and runs them through a PJRT plugin, on
  * whatever hardware the plugin drives: a CPU, a GPU or a TPU.
  *
  * The plugin is a native library, named by its path or by the `TENSORALG_PJRT_PLUGIN`
  * environment variable. Native calls need the JVM to be started with
  * `--enable-native-access=ALL-UNNAMED`.
  *
  * {{{
  * PjrtExecutor.fromEnvironment[IO].use { executor =>
  *   executor.compile(program, sizing).flatMap(c => …)
  * }
  * }}}
  *
  * The executor runs on one of its plugin's devices, the first unless another is chosen (see
  * [[PjrtExecutor.devices]]). Each program is compiled into one StableHLO module, shown by
  * `explain`, written with the [[Lowering]] for the device's platform unless another is given;
  * XLA, behind the plugin, decides how the module's intermediate values are stored and
  * computed.
  *
  * Results are the CPU executor's, exactly, except for floating-point sums and products, whose
  * elements XLA may combine in a different order: they can differ in the last bits.
  */
object PjrtExecutor:

  /** A PJRT executor using the plugin library at `plugin`. Releasing it releases everything
    * it compiled. The client is created with the options in `TENSORALG_PJRT_CREATE_OPTIONS`,
    * if it's set, such as `preallocate=false` for the CUDA plugin.
    *
    * @note raises `IllegalArgumentException` if there is no usable plugin at `plugin`, or the
    *   options variable is malformed
    */
  def resource[F[_]: Async](
      plugin: Path,
      device: PjrtDevice => Boolean = _ => true,
      lowering: Option[Lowering] = None
  ): Resource[F, Executor[F]] =
    Plugin.load[F](plugin).flatMap(build[F](_, device, lowering))

  /** A PJRT executor using the plugin library named by the `TENSORALG_PJRT_PLUGIN`
    * environment variable.
    *
    * @note raises `IllegalStateException` if the variable isn't set, and
    *   `IllegalArgumentException` if there is no usable plugin at its path
    */
  def fromEnvironment[F[_]: Async]: Resource[F, Executor[F]] = fromEnvironmentWith[F]()

  /** A PJRT executor using the plugin named by `TENSORALG_PJRT_PLUGIN`, on the first of its
    * devices `device` accepts, lowering with `lowering` rather than its platform's, if given.
    *
    * @note raises `IllegalArgumentException` if `device` accepts none of the plugin's devices
    */
  def fromEnvironmentWith[F[_]: Async](
      device: PjrtDevice => Boolean = _ => true,
      lowering: Option[Lowering] = None
  ): Resource[F, Executor[F]] =
    Plugin.fromEnvironment[F].flatMap(build[F](_, device, lowering))

  /** The devices of the PJRT plugin at `plugin`, as its client sees them, for choosing one
    * with `resource`'s `device`.
    *
    * @note raises `IllegalArgumentException` if there is no usable plugin at `plugin`
    */
  def devices[F[_]: Async](plugin: Path): F[List[PjrtDevice]] =
    Plugin.load[F](plugin).flatMap(clientOf[F]).use(c => Async[F].delay(describe(c)))

  /** The devices of the PJRT plugin named by `TENSORALG_PJRT_PLUGIN`. */
  def devicesFromEnvironment[F[_]: Async]: F[List[PjrtDevice]] =
    Plugin.fromEnvironment[F].flatMap(clientOf[F]).use(c => Async[F].delay(describe(c)))

  private def clientOf[F[_]](plugin: Plugin)(using F: Async[F]): Resource[F, Client] =
    Resource.eval(F.delay(ClientOptions.fromEnvironment)).flatMap(plugin.client[F](_))

  private def describe(client: Client): List[PjrtDevice] =
    client.devices.toList.map(d => PjrtDevice(d.id, d.kind, client.platformName))

  private def build[F[_]](plugin: Plugin, chosen: PjrtDevice => Boolean, lowering: Option[Lowering])(using
      F: Async[F]
  ): Resource[F, Executor[F]] =
    for
      client <- clientOf[F](plugin)
      device <- Resource.eval(F.delay {
        val all = client.devices.toList.zip(describe(client))
        if all.isEmpty then throw new IllegalStateException(s"the PJRT plugin at ${plugin.path} has no devices")
        all.collectFirst { case (d, description) if chosen(description) => d }.getOrElse(
          throw new IllegalArgumentException(
            s"no device of the PJRT plugin at ${plugin.path} was chosen; it has ${all.map(_._2).mkString(", ")}"
          )
        )
      })
      executor <- Resource.make(F.delay(
        new PjrtExecutor[F](client, device, lowering.getOrElse(Lowering.forPlatform(client.platformName)))
      ))(_.close)
    yield executor

  /** The platform, the device's kind when it says more than the platform, and the lowering,
    * as `explain`'s header and `toString` show them: `cuda, NVIDIA L4, lowering gpu`. */
  private[pjrt] def target(client: Client, device: Device, lowering: Lowering): String =
    val platform = client.platformName
    val kind     = if device.kind.equalsIgnoreCase(platform) then "" else s", ${device.kind}"
    s"$platform$kind, lowering ${Lowering.describe(lowering, platform)}"

end PjrtExecutor


/** A PJRT executor, on one device of one client. */
private[pjrt] final class PjrtExecutor[F[_]](val client: Client, val device: Device, val lowering: Lowering)(using
    F: Async[F]
)
    extends Executor[F]:

  private val alive      = AtomicBoolean(true)
  private val finalizers = ConcurrentLinkedDeque[F[Unit]]()

  override def toString: String = s"PJRT executor (${PjrtExecutor.target(client, device, lowering)})"

  def isAlive: Boolean = alive.get

  /** Marks the executor released, then releases everything it compiled, newest first. */
  private[pjrt] def close: F[Unit] =
    F.defer {
      alive.set(false)
      def drain: F[Unit] = Option(finalizers.pollLast()).fold(F.unit)(release => release.attempt *> drain)
      drain
    }

  private[pjrt] def checkAlive(fail: String => Exception): Unit =
    if !alive.get then throw fail("the executor has already been released")

  // A native handle's release, skipped once the executor (and so its client) is gone.
  private def guarded[A](allocated: F[(A, F[Unit])]): Resource[F, A] =
    Resource.make(allocated)((_, release) => F.defer(if alive.get then release else F.unit)).map(_._1)

  // --- compiling ----------------------------------------------------------------------------

  def compileLoop[S](source: Loop[S], sizing: Sizing): F[CompiledLoop[F, S]] =
    val loop = source.prepared(StableHlo.implementsDirectly(lowering))
    F.delay {
      checkAlive(new CompileException(_))
      val bodyShapes      = Checks.bindShapes(loop.body, sizing)
      val conditionShapes = loop.condition.fold(Map.empty[Expr[?], Shape])(Checks.bindShapes(_, sizing))
      Loops.checkShapes(loop, bodyShapes)
      (bodyShapes, StableHlo.loopModule(loop, bodyShapes, conditionShapes, lowering))
    }.flatMap { (bodyShapes, module) =>
      load(module, s"loop ${loop.name}", loop.state.size + 2).map { executable =>
        val stateShapes = loop.state.map(bodyShapes)
        val header =
          s"compiled loop ${loop.name}${Loops.boundSizes(sizing)}, " +
            s"on PJRT (${PjrtExecutor.target(client, device, lowering)}): " +
            "each chunk of iterations between snapshots runs as one execution of @main"
        val explain = (header :: StableHlo.abbreviated(module).linesIterator.map("  " + _).toList).mkString("\n")
        new SteppedCompiledLoop[F, S](this, loop, sizing, stateShapes, new PjrtLoopStepper[F](this, loop, stateShapes, executable), explain)
      }
    }

  def compile[I, O](source: Program[I, O], sizing: Sizing): F[Compiled[F, I, O]] =
    val program = source.prepared(StableHlo.implementsDirectly(lowering))
    F.delay {
      checkAlive(new CompileException(_))
      val shapes = Checks.bindShapes(program, sizing)
      (shapes, StableHlo.module(program, shapes, lowering))
    }.flatMap { (shapes, module) =>
      load(module, program.name, program.outputs.size).map { executable =>
        new PjrtCompiled[F, I, O](this, program, sizing, shapes, executable, module)
      }
    }

  /** `module` compiled and loaded, released with the executor, and checked: on this
    * executor's device, with `outputs` outputs.
    *
    * @param what what was compiled, for messages: a program's name, or `loop life`
    */
  private def load(module: String, what: String, outputs: Int): F[Executable] =
    F.uncancelable { _ =>
      client.compile[F](module).allocated.flatTap((_, release) => F.delay(finalizers.add(release)))
    }.flatMap { (executable, _) =>
      F.delay {
        if executable.devices.headOption.map(_.address) != Some(device.handle.address) then
          throw new CompileException(
            s"the PJRT plugin compiled $what for a different device than the executor's (device ${device.id})"
          )
        if executable.numOutputs != outputs then
          throw new CompileException(s"the PJRT plugin compiled $what with ${executable.numOutputs} outputs, not $outputs")
        executable
      }
    }

  // --- device tensors -----------------------------------------------------------------------

  /** A new buffer on the executor's device holding a copy of `t`'s elements. */
  private[pjrt] def upload(t: HostTensor[?]): Resource[F, Buffer] =
    guarded(client.toDevice[F](t.segment, t.elemType.kind, StableHlo.sizes(t.shape), device).allocated)

  /** `buffer` as a device tensor of `shape` and `elemType`, marked released with its `Resource`. */
  private[pjrt] def wrap[E](buffer: Buffer, shape: Shape, elemType: ElemType[E]): Resource[F, PjrtDeviceTensor[E]] =
    Resource.make(F.delay(new PjrtDeviceTensor[E](this, buffer, shape, elemType)))(d => F.delay(d.markReleased()))

  def toDevice[E](t: HostTensor[E]): Resource[F, DeviceTensor[E]] =
    Resource
      .eval(F.delay {
        checkAlive(new RunException(_))
        if !t.isAlive then throw new RunException("the host tensor has already been released")
      })
      .flatMap(_ => upload(t))
      .flatMap(buffer => wrap(buffer, t.shape, t.elemType))

  def toHost[E](d: DeviceTensor[E], into: HostTensor[E]): F[Unit] =
    F.delay {
      val src = own(d)
      if !into.isAlive then throw new RunException(s"the host tensor to copy $d into has already been released")
      if into.shape != d.shape || into.elemType.kind != d.elemType.kind then
        throw new RunException(s"cannot copy $d into $into: the shapes or element types differ")
      src
    }.flatMap(src => src.buffer.toHost[F](into.segment, StableHlo.sizes(src.shape).size))

  def toHost[E](d: DeviceTensor[E]): Resource[F, HostTensor[E]] =
    Resource
      .eval(F.delay(own(d)))
      .flatMap(src =>
        HostTensor.allocate[F, E](src.shape)(using src.elemType, F)
          .evalTap(t => src.buffer.toHost[F](t.segment, StableHlo.sizes(src.shape).size))
      )

  /** `d` as this executor's device tensor.
    * @throws RunException if `d` belongs to another executor, or it or the executor has been released
    */
  private[pjrt] def own[E](d: DeviceTensor[E], what: => String = "the device tensor"): PjrtDeviceTensor[E] =
    d match
      case p: PjrtDeviceTensor[E] @unchecked if p.owner eq this =>
        checkAlive(new RunException(_))
        if !p.isAlive then throw new RunException(s"$what has already been released")
        p
      case _ => throw new RunException(s"$what belongs to another executor: $d")

end PjrtExecutor


/** A device tensor of a PJRT executor: a PJRT buffer on the executor's device. */
private[pjrt] final class PjrtDeviceTensor[E](
    val owner: PjrtExecutor[?],
    val buffer: Buffer,
    val shape: Shape,
    val elemType: ElemType[E]
) extends DeviceTensor[E]:

  private val released = AtomicBoolean(false)

  private[tensoralg] def isAlive: Boolean = !released.get && owner.isAlive

  private[pjrt] def markReleased(): Unit = released.set(true)

end PjrtDeviceTensor


/** A program compiled by a PJRT executor: its StableHLO module, loaded as an executable. */
private[pjrt] final class PjrtCompiled[F[_], I, O](
    executor: PjrtExecutor[F],
    val program: Program[I, O],
    val sizing: Sizing,
    shapes: Map[Expr[?], Shape],
    executable: Executable,
    module: String
)(using F: Async[F])
    extends Compiled[F, I, O]:

  def shapeOf(e: Expr[?]): Shape =
    shapes.getOrElse(e, throw new IllegalArgumentException(s"$e is not a node of program ${program.name}"))

  // Runs the executable on `args`, giving its output buffers, destroyed when released.
  private def execute(args: List[Buffer]): Resource[F, Vector[Buffer]] =
    Resource
      .make(executable.execute[F](args).allocated)((_, release) => F.defer(if executor.isAlive then release else F.unit))
      .map(_._1)

  private def allocateFor[E](e: Expr[E]): Resource[F, HostTensor[?]] =
    HostTensor.allocate[F, E](shapes(e))(using e.elemType, F)

  private def hostTensors(elements: List[Any]): List[HostTensor[?]] = elements.map(_.asInstanceOf[HostTensor[?]])

  def runOnDevice(inputs: DeviceInputData[I]): Resource[F, DeviceOutputData[O]] =
    Resource
      .eval(F.delay {
        val supplied = program.inputPorts.elements(inputs).map(_.asInstanceOf[DeviceTensor[?]])
        program.inputs.zip(supplied).map { (in, d) =>
          val p = executor.own(d, s"input \"${in.name}\"")
          if p.shape != shapes(in) then throw new RunException(s"input \"${in.name}\" should be ${shapes(in)}, got ${p.shape}")
          p.buffer
        }
      })
      .flatMap(execute)
      .flatMap { buffers =>
        program.outputs.zip(buffers).traverse { case ((_, e), b) => executor.wrap(b, shapes(e), e.elemType).map(t => t: DeviceTensor[?]) }
      }
      .map(ts => program.outputPorts.assemble(ts).asInstanceOf[DeviceOutputData[O]])

  def run(inputs: InputData[I]): Resource[F, OutputData[O]] =
    program.outputs
      .traverse((_, e) => allocateFor(e))
      .evalTap(outs => runWith(hostTensors(program.inputPorts.elements(inputs)), outs))
      .map(outs => program.outputPorts.assemble(outs).asInstanceOf[OutputData[O]])

  def runInto(inputs: InputData[I])(outputs: OutputData[O]): F[Unit] =
    F.defer(runWith(hostTensors(program.inputPorts.elements(inputs)), hostTensors(program.outputPorts.elements(outputs))))

  // Checks the tensors, copies the inputs to the device, runs, and copies the outputs back.
  private def runWith(inputs: => List[HostTensor[?]], outs: List[HostTensor[?]]): F[Unit] =
    F.defer {
      val ins = inputs
      Checks.validateRun(program, shapes, ins, outs)
      executor.checkAlive(new RunException(_))
      ins.traverse(executor.upload).flatMap(execute).use { buffers =>
        outs.zip(buffers).traverse_((out, b) => b.toHost[F](out.segment, StableHlo.sizes(out.shape).size))
      }
    }

  def explain: String =
    val platform = PjrtExecutor.target(executor.client, executor.device, executor.lowering)
    val header =
      if sizing.values.isEmpty then s"compiled ${program.name} on PJRT ($platform)"
      else
        val bound = sizing.values.toList.sortBy(_._1.name).map((s, v) => s"${s.name} = $v")
        s"compiled ${program.name} for ${bound.mkString(", ")}, on PJRT ($platform)"
    def bytes(e: Expr[?]): Long = shapes(e).elementCount * e.elemType.byteSize
    val inputBytes  = program.inputs.map(bytes).sum
    val constBytes  = program.nodes.iterator.collect { case c: Const[?] => bytes(c) }.sum
    val outputBytes = program.outputs.map((_, e) => bytes(e)).sum
    val memory =
      s"  device memory per run: ${PjrtCompiled.formatBytes(inputBytes)} for inputs, " +
        s"${PjrtCompiled.formatBytes(constBytes)} for constants, ${PjrtCompiled.formatBytes(outputBytes)} for outputs; " +
        "XLA decides how intermediates are stored"
    (header :: StableHlo.abbreviated(module).linesIterator.map("  " + _).toList ::: List(memory)).mkString("\n")

end PjrtCompiled

private[pjrt] object PjrtCompiled:

  /** `512 B`, `9.8 KiB`, `95.4 MiB`, `1.5 GiB`. */
  def formatBytes(n: Long): String =
    def fmt(value: Double, unit: String) = String.format(Locale.ROOT, "%.1f %s", value, unit)
    if n < 1024L then s"$n B"
    else if n < 1024L * 1024 then fmt(n / 1024.0, "KiB")
    else if n < 1024L * 1024 * 1024 then fmt(n / (1024.0 * 1024), "MiB")
    else fmt(n / (1024.0 * 1024 * 1024), "GiB")

end PjrtCompiled
