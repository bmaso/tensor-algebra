package bmaso.tensoralg.pjrt

import java.lang.foreign.MemorySegment
import java.lang.foreign.ValueLayout.{ADDRESS, JAVA_LONG}
import java.nio.charset.StandardCharsets.UTF_8

import cats.effect.{Async, Resource}

import Layout.*

/** A compiled program, loaded onto its client's devices.
  *
  * @param numOutputs how many buffers each execution produces
  * @param devices    the devices it runs on (their `PJRT_Device` handles)
  */
private[pjrt] final class Executable private (
    api: Api,
    val handle: MemorySegment,
    val numOutputs: Int,
    val devices: Vector[MemorySegment]
):

  /** Runs the program once, on one device, with `args` as its inputs, in order. Completes when
    * the execution has, with the outputs, which are destroyed when released.
    *
    * @throws PjrtException if the plugin rejects the arguments or the execution fails
    */
  def execute[F[_]](args: Seq[Buffer])(using F: Async[F]): Resource[F, Vector[Buffer]] =
    Resource
      .make(F.delay(launch(args))) { case (outputs, _) => F.delay(outputs.foreach(_.destroy())) }
      .evalMap { case (outputs, done) =>
        F.as(api.events.await("PJRT_LoadedExecutable_Execute", done), outputs)
      }

  // Starts the execution, returning its outputs and the event that completes with it. The
  // argument and output lists only need to live for the duration of the call.
  private def launch(args: Seq[Buffer]): (Vector[Buffer], MemorySegment) =
    api.withArgs(PJRT_LoadedExecutable_Execute_Args_SIZE): a =>
      val outputs = a.arena.allocate(ADDRESS, math.max(numOutputs, 1).toLong)
      val done    = a.arena.allocate(ADDRESS, 1L)
      a.ptr(PJRT_LoadedExecutable_Execute_Args_executable, handle)
      a.ptr(PJRT_LoadedExecutable_Execute_Args_options, a.struct(PJRT_ExecuteOptions_SIZE))
      a.ptr(PJRT_LoadedExecutable_Execute_Args_argument_lists, a.pointers(Seq(a.pointers(args.map(_.handle)))))
      a.long(PJRT_LoadedExecutable_Execute_Args_num_devices, 1L)
      a.long(PJRT_LoadedExecutable_Execute_Args_num_args, args.size.toLong)
      a.ptr(PJRT_LoadedExecutable_Execute_Args_output_lists, a.pointers(Seq(outputs)))
      a.ptr(PJRT_LoadedExecutable_Execute_Args_device_complete_events, done)
      api.invoke("PJRT_LoadedExecutable_Execute", api_PJRT_LoadedExecutable_Execute, a)
      val buffers = Vector.tabulate(numOutputs)(k => new Buffer(api, outputs.getAtIndex(ADDRESS, k.toLong)))
      (buffers, done.get(ADDRESS, 0))

  private[pjrt] def destroy(): Unit =
    api.withArgs(PJRT_LoadedExecutable_Destroy_Args_SIZE): a =>
      a.ptr(PJRT_LoadedExecutable_Destroy_Args_executable, handle)
      api.invoke("PJRT_LoadedExecutable_Destroy", api_PJRT_LoadedExecutable_Destroy, a)

end Executable

private[pjrt] object Executable:

  /** Compiles `stablehlo`, MLIR text, for `client`. Blocks while the plugin compiles.
    *
    * @throws PjrtException if the plugin can't parse or compile it
    */
  def compile(api: Api, client: Client, stablehlo: String, options: CompileOptions): Executable =
    val handle = api.withArgs(PJRT_Client_Compile_Args_SIZE): a =>
      val code    = stablehlo.getBytes(UTF_8)
      val format  = "mlir".getBytes(UTF_8)
      val encoded = options.encode
      val program = a.struct(PJRT_Program_SIZE)
      program.set(ADDRESS, PJRT_Program_code, a.bytes(code))
      program.set(JAVA_LONG, PJRT_Program_code_size, code.length.toLong)
      program.set(ADDRESS, PJRT_Program_format, a.bytes(format))
      program.set(JAVA_LONG, PJRT_Program_format_size, format.length.toLong)
      a.ptr(PJRT_Client_Compile_Args_client, client.handle)
      a.ptr(PJRT_Client_Compile_Args_program, program)
      a.ptr(PJRT_Client_Compile_Args_compile_options, a.bytes(encoded))
      a.long(PJRT_Client_Compile_Args_compile_options_size, encoded.length.toLong)
      api.invoke("PJRT_Client_Compile", api_PJRT_Client_Compile, a)
      a.ptr(PJRT_Client_Compile_Args_executable)
    val executable = new Executable(api, handle, 0, Vector.empty)
    try new Executable(api, handle, numOutputs(api, handle), devices(api, handle))
    catch
      case e: Throwable =>
        executable.destroy()
        throw e

  // The devices the loaded executable runs on.
  private def devices(api: Api, loaded: MemorySegment): Vector[MemorySegment] =
    api.withArgs(PJRT_LoadedExecutable_AddressableDevices_Args_SIZE): a =>
      a.ptr(PJRT_LoadedExecutable_AddressableDevices_Args_executable, loaded)
      api.invoke("PJRT_LoadedExecutable_AddressableDevices", api_PJRT_LoadedExecutable_AddressableDevices, a)
      val n     = a.long(PJRT_LoadedExecutable_AddressableDevices_Args_num_addressable_devices)
      val array = a.ptr(PJRT_LoadedExecutable_AddressableDevices_Args_addressable_devices).reinterpret(n * ADDRESS.byteSize)
      Vector.tabulate(n.toInt)(k => array.getAtIndex(ADDRESS, k.toLong))

  // The number of outputs, read from the executable behind the loaded one.
  private def numOutputs(api: Api, loaded: MemorySegment): Int =
    val executable = api.withArgs(PJRT_LoadedExecutable_GetExecutable_Args_SIZE): a =>
      a.ptr(PJRT_LoadedExecutable_GetExecutable_Args_loaded_executable, loaded)
      api.invoke("PJRT_LoadedExecutable_GetExecutable", api_PJRT_LoadedExecutable_GetExecutable, a)
      a.ptr(PJRT_LoadedExecutable_GetExecutable_Args_executable)
    try
      api.withArgs(PJRT_Executable_NumOutputs_Args_SIZE): a =>
        a.ptr(PJRT_Executable_NumOutputs_Args_executable, executable)
        api.invoke("PJRT_Executable_NumOutputs", api_PJRT_Executable_NumOutputs, a)
        a.long(PJRT_Executable_NumOutputs_Args_num_outputs).toInt
    finally
      api.withArgs(PJRT_Executable_Destroy_Args_SIZE): a =>
        a.ptr(PJRT_Executable_Destroy_Args_executable, executable)
        api.invoke("PJRT_Executable_Destroy", api_PJRT_Executable_Destroy, a)

end Executable
