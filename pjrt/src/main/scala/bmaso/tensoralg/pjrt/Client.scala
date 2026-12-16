package bmaso.tensoralg.pjrt

import java.lang.foreign.MemorySegment
import java.lang.foreign.ValueLayout.ADDRESS

import cats.effect.{Async, Resource, Sync}

import bmaso.tensoralg.ElemKind

import Layout.*

/** One of a client's addressable devices: a CPU, a GPU or a TPU core.
  *
  * Devices belong to their client, and must not be used after it is released.
  *
  * @param id   the device's id, unique within its client
  * @param kind the plugin's name for the kind of device, such as `cpu`
  */
private[pjrt] final case class Device(handle: MemorySegment, id: Int, kind: String)

/** A PJRT client: a plugin's view of its devices, which compiles programs and holds buffers.
  *
  * @param platformName the plugin's platform: `cpu`, `cuda`, `tpu`, …
  * @param devices      the devices the client can address directly
  */
private[pjrt] final class Client private (
    api: Api,
    val handle: MemorySegment,
    val platformName: String,
    val devices: Vector[Device]
):

  /** Compiles a StableHLO module, given as MLIR text, for this client's devices. */
  def compile[F[_]](stablehlo: String, options: CompileOptions = CompileOptions())(using
      F: Sync[F]
  ): Resource[F, Executable] =
    Resource.make(F.blocking(Executable.compile(api, this, stablehlo, options)))(e => F.blocking(e.destroy()))

  /** Copies `data`, the elements of a `kind` array with dimensions `dims` (major to minor), to a
    * new buffer on `device`. `data` may be reused or freed as soon as this completes.
    *
    * @throws IllegalArgumentException if `data` isn't native memory of exactly the right size
    */
  def toDevice[F[_]](data: MemorySegment, kind: ElemKind, dims: Seq[Long], device: Device)(using
      F: Async[F]
  ): Resource[F, Buffer] =
    Resource
      .make(F.delay(Buffer.fromHost(api, this, data, kind, dims, device))) { case (buffer, _) =>
        F.delay(buffer.destroy())
      }
      .evalMap { case (buffer, done) =>
        F.as(api.events.await("PJRT_Client_BufferFromHostBuffer", done), buffer)
      }

end Client

private[pjrt] object Client:

  /** A new client of the plugin behind `api`, created with `options` (see `ClientOptions`),
    * destroyed when released. */
  def create[F[_]](api: Api, options: List[(String, OptionValue)] = Nil)(using F: Sync[F]): Resource[F, Client] =
    Resource
      .make(F.blocking(open(api, options)))(handle => F.blocking(destroy(api, handle)))
      .evalMap(handle => F.blocking(describe(api, handle)))

  private def open(api: Api, options: List[(String, OptionValue)]): MemorySegment =
    api.withArgs(PJRT_Client_Create_Args_SIZE): a =>
      a.ptr(PJRT_Client_Create_Args_create_options, ClientOptions.namedValues(a.arena, options))
      a.long(PJRT_Client_Create_Args_num_options, options.size.toLong)
      api.invoke("PJRT_Client_Create", api_PJRT_Client_Create, a)
      a.ptr(PJRT_Client_Create_Args_client)

  private def destroy(api: Api, handle: MemorySegment): Unit =
    api.withArgs(PJRT_Client_Destroy_Args_SIZE): a =>
      a.ptr(PJRT_Client_Destroy_Args_client, handle)
      api.invoke("PJRT_Client_Destroy", api_PJRT_Client_Destroy, a)

  private def describe(api: Api, handle: MemorySegment): Client =
    val platform = api.withArgs(PJRT_Client_PlatformName_Args_SIZE): a =>
      a.ptr(PJRT_Client_PlatformName_Args_client, handle)
      api.invoke("PJRT_Client_PlatformName", api_PJRT_Client_PlatformName, a)
      a.string(PJRT_Client_PlatformName_Args_platform_name, PJRT_Client_PlatformName_Args_platform_name_size)
    val pointers = api.withArgs(PJRT_Client_AddressableDevices_Args_SIZE): a =>
      a.ptr(PJRT_Client_AddressableDevices_Args_client, handle)
      api.invoke("PJRT_Client_AddressableDevices", api_PJRT_Client_AddressableDevices, a)
      val n     = a.long(PJRT_Client_AddressableDevices_Args_num_addressable_devices)
      val array = a.ptr(PJRT_Client_AddressableDevices_Args_addressable_devices).reinterpret(n * ADDRESS.byteSize)
      Vector.tabulate(n.toInt)(k => array.getAtIndex(ADDRESS, k.toLong))
    new Client(api, handle, platform, pointers.map(device(api, _)))

  private def device(api: Api, handle: MemorySegment): Device =
    val description = api.withArgs(PJRT_Device_GetDescription_Args_SIZE): a =>
      a.ptr(PJRT_Device_GetDescription_Args_device, handle)
      api.invoke("PJRT_Device_GetDescription", api_PJRT_Device_GetDescription, a)
      a.ptr(PJRT_Device_GetDescription_Args_device_description)
    val id = api.withArgs(PJRT_DeviceDescription_Id_Args_SIZE): a =>
      a.ptr(PJRT_DeviceDescription_Id_Args_device_description, description)
      api.invoke("PJRT_DeviceDescription_Id", api_PJRT_DeviceDescription_Id, a)
      a.int(PJRT_DeviceDescription_Id_Args_id)
    val kind = api.withArgs(PJRT_DeviceDescription_Kind_Args_SIZE): a =>
      a.ptr(PJRT_DeviceDescription_Kind_Args_device_description, description)
      api.invoke("PJRT_DeviceDescription_Kind", api_PJRT_DeviceDescription_Kind, a)
      a.string(PJRT_DeviceDescription_Kind_Args_device_kind, PJRT_DeviceDescription_Kind_Args_device_kind_size)
    Device(handle, id, kind)

end Client
