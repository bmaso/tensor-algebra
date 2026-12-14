package bmaso.tensoralg.pjrt

import java.lang.foreign.MemorySegment
import java.lang.foreign.ValueLayout.JAVA_LONG

import cats.effect.{Async, Sync}

import bmaso.tensoralg.{checkArg, ElemKind}

import Layout.*

/** An array in a device's memory. Destroyed by the `Resource` that produced it. */
private[pjrt] final class Buffer private[pjrt] (api: Api, val handle: MemorySegment):

  /** The size of the buffer's elements, in bytes, as copied to the host. */
  def byteSize[F[_]](using F: Sync[F]): F[Long] = F.delay(hostSize())

  /** Copies the buffer's elements into `into`, which the caller keeps alive and doesn't touch
    * until this completes. It may then be read from any thread: allocate it in a shared or
    * automatic arena, not a confined one.
    *
    * @throws IllegalArgumentException if `into` isn't native memory of exactly the buffer's size
    */
  def toHost[F[_]](into: MemorySegment)(using F: Async[F]): F[Unit] =
    F.flatMap(F.delay(startCopy(into)))(event => api.events.await("PJRT_Buffer_ToHostBuffer", event))

  // With a null destination, ToHostBuffer reports the size it needs and copies nothing.
  private def hostSize(): Long =
    api.withArgs(PJRT_Buffer_ToHostBuffer_Args_SIZE): a =>
      a.ptr(PJRT_Buffer_ToHostBuffer_Args_src, handle)
      a.ptr(PJRT_Buffer_ToHostBuffer_Args_dst, MemorySegment.NULL)
      api.invoke("PJRT_Buffer_ToHostBuffer", api_PJRT_Buffer_ToHostBuffer, a)
      api.destroyEvent(a.ptr(PJRT_Buffer_ToHostBuffer_Args_event))
      a.long(PJRT_Buffer_ToHostBuffer_Args_dst_size)

  private def startCopy(into: MemorySegment): MemorySegment =
    checkArg(into.isNative, "a buffer can only be copied into native memory, not a heap array")
    val size = hostSize()
    checkArg(into.byteSize == size, s"the buffer has $size bytes, but its destination has ${into.byteSize}")
    api.withArgs(PJRT_Buffer_ToHostBuffer_Args_SIZE): a =>
      a.ptr(PJRT_Buffer_ToHostBuffer_Args_src, handle)
      a.ptr(PJRT_Buffer_ToHostBuffer_Args_dst, into)
      a.long(PJRT_Buffer_ToHostBuffer_Args_dst_size, size)
      api.invoke("PJRT_Buffer_ToHostBuffer", api_PJRT_Buffer_ToHostBuffer, a)
      a.ptr(PJRT_Buffer_ToHostBuffer_Args_event)

  private[pjrt] def destroy(): Unit =
    api.withArgs(PJRT_Buffer_Destroy_Args_SIZE): a =>
      a.ptr(PJRT_Buffer_Destroy_Args_buffer, handle)
      api.invoke("PJRT_Buffer_Destroy", api_PJRT_Buffer_Destroy, a)

end Buffer

private[pjrt] object Buffer:

  /** The PJRT buffer type holding elements of `kind`. */
  def bufferType(kind: ElemKind): Int = kind match
    case ElemKind.U8  => PJRT_Buffer_Type_U8
    case ElemKind.I32 => PJRT_Buffer_Type_S32
    case ElemKind.I64 => PJRT_Buffer_Type_S64
    case ElemKind.F32 => PJRT_Buffer_Type_F32
    case ElemKind.F64 => PJRT_Buffer_Type_F64
    case ElemKind.Bool => PJRT_Buffer_Type_PRED

  /** Starts copying `data` to a new buffer on `device`, returning the buffer and the event that
    * completes when `data` is no longer needed. */
  def fromHost(
      api: Api,
      client: Client,
      data: MemorySegment,
      kind: ElemKind,
      dims: Seq[Long],
      device: Device
  ): (Buffer, MemorySegment) =
    checkArg(data.isNative, "a buffer can only be copied from native memory, not a heap array")
    checkArg(dims.forall(_ >= 0), s"dimensions can't be negative: [${dims.mkString(", ")}]")
    val needed = dims.product * kind.byteSize
    checkArg(
      data.byteSize == needed,
      s"${kind.name} data of dimensions [${dims.mkString(", ")}] needs $needed bytes, but there are ${data.byteSize}"
    )
    api.withArgs(PJRT_Client_BufferFromHostBuffer_Args_SIZE): a =>
      a.ptr(PJRT_Client_BufferFromHostBuffer_Args_client, client.handle)
      a.ptr(PJRT_Client_BufferFromHostBuffer_Args_data, data)
      a.int(PJRT_Client_BufferFromHostBuffer_Args_type, bufferType(kind))
      a.ptr(
        PJRT_Client_BufferFromHostBuffer_Args_dims,
        if dims.isEmpty then MemorySegment.NULL else a.arena.allocateFrom(JAVA_LONG, dims*)
      )
      a.long(PJRT_Client_BufferFromHostBuffer_Args_num_dims, dims.size.toLong)
      a.int(
        PJRT_Client_BufferFromHostBuffer_Args_host_buffer_semantics,
        PJRT_HostBufferSemantics_kImmutableOnlyDuringCall
      )
      a.ptr(PJRT_Client_BufferFromHostBuffer_Args_device, device.handle)
      api.invoke("PJRT_Client_BufferFromHostBuffer", api_PJRT_Client_BufferFromHostBuffer, a)
      (
        new Buffer(api, a.ptr(PJRT_Client_BufferFromHostBuffer_Args_buffer)),
        a.ptr(PJRT_Client_BufferFromHostBuffer_Args_done_with_host_buffer)
      )

end Buffer
