package bmaso.tensoralg.pjrt

import java.lang.foreign.{Arena, MemorySegment}
import java.lang.foreign.ValueLayout.{ADDRESS, JAVA_INT, JAVA_LONG}

import cats.effect.{Async, Sync}

import bmaso.tensoralg.{checkArg, ElemKind}

import Layout.*

/** An array in a device's memory. Destroyed by the `Resource` that produced it. */
private[pjrt] final class Buffer private[pjrt] (api: Api, val handle: MemorySegment):

  /** The size of the buffer's elements, in bytes, as copied to the host, for a buffer with
    * `rank` dimensions. */
  def byteSize[F[_]](rank: Int)(using F: Sync[F]): F[Long] = F.delay(hostSize(rank))

  /** Copies the buffer's elements, of a buffer with `rank` dimensions, into `into` in row-major
    * order (the last dimension varying fastest), whatever order the device keeps them in. The
    * caller keeps `into` alive and doesn't touch
    * until this completes. It may then be read from any thread: allocate it in a shared or
    * automatic arena, not a confined one.
    *
    * @throws IllegalArgumentException if `into` isn't native memory of exactly the buffer's size
    */
  def toHost[F[_]](into: MemorySegment, rank: Int)(using F: Async[F]): F[Unit] =
    F.flatMap(F.delay(startCopy(into, rank)))(event => api.events.await("PJRT_Buffer_ToHostBuffer", event))

  // With a null destination, ToHostBuffer reports the size it needs and copies nothing. The
  // size is asked for in row-major order too: in a device's own order, an array can be padded.
  private def hostSize(rank: Int): Long =
    api.withArgs(PJRT_Buffer_ToHostBuffer_Args_SIZE): a =>
      a.ptr(PJRT_Buffer_ToHostBuffer_Args_src, handle)
      a.ptr(PJRT_Buffer_ToHostBuffer_Args_host_layout, Buffer.rowMajorLayout(a.arena, rank))
      a.ptr(PJRT_Buffer_ToHostBuffer_Args_dst, MemorySegment.NULL)
      api.invoke("PJRT_Buffer_ToHostBuffer", api_PJRT_Buffer_ToHostBuffer, a)
      api.destroyEvent(a.ptr(PJRT_Buffer_ToHostBuffer_Args_event))
      a.long(PJRT_Buffer_ToHostBuffer_Args_dst_size)

  // The copy is asked for in row-major order, as the host keeps arrays: without a layout, PJRT
  // copies the device's own order, which on a TPU needn't be row-major.
  private def startCopy(into: MemorySegment, rank: Int): MemorySegment =
    checkArg(into.isNative, "a buffer can only be copied into native memory, not a heap array")
    val size = hostSize(rank)
    checkArg(into.byteSize == size, s"the buffer has $size bytes, but its destination has ${into.byteSize}")
    api.withArgs(PJRT_Buffer_ToHostBuffer_Args_SIZE): a =>
      a.ptr(PJRT_Buffer_ToHostBuffer_Args_src, handle)
      a.ptr(PJRT_Buffer_ToHostBuffer_Args_host_layout, Buffer.rowMajorLayout(a.arena, rank))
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

  /** A `PJRT_Buffer_MemoryLayout` in `arena` for row-major order with `rank` dimensions: tiled,
    * with minor-to-major order `[rank - 1, …, 0]` (the last dimension the most minor) and no
    * tiles. Row-major is how host tensors, and the bindings' dimensions, are laid out. */
  def rowMajorLayout(arena: Arena, rank: Int): MemorySegment =
    val layout       = arena.allocate(PJRT_Buffer_MemoryLayout_SIZE, 8L)
    val minorToMajor = arena.allocate(8L * math.max(rank, 1), 8L)
    (0 until rank).foreach(k => minorToMajor.setAtIndex(JAVA_LONG, k.toLong, (rank - 1 - k).toLong))
    val tiled = layout.asSlice(PJRT_Buffer_MemoryLayout_tiled, PJRT_Buffer_MemoryLayout_Tiled_SIZE)
    layout.set(JAVA_LONG, 0L, PJRT_Buffer_MemoryLayout_SIZE)
    tiled.set(JAVA_LONG, 0L, PJRT_Buffer_MemoryLayout_Tiled_SIZE)
    tiled.set(ADDRESS, PJRT_Buffer_MemoryLayout_Tiled_minor_to_major, minorToMajor)
    tiled.set(JAVA_LONG, PJRT_Buffer_MemoryLayout_Tiled_minor_to_major_size, rank.toLong)
    tiled.set(ADDRESS, PJRT_Buffer_MemoryLayout_Tiled_tile_dims, MemorySegment.NULL)
    tiled.set(ADDRESS, PJRT_Buffer_MemoryLayout_Tiled_tile_dim_sizes, MemorySegment.NULL)
    tiled.set(JAVA_LONG, PJRT_Buffer_MemoryLayout_Tiled_num_tiles, 0L)
    layout.set(JAVA_INT, PJRT_Buffer_MemoryLayout_type, PJRT_Buffer_MemoryLayout_Type_Tiled)
    layout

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
