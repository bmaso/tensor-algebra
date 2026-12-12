package bmaso.tensoralg.pjrt

import java.lang.foreign.{Arena, FunctionDescriptor, Linker, MemorySegment, SymbolLookup}
import java.lang.foreign.ValueLayout.{ADDRESS, JAVA_BYTE, JAVA_INT, JAVA_LONG}
import java.lang.invoke.MethodHandle
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Path}
import java.util.concurrent.ConcurrentHashMap

import Layout.*

/** A PJRT C API version. */
private[pjrt] final case class ApiVersion(major: Int, minor: Int):
  override def toString: String = s"$major.$minor"

/** The arguments struct of one PJRT call, and the confined arena it and its inputs live in.
  *
  * Every PJRT function takes a pointer to such a struct. It starts with `struct_size`, already
  * set, and `extension_start`, left null; the function reads its inputs from it and writes its
  * outputs back into it.
  */
private[pjrt] final class Args(val segment: MemorySegment, val arena: Arena):

  def ptr(offset: Long): MemorySegment             = segment.get(ADDRESS, offset)
  def ptr(offset: Long, value: MemorySegment): Unit = segment.set(ADDRESS, offset, value)
  def long(offset: Long): Long                     = segment.get(JAVA_LONG, offset)
  def long(offset: Long, value: Long): Unit        = segment.set(JAVA_LONG, offset, value)
  def int(offset: Long): Int                       = segment.get(JAVA_INT, offset)
  def int(offset: Long, value: Int): Unit          = segment.set(JAVA_INT, offset, value)

  /** The string at the pointer stored at `ptrOffset`, of the length stored at `sizeOffset`. */
  def string(ptrOffset: Long, sizeOffset: Long): String = Api.readString(ptr(ptrOffset), long(sizeOffset))

  /** A copy of `bytes` in this call's arena. */
  def bytes(bytes: Array[Byte]): MemorySegment = arena.allocateFrom(JAVA_BYTE, bytes*)

  /** A nested struct of `size` bytes in this call's arena, with its `struct_size` set. */
  def struct(size: Long): MemorySegment = Api.struct(arena, size)

  /** An array of `pointers` in this call's arena. */
  def pointers(pointers: Seq[MemorySegment]): MemorySegment =
    val array = arena.allocate(ADDRESS, math.max(pointers.size, 1).toLong)
    pointers.zipWithIndex.foreach((p, k) => array.setAtIndex(ADDRESS, k.toLong, p))
    array

end Args

/** A loaded plugin's `PJRT_Api` table, and the calls made through it.
  *
  * Calls are synchronous: each one runs to completion on the calling thread, so its arguments
  * live in a confined arena that is closed when it returns. Memory that must outlive a call, such
  * as the destination of a copy that completes later, belongs to the caller.
  */
private[pjrt] final class Api private (val path: Path, val table: MemorySegment):

  private val linker  = Linker.nativeLinker()
  private val handles = new ConcurrentHashMap[java.lang.Long, MethodHandle]()

  val version: ApiVersion =
    ApiVersion(
      table.get(JAVA_INT, PJRT_Api_pjrt_api_version + PJRT_Api_Version_major_version),
      table.get(JAVA_INT, PJRT_Api_pjrt_api_version + PJRT_Api_Version_minor_version)
    )

  /** The functions the bindings call that this plugin's table lacks. `PJRT_Plugin_Initialize`
    * is optional, since plugins that need no initialization may leave it out. */
  def missingFunctions: List[String] =
    apiFunctions.collect { case (name, offset) if name != "PJRT_Plugin_Initialize" && !has(offset) => name }

  /** Whether the table reaches `offset` and holds a function pointer there. */
  def has(offset: Long): Boolean =
    offset + ADDRESS.byteSize <= table.byteSize && table.get(ADDRESS, offset).address != 0L

  private def function(offset: Long, descriptor: FunctionDescriptor): MethodHandle =
    linker.downcallHandle(table.get(ADDRESS, offset), descriptor)

  // Error_Message and Error_Destroy return nothing; every other function returns a PJRT_Error*.
  private lazy val errorMessage = function(api_PJRT_Error_Message, FunctionDescriptor.ofVoid(ADDRESS))
  private lazy val errorDestroy = function(api_PJRT_Error_Destroy, FunctionDescriptor.ofVoid(ADDRESS))
  private val returnsError      = FunctionDescriptor.of(ADDRESS, ADDRESS)

  private def handle(offset: Long): MethodHandle =
    handles.computeIfAbsent(offset, _ => function(offset, returnsError))

  /** Runs `body` with a fresh arguments struct of `size` bytes, in a confined arena closed when
    * `body` returns. `body` fills in the inputs, calls `invoke`, and reads the outputs. */
  def withArgs[A](size: Long)(body: Args => A): A =
    val arena = Arena.ofConfined()
    try body(Args(Api.struct(arena, size), arena))
    finally arena.close()

  /** Calls the function at `offset` in the table with `args`.
    *
    * @throws PjrtException if it returns an error, which is freed
    */
  def invoke(function: String, offset: Long, args: Args): Unit =
    val error = handle(offset).invokeWithArguments(args.segment).asInstanceOf[MemorySegment]
    if error.address != 0L then throw toException(function, error)

  /** The exception describing `error`, which is freed. Safe to call on any thread. */
  def toException(function: String, error: MemorySegment): PjrtException =
    val arena = Arena.ofConfined()
    try
      val m = Api.struct(arena, PJRT_Error_Message_Args_SIZE)
      m.set(ADDRESS, PJRT_Error_Message_Args_error, error)
      errorMessage.invokeWithArguments(m)
      val message =
        Api.readString(m.get(ADDRESS, PJRT_Error_Message_Args_message), m.get(JAVA_LONG, PJRT_Error_Message_Args_message_size))

      val c = Api.struct(arena, PJRT_Error_GetCode_Args_SIZE)
      c.set(ADDRESS, PJRT_Error_GetCode_Args_error, error)
      val codeError = handle(api_PJRT_Error_GetCode).invokeWithArguments(c).asInstanceOf[MemorySegment]
      val code =
        if codeError.address == 0L then ErrorCode.fromCode(c.get(JAVA_INT, PJRT_Error_GetCode_Args_code))
        else
          destroyError(codeError)
          ErrorCode.Unknown
      PjrtException(function, code, message)
    finally
      try destroyError(error)
      finally arena.close()

  private def destroyError(error: MemorySegment): Unit =
    val arena = Arena.ofConfined()
    try
      val d = Api.struct(arena, PJRT_Error_Destroy_Args_SIZE)
      d.set(ADDRESS, PJRT_Error_Destroy_Args_error, error)
      errorDestroy.invokeWithArguments(d)
    finally arena.close()

  /** Destroys `event`, if there is one. */
  def destroyEvent(event: MemorySegment): Unit =
    if event.address != 0L then
      withArgs(PJRT_Event_Destroy_Args_SIZE): a =>
        a.ptr(PJRT_Event_Destroy_Args_event, event)
        invoke("PJRT_Event_Destroy", api_PJRT_Event_Destroy, a)

  /** Waiting for this plugin's events. */
  val events: Events = Events(this)

end Api

private[pjrt] object Api:

  // A plugin library is loaded at most once per path and never unloaded: it keeps threads of its
  // own, and unloading it under them would crash the JVM.
  private val loaded = new ConcurrentHashMap[Path, Api]()

  /** The API table of the plugin at `path`, loading the plugin if this is the first time.
    *
    * @throws IllegalArgumentException if there is no plugin at `path`, or it can't be used
    */
  def load(path: Path): Api =
    loaded.computeIfAbsent(path.toAbsolutePath.normalize, p => open(p))

  private def open(path: Path): Api =
    if !Files.isRegularFile(path) then throw IllegalArgumentException(s"there is no PJRT plugin at $path")
    val lookup =
      try SymbolLookup.libraryLookup(path, Arena.global())
      catch
        case e: IllegalArgumentException =>
          throw IllegalArgumentException(s"$path can't be loaded as a native library: ${e.getMessage}", e)
    val getApi = lookup.find("GetPjrtApi").orElseThrow(() =>
      IllegalArgumentException(s"$path is not a PJRT plugin: it has no GetPjrtApi function"))
    val pointer = Linker.nativeLinker()
      .downcallHandle(getApi, FunctionDescriptor.of(ADDRESS))
      .invokeWithArguments()
      .asInstanceOf[MemorySegment]
    if pointer.address == 0L then throw IllegalArgumentException(s"the PJRT plugin at $path returned no API table")
    val size = pointer.reinterpret(8).get(JAVA_LONG, 0)
    if size < PJRT_Api_pjrt_api_version + PJRT_Api_Version_minor_version + 4 then
      throw IllegalArgumentException(s"the PJRT plugin at $path has an API table of only $size bytes")
    val api   = new Api(path, pointer.reinterpret(size))
    val built = ApiVersion(apiMajor, apiMinor)
    if api.version.major != apiMajor then
      throw IllegalArgumentException(
        s"the PJRT plugin at $path has PJRT C API version ${api.version}, but tensor-algebra needs " +
          s"major version $apiMajor (it was built against $built)")
    val missing = api.missingFunctions
    if missing.nonEmpty then
      throw IllegalArgumentException(
        s"the PJRT plugin at $path (PJRT C API ${api.version}) lacks functions tensor-algebra needs: " +
          s"${missing.mkString(", ")} (tensor-algebra was built against $built)")
    if api.has(api_PJRT_Plugin_Initialize) then
      api.withArgs(PJRT_Plugin_Initialize_Args_SIZE)(a => api.invoke("PJRT_Plugin_Initialize", api_PJRT_Plugin_Initialize, a))
    api

  /** A zeroed struct of `size` bytes in `arena`, with its `struct_size` set. */
  def struct(arena: Arena, size: Long): MemorySegment =
    val s = arena.allocate(size, 8)
    s.set(JAVA_LONG, 0, size)
    s

  /** A copy of the `size` bytes of UTF-8 text at `pointer`. */
  def readString(pointer: MemorySegment, size: Long): String =
    if size == 0L || pointer.address == 0L then ""
    else String(pointer.reinterpret(size).toArray(JAVA_BYTE), UTF_8)

end Api
