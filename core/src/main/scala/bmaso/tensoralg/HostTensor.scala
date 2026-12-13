package bmaso.tensoralg

import cats.effect.{Resource, Sync}
import java.lang.foreign.{Arena, MemorySegment}
import scala.reflect.ClassTag

/** A tensor's data in host memory.
  *
  * The memory is off the JVM heap, so a host tensor is not limited to `Int`-sized arrays and
  * adds no garbage-collection work. Elements are stored densely with `_X` varying fastest,
  * the same order as [[Shape.indices]].
  *
  * Host tensors are created and released as cats-effect `Resource`s; see the constructors in
  * the companion object. Using a tensor after its `Resource` has been released throws
  * `IllegalStateException`.
  *
  * {{{
  * HostTensor.tabulate[IO, U8](Shape(_X := 3, _Y := 3))(i => if i(_X) == i(_Y) then 1 else 0)
  *   .use { t =>
  *     IO {
  *       val corner: Int = t(Index.origin)   // 1
  *       t(Index(_X := 1)) = 7
  *       t.toArray                           // Array(1, 7, 0, 0, 1, 0, 0, 0, 1)
  *     }
  *   }
  * }}}
  *
  * Element access is synchronous and not synchronized: concurrent writes from several
  * threads need coordinating by the caller.
  *
  * @param shape    the tensor's shape
  * @param elemType the tensor's element type
  */
final class HostTensor[E] private (
    val shape: Shape,
    private[tensoralg] val segment: MemorySegment,
    private[tensoralg] val layout: Layout,
    val elemType: ElemType[E]
):

  /** Total size of the tensor's data, in bytes. */
  def byteSize: Long = layout.byteSize

  /** Reads the element at `i`.
    * @throws IndexOutOfBoundsException if `i` is not contained in [[shape]]
    * @throws java.lang.IllegalStateException if the tensor has been released
    */
  def apply(using et: ElemType[E])(i: Index): et.Host =
    et.read(segment, layout.byteOffset(i))

  /** Writes `value` at `i`, as in `t(i) = value`.
    * @throws IllegalArgumentException if `value` is not a valid element value (e.g. 256 for `U8`)
    * @throws IndexOutOfBoundsException if `i` is not contained in [[shape]]
    * @throws java.lang.IllegalStateException if the tensor has been released
    */
  def update(using et: ElemType[E])(i: Index, value: et.Host): Unit =
    et.write(segment, layout.byteOffset(i), et.check(value))

  /** Every element, in layout order (`_X` varying fastest).
    * @throws UnsupportedOperationException if there are more elements than a JVM array can hold
    * @throws java.lang.IllegalStateException if the tensor has been released
    */
  def toArray(using et: ElemType[E]): Array[et.Host] =
    val n = layout.elementCount
    if n > HostTensor.MaxArrayLength then
      throw new UnsupportedOperationException(
        s"$this has $n elements, more than a JVM array can hold"
      )
    given ClassTag[et.Host] = et.hostClassTag
    val out  = new Array[et.Host](n.toInt)
    val step = et.byteSize.toLong
    var k    = 0
    while k < out.length do
      out(k) = et.read(segment, k * step)
      k += 1
    out

  /** Whether the tensor's memory is still allocated (its `Resource` has not been released). */
  private[tensoralg] def isAlive: Boolean = segment.scope().isAlive()

  /** Copies every element of `src` into this tensor.
    * @throws IllegalArgumentException if the shapes or element types differ
    */
  private[tensoralg] def copyFrom(src: HostTensor[?]): Unit =
    checkArg(
      shape == src.shape && elemType.kind == src.elemType.kind,
      s"cannot copy $src into $this"
    )
    MemorySegment.copy(src.segment, 0L, segment, 0L, layout.byteSize)

  /** `HostTensor[u8](Shape{_X: 3, _Y: 3})`: element type and shape, not data. */
  override def toString: String = s"HostTensor[${elemType.name}]($shape)"

end HostTensor

/** Making host tensors, each as a `Resource` that allocates its memory when acquired and
  * frees it when released: [[allocate]], [[fill]], [[tabulate]], [[fromArray]] and
  * [[fromBytes]]. */
object HostTensor:

  /** A new tensor holding the values of the constant `c`. */
  private[tensoralg] def fromConst[F[_], E](c: Const[E])(using S: Sync[F]): Resource[F, HostTensor[E]] =
    given ElemType[E] = c.elemType
    allocate[F, E](c.concreteShape).evalTap { t =>
      S.delay {
        val values = c.valuesInLayoutOrder
        val step   = c.elemType.byteSize.toLong
        var k      = 0
        while k < values.length do
          c.elemType.write(t.segment, k * step, values(k).asInstanceOf[c.elemType.Host])
          k += 1
      }
    }

  /** The practical maximum length of a JVM array. */
  private val MaxArrayLength: Long = Int.MaxValue - 8L

  /** A zero-filled tensor of the given shape.
    *
    * The memory is allocated from a shared `Arena` when the `Resource` is acquired and freed
    * when it is released, from whichever thread releases it.
    *
    * @note raises `ArithmeticException` if the size in bytes does not fit in a `Long`
    */
  def allocate[F[_], E](shape: Shape)(using et: ElemType[E], S: Sync[F]): Resource[F, HostTensor[E]] =
    for
      layout <- Resource.eval(S.delay(Layout(shape, et.byteSize)))
      arena  <- Resource.make(S.delay(Arena.ofShared()))(a => S.delay(a.close()))
      seg    <- Resource.eval(S.delay(arena.allocate(layout.byteSize, et.byteSize.toLong)))
    yield new HostTensor(shape, seg, layout, et)

  /** A tensor with every element set to `value`.
    * @note raises `IllegalArgumentException` if `value` is not a valid element value
    */
  def fill[F[_], E](shape: Shape)(using et: ElemType[E], S: Sync[F])(value: et.Host): Resource[F, HostTensor[E]] =
    allocate[F, E](shape).evalTap { t =>
      S.delay {
        val v    = et.check(value)
        val step = et.byteSize.toLong
        var off  = 0L
        while off < t.layout.byteSize do
          et.write(t.segment, off, v)
          off += step
      }
    }

  /** A tensor whose element at each index `i` is `f(i)`.
    *
    * `f` is called once per element, in [[Shape.indices]] order.
    *
    * @note raises `IllegalArgumentException` if `f` returns an invalid element value, and
    *   any exception `f` throws; the memory is released in either case
    */
  def tabulate[F[_], E](shape: Shape)(using et: ElemType[E], S: Sync[F])(f: Index => et.Host): Resource[F, HostTensor[E]] =
    allocate[F, E](shape).evalTap { t =>
      S.delay {
        val step = et.byteSize.toLong
        var off  = 0L
        val it   = shape.indices
        while it.hasNext do
          et.write(t.segment, off, et.check(f(it.next())))
          off += step
      }
    }

  /** Bulk access to `U8` tensors. */
  extension (t: HostTensor[U8])

    /** Every element of a `U8` tensor as one byte (0 to 255 read back as `b & 0xff`), in
      * layout order, copied in bulk. For large grids this takes a quarter of the memory of
      * `toArray`, whose elements are `Int`s.
      * @throws UnsupportedOperationException if there are more elements than a JVM array can hold
      * @throws java.lang.IllegalStateException if the tensor has been released
      */
    def toBytes: Array[Byte] =
      val n = t.layout.byteSize
      if n > MaxArrayLength then
        throw new UnsupportedOperationException(s"$t has $n elements, more than a JVM array can hold")
      val out = new Array[Byte](n.toInt)
      MemorySegment.copy(t.segment, 0L, MemorySegment.ofArray(out), 0L, n)
      out

  end extension

  /** A `U8` tensor holding `bytes`, given in layout order (`_X` varying fastest) and copied in
    * bulk. Each byte is one element, `b & 0xff`, so every byte is a valid value.
    * @note raises `IllegalArgumentException` if `bytes` does not have exactly
    *   `shape.elementCount` elements
    */
  def fromBytes[F[_]](shape: Shape)(bytes: Array[Byte])(using S: Sync[F]): Resource[F, HostTensor[U8]] =
    Resource.eval(S.delay {
      checkArg(
        bytes.length.toLong == shape.elementCount,
        s"fromBytes needs ${shape.elementCount} bytes for ${shape.toExpr.render}, got ${bytes.length}"
      )
    }).flatMap(_ => allocate[F, U8](shape)).evalTap { t =>
      S.delay(MemorySegment.copy(MemorySegment.ofArray(bytes), 0L, t.segment, 0L, bytes.length.toLong))
    }

  /** A tensor holding `values`, given in layout order (`_X` varying fastest).
    * @note raises `IllegalArgumentException` if `values` does not have exactly
    *   `shape.elementCount` elements, or holds an invalid element value
    */
  def fromArray[F[_], E](shape: Shape)(using et: ElemType[E], S: Sync[F])(values: Array[et.Host]): Resource[F, HostTensor[E]] =
    Resource.eval(S.delay {
      checkArg(
        values.length.toLong == shape.elementCount,
        s"$shape has ${shape.elementCount} elements, but ${values.length} values were given"
      )
    }).flatMap(_ => allocate[F, E](shape)).evalTap { t =>
      S.delay {
        val step = et.byteSize.toLong
        var k    = 0
        while k < values.length do
          et.write(t.segment, k * step, et.check(values(k)))
          k += 1
      }
    }

end HostTensor
