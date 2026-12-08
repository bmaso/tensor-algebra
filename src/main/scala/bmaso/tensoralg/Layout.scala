package bmaso.tensoralg

/** Where each element of a tensor lives in a dense block of memory.
  *
  * Elements are stored with `_X` varying fastest: the same order as [[Shape.indices]]. Only
  * the dimensions in the shape's support take up space, so `{_X: 10, _P: 4}` is laid out
  * exactly like `{_X: 10, _Y: 4}`, and high dimension numbers cost nothing.
  *
  * Going through the support in ascending order, each dimension's stride (the distance in
  * elements between neighbours along it) is the product of the sizes of the dimensions
  * before it. An element's offset is the sum, over the support, of its coordinate times the
  * stride.
  *
  * A pure value: it does no allocation, so its arithmetic can be checked for shapes far too
  * large to allocate.
  */
private[tensoralg] final class Layout private (val shape: Shape, val elemByteSize: Int):

  /** Number of elements. */
  val elementCount: Long = shape.elementCount

  /** Total size in bytes.
    * @throws ArithmeticException (at construction) if it does not fit in a `Long`
    */
  val byteSize: Long = Math.multiplyExact(elementCount, elemByteSize.toLong)

  private val dims: IArray[Dim] = shape.support

  private val strides: IArray[Long] =
    val out = new Array[Long](dims.length)
    var s = 1L
    var k = 0
    while k < dims.length do
      out(k) = s
      s = s * shape(dims(k)) // cannot overflow: bounded by elementCount
      k += 1
    IArray.unsafeFromArray(out)

  /** Elements between neighbours along `d`; 0 for a dimension outside the support. */
  def stride(d: Dim): Long =
    var k = 0
    var result = 0L
    while k < dims.length do
      if dims(k) == d then result = strides(k)
      k += 1
    result

  /** The position of `i`, counted in elements from the start.
    * @throws IndexOutOfBoundsException if `i` is not contained in the shape
    */
  def elementOffset(i: Index): Long =
    if !shape.contains(i) then throw new IndexOutOfBoundsException(s"$i is outside $shape")
    var off = 0L
    var k = 0
    while k < dims.length do
      off += i(dims(k)) * strides(k)
      k += 1
    off

  /** The position of `i`, counted in bytes from the start.
    * @throws IndexOutOfBoundsException if `i` is not contained in the shape
    */
  def byteOffset(i: Index): Long = elementOffset(i) * elemByteSize

end Layout

private[tensoralg] object Layout:

  /** The layout of `shape` with elements of `elemByteSize` bytes.
    * @throws ArithmeticException if the total size in bytes does not fit in a `Long`
    */
  def apply(shape: Shape, elemByteSize: Int): Layout =
    checkArg(elemByteSize > 0, s"element size must be positive, got $elemByteSize")
    new Layout(shape, elemByteSize)

end Layout
