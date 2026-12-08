package bmaso.tensoralg

import java.lang.foreign.{MemorySegment, ValueLayout}
import scala.collection.mutable.ArrayBuffer

/** The CPU executor's loops.
  *
  * Kernels work directly on memory and element positions, the same way for every element
  * type, so element values are never boxed. Sources are read through [[ViewTree]]s, so a
  * kernel can read a slice, broadcast, pivot or join of tensors where the elements are,
  * without the view ever being copied. Each source row is split into [[Piece]]s, one per run
  * of elements in one tensor.
  *
  * Most kernels walk their output row by row along its lowest dimension. How a row is
  * filled depends on the source's stride along that dimension (see [[copyRow]]): one bulk
  * copy for stride 1, one element doubled with bulk copies for stride 0, element by element
  * otherwise.
  */
private[tensoralg] object CpuKernels:

  /** Sets every element of `t` to `value`.
    *
    * Precondition: `t` is newly allocated, so all zero. A value whose bytes are all zero then
    * needs no work; any other value is written once and the filled region doubled with bulk
    * copies until the tensor is full.
    */
  def fillAll(t: HostTensor[?], value: Any): Unit =
    val et    = t.elemType
    val elem  = et.byteSize.toLong
    val total = t.layout.byteSize
    val seg   = t.segment
    et.write(seg, 0L, value.asInstanceOf[et.Host])
    val allZero = (0L until elem).forall(k => seg.get(ValueLayout.JAVA_BYTE, k) == 0)
    if !allZero then
      var filled = elem
      while filled < total do
        val n = math.min(filled, total - filled)
        MemorySegment.copy(seg, 0L, seg, filled, n)
        filled += n

  /** Copies a row of `length` elements. Positions and strides are counted in elements. */
  def copyRow(
      src: MemorySegment, srcPos: Long, srcStride: Long,
      dst: MemorySegment, dstPos: Long, dstStride: Long,
      length: Long, elem: Long
  ): Unit =
    if srcStride == 1L && dstStride == 1L then
      MemorySegment.copy(src, srcPos * elem, dst, dstPos * elem, length * elem)
    else if srcStride == 0L && dstStride == 1L then
      MemorySegment.copy(src, srcPos * elem, dst, dstPos * elem, elem)
      var filled = 1L
      while filled < length do
        val n = math.min(filled, length - filled)
        MemorySegment.copy(dst, dstPos * elem, dst, (dstPos + filled) * elem, n * elem)
        filled += n
    else
      var x = 0L
      while x < length do
        MemorySegment.copy(src, (srcPos + x * srcStride) * elem, dst, (dstPos + x * dstStride) * elem, elem)
        x += 1

  /** Calls `f` with every combination of coordinates in `[lo(k), hi(k))`, the first
    * coordinate varying fastest. Calls `f` once when there are no coordinates. */
  private def forEachCoords(lo: Array[Long], hi: Array[Long])(f: Array[Long] => Unit): Unit =
    val n = lo.length
    if (0 until n).forall(k => lo(k) < hi(k)) then
      val coords = lo.clone()
      var done   = false
      while !done do
        f(coords)
        var k     = 0
        var carry = true
        while carry && k < n do
          coords(k) += 1
          if coords(k) == hi(k) then
            coords(k) = lo(k)
            k += 1
          else carry = false
        if carry then done = true

  /** The dimension rows run along for `shape`: its lowest support dimension, or `_X` for a
    * scalar (whose every stride is 0, so a row of length 1 at coordinate 0 is its element). */
  private def rowDimOf(shape: Shape): Dim =
    if shape.support.isEmpty then _X else shape.support(0)

  /** Copies the pieces of a source row into consecutive positions of a destination row. */
  private def copyPieces(
      pieces: ArrayBuffer[Piece],
      dst: MemorySegment, dstPos: Long, dstStride: Long,
      elem: Long
  ): Unit =
    var offset = 0L
    pieces.foreach { p =>
      copyRow(p.segment, p.pos, p.stride, dst, dstPos + offset * dstStride, dstStride, p.length, elem)
      offset += p.length
    }

  /** Copies every element described by `src` into `dst`, which has the same shape.
    *
    * @param memory each root node's memory
    */
  def copyView(src: ViewTree, memory: Expr[?] => MemorySegment, dst: View): Unit =
    val shape  = dst.layout.shape
    val elem   = dst.elemType.byteSize.toLong
    val rowDim = rowDimOf(shape)
    val rowLen = shape(rowDim)
    val others = shape.support.filterNot(_ == rowDim)
    val buf    = ArrayBuffer.empty[Piece]
    forEachCoords(Array.fill(others.length)(0L), Array.tabulate(others.length)(k => shape(others(k)))) { c =>
      var dstPos = dst.layout.base
      var k      = 0
      while k < c.length do
        dstPos += c(k) * dst.layout.strideOf(others(k))
        k += 1
      buf.clear()
      Piece.of(src, memory, rowDim, Coords(others, c), 0L, rowLen, buf)
      copyPieces(buf, dst.segment, dstPos, dst.layout.strideOf(rowDim), elem)
    }

  /** `dst` = `src` translated by `offset`, with `fill` for cells shifted in from outside.
    *
    * Precondition: `dst` is newly allocated, with `src`'s shape and element type.
    */
  def translate(src: ViewTree, memory: Expr[?] => MemorySegment, dst: HostTensor[?], offset: Offset, fill: Any): Unit =
    fillAll(dst, fill)
    val shape = dst.shape
    val elem  = dst.elemType.byteSize.toLong
    val dims  = shape.support
    val n     = dims.length
    val buf   = ArrayBuffer.empty[Piece]

    // A non-zero offset along a dimension of size 1 shifts every element out: all fill.
    val shiftedOutEntirely = offset.support.exists(d => shape(d) == 1L)

    if !shiftedOutEntirely then
      if n == 0 then
        Piece.of(src, memory, _X, Coords.empty, 0L, 1L, buf)
        copyPieces(buf, dst.segment, 0L, 1L, elem)
      else
        val sizes  = Array.tabulate(n)(k => shape(dims(k)))
        val offs   = Array.tabulate(n)(k => offset(dims(k)))
        val dstStr = Array.tabulate(n)(k => dst.layout.stride(dims(k)))
        val others = dims.drop(1)

        // Output coordinates [lo, hi) whose source lies inside `src`, per dimension. Checked
        // for emptiness first, so extreme offsets cannot overflow.
        val empty = (0 until n).exists(k => offs(k) >= sizes(k) || offs(k) <= -sizes(k))
        if !empty then
          val lo = Array.tabulate(n)(k => math.max(0L, offs(k)))
          val hi = Array.tabulate(n)(k => math.min(sizes(k), sizes(k) + offs(k)))
          forEachCoords(lo.tail, hi.tail) { c =>
            var dstPos = lo(0)
            var k      = 0
            while k < c.length do
              dstPos += c(k) * dstStr(k + 1)
              k += 1
            val srcCoords = Coords(others, Array.tabulate(c.length)(k => c(k) - offs(k + 1)))
            buf.clear()
            Piece.of(src, memory, dims(0), srcCoords, lo(0) - offs(0), hi(0) - lo(0), buf)
            copyPieces(buf, dst.segment, dstPos, 1L, elem)
          }

  /** `dst` = `src` repeated along each dimension, out to `dst`'s shape (each of whose sizes is
    * a whole multiple of `src`'s).
    *
    * Copies `src` once into the corner of `dst`, then, for each repeated dimension from the
    * lowest to the highest, doubles the filled region along it with bulk copies. Because every
    * lower dimension is already full at that point, each region being doubled is one
    * contiguous block of `dst`.
    */
  def repeat(src: ViewTree, memory: Expr[?] => MemorySegment, dst: HostTensor[?]): Unit =
    val out  = dst.shape
    val in   = src.shape
    val elem = dst.elemType.byteSize.toLong
    val dims = out.support
    val n    = dims.length
    val dstStr = Array.tabulate(n)(k => dst.layout.stride(dims(k)))

    // 1. the source, once, into the corner
    val corner = View(dst.segment, dst.elemType, new ViewShape(in, 0L, in.support.map(dst.layout.stride)))
    copyView(src, memory, corner)

    // 2. double along each repeated dimension, lowest first
    var k = 0
    while k < n do
      val inSize  = in(dims(k))
      val outSize = out(dims(k))
      if outSize > inSize then
        val block = dstStr(k) // elements in one step along dims(k), all lower dimensions full
        // every combination of the higher dimensions' coordinates, still at the input's size
        forEachCoords(Array.fill(n - k - 1)(0L), Array.tabulate(n - k - 1)(j => in(dims(k + 1 + j)))) { c =>
          var start = 0L
          var j     = 0
          while j < c.length do
            start += c(j) * dstStr(k + 1 + j)
            j += 1
          var filled = inSize * block
          val total  = outSize * block
          while filled < total do
            val m = math.min(filled, total - filled)
            MemorySegment.copy(dst.segment, start * elem, dst.segment, (start + filled) * elem, m * elem)
            filled += m
        }
      k += 1

end CpuKernels
