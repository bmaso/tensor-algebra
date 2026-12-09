package bmaso.tensoralg

import java.lang.foreign.{MemorySegment, ValueLayout}
import scala.collection.mutable.ArrayBuffer

/** The CPU executor's loops.
  *
  * Kernels work directly on memory and element positions, the same way for every element
  * type, so element values are never boxed (except by `cast`, which converts each element
  * through its host value; `reduce`'s arithmetic runs on primitives in [[ReduceLoops]]). Sources are read through [[ViewTree]]s, so a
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

  /** `dst` = `src` reduced with `op` along `dims`.
    *
    * `dst` is treated as a view over `src`'s whole shape, with stride 0 along every reduced
    * dimension, so every source row has a destination row and the reduced dimensions collapse
    * onto it. Source rows are visited in layout order: a row whose reduced coordinates are all
    * 0 is copied into place, and every later row is combined into it. When the row dimension
    * is itself reduced, the row's elements are combined into one destination element in
    * order. Either way, each result element is a left fold of its inputs in layout order.
    *
    * Precondition: `dst` is newly allocated, with `src`'s shape less `dims`.
    */
  def reduce(src: ViewTree, memory: Expr[?] => MemorySegment, dst: HostTensor[?], dims: Set[Dim], op: Reduction): Unit =
    val in     = src.shape
    val kind   = dst.elemType.kind
    val elem   = kind.byteSize.toLong
    val rowDim = rowDimOf(in)
    val rowLen = in(rowDim)
    val others = in.support.filterNot(_ == rowDim)
    def dstStride(d: Dim): Long = if dims.contains(d) || !dst.shape.support.contains(d) then 0L else dst.layout.stride(d)
    val rowStride = dstStride(rowDim)
    val otherStr  = others.map(dstStride)
    val otherRed  = others.map(dims.contains)
    val seg       = dst.segment
    val buf       = ArrayBuffer.empty[Piece]
    forEachCoords(Array.fill(others.length)(0L), Array.tabulate(others.length)(k => in(others(k)))) { c =>
      var dstPos = 0L
      var first  = true
      var k      = 0
      while k < c.length do
        dstPos += c(k) * otherStr(k)
        if otherRed(k) && c(k) != 0L then first = false
        k += 1
      buf.clear()
      Piece.of(src, memory, rowDim, Coords(others, c), 0L, rowLen, buf)
      var offset = 0L // elements of the row done so far
      buf.foreach { p =>
        var pos    = p.pos
        var length = p.length
        if first && rowStride == 0L && offset == 0L then
          // the row folds into one element: its first element starts the fold
          copyRow(p.segment, pos, 0L, seg, dstPos, 0L, 1L, elem)
          pos += p.stride
          length -= 1
          offset += 1
        if length > 0 then
          val at = dstPos + offset * rowStride
          if first && rowStride != 0L then copyRow(p.segment, pos, p.stride, seg, at, rowStride, length, elem)
          else ReduceLoops.combine(kind, op, p.segment, pos, p.stride, seg, at, rowStride, length)
          offset += length
      }
    }

  /** `dst` = each element of `src`, of element type `from`, converted by `convert`.
    *
    * Precondition: `dst` is newly allocated, with `src`'s shape.
    */
  def cast(src: ViewTree, memory: Expr[?] => MemorySegment, from: ElemType[?], dst: HostTensor[?], convert: Any => Any): Unit =
    val shape   = dst.shape
    val to      = dst.elemType
    val inElem  = from.byteSize.toLong
    val outElem = to.byteSize.toLong
    val rowDim  = rowDimOf(shape)
    val rowLen  = shape(rowDim)
    val others  = shape.support.filterNot(_ == rowDim)
    val rowStr  = if shape.support.isEmpty then 0L else dst.layout.stride(rowDim)
    val buf     = ArrayBuffer.empty[Piece]
    forEachCoords(Array.fill(others.length)(0L), Array.tabulate(others.length)(k => shape(others(k)))) { c =>
      var dstPos = 0L
      var k      = 0
      while k < c.length do
        dstPos += c(k) * dst.layout.stride(others(k))
        k += 1
      buf.clear()
      Piece.of(src, memory, rowDim, Coords(others, c), 0L, rowLen, buf)
      buf.foreach { p =>
        var x = 0L
        while x < p.length do
          val v = from.read(p.segment, (p.pos + x * p.stride) * inElem)
          to.write(dst.segment, dstPos * outElem, convert(v).asInstanceOf[to.Host])
          dstPos += rowStr
          x += 1
      }
    }

  /** `dst` = the elements of `table` at the positions given by `indices`, with
    * `outOfBounds` for positions outside the table.
    *
    * The table is one row along `tableDim`, so its pieces are found once; an index is located
    * by binary search over where the pieces start (directly, for the usual single piece).
    * Indices are read from memory as primitive integers, and each element is copied byte for
    * byte, so values are never boxed.
    *
    * Precondition: `dst` is newly allocated, with the indices' shape and the table's element
    * type.
    */
  def gather(
      table: ViewTree,
      tableDim: Option[Dim],
      indices: ViewTree,
      indexKind: ElemKind,
      memory: Expr[?] => MemorySegment,
      dst: HostTensor[?],
      outOfBounds: OutOfBounds[Any]
  ): Unit =
    val et   = dst.elemType
    val elem = et.byteSize.toLong
    val tDim = tableDim.getOrElse(_X)
    val n    = table.shape(tDim)

    val tablePieces = ArrayBuffer.empty[Piece]
    Piece.of(table, memory, tDim, Coords.empty, 0L, n, tablePieces)
    val starts = tablePieces.scanLeft(0L)(_ + _.length).toArray // starts(k) = first index of piece k

    // the fill value's bytes, written once (into a long[], so aligned for any element type)
    val fillSeg = MemorySegment.ofArray(new Array[Long](1))
    outOfBounds match
      case OutOfBounds.Fill(v) => et.write(fillSeg, 0L, v.asInstanceOf[et.Host])
      case OutOfBounds.Clamp   => ()
    val clamp = outOfBounds == OutOfBounds.Clamp

    def readIndex(seg: MemorySegment, pos: Long): Long = indexKind match
      case ElemKind.U8  => (seg.get(ValueLayout.JAVA_BYTE, pos) & 0xff).toLong
      case ElemKind.I32 => seg.get(ValueLayout.JAVA_INT, pos * 4L).toLong
      case _            => seg.get(ValueLayout.JAVA_LONG, pos * 8L)

    def copyEntry(k: Long, dstPos: Long): Unit =
      var p = 0
      if tablePieces.length > 1 then
        // the last piece starting at or before k
        var lo = 0
        var hi = tablePieces.length - 1
        while lo < hi do
          val mid = (lo + hi + 1) >>> 1
          if starts(mid) <= k then lo = mid else hi = mid - 1
        p = lo
      val piece = tablePieces(p)
      MemorySegment.copy(piece.segment, (piece.pos + (k - starts(p)) * piece.stride) * elem, dst.segment, dstPos * elem, elem)

    val shape  = dst.shape
    val rowDim = rowDimOf(shape)
    val rowLen = shape(rowDim)
    val others = shape.support.filterNot(_ == rowDim)
    val rowStr = if shape.support.isEmpty then 0L else dst.layout.stride(rowDim)
    val buf    = ArrayBuffer.empty[Piece]
    forEachCoords(Array.fill(others.length)(0L), Array.tabulate(others.length)(k => shape(others(k)))) { c =>
      var dstPos = 0L
      var k      = 0
      while k < c.length do
        dstPos += c(k) * dst.layout.stride(others(k))
        k += 1
      buf.clear()
      Piece.of(indices, memory, rowDim, Coords(others, c), 0L, rowLen, buf)
      buf.foreach { p =>
        var x = 0L
        while x < p.length do
          val i = readIndex(p.segment, p.pos + x * p.stride)
          if i >= 0L && i < n then copyEntry(i, dstPos)
          else if clamp then copyEntry(if i < 0L then 0L else n - 1, dstPos)
          else MemorySegment.copy(fillSeg, 0L, dst.segment, dstPos * elem, elem)
          dstPos += rowStr
          x += 1
      }
    }

end CpuKernels

/** The element-wise loops of [[CpuKernels.reduce]], one per element kind and reduction, on
  * primitive values: `dst(i) = op(dst(i), src(i))` for `length` elements. Positions and strides
  * are counted in elements. The arithmetic matches [[ElemType]]'s. */
private object ReduceLoops:
  import java.lang.foreign.ValueLayout.{JAVA_BYTE, JAVA_DOUBLE, JAVA_FLOAT, JAVA_INT, JAVA_LONG}

  def combine(
      kind: ElemKind, op: Reduction,
      src: MemorySegment, srcPos: Long, srcStride: Long,
      dst: MemorySegment, dstPos: Long, dstStride: Long,
      length: Long
  ): Unit =
    kind match
      case ElemKind.U8 =>
        op match
          case Reduction.Sum     => u8Loop(src, srcPos, srcStride, dst, dstPos, dstStride, length)(_ + _)
          case Reduction.Product => u8Loop(src, srcPos, srcStride, dst, dstPos, dstStride, length)(_ * _)
          case Reduction.Max     => u8Loop(src, srcPos, srcStride, dst, dstPos, dstStride, length)(math.max(_, _))
          case Reduction.Min     => u8Loop(src, srcPos, srcStride, dst, dstPos, dstStride, length)(math.min(_, _))
      case ElemKind.I32 =>
        op match
          case Reduction.Sum     => i32Loop(src, srcPos, srcStride, dst, dstPos, dstStride, length)(_ + _)
          case Reduction.Product => i32Loop(src, srcPos, srcStride, dst, dstPos, dstStride, length)(_ * _)
          case Reduction.Max     => i32Loop(src, srcPos, srcStride, dst, dstPos, dstStride, length)(math.max(_, _))
          case Reduction.Min     => i32Loop(src, srcPos, srcStride, dst, dstPos, dstStride, length)(math.min(_, _))
      case ElemKind.I64 =>
        op match
          case Reduction.Sum     => i64Loop(src, srcPos, srcStride, dst, dstPos, dstStride, length)(_ + _)
          case Reduction.Product => i64Loop(src, srcPos, srcStride, dst, dstPos, dstStride, length)(_ * _)
          case Reduction.Max     => i64Loop(src, srcPos, srcStride, dst, dstPos, dstStride, length)(math.max(_, _))
          case Reduction.Min     => i64Loop(src, srcPos, srcStride, dst, dstPos, dstStride, length)(math.min(_, _))
      case ElemKind.F32 =>
        op match
          case Reduction.Sum     => f32Loop(src, srcPos, srcStride, dst, dstPos, dstStride, length)(_ + _)
          case Reduction.Product => f32Loop(src, srcPos, srcStride, dst, dstPos, dstStride, length)(_ * _)
          case Reduction.Max     => f32Loop(src, srcPos, srcStride, dst, dstPos, dstStride, length)(java.lang.Math.max(_, _))
          case Reduction.Min     => f32Loop(src, srcPos, srcStride, dst, dstPos, dstStride, length)(java.lang.Math.min(_, _))
      case ElemKind.F64 =>
        op match
          case Reduction.Sum     => f64Loop(src, srcPos, srcStride, dst, dstPos, dstStride, length)(_ + _)
          case Reduction.Product => f64Loop(src, srcPos, srcStride, dst, dstPos, dstStride, length)(_ * _)
          case Reduction.Max     => f64Loop(src, srcPos, srcStride, dst, dstPos, dstStride, length)(java.lang.Math.max(_, _))
          case Reduction.Min     => f64Loop(src, srcPos, srcStride, dst, dstPos, dstStride, length)(java.lang.Math.min(_, _))

  // Each loop is inlined with its function, so the arithmetic runs on unboxed values.

  private inline def u8Loop(src: MemorySegment, sp: Long, ss: Long, dst: MemorySegment, dp: Long, ds: Long, n: Long)(
      inline f: (Int, Int) => Int
  ): Unit =
    var i = 0L
    while i < n do
      val at = dp + i * ds
      val a  = dst.get(JAVA_BYTE, at) & 0xff
      val b  = src.get(JAVA_BYTE, sp + i * ss) & 0xff
      dst.set(JAVA_BYTE, at, f(a, b).toByte) // keeps the low 8 bits: wraps
      i += 1

  private inline def i32Loop(src: MemorySegment, sp: Long, ss: Long, dst: MemorySegment, dp: Long, ds: Long, n: Long)(
      inline f: (Int, Int) => Int
  ): Unit =
    var i = 0L
    while i < n do
      val at = (dp + i * ds) * 4L
      dst.set(JAVA_INT, at, f(dst.get(JAVA_INT, at), src.get(JAVA_INT, (sp + i * ss) * 4L)))
      i += 1

  private inline def i64Loop(src: MemorySegment, sp: Long, ss: Long, dst: MemorySegment, dp: Long, ds: Long, n: Long)(
      inline f: (Long, Long) => Long
  ): Unit =
    var i = 0L
    while i < n do
      val at = (dp + i * ds) * 8L
      dst.set(JAVA_LONG, at, f(dst.get(JAVA_LONG, at), src.get(JAVA_LONG, (sp + i * ss) * 8L)))
      i += 1

  private inline def f32Loop(src: MemorySegment, sp: Long, ss: Long, dst: MemorySegment, dp: Long, ds: Long, n: Long)(
      inline f: (Float, Float) => Float
  ): Unit =
    var i = 0L
    while i < n do
      val at = (dp + i * ds) * 4L
      dst.set(JAVA_FLOAT, at, f(dst.get(JAVA_FLOAT, at), src.get(JAVA_FLOAT, (sp + i * ss) * 4L)))
      i += 1

  private inline def f64Loop(src: MemorySegment, sp: Long, ss: Long, dst: MemorySegment, dp: Long, ds: Long, n: Long)(
      inline f: (Double, Double) => Double
  ): Unit =
    var i = 0L
    while i < n do
      val at = (dp + i * ds) * 8L
      dst.set(JAVA_DOUBLE, at, f(dst.get(JAVA_DOUBLE, at), src.get(JAVA_DOUBLE, (sp + i * ss) * 8L)))
      i += 1

end ReduceLoops
