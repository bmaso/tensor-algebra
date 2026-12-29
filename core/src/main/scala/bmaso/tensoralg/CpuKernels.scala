package bmaso.tensoralg

import java.lang.foreign.MemorySegment
import scala.collection.mutable.ArrayBuffer

/** The CPU executor's loops.
  *
  * Kernels work directly on memory and element positions, the same way for every element
  * type, so element values are never boxed (except by `cast`, which converts each element
  * through its host value; `reduce`'s arithmetic runs on primitives in [[ReduceLoops]]).
  *
  * Sources are read through [[ViewTree]]s, so a kernel reads a slice, broadcast, pivot, join,
  * translate or repeat of tensors where the elements are, without the view ever being
  * copied. Each source row is split into [[Piece]]s, one per run of elements in one tensor;
  * a run of a translate's fill value is a piece with stride 0 over a single stored element.
  *
  * Each kernel returns a [[Job]] that walks its output row by row along the output's lowest
  * dimension; the executor runs a job in chunks of rows, so chunk boundaries never change a
  * result. How a row is copied depends on the source's stride along that dimension (see
  * [[copyRow]]): one bulk copy for stride 1, one element doubled with bulk copies for stride
  * 0, element by element otherwise.
  */
private[tensoralg] object CpuKernels:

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

  /** The rows of a shape: runs along its lowest dimension (`rowDim`, `rowLen` long), one for
    * each combination of coordinates in its other dimensions (`others`, sizes `sizes`), in
    * layout order. A scalar is one row of length 1 along `_X`. */
  private final class Rows(shape: Shape):
    val rowDim: Dim          = rowDimOf(shape)
    val rowLen: Long         = shape(rowDim)
    val others: IArray[Dim]  = shape.support.filterNot(_ == rowDim)
    val sizes: Array[Long]   = Array.tabulate(others.length)(k => shape(others(k)))
    val count: Long          = sizes.product

  /** Calls `f` with the coordinates (along `Rows.others`) of rows `from` until `until`, in
    * layout order: the first coordinate varies fastest. */
  private def forEachRow(sizes: Array[Long], from: Long, until: Long)(f: Array[Long] => Unit): Unit =
    val n = sizes.length
    val c = new Array[Long](n)
    var r = from
    var k = 0
    while k < n do
      c(k) = r % sizes(k)
      r /= sizes(k)
      k += 1
    var row = from
    while row < until do
      f(c)
      row += 1
      var j     = 0
      var carry = true
      while carry && j < n do
        c(j) += 1
        if c(j) == sizes(j) then
          c(j) = 0L
          j += 1
        else carry = false

  /** Calls `f` with every combination of coordinates below `sizes`, the first varying
    * fastest, and whether it is the first combination. Calls `f` once when there are none. */
  private def forEachCombination(sizes: Array[Long])(f: (Array[Long], Boolean) => Unit): Unit =
    val total = sizes.product
    var first = true
    forEachRow(sizes, 0L, total) { c =>
      f(c, first)
      first = false
    }

  /** The lowest support dimension of `shape`, or `_X` for a scalar (whose every stride is 0, so
    * a row of length 1 at coordinate 0 is its element). */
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

  /** Coordinates along `dims` (in that order) from several arrays, concatenated. */
  private def coordsOf(dims: IArray[Dim], parts: Array[Long]*): Coords =
    Coords(dims, parts.flatten.toArray)

  /** Copies every element described by `src` into `dst`, which has the same shape. */
  def copyView(src: ViewTree, memory: Memory, dst: View): Job =
    val rows      = new Rows(dst.layout.shape)
    val elem      = dst.elemType.byteSize.toLong
    val otherStr  = rows.others.map(dst.layout.strideOf)
    val rowStride = dst.layout.strideOf(rows.rowDim)
    val buf       = ArrayBuffer.empty[Piece]
    Job(rows.count, rows.rowLen) { (from, until) =>
      forEachRow(rows.sizes, from, until) { c =>
        var dstPos = dst.layout.base
        var k      = 0
        while k < c.length do
          dstPos += c(k) * otherStr(k)
          k += 1
        buf.clear()
        Piece.of(src, memory, rows.rowDim, Coords(rows.others, c), 0L, rows.rowLen, buf)
        copyPieces(buf, dst.segment, dstPos, rowStride, elem)
      }
    }

  /** `dst` = `src` reduced with `op` along `dims`.
    *
    * The job walks the *output* row by row. Each output element combines its inputs as a left
    * fold in layout order (the lowest reduced dimension fastest):
    *
    *  - When the source's row dimension is kept, it is also the output's. For each output
    *    row, the matching source row of every combination of reduced coordinates is combined
    *    into it in turn (the first is copied), so the output row stays in cache.
    *  - When the source's row dimension is reduced, each output element folds the source rows
    *    of every combination of the other reduced coordinates in turn, element by element.
    *
    * Precondition: `dst` is newly allocated, with `src`'s shape less `dims`.
    */
  def reduce(src: ViewTree, memory: Memory, dst: HostTensor[?], dims: Set[Dim], op: Reduction): Job =
    val in      = src.shape
    val kind    = dst.elemType.kind
    val elem    = kind.byteSize.toLong
    val inRow   = rowDimOf(in)
    val out     = new Rows(dst.shape)
    val outStr  = out.others.map(dst.layout.stride)
    val reduced = in.support.filter(d => dims.contains(d) && d != inRow) // in layout order
    val redSize = Array.tabulate(reduced.length)(k => in(reduced(k)))
    val buf     = ArrayBuffer.empty[Piece]
    val seg     = dst.segment

    if !dims.contains(inRow) then
      // the row dimension is kept: out.rowDim == inRow, and out's rows are dense (stride 1)
      val dimsIn = out.others ++ reduced
      Job(out.count, out.rowLen * redSize.product) { (from, until) =>
        forEachRow(out.sizes, from, until) { c =>
          var dstPos = 0L
          var k      = 0
          while k < c.length do
            dstPos += c(k) * outStr(k)
            k += 1
          forEachCombination(redSize) { (r, first) =>
            buf.clear()
            Piece.of(src, memory, inRow, coordsOf(dimsIn, c, r), 0L, out.rowLen, buf)
            var offset = 0L
            buf.foreach { p =>
              if first then copyRow(p.segment, p.pos, p.stride, seg, dstPos + offset, 1L, p.length, elem)
              else ReduceLoops.combine(kind, op, p.segment, p.pos, p.stride, seg, dstPos + offset, 1L, p.length)
              offset += p.length
            }
          }
        }
      }
    else
      // the row dimension is reduced: each output element folds whole source rows
      val inRowLen = in(inRow)
      val outRowStr = if dst.shape.support.isEmpty then 0L else dst.layout.stride(out.rowDim)
      val outRowIn  = !dims.contains(out.rowDim) && out.rowDim != inRow // the output's row dim, if real
      val dimsIn    = if outRowIn then (out.others :+ out.rowDim) ++ reduced else out.others ++ reduced
      Job(out.count, out.rowLen * inRowLen * redSize.product) { (from, until) =>
        forEachRow(out.sizes, from, until) { c =>
          var rowPos = 0L
          var k      = 0
          while k < c.length do
            rowPos += c(k) * outStr(k)
            k += 1
          var x = 0L
          while x < out.rowLen do
            val dstPos = rowPos + x * outRowStr
            val xs     = if outRowIn then Array(x) else Array.emptyLongArray
            forEachCombination(redSize) { (r, first) =>
              buf.clear()
              Piece.of(src, memory, inRow, coordsOf(dimsIn, c, xs, r), 0L, inRowLen, buf)
              var started = !first
              buf.foreach { p =>
                var pos    = p.pos
                var length = p.length
                if !started then
                  // the fold's first element
                  copyRow(p.segment, pos, 0L, seg, dstPos, 0L, 1L, elem)
                  pos += p.stride
                  length -= 1
                  started = true
                if length > 0 then ReduceLoops.combine(kind, op, p.segment, pos, p.stride, seg, dstPos, 0L, length)
              }
            }
            x += 1
        }
      }

  /** `dst` = the weighted sum of `terms`, each a view of `dst`'s shape: for each element,
    * `w(0)·t(0)`, then `+ w(j)·t(j)` for each later term in turn, in the element type, which
    * is a left fold over the terms, as `crossCorrelate`'s expansion computes it. The weights
    * are `kernel`'s elements in layout order, one per term, read when the job is made.
    *
    * Precondition: `dst` is newly allocated, with each term's shape; `kernel` has as many
    * elements as there are terms.
    */
  def weightedSum(terms: List[ViewTree], kernel: ViewTree, memory: Memory, dst: HostTensor[?]): Job =
    val kind    = dst.elemType.kind
    val weights = elementsOf(kernel, memory, kind)
    val rows    = new Rows(dst.shape)
    val rowStr  = if dst.shape.support.isEmpty then 0L else dst.layout.stride(rows.rowDim)
    val others  = rows.others.map(dst.layout.stride)
    val trees   = terms.toArray
    val buf     = ArrayBuffer.empty[Piece]
    val seg     = dst.segment
    Job(rows.count, rows.rowLen * trees.length) { (from, until) =>
      forEachRow(rows.sizes, from, until) { c =>
        var dstPos = 0L
        var k      = 0
        while k < c.length do
          dstPos += c(k) * others(k)
          k += 1
        var j = 0
        while j < trees.length do
          buf.clear()
          Piece.of(trees(j), memory, rows.rowDim, Coords(rows.others, c), 0L, rows.rowLen, buf)
          var offset = 0L
          buf.foreach { p =>
            WeightedLoops.add(kind, j == 0, weights, j, p.segment, p.pos, p.stride, seg, dstPos + offset * rowStr, rowStr, p.length)
            offset += p.length
          }
          j += 1
      }
    }

  /** The elements of `tree` in layout order, as primitives: an `Array[Float]` for `F32`, an
    * `Array[Double]` for `F64`, an `Array[Long]` for `I64` and an `Array[Int]` otherwise. */
  private def elementsOf(tree: ViewTree, memory: Memory, kind: ElemKind): AnyRef =
    val shape = tree.shape
    val n     = shape.elementCount.toInt
    val rows  = new Rows(shape)
    val buf   = ArrayBuffer.empty[Piece]
    val out: AnyRef = kind match
      case ElemKind.F32 => new Array[Float](n)
      case ElemKind.F64 => new Array[Double](n)
      case ElemKind.I64 => new Array[Long](n)
      case _            => new Array[Int](n)
    var at = 0
    forEachRow(rows.sizes, 0L, rows.count) { c =>
      buf.clear()
      Piece.of(tree, memory, rows.rowDim, Coords(rows.others, c), 0L, rows.rowLen, buf)
      buf.foreach { p =>
        var x = 0L
        while x < p.length do
          WeightedLoops.read(kind, p.segment, p.pos + x * p.stride, out, at)
          at += 1
          x += 1
      }
    }
    out

  /** `dst` = whether `a op b` holds for each pair of elements, as `Bool` bytes 0 and 1. `a`
    * and `b` have element type `et`.
    *
    * Precondition: `dst` is newly allocated, with the operands' shape.
    */
  def compare(a: ViewTree, b: ViewTree, memory: Memory, et: ElemType[?], op: Comparison, dst: HostTensor[?]): Job =
    val kind = et.kind
    elementwise(List(a, b), memory, dst, dst.shape) { (cs, x, n, dstPos, dstStride, _) =>
      CompareLoops.run(
        kind, op,
        cs(0).segment, cs(0).pos(x), cs(0).stride,
        cs(1).segment, cs(1).pos(x), cs(1).stride,
        dst.segment, dstPos, dstStride, n
      )
    }

  /** `dst` = `onTrue`'s element where `p`'s is true, `onFalse`'s where it is false.
    *
    * Precondition: `dst` is newly allocated, with the operands' shape.
    */
  def select(p: ViewTree, onTrue: ViewTree, onFalse: ViewTree, memory: Memory, dst: HostTensor[?]): Job =
    val elem = dst.elemType.byteSize
    elementwise(List(p, onTrue, onFalse), memory, dst, dst.shape) { (cs, x, n, dstPos, dstStride, _) =>
      SelectLoops.run(
        elem,
        cs(0).segment, cs(0).pos(x), cs(0).stride,
        cs(1).segment, cs(1).pos(x), cs(1).stride,
        cs(2).segment, cs(2).pos(x), cs(2).stride,
        dst.segment, dstPos, dstStride, n
      )
    }

  /** `dst` = `evaluator`'s formula of the elements at the same index of `sources`, the
    * operands in order (a scalar operand as a broadcast view of the result's shape).
    *
    * Precondition: `dst` is newly allocated, with the result's shape and element type.
    */
  def map(sources: List[ViewTree], memory: Memory, evaluator: MapEvaluator, dst: HostTensor[?], result: Shape): Job =
    val instance  = evaluator.instance()
    val segments  = new Array[MemorySegment](sources.size)
    val positions = new Array[Long](sources.size)
    val strides   = new Array[Long](sources.size)
    val iterated  = Shape(dst.shape.support.toList.filterNot(result.support.contains).map(d => d := dst.shape(d))*)
    val rows      = new Rows(iterated)
    // each result's offset in `dst`, from the element of the iterated shape it is computed at
    val offsets   = result.indices.map(i => result.support.iterator.map(d => i(d) * dst.layout.stride(d)).sum).toArray
    elementwise(sources, memory, dst, iterated) { (cs, x, n, dstPos, dstStride, coords) =>
      var k = 0
      while k < cs.length do
        segments(k) = cs(k).segment
        positions(k) = cs(k).pos(x)
        strides(k) = cs(k).stride
        k += 1
      instance.run(segments, positions, strides, n, dst.segment, dstPos, dstStride, offsets, rows.rowDim, x, rows.others, coords)
    }

  /** A job computing each element of `dst` from the elements at the same index of `sources`,
    * a run at a time: `run(cursors, x, n, dstPos, dstStride, coords)` computes elements `x` until
    * `x + n` of the current row, which lie in one piece of every source (each cursor's
    * `segment`, `pos(x)` and `stride`), writing them to `dst` from position `dstPos`;
    * `coords` are the row's coordinates along the dimensions other than the row's. */
  private def elementwise(sources: List[ViewTree], memory: Memory, dst: HostTensor[?], iterated: Shape)(
      run: (Array[RowCursor], Long, Long, Long, Long, Array[Long]) => Unit
  ): Job =
    val rows     = new Rows(iterated)
    val rowStr   = if iterated.support.isEmpty then 0L else dst.layout.stride(rows.rowDim)
    val otherStr = rows.others.map(dst.layout.stride)
    val trees    = sources.toArray
    val cursors  = trees.map(_ => new RowCursor(ArrayBuffer.empty[Piece]))
    Job(rows.count, rows.rowLen * sources.size) { (from0, until) =>
      forEachRow(rows.sizes, from0, until) { c =>
        var dstPos = 0L
        var k      = 0
        while k < c.length do
          dstPos += c(k) * otherStr(k)
          k += 1
        k = 0
        while k < trees.length do
          cursors(k).pieces.clear()
          Piece.of(trees(k), memory, rows.rowDim, Coords(rows.others, c), 0L, rows.rowLen, cursors(k).pieces)
          cursors(k).reset()
          k += 1
        var x = 0L
        while x < rows.rowLen do
          var n = rows.rowLen - x
          k = 0
          while k < cursors.length do
            cursors(k).seek(x)
            n = math.min(n, cursors(k).remaining(x))
            k += 1
          run(cursors, x, n, dstPos, rowStr, c)
          dstPos += n * rowStr
          x += n
      }
    }

  /** `dst` = each element of `src`, of element type `from`, converted by `convert`.
    *
    * Precondition: `dst` is newly allocated, with `src`'s shape.
    */
  def cast(src: ViewTree, memory: Memory, from: ElemType[?], dst: HostTensor[?], convert: Any => Any): Job =
    val rows    = new Rows(dst.shape)
    val to      = dst.elemType
    val inElem  = from.byteSize.toLong
    val outElem = to.byteSize.toLong
    val rowStr  = if dst.shape.support.isEmpty then 0L else dst.layout.stride(rows.rowDim)
    val otherStr = rows.others.map(dst.layout.stride)
    val buf     = ArrayBuffer.empty[Piece]
    Job(rows.count, rows.rowLen) { (from0, until) =>
      forEachRow(rows.sizes, from0, until) { c =>
        var dstPos = 0L
        var k      = 0
        while k < c.length do
          dstPos += c(k) * otherStr(k)
          k += 1
        buf.clear()
        Piece.of(src, memory, rows.rowDim, Coords(rows.others, c), 0L, rows.rowLen, buf)
        buf.foreach { p =>
          var x = 0L
          while x < p.length do
            val v = from.read(p.segment, (p.pos + x * p.stride) * inElem)
            to.write(dst.segment, dstPos * outElem, convert(v).asInstanceOf[to.Host])
            dstPos += rowStr
            x += 1
        }
      }
    }

  /** `dst` = the elements of `table` at the positions given by `indices`, with
    * `outOfBounds` for positions outside the table.
    *
    * The table is one row along `tableDim`, so its pieces are found once; an index is located
    * by binary search over where the pieces start (directly, for the usual single piece).
    * Indices and elements are read and written as primitives (see [[GatherLoops]]).
    *
    * Precondition: `dst` is newly allocated, with the indices' shape and the table's element
    * type.
    */
  def gather(
      table: ViewTree,
      tableDim: Option[Dim],
      indices: ViewTree,
      indexKind: ElemKind,
      memory: Memory,
      dst: HostTensor[?],
      outOfBounds: OutOfBounds[Any]
  ): Job =
    val tDim        = tableDim.getOrElse(_X)
    val tablePieces = ArrayBuffer.empty[Piece]
    Piece.of(table, memory, tDim, Coords.empty, 0L, table.shape(tDim), tablePieces)
    val lookup = new TableLookup(tablePieces, table.shape(tDim), outOfBounds)
    val kind   = dst.elemType.kind
    val rows   = new Rows(dst.shape)
    val rowStr = if dst.shape.support.isEmpty then 0L else dst.layout.stride(rows.rowDim)
    val otherStr = rows.others.map(dst.layout.stride)
    val buf    = ArrayBuffer.empty[Piece]
    Job(rows.count, rows.rowLen) { (from, until) =>
      forEachRow(rows.sizes, from, until) { c =>
        var dstPos = 0L
        var k      = 0
        while k < c.length do
          dstPos += c(k) * otherStr(k)
          k += 1
        buf.clear()
        Piece.of(indices, memory, rows.rowDim, Coords(rows.others, c), 0L, rows.rowLen, buf)
        buf.foreach { p =>
          GatherLoops.run(kind, indexKind, lookup, p.segment, p.pos, p.stride, dst.segment, dstPos, rowStr, p.length)
          dstPos += p.length * rowStr
        }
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
      // Bool is stored as bytes 0 and 1, so its Max and Min (any and all) are U8's; it has no
      // Sum or Product (rejected when the node is built)
      case ElemKind.U8 | ElemKind.Bool =>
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

/** Walks a row's pieces in order: `seek(x)` moves to the piece holding element `x` of the row
  * (`x` never decreasing between resets), whose segment and element position `pos(x)` give. */
private final class RowCursor(val pieces: ArrayBuffer[Piece]):
  private var k     = 0
  private var start = 0L

  def reset(): Unit =
    k = 0
    start = 0L

  def seek(x: Long): Unit =
    while x >= start + pieces(k).length do
      start += pieces(k).length
      k += 1

  def segment: MemorySegment = pieces(k).segment

  def pos(x: Long): Long = pieces(k).pos + (x - start) * pieces(k).stride

  /** The current piece's stride, in elements. */
  def stride: Long = pieces(k).stride

  /** How many elements of the current piece there are from element `x` of the row on. */
  def remaining(x: Long): Long = start + pieces(k).length - x

end RowCursor

/** The loops of [[CpuKernels.compare]], one per element kind, on primitive values. The
  * comparison is decided by the order of the two values (less, equal, greater, or unordered
  * for a NaN), so each loop has no branch on the operator. Positions and strides are counted
  * in elements; the output is `Bool` bytes. */
private object CompareLoops:
  import java.lang.foreign.ValueLayout.{JAVA_BYTE, JAVA_DOUBLE, JAVA_FLOAT, JAVA_INT, JAVA_LONG}

  def run(
      kind: ElemKind, op: Comparison,
      a: MemorySegment, ap: Long, as: Long,
      b: MemorySegment, bp: Long, bs: Long,
      dst: MemorySegment, dp: Long, ds: Long,
      n: Long
  ): Unit =
    // whether op holds when a is less than, equal to, greater than, or unordered with b
    val lt = op == Comparison.Lt || op == Comparison.Le || op == Comparison.Ne
    val eq = op == Comparison.Eq || op == Comparison.Le || op == Comparison.Ge
    val gt = op == Comparison.Gt || op == Comparison.Ge || op == Comparison.Ne
    val un = op == Comparison.Ne
    kind match
      case ElemKind.U8 | ElemKind.Bool =>
        loop(dst, dp, ds, n) { i =>
          val x = a.get(JAVA_BYTE, ap + i * as) & 0xff
          val y = b.get(JAVA_BYTE, bp + i * bs) & 0xff
          if x < y then lt else if x == y then eq else gt
        }
      case ElemKind.I32 =>
        loop(dst, dp, ds, n) { i =>
          val x = a.get(JAVA_INT, (ap + i * as) * 4L)
          val y = b.get(JAVA_INT, (bp + i * bs) * 4L)
          if x < y then lt else if x == y then eq else gt
        }
      case ElemKind.I64 =>
        loop(dst, dp, ds, n) { i =>
          val x = a.get(JAVA_LONG, (ap + i * as) * 8L)
          val y = b.get(JAVA_LONG, (bp + i * bs) * 8L)
          if x < y then lt else if x == y then eq else gt
        }
      case ElemKind.F32 =>
        loop(dst, dp, ds, n) { i =>
          val x = a.get(JAVA_FLOAT, (ap + i * as) * 4L)
          val y = b.get(JAVA_FLOAT, (bp + i * bs) * 4L)
          if x < y then lt else if x == y then eq else if x > y then gt else un
        }
      case ElemKind.F64 =>
        loop(dst, dp, ds, n) { i =>
          val x = a.get(JAVA_DOUBLE, (ap + i * as) * 8L)
          val y = b.get(JAVA_DOUBLE, (bp + i * bs) * 8L)
          if x < y then lt else if x == y then eq else if x > y then gt else un
        }

  private inline def loop(dst: MemorySegment, dp: Long, ds: Long, n: Long)(inline holds: Long => Boolean): Unit =
    var i = 0L
    while i < n do
      dst.set(JAVA_BYTE, dp + i * ds, if holds(i) then 1.toByte else 0.toByte)
      i += 1

end CompareLoops

/** The loops of [[CpuKernels.select]], one per element size: each element is copied as raw
  * bits, whatever its type. Positions and strides are counted in elements; the condition is
  * `Bool` bytes. */
private object SelectLoops:
  import java.lang.foreign.ValueLayout.{JAVA_BYTE, JAVA_INT, JAVA_LONG}

  def run(
      elem: Int,
      p: MemorySegment, pp: Long, ps: Long,
      t: MemorySegment, tp: Long, ts: Long,
      f: MemorySegment, fp: Long, fs: Long,
      dst: MemorySegment, dp: Long, ds: Long,
      n: Long
  ): Unit =
    elem match
      case 1 =>
        loop(p, pp, ps, n) { (i, cond) =>
          dst.set(JAVA_BYTE, dp + i * ds, if cond then t.get(JAVA_BYTE, tp + i * ts) else f.get(JAVA_BYTE, fp + i * fs))
        }
      case 4 =>
        loop(p, pp, ps, n) { (i, cond) =>
          dst.set(JAVA_INT, (dp + i * ds) * 4L, if cond then t.get(JAVA_INT, (tp + i * ts) * 4L) else f.get(JAVA_INT, (fp + i * fs) * 4L))
        }
      case 8 =>
        loop(p, pp, ps, n) { (i, cond) =>
          dst.set(JAVA_LONG, (dp + i * ds) * 8L, if cond then t.get(JAVA_LONG, (tp + i * ts) * 8L) else f.get(JAVA_LONG, (fp + i * fs) * 8L))
        }
      case other => throw new IllegalStateException(s"select has no loop for $other-byte elements")

  private inline def loop(p: MemorySegment, pp: Long, ps: Long, n: Long)(inline body: (Long, Boolean) => Unit): Unit =
    var i = 0L
    while i < n do
      body(i, p.get(JAVA_BYTE, pp + i * ps) != 0)
      i += 1

end SelectLoops

/** A kernel's work, ready to run: `rows` output rows, computed in any order of ranges by
  * `run(from, until)`, each range of whole rows. `elementsPerRow` (the source elements read
  * per output row) lets the executor size chunks of roughly equal work. */
private[tensoralg] final class Job(val rows: Long, val elementsPerRow: Long)(body: (Long, Long) => Unit):
  def run(from: Long, until: Long): Unit = body(from, until)

/** A gather's table: its pieces, where each starts, its size, and the out-of-bounds policy. */
private final class TableLookup(pieces: ArrayBuffer[Piece], val size: Long, outOfBounds: OutOfBounds[Any]):
  val segments: Array[MemorySegment] = pieces.map(_.segment).toArray
  val positions: Array[Long]         = pieces.map(_.pos).toArray
  val strides: Array[Long]           = pieces.map(_.stride).toArray
  val starts: Array[Long]            = pieces.scanLeft(0L)(_ + _.length).toArray // starts(k) = first index of piece k
  val clamp: Boolean                 = outOfBounds == OutOfBounds.Clamp
  /** The fill value, for an index outside the table when not clamping. */
  val fill: Any = outOfBounds match
    case OutOfBounds.Fill(v) => v
    case OutOfBounds.Clamp   => null

  /** The index `k` (in range) as a position, counted in elements, in `segments(piece(k))`. */
  inline def piece(k: Long): Int =
    if segments.length == 1 then 0
    else
      var lo = 0
      var hi = segments.length - 1
      while lo < hi do
        val mid = (lo + hi + 1) >>> 1
        if starts(mid) <= k then lo = mid else hi = mid - 1
      lo

  /** The index actually looked up for `i`: `i` itself, clamped, or -1 for the fill value. */
  inline def resolve(i: Long): Long =
    if i >= 0L && i < size then i
    else if clamp then (if i < 0L then 0L else size - 1)
    else -1L

/** The element-wise loops of [[CpuKernels.gather]], one per table element kind, on primitive
  * values. Positions and strides are counted in elements. */
private object GatherLoops:
  import java.lang.foreign.ValueLayout.{JAVA_BYTE, JAVA_DOUBLE, JAVA_FLOAT, JAVA_INT, JAVA_LONG}

  def run(
      kind: ElemKind, indexKind: ElemKind, t: TableLookup,
      idx: MemorySegment, ip: Long, is: Long,
      dst: MemorySegment, dp: Long, ds: Long,
      n: Long
  ): Unit =
    kind match
      case ElemKind.U8 =>
        val fill = if t.clamp then 0.toByte else t.fill.asInstanceOf[Int].toByte
        loop(indexKind, t, idx, ip, is, n, fill)((s, k) => s.get(JAVA_BYTE, k))((x, v) => dst.set(JAVA_BYTE, dp + x * ds, v))
      case ElemKind.I32 =>
        val fill = if t.clamp then 0 else t.fill.asInstanceOf[Int]
        loop(indexKind, t, idx, ip, is, n, fill)((s, k) => s.get(JAVA_INT, k * 4L))((x, v) => dst.set(JAVA_INT, (dp + x * ds) * 4L, v))
      case ElemKind.I64 =>
        val fill = if t.clamp then 0L else t.fill.asInstanceOf[Long]
        loop(indexKind, t, idx, ip, is, n, fill)((s, k) => s.get(JAVA_LONG, k * 8L))((x, v) => dst.set(JAVA_LONG, (dp + x * ds) * 8L, v))
      case ElemKind.F32 =>
        val fill = if t.clamp then 0f else t.fill.asInstanceOf[Float]
        loop(indexKind, t, idx, ip, is, n, fill)((s, k) => s.get(JAVA_FLOAT, k * 4L))((x, v) => dst.set(JAVA_FLOAT, (dp + x * ds) * 4L, v))
      case ElemKind.F64 =>
        val fill = if t.clamp then 0.0 else t.fill.asInstanceOf[Double]
        loop(indexKind, t, idx, ip, is, n, fill)((s, k) => s.get(JAVA_DOUBLE, k * 8L))((x, v) => dst.set(JAVA_DOUBLE, (dp + x * ds) * 8L, v))
      case ElemKind.Bool =>
        val fill = if t.clamp || !t.fill.asInstanceOf[Boolean] then 0.toByte else 1.toByte
        loop(indexKind, t, idx, ip, is, n, fill)((s, k) => s.get(JAVA_BYTE, k))((x, v) => dst.set(JAVA_BYTE, dp + x * ds, v))

  private inline def readIndex(indexKind: ElemKind, s: MemorySegment, pos: Long): Long = indexKind match
    case ElemKind.U8  => (s.get(JAVA_BYTE, pos) & 0xff).toLong
    case ElemKind.I32 => s.get(JAVA_INT, pos * 4L).toLong
    case _            => s.get(JAVA_LONG, pos * 8L)

  /** For each `x < n`: the index at `ip + x·is`, looked up in the table (or `fill`), written
    * by `set(x, value)`. `get(segment, position)` reads one table element. */
  private inline def loop[A](indexKind: ElemKind, t: TableLookup, idx: MemorySegment, ip: Long, is: Long, n: Long, fill: A)(
      inline get: (MemorySegment, Long) => A
  )(inline set: (Long, A) => Unit): Unit =
    var x = 0L
    while x < n do
      val k = t.resolve(readIndex(indexKind, idx, ip + x * is))
      if k < 0L then set(x, fill)
      else
        val p = t.piece(k)
        set(x, get(t.segments(p), t.positions(p) + (k - t.starts(p)) * t.strides(p)))
      x += 1

end GatherLoops

/** The loops of [[CpuKernels.weightedSum]], one per element kind, on primitive values:
  * integers wrap, as the scalar language's do. */
private object WeightedLoops:
  import java.lang.foreign.ValueLayout.{JAVA_BYTE, JAVA_DOUBLE, JAVA_FLOAT, JAVA_INT, JAVA_LONG}

  /** Element `pos` of `seg` into element `at` of `out`, an array as [[CpuKernels]]'s
    * `elementsOf` makes. */
  def read(kind: ElemKind, seg: MemorySegment, pos: Long, out: AnyRef, at: Int): Unit = kind match
    case ElemKind.F32 => out.asInstanceOf[Array[Float]](at) = seg.get(JAVA_FLOAT, pos * 4L)
    case ElemKind.F64 => out.asInstanceOf[Array[Double]](at) = seg.get(JAVA_DOUBLE, pos * 8L)
    case ElemKind.I64 => out.asInstanceOf[Array[Long]](at) = seg.get(JAVA_LONG, pos * 8L)
    case ElemKind.I32 => out.asInstanceOf[Array[Int]](at) = seg.get(JAVA_INT, pos * 4L)
    case _            => out.asInstanceOf[Array[Int]](at) = seg.get(JAVA_BYTE, pos) & 0xff

  /** `n` elements of `dst` from `dp`, stride `ds`: each `w·s`, with `first`, or itself plus
    * `w·s`, where `s` is the element of `src` from `sp`, stride `ss`, and `w` weight `j`. */
  def add(
      kind: ElemKind, first: Boolean, weights: AnyRef, j: Int,
      src: MemorySegment, sp: Long, ss: Long, dst: MemorySegment, dp: Long, ds: Long, n: Long
  ): Unit =
    var i = 0L
    kind match
      case ElemKind.F32 =>
        val w = weights.asInstanceOf[Array[Float]](j)
        if first then
          while i < n do
            dst.set(JAVA_FLOAT, (dp + i * ds) * 4L, src.get(JAVA_FLOAT, (sp + i * ss) * 4L) * w)
            i += 1
        else
          while i < n do
            val at = (dp + i * ds) * 4L
            dst.set(JAVA_FLOAT, at, dst.get(JAVA_FLOAT, at) + src.get(JAVA_FLOAT, (sp + i * ss) * 4L) * w)
            i += 1
      case ElemKind.F64 =>
        val w = weights.asInstanceOf[Array[Double]](j)
        if first then
          while i < n do
            dst.set(JAVA_DOUBLE, (dp + i * ds) * 8L, src.get(JAVA_DOUBLE, (sp + i * ss) * 8L) * w)
            i += 1
        else
          while i < n do
            val at = (dp + i * ds) * 8L
            dst.set(JAVA_DOUBLE, at, dst.get(JAVA_DOUBLE, at) + src.get(JAVA_DOUBLE, (sp + i * ss) * 8L) * w)
            i += 1
      case ElemKind.I64 =>
        val w = weights.asInstanceOf[Array[Long]](j)
        while i < n do
          val at = (dp + i * ds) * 8L
          val v  = src.get(JAVA_LONG, (sp + i * ss) * 8L) * w
          dst.set(JAVA_LONG, at, if first then v else dst.get(JAVA_LONG, at) + v)
          i += 1
      case ElemKind.I32 =>
        val w = weights.asInstanceOf[Array[Int]](j)
        while i < n do
          val at = (dp + i * ds) * 4L
          val v  = src.get(JAVA_INT, (sp + i * ss) * 4L) * w
          dst.set(JAVA_INT, at, if first then v else dst.get(JAVA_INT, at) + v)
          i += 1
      case _ =>
        val w = weights.asInstanceOf[Array[Int]](j)
        while i < n do
          val at = dp + i * ds
          val v  = (src.get(JAVA_BYTE, sp + i * ss) & 0xff) * w
          dst.set(JAVA_BYTE, at, (if first then v else (dst.get(JAVA_BYTE, at) & 0xff) + v).toByte)
          i += 1

end WeightedLoops
