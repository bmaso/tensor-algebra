package bmaso.tensoralg

import java.lang.foreign.MemorySegment

/** Where the elements of a tensor of `shape` live in a block of memory: element `i` is at
  * position `base + Σ i(d) × stride(d)`, summed over the dimensions of `shape`'s support and
  * counted in elements.
  *
  * A dense tensor is the case `base = 0` with the usual layout strides (`_X` fastest). Other
  * strides describe slices (a moved base), broadcasts from size 1 (stride 0) and pivots
  * (exchanged strides) without moving any data.
  *
  * @param strides one per dimension of `shape.support`, in the same order
  */
private[tensoralg] final class ViewShape(val shape: Shape, val base: Long, val strides: IArray[Long]):

  /** The stride along `d`; 0 for a dimension outside the support. */
  def strideOf(d: Dim): Long =
    val dims = shape.support
    var k    = 0
    var s    = 0L
    while k < dims.length do
      if dims(k) == d then s = strides(k)
      k += 1
    s

  /** True when the strides are the dense layout strides of `shape`, so that the elements
    * occupy one contiguous block in layout order (starting at `base`). */
  def isContiguous: Boolean =
    val dense = ViewShape.denseStrides(shape)
    (0 until strides.length).forall(k => strides(k) == dense(k))

  /** Every `step`-th element starting at `from`, `size` of them along each dimension (which
    * must fit): the base moved, and the strides multiplied by the step. */
  def slicedStrided(from: Index, size: Shape, step: Shape): ViewShape =
    var newBase = base
    from.support.foreach(d => newBase += from(d) * strideOf(d))
    new ViewShape(size, newBase, size.support.map(d => strideOf(d) * step(d)))

  /** The part starting at `from`, with shape `size` (which must fit). */
  def sliced(from: Index, size: Shape): ViewShape =
    var newBase = base
    from.support.foreach(d => newBase += from(d) * strideOf(d))
    new ViewShape(size, newBase, size.support.map(strideOf))

  /** Broadcast to `to`, along dimensions where this view has size 1 (stride 0 there).
    * Dimensions where the size is unchanged keep their strides. */
  def broadcastFromOne(to: Shape): ViewShape =
    new ViewShape(to, base, to.support.map(d => if shape(d) == 1L then 0L else strideOf(d)))

  /** With dimensions `d1` and `d2` exchanged; `to` is the resulting shape. */
  def pivoted(d1: Dim, d2: Dim, to: Shape): ViewShape =
    def swap(d: Dim): Dim = if d == d1 then d2 else if d == d2 then d1 else d
    new ViewShape(to, base, to.support.map(d => strideOf(swap(d))))

  /** The same elements with shape `to`, if this view is contiguous. */
  def reshaped(to: Shape): Option[ViewShape] =
    if isContiguous then Some(new ViewShape(to, base, ViewShape.denseStrides(to))) else None

  override def toString: String =
    s"ViewShape(${shape.toExpr.render}, base $base, strides ${strides.mkString("[", ", ", "]")})"

end ViewShape

private[tensoralg] object ViewShape:

  /** A dense tensor of `shape`. */
  def dense(shape: Shape): ViewShape = new ViewShape(shape, 0L, denseStrides(shape))

  /** The layout strides of a dense tensor: `_X`'s is 1, each later dimension's is the product
    * of the sizes before it. */
  def denseStrides(shape: Shape): IArray[Long] =
    val dims = shape.support
    val out  = new Array[Long](dims.length)
    var s    = 1L
    var k    = 0
    while k < dims.length do
      out(k) = s
      s *= shape(dims(k))
      k += 1
    IArray.unsafeFromArray(out)

end ViewShape

/** A view of actual memory: a [[ViewShape]] in the memory of some tensor. */
private[tensoralg] final case class View(segment: MemorySegment, elemType: ElemType[?], layout: ViewShape)

private[tensoralg] object View:

  /** The whole of a dense tensor. */
  def of(t: HostTensor[?]): View = View(t.segment, t.elemType, ViewShape.dense(t.shape))

  /** A dense tensor's memory viewed with a different (dense) shape of the same size. */
  def asShape(t: HostTensor[?], shape: Shape): View = View(t.segment, t.elemType, ViewShape.dense(shape))

/** Where a node's elements are: a tree whose leaves are [[Strided]] views of root tensors
  * (or [[Filled]], which needs none).
  *
  *  - [[Joined]] places its parts one after another along a dimension, so a join of several
  *    tensors is described without copying any of them.
  *  - [[Masked]] places a view inside a larger shape, with a fill value everywhere else: a
  *    translate.
  *  - [[Tiled]] repeats a view, coordinates wrapping around: a broadcast with repeats.
  *
  * Trees are built when a program is compiled, from the concrete shapes alone;
  * [[Piece.of]] then locates the elements of a row.
  */
private[tensoralg] sealed trait ViewTree:

  /** The shape of the elements described. */
  def shape: Shape

  /** The nodes whose tensors hold the elements, distinct, in first-use order. */
  def roots: List[Expr[?]]

/** Elements in the tensor of `root`, at the positions given by `layout`. */
private[tensoralg] final case class Strided(root: Expr[?], layout: ViewShape) extends ViewTree:
  def shape: Shape          = layout.shape
  def roots: List[Expr[?]]  = List(root)

/** Parts placed one after another along `dim`: each part's elements start at the given
  * coordinate along `dim`. Parts are in order and their ranges are adjacent. */
private[tensoralg] final case class Joined(dim: Dim, shape: Shape, parts: List[(Long, ViewTree)]) extends ViewTree:
  def roots: List[Expr[?]] = parts.flatMap(_._2.roots).distinct

/** A fill value of a view: `value`, a valid host value of `elemType`.
  *
  * It holds no memory itself. Each run stores every fill value of the program once, in native
  * memory (see [[Memory.fill]]), so that a run of fill of any length is a piece with stride 0
  * over that one element. Fill values are compared by identity. */
private[tensoralg] final class FillValue private (val elemType: ElemType[?], val value: Any):
  override def toString: String = s"FillValue($value)"

private[tensoralg] object FillValue:
  def of(et: ElemType[?], value: Any): FillValue = new FillValue(et, value)

/** Where a running program's elements are: each root node's tensor, and each fill value's one
  * stored element. Both are native memory, so the kernels' loops see one kind of segment. */
private[tensoralg] trait Memory:
  def apply(root: Expr[?]): MemorySegment
  def fill(f: FillValue): MemorySegment

/** `inner` placed at `offset` within `shape`, with `fill` everywhere else: element `i` is
  * `inner(i - offset)` where `0 <= i(d) - offset(d) < inner.shape(d)` along every dimension.
  *
  * Built so that some of `inner` always shows, and offsets are smaller than the sizes, so
  * coordinate arithmetic can't overflow. */
private[tensoralg] final case class Masked(inner: ViewTree, shape: Shape, offset: Offset, fill: FillValue)
    extends ViewTree:
  def roots: List[Expr[?]] = inner.roots

  /** The dimensions along which a row's coordinates are checked against the mask. */
  val dims: IArray[Dim] =
    IArray.from((shape.support.toList ++ inner.shape.support.toList ++ offset.support.toList).distinct.sortBy(_.ordinal))

/** `inner` repeated out to `shape`: element `i` is `inner(j)` with
  * `j(d) = (i(d) + phase(d)) mod inner.shape(d)` along every dimension. */
private[tensoralg] final case class Tiled(inner: ViewTree, shape: Shape, phase: Offset) extends ViewTree:
  def roots: List[Expr[?]] = inner.roots

  /** The dimensions along which a row's coordinates are wrapped. */
  val dims: IArray[Dim] =
    IArray.from((shape.support.toList ++ inner.shape.support.toList).distinct.sortBy(_.ordinal))

/** Every element is `fill`. */
private[tensoralg] final case class Filled(shape: Shape, fill: FillValue) extends ViewTree:
  def roots: List[Expr[?]] = Nil

private[tensoralg] object ViewTree:

  private def all(dims: List[Dim]*): List[Dim] = dims.flatten.distinct.toList

  private def swapIn(o: Offset, d1: Dim, d2: Dim): Offset =
    def swap(d: Dim): Dim = if d == d1 then d2 else if d == d2 then d1 else d
    Offset(o.support.toList.map(d => swap(d) := o(d))*)

  private def withCoord(i: Index, d: Dim, v: Long): Index =
    Index((i.support.toList.filterNot(_ == d).map(x => x := i(x)) :+ (d := v))*)

  private def withSize(s: Shape, d: Dim, n: Long): Shape =
    Shape((s.support.toList.filterNot(_ == d).map(x => x := s(x)) :+ (d := n))*)

  // ceiling and floor of a / b, for b > 0
  private def ceilDiv(a: Long, b: Long): Long  = -Math.floorDiv(-a, b)
  private def floorDiv(a: Long, b: Long): Long = Math.floorDiv(a, b)

  /** Every `step`-th element of `t` starting at `from`, `size` of them along each dimension
    * (which must fit): element `i` is `t(from + i·step)`. Every kind of view gives a view. */
  def sliceStrided(t: ViewTree, from: Index, size: Shape, step: Shape): ViewTree =
    if step.support.isEmpty then slice(t, from, size)
    else
      t match
        case Strided(root, layout) => Strided(root, layout.slicedStrided(from, size, step))
        case Filled(_, fill)       => Filled(size, fill)
        case Joined(d, _, parts) =>
          // each part's elements that fall on the stride along d, strided from its first one
          val f = from(d)
          val n = size(d)
          val s = step(d)
          val kept = parts.flatMap { (start, part) =>
            val lo = math.max(0L, ceilDiv(start - f, s))
            val hi = math.min(n - 1, floorDiv(start + part.shape(d) - 1 - f, s))
            if lo <= hi then
              Some((lo, sliceStrided(part, withCoord(from, d, f + lo * s - start), withSize(size, d, hi - lo + 1), step)))
            else None
          }
          kept match
            case List((_, only)) => only
            case _               => Joined(d, size, kept)
        case Masked(inner, shape, offset, fill) =>
          // the elements on the stride that land on `inner`, strided, and where they start
          val dims = all(size.support.toList, from.support.toList, step.support.toList, shape.support.toList,
            inner.shape.support.toList, offset.support.toList)
          val ranges = dims.map { d =>
            val f  = from(d) - offset(d) // in inner's coordinates
            val s  = step(d)
            val lo = math.max(0L, ceilDiv(-f, s))
            val hi = math.min(size(d) - 1, floorDiv(inner.shape(d) - 1 - f, s))
            (d, f, s, lo, hi)
          }
          if ranges.exists((_, _, _, lo, hi) => lo > hi) then Filled(size, fill)
          else
            val shown = sliceStrided(
              inner,
              Index(ranges.map((d, f, s, lo, _) => d := f + lo * s)*),
              Shape(ranges.map((d, _, _, lo, hi) => d := hi - lo + 1)*),
              step
            )
            val at = Offset(ranges.map((d, _, _, lo, _) => d := lo)*)
            if at == Offset.zero && shown.shape == size then shown else Masked(shown, size, at, fill)
        case Tiled(inner, _, phase) =>
          // The elements taken repeat with a period of n / gcd(n, step) along each dimension,
          // for a tile of size n. One period of them is a strided slice of enough tiles joined
          // end to end; that period, tiled again, gives the rest.
          val dims = all(size.support.toList, from.support.toList, step.support.toList, inner.shape.support.toList,
            phase.support.toList)
          val plan = dims.map { d =>
            val n      = inner.shape(d)
            val q      = Math.floorMod(phase(d) + from(d), n)
            val s      = step(d)
            val period = n / java.math.BigInteger.valueOf(n).gcd(java.math.BigInteger.valueOf(s % n)).longValue
            val taken  = math.min(size(d), period)
            val copies = ceilDiv(q + (taken - 1) * s + 1, n)
            (d, q, taken, copies)
          }
          val extended = plan.foldLeft(inner) { case (tree, (d, _, _, copies)) =>
            if copies == 1 then tree
            else join(d, withSize(tree.shape, d, tree.shape(d) * copies), List.fill(copies.toInt)(tree))
          }
          val sampled = sliceStrided(
            extended,
            Index(plan.map((d, q, _, _) => d := q)*),
            Shape(plan.map((d, _, taken, _) => d := taken)*),
            step
          )
          if sampled.shape == size then sampled else Tiled(sampled, size, Offset.zero)

  /** The part of `t` starting at `from`, with shape `size` (which must fit). */
  def slice(t: ViewTree, from: Index, size: Shape): ViewTree = t match
    case Strided(root, layout) => Strided(root, layout.sliced(from, size))
    case Joined(d, _, parts) =>
      val f = from(d)
      val s = size(d)
      val kept = parts.flatMap { (start, part) =>
        val lo = math.max(f, start)
        val hi = math.min(f + s, start + part.shape(d))
        if lo < hi then Some((lo - f, slice(part, withCoord(from, d, lo - start), withSize(size, d, hi - lo))))
        else None
      }
      kept match
        case List((_, only)) => only
        case _               => Joined(d, size, kept)
    case Masked(inner, shape, offset, fill) =>
      // the part of `inner` the slice shows, and where it lands in the slice
      val dims = all(size.support.toList, from.support.toList, shape.support.toList, inner.shape.support.toList, offset.support.toList)
      val ranges = dims.map { d =>
        val lo = from(d) - offset(d) // in inner's coordinates
        val hi = lo + size(d)
        (d, lo, math.max(0L, lo), math.min(inner.shape(d), hi))
      }
      if ranges.exists((_, _, a, b) => a >= b) then Filled(size, fill)
      else
        val shown = slice(
          inner,
          Index(ranges.map((d, _, a, _) => d := a)*),
          Shape(ranges.map((d, _, a, b) => d := b - a)*)
        )
        val at = Offset(ranges.map((d, lo, a, _) => d := a - lo)*)
        if at == Offset.zero && shown.shape == size then shown else Masked(shown, size, at, fill)
    case Tiled(inner, _, phase) =>
      val dims = all(size.support.toList, from.support.toList, inner.shape.support.toList, phase.support.toList)
      val start = dims.map(d => d -> Math.floorMod(phase(d) + from(d), inner.shape(d)))
      if start.forall((d, p) => p + size(d) <= inner.shape(d)) then
        slice(inner, Index(start.map((d, p) => d := p)*), size) // within one tile
      else Tiled(inner, size, Offset(start.map((d, p) => d := p)*))
    case Filled(_, fill) => Filled(size, fill)

  /** `t` with dimensions `d1` and `d2` exchanged; `to` is the resulting shape. */
  def pivot(t: ViewTree, d1: Dim, d2: Dim, to: Shape): ViewTree =
    def swap(d: Dim): Dim = if d == d1 then d2 else if d == d2 then d1 else d
    def swapped(s: Shape): Shape = Shape(s.support.toList.map(d => swap(d) := s(d))*)
    t match
      case Strided(root, layout) => Strided(root, layout.pivoted(d1, d2, to))
      case Joined(d, _, parts) =>
        Joined(swap(d), to, parts.map((start, part) => (start, pivot(part, d1, d2, swapped(part.shape)))))
      case Masked(inner, _, offset, fill) =>
        Masked(pivot(inner, d1, d2, swapped(inner.shape)), to, swapIn(offset, d1, d2), fill)
      case Tiled(inner, _, phase) => Tiled(pivot(inner, d1, d2, swapped(inner.shape)), to, swapIn(phase, d1, d2))
      case Filled(_, fill)        => Filled(to, fill)

  /** `t` broadcast to `to` along dimensions where it has size 1 (sizes elsewhere unchanged). */
  def broadcastFromOne(t: ViewTree, to: Shape): ViewTree = t match
    case Strided(root, layout) => Strided(root, layout.broadcastFromOne(to))
    case Joined(d, _, parts) =>
      Joined(d, to, parts.map((start, part) => (start, broadcastFromOne(part, withSize(to, d, part.shape(d))))))
    case Masked(inner, shape, offset, fill) =>
      // along a broadcast dimension the mask has size 1 and shows inner, at offset 0
      val grown = to.support.toList.filter(d => shape(d) == 1L)
      val innerTo = Shape(all(inner.shape.support.toList, grown).map(d => d := (if grown.contains(d) then to(d) else inner.shape(d)))*)
      Masked(broadcastFromOne(inner, innerTo), to, offset, fill)
    case Tiled(inner, shape, phase) =>
      // along a broadcast dimension the tiling has size 1: fix inner's coordinate there first
      val grown  = to.support.toList.filter(d => shape(d) == 1L)
      val fixed  = slice(inner, Index(grown.map(d => d := Math.floorMod(phase(d), inner.shape(d)))*), Shape(inner.shape.support.toList.filterNot(grown.contains).map(d => d := inner.shape(d))*))
      val innerTo = Shape(all(fixed.shape.support.toList, grown).map(d => d := (if grown.contains(d) then to(d) else fixed.shape(d)))*)
      Tiled(broadcastFromOne(fixed, innerTo), to, Offset(phase.support.toList.filterNot(grown.contains).map(d => d := phase(d))*))
    case Filled(_, fill) => Filled(to, fill)

  /** The same elements with shape `to`, if `t` is a contiguous [[Strided]] view. */
  def reshape(t: ViewTree, to: Shape): Option[ViewTree] = t match
    case Strided(root, layout) => layout.reshaped(to).map(Strided(root, _))
    case Joined(_, _, _)       => None // never contiguous
    case Masked(_, _, _, _)    => None
    case Tiled(_, _, _)        => None
    case Filled(_, fill)       => Some(Filled(to, fill))

  /** `trees` placed one after another along `d`, giving `shape`. A part that is itself joined
    * along `d` is flattened into the list. */
  def join(d: Dim, shape: Shape, trees: List[ViewTree]): ViewTree =
    var start = 0L
    val parts = trees.flatMap { t =>
      val ps = t match
        case Joined(jd, _, inner) if jd == d => inner.map((s, p) => (start + s, p))
        case _                               => List((start, t))
      start += t.shape(d)
      ps
    }
    Joined(d, shape, parts)

  /** Every fill value `t` reads, possibly with repeats. */
  def fills(t: ViewTree): List[FillValue] = t match
    case Strided(_, _)          => Nil
    case Joined(_, _, parts)    => parts.flatMap(p => fills(p._2))
    case Masked(inner, _, _, f) => f :: fills(inner)
    case Tiled(inner, _, _)     => fills(inner)
    case Filled(_, f)           => List(f)

  /** `t` (of `shape`) translated by `offset`, with `fill` for elements shifted in. An offset
    * at least as large as the size along some dimension leaves nothing of `t`. */
  def translate(t: ViewTree, shape: Shape, offset: Offset, fill: FillValue): ViewTree =
    if offset.support.exists(d => offset(d) >= shape(d) || offset(d) <= -shape(d)) then Filled(shape, fill)
    else if offset == Offset.zero then t
    else Masked(t, shape, offset, fill)

  /** `t` repeated out to `to`, whose sizes are whole multiples of `t`'s. */
  def tile(t: ViewTree, to: Shape): ViewTree = t match
    case Filled(_, fill) => Filled(to, fill)
    case Tiled(inner, shape, phase) if all(shape.support.toList, inner.shape.support.toList).forall(d => shape(d) % inner.shape(d) == 0L) =>
      Tiled(inner, to, phase) // a whole number of tiles, repeated again
    case _ => Tiled(t, to, Offset.zero)

  /** `t` (of `in`) broadcast to `out`: repeated along dimensions where its size is greater
    * than 1, and broadcast from size 1 elsewhere. */
  def broadcast(t: ViewTree, in: Shape, out: Shape): ViewTree =
    val repeated = out.support.toList.filter(d => in(d) > 1L && out(d) != in(d))
    val tiled =
      if repeated.isEmpty then t
      else tile(t, Shape(in.support.toList.map(d => d := (if repeated.contains(d) then out(d) else in(d)))*))
    if tiled.shape == out then tiled else broadcastFromOne(tiled, out)

end ViewTree

/** Coordinates of a row in the dimensions other than the row's own; 0 for any dimension not
  * given. */
private[tensoralg] final class Coords private (private val dims: Array[Long], private val values: Array[Long]):

  def apply(d: Dim): Long =
    var k      = 0
    var result = 0L
    while k < dims.length do
      if dims(k) == d.ordinal then result = values(k)
      k += 1
    result

  /** These coordinates with `d` set to `v`. */
  def updated(d: Dim, v: Long): Coords =
    val k = dims.indexOf(d.ordinal)
    if k >= 0 then
      val vs = values.clone()
      vs(k) = v
      new Coords(dims, vs)
    else new Coords(dims :+ d.ordinal, values :+ v)

private[tensoralg] object Coords:
  val empty: Coords = new Coords(Array.empty, Array.empty)

  /** `values(k)` along `dims(k)`. */
  def apply(dims: IArray[Dim], values: Array[Long]): Coords =
    new Coords(Array.tabulate(dims.length)(k => dims(k).ordinal), values.clone())

/** A run of elements in memory: `length` elements starting at `pos`, `stride` apart (counted in
  * elements). */
private[tensoralg] final case class Piece(segment: java.lang.foreign.MemorySegment, pos: Long, stride: Long, length: Long)

private[tensoralg] object Piece:

  /** Appends to `out` the pieces holding elements `x0` until `x0 + length` along `rowDim` of
    * `tree`, at coordinates `coords` in its other dimensions. `memory` gives each root's
    * memory. */
  def of(
      tree: ViewTree,
      memory: Memory,
      rowDim: Dim,
      coords: Coords,
      x0: Long,
      length: Long,
      out: scala.collection.mutable.ArrayBuffer[Piece]
  ): Unit =
    tree match
      case Strided(root, layout) =>
        var pos  = layout.base + x0 * layout.strideOf(rowDim)
        val dims = layout.shape.support
        var k    = 0
        while k < dims.length do
          if dims(k) != rowDim then pos += coords(dims(k)) * layout.strides(k)
          k += 1
        out += Piece(memory(root), pos, layout.strideOf(rowDim), length)

      case Joined(d, _, parts) if d != rowDim =>
        // the whole row lies in the one part containing the row's coordinate along d
        val c = coords(d)
        parts.find((start, part) => start <= c && c < start + part.shape(d)).foreach { (start, part) =>
          of(part, memory, rowDim, coords.updated(d, c - start), x0, length, out)
        }

      case Joined(_, _, parts) =>
        // joined along the row: one or more pieces from each part the row crosses
        parts.foreach { (start, part) =>
          val lo = math.max(x0, start)
          val hi = math.min(x0 + length, start + part.shape(rowDim))
          if lo < hi then of(part, memory, rowDim, coords, lo - start, hi - lo, out)
        }

      case Filled(_, fill) => out += Piece(memory.fill(fill), 0L, 0L, length)

      case m @ Masked(inner, _, offset, fill) =>
        // the row's coordinates in inner, unless the row misses inner entirely
        var c      = coords
        var inside = true
        var k      = 0
        while inside && k < m.dims.length do
          val d = m.dims(k)
          if d != rowDim then
            val s = coords(d) - offset(d)
            if s < 0L || s >= inner.shape(d) then inside = false else c = c.updated(d, s)
          k += 1
        val o  = offset(rowDim)
        val lo = math.max(x0, o)
        val hi = math.min(x0 + length, o + inner.shape(rowDim))
        if !inside || lo >= hi then out += Piece(memory.fill(fill), 0L, 0L, length)
        else
          if lo > x0 then out += Piece(memory.fill(fill), 0L, 0L, lo - x0)
          of(inner, memory, rowDim, c, lo - o, hi - lo, out)
          if hi < x0 + length then out += Piece(memory.fill(fill), 0L, 0L, x0 + length - hi)

      case t @ Tiled(inner, _, phase) =>
        var c = coords
        var k = 0
        while k < t.dims.length do
          val d = t.dims(k)
          if d != rowDim then c = c.updated(d, Math.floorMod(coords(d) + phase(d), inner.shape(d)))
          k += 1
        val n = inner.shape(rowDim)
        if n == 1L then
          // one element, repeated: a single piece with stride 0
          val before = out.length
          of(inner, memory, rowDim, c, 0L, 1L, out)
          val p = out(before)
          out(before) = Piece(p.segment, p.pos, 0L, length)
        else
          var at        = Math.floorMod(x0 + phase(rowDim), n)
          var remaining = length
          while remaining > 0L do
            val run = math.min(n - at, remaining)
            of(inner, memory, rowDim, c, at, run, out)
            remaining -= run
            at = 0L

end Piece

/** How the CPU executor stores one node of a program, decided when the program is compiled. */
private[tensoralg] enum Storage:

  /** The node has its own tensor: an input's, a constant's, or one computed by a kernel. */
  case Own

  /** The node has its own tensor, filled by copying the view `from`. */
  case Materialized(from: ViewTree)

  /** The node has no tensor of its own: its elements are where its tree says. */
  case Viewed

/** A node's storage, and where its elements are. A node with its own tensor (`Own` or
  * `Materialized`) has the tree `Strided(node, dense layout)`. */
private[tensoralg] final case class Placement(storage: Storage, tree: ViewTree)

/** Decides, for each index-only node that *could* be a view, whether it is one or is
  * materialized into its own tensor. A future planner replaces this. */
private[tensoralg] trait StoragePolicy:
  def view(node: Expr[?]): Boolean

private[tensoralg] object StoragePolicy:

  /** Every node that can be a view is one (the default). */
  val viewWherePossible: StoragePolicy = _ => true

  /** Every index-only node gets its own tensor. Used by tests to keep both paths working. */
  val materializeAll: StoragePolicy = _ => false
