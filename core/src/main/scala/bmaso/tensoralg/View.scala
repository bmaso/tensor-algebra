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

/** Where a node's elements are: a tree whose leaves are [[Strided]] views of root tensors.
  *
  * A [[Joined]] node places its parts one after another along a dimension, so a join of
  * several tensors is described without copying any of them. Trees are built when a program
  * is compiled, from the concrete shapes alone; [[pieces]] then locates the elements of a row.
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

private[tensoralg] object ViewTree:

  private def withCoord(i: Index, d: Dim, v: Long): Index =
    Index((i.support.toList.filterNot(_ == d).map(x => x := i(x)) :+ (d := v))*)

  private def withSize(s: Shape, d: Dim, n: Long): Shape =
    Shape((s.support.toList.filterNot(_ == d).map(x => x := s(x)) :+ (d := n))*)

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

  /** `t` with dimensions `d1` and `d2` exchanged; `to` is the resulting shape. */
  def pivot(t: ViewTree, d1: Dim, d2: Dim, to: Shape): ViewTree =
    def swap(d: Dim): Dim = if d == d1 then d2 else if d == d2 then d1 else d
    def swapped(s: Shape): Shape = Shape(s.support.toList.map(d => swap(d) := s(d))*)
    t match
      case Strided(root, layout) => Strided(root, layout.pivoted(d1, d2, to))
      case Joined(d, _, parts) =>
        Joined(swap(d), to, parts.map((start, part) => (start, pivot(part, d1, d2, swapped(part.shape)))))

  /** `t` broadcast to `to` along dimensions where it has size 1 (sizes elsewhere unchanged). */
  def broadcastFromOne(t: ViewTree, to: Shape): ViewTree = t match
    case Strided(root, layout) => Strided(root, layout.broadcastFromOne(to))
    case Joined(d, _, parts) =>
      Joined(d, to, parts.map((start, part) => (start, broadcastFromOne(part, withSize(to, d, part.shape(d))))))

  /** The same elements with shape `to`, if `t` is a contiguous [[Strided]] view. */
  def reshape(t: ViewTree, to: Shape): Option[ViewTree] = t match
    case Strided(root, layout) => layout.reshaped(to).map(Strided(root, _))
    case Joined(_, _, _)       => None // never contiguous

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
      memory: Expr[?] => java.lang.foreign.MemorySegment,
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
