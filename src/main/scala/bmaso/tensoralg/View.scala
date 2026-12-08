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

/** How the CPU executor stores one node of a program, decided when the program is compiled. */
private[tensoralg] enum Storage:

  /** The node has its own tensor: an input's, a constant's, or a new one per run. */
  case Own

  /** The node is a view of the tensor of `root`, a node with [[Own]] storage. */
  case ViewOf(root: Expr[?])

/** A node's storage, and where its elements are relative to its root's memory. */
private[tensoralg] final case class Placement(storage: Storage, layout: ViewShape)
