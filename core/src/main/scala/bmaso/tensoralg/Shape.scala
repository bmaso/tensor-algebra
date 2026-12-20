package bmaso.tensoralg

/** The size of a tensor in every dimension.
  *
  * A shape is a finitely-supported map from [[Dim]] to size: every dimension has a size, and
  * all but finitely many sizes are 1. Two shapes are equal exactly when they have the same
  * size in every dimension, so `Shape(_X := 3)` and `Shape(_X := 3, _Y := 1)` are equal.
  *
  * Vocabulary:
  *  - '''support''': the set of dimensions with size greater than 1, listed in ascending
  *    order. A support has no order of its own; ascending is just its canonical listing.
  *  - '''order''': the number of dimensions in the support.
  *  - '''dimensionality''': the highest dimension in the support, plus one (0 for a scalar).
  *  - '''compact''': order equals dimensionality, i.e. the support is `_X`, `_Y`, … with no
  *    gaps. "2-D" in everyday speech means "order 2 and compact".
  *
  * {{{
  * val s = Shape(_X := 10, _P := 4)
  * s.support         // _X, _P
  * s.order           // 2
  * s.dimensionality  // 11
  * s.isCompact       // false
  * s.compacted       // Shape{_X: 10, _Y: 4}
  * }}}
  *
  * Sizes are concrete. Symbolic sizes, bound when a program is compiled, are not modelled
  * yet. A shape says nothing about memory layout.
  */
final class Shape private (private val sizes: DimMap):

  /** The size along `d`; 1 for any dimension outside the support. */
  def apply(d: Dim): Long = sizes(d)

  /** The dimensions with size greater than 1, in ascending order. */
  def support: IArray[Dim] = sizes.support

  /** The number of dimensions in the support. */
  def order: Int = sizes.support.length

  /** The highest dimension in the support plus one; 0 for a scalar. */
  def dimensionality: Long = sizes.lastDim.fold(0L)(_.ordinal + 1)

  /** True when the support is exactly `_X`, `_Y`, … up to `order` dimensions, with no gaps. */
  def isCompact: Boolean = order.toLong == dimensionality

  /** The total number of elements: the product of the sizes in the support.
    * @throws java.lang.ArithmeticException if the product does not fit in a `Long`
    */
  lazy val elementCount: Long =
    val values = sizes.supportValues
    var n = 1L
    var i = 0
    while i < values.length do
      n = Math.multiplyExact(n, values(i))
      i += 1
    n

  /** True when every coordinate of `i` lies within this shape: `0 <= i(d) < this(d)` for every
    * dimension `d`. An index with a non-zero coordinate outside this shape's support is not
    * contained.
    */
  def contains(i: Index): Boolean = i.support.forall(d => i(d) < this(d))

  /** The same sizes, moved down to the lowest dimensions in ascending order:
    * `{_X: 10, _P: 4}` becomes `{_X: 10, _Y: 4}`. The result is compact and has the same order
    * and element count.
    */
  def compacted: Shape =
    val dims = support
    Shape((0 until dims.length).map(n => Dim(n.toLong) := this(dims(n)))*)

  /** Every index in this shape, exactly once, with the lowest dimension varying fastest.
    *
    * This is an iteration order only; it implies nothing about memory layout. A scalar
    * shape yields exactly one index, [[Index.origin]].
    */
  def indices: Iterator[Index] =
    val dims    = support
    val extents = sizes.supportValues
    new Iterator[Index]:
      private val coords    = Array.fill(dims.length)(0L)
      private var remaining = elementCount

      def hasNext: Boolean = remaining > 0

      def next(): Index =
        if !hasNext then throw new NoSuchElementException("Shape.indices is exhausted")
        val idx = Index((0 until dims.length).map(k => dims(k) := coords(k))*)
        // advance the odometer, lowest dimension first
        var k     = 0
        var carry = true
        while carry && k < coords.length do
          coords(k) += 1
          if coords(k) == extents(k) then
            coords(k) = 0
            k += 1
          else carry = false
        remaining -= 1
        idx

  override def equals(other: Any): Boolean = other match
    case that: Shape => sizes == that.sizes
    case _           => false

  override def hashCode: Int = sizes.hashCode

  /** `Shape{_X: 3, _Y: 5}`; `Shape{}` for a scalar. */
  override def toString: String = s"Shape${sizes.render}"

end Shape

/** Making shapes: [[scalar]], or from sizes with `Shape(_X := 3, _Y := 3)`. */
object Shape:

  /** The shape with every size 1: a single element. */
  val scalar: Shape = new Shape(DimMap(1L, Nil))

  /** Every size 1, the same as [[scalar]]: the default step of a slice or a window, taking
    * every element. */
  val ones: Shape = scalar

  /** `Shape(_X := 3, _Y := 5)`. Sizes of 1 are the default and are not stored.
    * @throws IllegalArgumentException if a size is less than 1, or a dimension appears twice
    */
  def apply(entries: DimEntry*): Shape =
    entries.foreach { e =>
      checkArg(e.value >= 1, s"size along ${e.dim.name} must be >= 1, got ${e.value}")
    }
    new Shape(DimMap(1L, entries))

end Shape
