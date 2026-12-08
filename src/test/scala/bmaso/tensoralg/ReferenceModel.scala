package bmaso.tensoralg

/** Deliberately simple versions of the operations, one `Index` at a time, for checking the
  * CPU kernels against. A tensor is represented as a function from index to value. */
object ReferenceModel:

  /** `values` translated by `offset` within `shape`, with `fill` outside. */
  def translate[A](shape: Shape, values: Index => A, offset: Offset, fill: A): Index => A =
    i =>
      val dims = (shape.support.toList ++ offset.support.toList ++ i.support.toList).distinct
      // BigInt, so that extreme offsets cannot overflow
      val source = dims.map(d => d -> (BigInt(i(d)) - BigInt(offset(d))))
      val inside = source.forall((d, c) => c >= 0 && c < BigInt(shape(d)))
      if inside then values(Index(source.map((d, c) => d := c.toLong)*)) else fill

  /** The part of `values` starting at `from`. */
  def slice[A](values: Index => A, from: Index): Index => A =
    i =>
      val dims = (i.support.toList ++ from.support.toList).distinct
      values(Index(dims.map(d => d := i(d) + from(d))*))

  /** `values` of `inShape` repeated: each coordinate taken modulo the input's size. */
  def broadcast[A](inShape: Shape, values: Index => A): Index => A =
    i => values(Index(i.support.toList.map(d => d := i(d) % inShape(d))*))

  /** `values` of `inShape` with shape `outShape`, keeping layout order. */
  def reshape[A](inShape: Shape, values: Index => A, outShape: Shape): Index => A =
    val inIndices = inShape.indices.toVector
    val position  = outShape.indices.zipWithIndex.toMap
    i => values(inIndices(position(i)))

  /** `values` with dimensions `d1` and `d2` exchanged. */
  def pivot[A](values: Index => A, d1: Dim, d2: Dim): Index => A =
    def swap(d: Dim): Dim = if d == d1 then d2 else if d == d2 then d1 else d
    i =>
      val dims = (i.support.toList ++ List(d1, d2)).distinct
      values(Index(dims.map(d => swap(d) := i(d))*))

  /** Parts placed one after another along `d`: each part given by its shape and values. */
  def join[A](d: Dim, parts: List[(Shape, Index => A)]): Index => A =
    val starts = parts.scanLeft(0L)((acc, p) => acc + p._1(d))
    i =>
      val c = i(d)
      val k = starts.indexWhere(_ > c) - 1
      val (_, values) = parts(k)
      val dims = (i.support.toList :+ d).distinct
      values(Index(dims.map(x => if x == d then x := c - starts(k) else x := i(x))*))

  /** The values of `f` over `shape`, in layout order. */
  def toList[A](shape: Shape, f: Index => A): List[A] = shape.indices.map(f).toList

end ReferenceModel
