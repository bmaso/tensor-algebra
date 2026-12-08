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

  /** The values of `f` over `shape`, in layout order. */
  def toList[A](shape: Shape, f: Index => A): List[A] = shape.indices.map(f).toList

end ReferenceModel
