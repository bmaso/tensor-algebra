package bmaso.tensoralg

/** A point in the (conceptually infinite-dimensional) index space.
  *
  * Every dimension has a coordinate, and all but finitely many coordinates are 0.
  * Coordinates are 0-based and non-negative. Two indices are equal exactly when they agree
  * in every dimension, so `Index(_X := 2)` and `Index(_X := 2, _P := 0)` are equal.
  *
  * An index does not know which shape it belongs to; use [[Shape.contains]] to check.
  */
final class Index private (private val coords: DimMap):

  /** The coordinate along `d`; 0 for any dimension outside the support. */
  def apply(d: Dim): Long = coords(d)

  /** The dimensions with a non-zero coordinate, in ascending order. */
  def support: IArray[Dim] = coords.support

  override def equals(other: Any): Boolean = other match
    case that: Index => coords == that.coords
    case _           => false

  override def hashCode: Int = coords.hashCode

  /** `{_X: 2, _W: 1}`; `{}` for the origin. */
  private[tensoralg] def render: String = coords.render

  /** `Index{_X: 2, _W: 1}`; `Index{}` for the origin. */
  override def toString: String = s"Index${coords.render}"

end Index

/** Making indices: [[origin]], or from coordinates with `Index(_X := 2, _Y := 1)`. */
object Index:

  /** The index with every coordinate 0. */
  val origin: Index = new Index(DimMap(0L, Nil))

  /** `Index(_X := 2, _W := 1)`. Coordinates of 0 are the default and are not stored.
    * @throws IllegalArgumentException if a coordinate is negative, or a dimension appears twice
    */
  def apply(entries: DimEntry*): Index =
    entries.foreach { e =>
      checkArg(e.value >= 0, s"coordinate along ${e.dim.name} must be >= 0, got ${e.value}")
    }
    new Index(DimMap(0L, entries))

end Index
