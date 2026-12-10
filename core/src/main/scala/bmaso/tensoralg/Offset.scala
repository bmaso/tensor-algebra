package bmaso.tensoralg

/** A shift in each dimension, for [[Expr.translate]]: `Offset(_X := 1, _Y := -1)`.
  *
  * Every dimension has an offset, 0 unless given. Offsets may be negative, and any `Long`
  * value is allowed.
  */
final class Offset private (private val offsets: DimMap):

  /** The offset along `d`; 0 for any dimension not given. */
  def apply(d: Dim): Long = offsets(d)

  /** The dimensions with a non-zero offset, in ascending order. */
  def support: IArray[Dim] = offsets.support

  /** `{_X: 1, _Y: -1}`; `{}` for no offset. */
  private[tensoralg] def render: String = offsets.render

  override def equals(other: Any): Boolean = other match
    case that: Offset => offsets == that.offsets
    case _            => false

  override def hashCode: Int = offsets.hashCode

  /** `Offset{_X: 1, _Y: -1}`. */
  override def toString: String = s"Offset$render"

end Offset

/** Making offsets: [[zero]], or from shifts with `Offset(_X := 1, _Y := -1)`. */
object Offset:

  /** No shift in any dimension. */
  val zero: Offset = new Offset(DimMap(0L, Nil))

  /** `Offset(_X := 1, _Y := -1)`. Offsets of 0 are the default and are not stored.
    * @throws IllegalArgumentException if a dimension appears twice
    */
  def apply(entries: DimEntry*): Offset = new Offset(DimMap(0L, entries))

end Offset
