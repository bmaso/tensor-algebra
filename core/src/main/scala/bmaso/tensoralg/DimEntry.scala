package bmaso.tensoralg

/** A dimension paired with a value: a size when building a [[Shape]], or a coordinate when
  * building an [[Index]]. Usually written `_X := 3`.
  */
final case class DimEntry(dim: Dim, value: Long):
  override def toString: String = s"${dim.name} := $value"
