package bmaso.tensoralg

import scala.util.hashing.MurmurHash3

/** A finitely-supported map from [[Dim]] to `Long` with a default value.
  *
  * The shared representation behind [[Shape]] (default 1) and [[Index]] (default 0).
  *
  * Canonical form: entries are stored in ascending dimension order, and an entry equal to the
  * default is never stored. Two maps with the same default are therefore equal exactly when
  * they agree in every dimension.
  */
private[tensoralg] final class DimMap private (
    private val keys: IArray[Long], // dimension numbers, strictly ascending
    private val vals: IArray[Long], // values, none equal to `default`
    val default: Long
):

  /** Dimensions whose value differs from the default, ascending. */
  val support: IArray[Dim] = keys.map(Dim(_))

  /** The values in the support, in the same order as [[support]]. */
  def supportValues: IArray[Long] = vals

  /** The highest dimension in the support, if any. */
  def lastDim: Option[Dim] =
    if keys.length == 0 then None else Some(Dim(keys(keys.length - 1)))

  /** The value for `d`: the stored value if `d` is in the support, otherwise the default. */
  def apply(d: Dim): Long =
    val i = find(d.ordinal)
    if i >= 0 then vals(i) else default

  private def find(key: Long): Int =
    var lo = 0
    var hi = keys.length - 1
    var found = -1
    while found < 0 && lo <= hi do
      val mid = (lo + hi) >>> 1
      val k = keys(mid)
      if k < key then lo = mid + 1
      else if k > key then hi = mid - 1
      else found = mid
    found

  /** `{_X: 3, _Y: 5}`; `{}` when the support is empty. */
  def render: String =
    (0 until keys.length)
      .map(i => s"${Dim(keys(i)).name}: ${vals(i)}")
      .mkString("{", ", ", "}")

  override def equals(other: Any): Boolean = other match
    case that: DimMap =>
      default == that.default &&
      DimMap.sameLongs(keys, that.keys) &&
      DimMap.sameLongs(vals, that.vals)
    case _ => false

  override val hashCode: Int =
    var h = MurmurHash3.mix(0x5f3a1c27, default.##)
    var i = 0
    while i < keys.length do
      h = MurmurHash3.mix(h, keys(i).##)
      h = MurmurHash3.mix(h, vals(i).##)
      i += 1
    MurmurHash3.finalizeHash(h, keys.length)

end DimMap

private[tensoralg] object DimMap:

  /** Builds the canonical map: sorts the entries, rejects a dimension given more than once,
    * and drops entries equal to `default`.
    * @throws IllegalArgumentException if a dimension appears more than once
    */
  def apply(default: Long, entries: Iterable[DimEntry]): DimMap =
    val sorted = entries.toArray.sortBy(_.dim.ordinal)
    var i = 1
    while i < sorted.length do
      if sorted(i - 1).dim == sorted(i).dim then
        throw new IllegalArgumentException(s"dimension ${sorted(i).dim.name} is given more than once")
      i += 1
    val kept = sorted.filter(_.value != default)
    new DimMap(IArray.from(kept.map(_.dim.ordinal)), IArray.from(kept.map(_.value)), default)

  private def sameLongs(a: IArray[Long], b: IArray[Long]): Boolean =
    a.length == b.length && (0 until a.length).forall(i => a(i) == b(i))

end DimMap
