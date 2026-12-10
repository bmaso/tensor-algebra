package bmaso.tensoralg

/** A shape whose sizes may be size variables: `ShapeExpr(_X := H, _Y := 3)`.
  *
  * Like [[Shape]], a `ShapeExpr` gives every dimension a size, and all but finitely many sizes
  * are 1. Each size is either a number or a [[Size]] variable, which gets its value when the
  * program is compiled (see [[bind]]).
  *
  * A concrete size of 1 is the default and is not stored. A size variable is always kept,
  * even though it might later be bound to 1, so the '''declared support''' (the dimensions
  * not given a literal 1) can be larger than the support of the bound shape.
  */
final class ShapeExpr private (
    private val dims: IArray[Long],      // dimension numbers, strictly ascending
    private val terms: IArray[SizeTerm]  // no Fixed(1)
):

  /** The size along `d`: a number or a variable; `Fixed(1)` outside the declared support. */
  def apply(d: Dim): SizeTerm =
    var lo    = 0
    var hi    = dims.length - 1
    var found = -1
    val key   = d.ordinal
    while found < 0 && lo <= hi do
      val mid = (lo + hi) >>> 1
      if dims(mid) < key then lo = mid + 1
      else if dims(mid) > key then hi = mid - 1
      else found = mid
    if found >= 0 then terms(found) else SizeTerm.Fixed(1)

  /** The dimensions not given a literal size of 1, in ascending order. */
  val declaredSupport: IArray[Dim] = dims.map(Dim(_))

  /** The size variables this shape uses. */
  lazy val sizes: Set[Size] =
    terms.iterator.collect { case SizeTerm.Variable(s) => s }.toSet

  /** True when every size is a number. */
  def isConcrete: Boolean = sizes.isEmpty

  /** The concrete shape obtained by giving each size variable its value.
    *
    * A variable bound to 1 drops out of the resulting shape's support.
    *
    * @return `Left` with a message if a variable has no value, or a value less than 1
    */
  def bind(values: Map[Size, Long]): Either[String, Shape] =
    val entries = new Array[DimEntry](dims.length)
    var k       = 0
    var error   = Option.empty[String]
    while error.isEmpty && k < dims.length do
      val d = Dim(dims(k))
      terms(k) match
        case SizeTerm.Fixed(n) => entries(k) = d := n
        case SizeTerm.Variable(s) =>
          values.get(s) match
            case None                => error = Some(s"no value for size ${s.name}")
            case Some(v) if v < 1    => error = Some(s"size ${s.name} must be >= 1, got $v")
            case Some(v)             => entries(k) = d := v
      k += 1
    error.toLeft(Shape(entries.toSeq*))

  /** The declared support's dimensions with their sizes, in ascending order. */
  private[tensoralg] def entries: List[(Dim, SizeTerm)] =
    (0 until dims.length).map(k => (Dim(dims(k)), terms(k))).toList

  /** `{_X: h, _Y: 3}`; `{}` for a scalar. */
  private[tensoralg] def render: String =
    (0 until dims.length)
      .map(k => s"${Dim(dims(k)).name}: ${terms(k)}")
      .mkString("{", ", ", "}")

  override def equals(other: Any): Boolean = other match
    case that: ShapeExpr =>
      dims.length == that.dims.length &&
      (0 until dims.length).forall(k => dims(k) == that.dims(k) && terms(k) == that.terms(k))
    case _ => false

  override lazy val hashCode: Int =
    (0 until dims.length).foldLeft(0x2d4c11a3)((h, k) => (h * 31 + dims(k).##) * 31 + terms(k).##)

  /** `ShapeExpr{_X: h, _Y: 3}`. */
  override def toString: String = s"ShapeExpr$render"

end ShapeExpr

/** Making symbolic shapes from numbers and size variables, `ShapeExpr(_X := H, _Y := 3)`, or
  * from a concrete [[Shape]]. */
object ShapeExpr:

  /** The shape with every size 1. */
  val scalar: ShapeExpr = new ShapeExpr(IArray.empty[Long], IArray.empty[SizeTerm])

  /** `ShapeExpr(_X := H, _Y := 3)`: each entry gives a dimension a number or a size variable.
    * @throws IllegalArgumentException if a number is less than 1, or a dimension appears twice
    */
  def apply(entries: (DimEntry | SizeEntry)*): ShapeExpr =
    fromEntries(entries.map {
      case DimEntry(d, n)  => (d, SizeTerm.Fixed(n))
      case SizeEntry(d, s) => (d, SizeTerm.Variable(s))
    })

  /** A shape from dimension–size pairs.
    * @throws IllegalArgumentException if a number is less than 1, or a dimension appears twice
    */
  private[tensoralg] def fromEntries(entries: Seq[(Dim, SizeTerm)]): ShapeExpr =
    val pairs: Array[(Long, SizeTerm)] = entries.map { (d, t) =>
      t match
        case SizeTerm.Fixed(n) => checkArg(n >= 1, s"size along ${d.name} must be >= 1, got $n")
        case _                 => ()
      (d.ordinal, t)
    }.toArray
    val sorted = pairs.sortBy(_._1)
    var i = 1
    while i < sorted.length do
      if sorted(i - 1)._1 == sorted(i)._1 then
        throw new IllegalArgumentException(
          s"dimension ${Dim(sorted(i)._1).name} is given more than once"
        )
      i += 1
    val kept = sorted.filter(_._2 != SizeTerm.Fixed(1))
    new ShapeExpr(IArray.from(kept.map(_._1)), IArray.from(kept.map(_._2)))

  /** The same shape, as a `ShapeExpr` with no size variables. */
  def of(shape: Shape): ShapeExpr =
    ShapeExpr(shape.support.toSeq.map(d => d := shape(d))*)

end ShapeExpr

/** Concrete shapes where symbolic ones are expected. */
extension (shape: Shape)
  /** This shape as a [[ShapeExpr]] with no size variables. */
  def toExpr: ShapeExpr = ShapeExpr.of(shape)
