package bmaso.tensoralg

import scala.reflect.ClassTag

/** A dimension (axis) identity.
  *
  * Dimensions are absolute natural numbers: `_X` is dimension 0, `_Y` is dimension 1,
  * `_Z` is 2, and so on. Their order is a property of the dimensions themselves, not of any
  * shape: a shape maps dimensions to sizes, it does not list them.
  *
  * Conceptually every tensor has a size in every dimension, and every index has a coordinate
  * in every dimension. All but finitely many sizes are 1, and all but finitely many
  * coordinates are 0. See [[Shape]] and [[Index]].
  *
  * Valid dimensions are `0` to [[Dim.MaxOrdinal]]. The 52 named constants cover dimensions 0
  * to 51: `_X`, `_Y`, `_Z`, `_W`, then `_A` to `_V` (4 to 25), then the same 26 letters
  * doubled, `_XX` to `_VV` (26 to 51). Any other dimension is written `Dim(n)`.
  */
opaque type Dim = Long

/** Dimensions by number, and the operations on them: `ordinal`, `name`, and `:=`, which pairs
  * a dimension with a size, a coordinate or a size variable. */
object Dim:

  /** The largest valid dimension number. One below `Long.MaxValue`, so that a shape's
    * dimensionality (its highest dimension plus one) always fits in a `Long`. */
  val MaxOrdinal: Long = Long.MaxValue - 1

  /** The dimension with number `n`.
    * @throws IllegalArgumentException if `n` is negative or greater than [[MaxOrdinal]]
    */
  def apply(n: Long): Dim =
    checkArg(n >= 0 && n <= MaxOrdinal, s"a dimension must be in 0..$MaxOrdinal, got $n")
    n

  /** Dimensions are ordered by their numbers. */
  given Ordering[Dim] = Ordering.Long

  /** Allows arrays of `Dim` (including `IArray[Dim]`) to be created where `Dim` is opaque. */
  given ClassTag[Dim] = ClassTag.Long

  extension (d: Dim)

    /** This dimension's number: 0 for `_X`, 1 for `_Y`, and so on. */
    def ordinal: Long = d

    /** `_X`, `_Y`, … for the 52 named dimensions, and `Dim(n)` for any other. */
    def name: String = if d < Names.length then Names(d.toInt) else s"Dim($d)"

    /** Pairs this dimension with a value, e.g. `_X := 3` for a size or a coordinate. */
    def :=(value: Long): DimEntry = DimEntry(d, value)

    /** Pairs this dimension with a size variable, e.g. `_X := H`, for a [[ShapeExpr]]. */
    def :=(size: Size): SizeEntry = SizeEntry(d, size)

  // X, Y, Z, W, then the rest of the alphabet in order; then the same letters doubled.
  private val Letters = "XYZWABCDEFGHIJKLMNOPQRSTUV"
  private val Names: IArray[String] =
    IArray.from(Letters.map(c => s"_$c") ++ Letters.map(c => s"_$c$c"))

end Dim

/** The named dimensions: `_X` (0), `_Y` (1), `_Z` (2), `_W` (3), `_A` (4) to `_V` (25), and
  * the same letters doubled, `_XX` (26) to `_VV` (51). */
val _X: Dim = 0L;   val _Y: Dim = 1L;   val _Z: Dim = 2L;   val _W: Dim = 3L
val _A: Dim = 4L;   val _B: Dim = 5L;   val _C: Dim = 6L;   val _D: Dim = 7L
val _E: Dim = 8L;   val _F: Dim = 9L;   val _G: Dim = 10L;  val _H: Dim = 11L
val _I: Dim = 12L;  val _J: Dim = 13L;  val _K: Dim = 14L;  val _L: Dim = 15L
val _M: Dim = 16L;  val _N: Dim = 17L;  val _O: Dim = 18L;  val _P: Dim = 19L
val _Q: Dim = 20L;  val _R: Dim = 21L;  val _S: Dim = 22L;  val _T: Dim = 23L
val _U: Dim = 24L;  val _V: Dim = 25L

val _XX: Dim = 26L;  val _YY: Dim = 27L;  val _ZZ: Dim = 28L;  val _WW: Dim = 29L
val _AA: Dim = 30L;  val _BB: Dim = 31L;  val _CC: Dim = 32L;  val _DD: Dim = 33L
val _EE: Dim = 34L;  val _FF: Dim = 35L;  val _GG: Dim = 36L;  val _HH: Dim = 37L
val _II: Dim = 38L;  val _JJ: Dim = 39L;  val _KK: Dim = 40L;  val _LL: Dim = 41L
val _MM: Dim = 42L;  val _NN: Dim = 43L;  val _OO: Dim = 44L;  val _PP: Dim = 45L
val _QQ: Dim = 46L;  val _RR: Dim = 47L;  val _SS: Dim = 48L;  val _TT: Dim = 49L
val _UU: Dim = 50L;  val _VV: Dim = 51L
