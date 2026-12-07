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
  * Valid dimensions are `0` to [[Dim.MaxOrdinal]]. The 52 named constants `_X`, `_Y`, …,
  * `_A`, `_XX`, …, `_AA` cover dimensions 0 to 51; any other dimension is written `Dim(n)`.
  */
opaque type Dim = Long

object Dim:

  /** The largest valid dimension number. One below `Long.MaxValue`, so that a shape's
    * dimensionality (its highest dimension plus one) always fits in a `Long`. */
  val MaxOrdinal: Long = Long.MaxValue - 1

  /** The dimension with number `n`.
    * @throws IllegalArgumentException if `n` is negative or greater than [[MaxOrdinal]]
    */
  def apply(n: Long): Dim =
    require(n >= 0 && n <= MaxOrdinal, s"a dimension must be in 0..$MaxOrdinal, got $n")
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

  // Naming scheme from the 2020 README: X, Y, Z, then W backwards to A, then the same
  // letters doubled.
  private val Letters = "XYZWVUTSRQPONMLKJIHGFEDCBA"
  private val Names: IArray[String] =
    IArray.from(Letters.map(c => s"_$c") ++ Letters.map(c => s"_$c$c"))

end Dim

val _X: Dim = 0L;  val _Y: Dim = 1L;  val _Z: Dim = 2L;  val _W: Dim = 3L
val _V: Dim = 4L;  val _U: Dim = 5L;  val _T: Dim = 6L;  val _S: Dim = 7L
val _R: Dim = 8L;  val _Q: Dim = 9L;  val _P: Dim = 10L; val _O: Dim = 11L
val _N: Dim = 12L; val _M: Dim = 13L; val _L: Dim = 14L; val _K: Dim = 15L
val _J: Dim = 16L; val _I: Dim = 17L; val _H: Dim = 18L; val _G: Dim = 19L
val _F: Dim = 20L; val _E: Dim = 21L; val _D: Dim = 22L; val _C: Dim = 23L
val _B: Dim = 24L; val _A: Dim = 25L

val _XX: Dim = 26L; val _YY: Dim = 27L; val _ZZ: Dim = 28L; val _WW: Dim = 29L
val _VV: Dim = 30L; val _UU: Dim = 31L; val _TT: Dim = 32L; val _SS: Dim = 33L
val _RR: Dim = 34L; val _QQ: Dim = 35L; val _PP: Dim = 36L; val _OO: Dim = 37L
val _NN: Dim = 38L; val _MM: Dim = 39L; val _LL: Dim = 40L; val _KK: Dim = 41L
val _JJ: Dim = 42L; val _II: Dim = 43L; val _HH: Dim = 44L; val _GG: Dim = 45L
val _FF: Dim = 46L; val _EE: Dim = 47L; val _DD: Dim = 48L; val _CC: Dim = 49L
val _BB: Dim = 50L; val _AA: Dim = 51L
