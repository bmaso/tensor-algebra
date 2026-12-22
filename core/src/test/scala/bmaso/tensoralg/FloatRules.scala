package bmaso.tensoralg

/** How an executor's floating-point results are compared with [[ScalarReference]]'s, by the
  * rules in the guide's "Differences between platforms":
  *
  *  - integers, `Bool`, comparisons, `select`, casts, and a single `+ - * / %`, `sqrt`,
  *    `floor`, `abs`, negation, `min` or `max` are exact everywhere (IEEE 754 defines them);
  *  - the functions `exp`, `log`, `sin`, `cos`, `tanh` and `pow` agree within a bound in units
  *    in the last place (ulps), measured per function, element type and platform;
  *  - a formula of several floating-point operations agrees within a tolerance relative to the
  *    largest value it computes on the way, since roundings and fused multiply-adds compound;
  *  - some operations on some platforms don't handle subnormal values: they may treat them as
  *    zero, or compute with them inaccurately.
  *
  * @param bounds          each function's ulp bound, by function name and element kind
  * @param defaultBound    the bound for a function with none in `bounds`: a platform not yet
  *   measured
  * @param flushes         the operations, by name, that don't handle subnormal values: their
  *   results with a subnormal argument aren't checked, and a subnormal result may be zero;
  *   `"*"` for every operation
  * @param exactF64        whether `F64` is IEEE 754 doubles (not on a TPU, which emulates it):
  *   if not, `F64` results agree within 1e-12 relative to their size (at least 1) rather than
  *   in ulps
  * @param f32Tolerance    a whole `F32` formula's tolerance, relative to its largest
  *   intermediate
  * @param f64Tolerance    the same for `F64`
  * @param f64Limits       on a platform whose `F64` has a narrower range than IEEE 754's, the
  *   smallest and largest magnitudes it keeps: a result beyond the largest must be an infinity
  *   of its sign, one below the smallest may be a zero or any value of its sign below the
  *   smallest (kept with less precision), and results with an argument outside
  *   the limits, or of a formula whose largest intermediate is beyond them, aren't checked
  */
final case class FloatRules(
    bounds: Map[(String, ElemKind), Int],
    defaultBound: Int,
    flushes: Set[String],
    exactF64: Boolean,
    f32Tolerance: Double,
    f64Tolerance: Double,
    f64Limits: Option[(Double, Double)] = None
):

  /** The ulp bound for one operation, by name, on `kind`: 0 for the exact ones. */
  def bound(op: String, kind: ElemKind): Int =
    if !FloatRules.Functions(op) then 0 else bounds.getOrElse((op, kind), defaultBound)

  /** Whether `op` may treat subnormal values as zero. */
  def flushesSubnormals(op: String): Boolean = flushes("*") || flushes(op)

  /** Whether `x` is an `F64` value outside [[f64Limits]]: not zero, not infinite, and smaller
    * or larger than the platform's `F64` keeps. */
  def outOfRange(x: Any): Boolean = (x, f64Limits) match
    case (d: Double, Some((smallest, largest))) =>
      d != 0.0 && !d.isInfinite && !d.isNaN && (math.abs(d) < smallest || math.abs(d) > largest)
    case _ => false

  /** Whether `actual` is within `ulps` of `expected`, both values of `kind`. Values of other
    * kinds are compared exactly. On emulated `F64`, within 1e-12 relative to the value's size
    * (at least 1) instead, and
    * outside [[f64Limits]] as they say. */
  def agrees(kind: ElemKind, expected: Any, actual: Any, ulps: Int): Boolean =
    (kind, expected, actual) match
      case (ElemKind.F64, e: Double, a: Double) if outOfRange(e) =>
        if math.abs(e) > f64Limits.get._2 then a == (if e > 0 then Double.PositiveInfinity else Double.NegativeInfinity)
        else a == 0.0 || (math.abs(a) < f64Limits.get._1 && math.signum(a) == math.signum(e))
      case (ElemKind.F64, e: Double, a: Double) if !exactF64 => FloatRules.near(e, a, 1e-12, math.abs(e))
      case (ElemKind.F32, e: Float, a: Float)                => FloatRules.ulps(e, a) <= ulps
      case (ElemKind.F64, e: Double, a: Double)              => FloatRules.ulps(e, a) <= ulps
      case _                                                 => expected == actual

  /** Whether a formula's result `actual` agrees with `expected`, for a formula whose largest
    * intermediate, by absolute value, is `scale`: exactly where it is exact, otherwise within
    * the formula tolerance relative to `scale`. */
  def formulaAgrees(expected: Any, actual: Any, scale: Double): Boolean =
    (expected, actual) match
      case (e: Float, a: Float)   => FloatRules.near(e.toDouble, a.toDouble, f32Tolerance, scale)
      case (e: Double, a: Double) =>
        f64Limits.exists((_, largest) => scale > largest) || FloatRules.near(e, a, f64Tolerance, scale)
      case _                      => expected == actual

end FloatRules

object FloatRules:

  /** The operations whose results aren't defined exactly by IEEE 754. */
  val Functions: Set[String] = Set("exp", "log", "sin", "cos", "tanh", "pow")

  /** The CPU executor: exactly the reference. */
  val exact: FloatRules = FloatRules(Map.empty, 0, Set.empty, exactF64 = true, f32Tolerance = 0.0, f64Tolerance = 0.0)

  /** The distance between two values in units in the last place: 0 for the same value (NaN
    * for NaN), and each step from one representable value to the next counting 1, +0.0 and
    * -0.0 being one step apart. A NaN and a number are infinitely far apart. */
  def ulps(a: Float, b: Float): Long =
    if a.isNaN || b.isNaN then (if a.isNaN && b.isNaN then 0L else Long.MaxValue)
    else math.abs(ordered(java.lang.Float.floatToRawIntBits(a)) - ordered(java.lang.Float.floatToRawIntBits(b)))

  def ulps(a: Double, b: Double): Long =
    if a.isNaN || b.isNaN then (if a.isNaN && b.isNaN then 0L else Long.MaxValue)
    else
      val d = BigInt(ordered(java.lang.Double.doubleToRawLongBits(a))) - BigInt(ordered(java.lang.Double.doubleToRawLongBits(b)))
      if d.abs > BigInt(Long.MaxValue) then Long.MaxValue else d.abs.toLong

  // The bits of a float as a number that orders like the float: negatives below zero.
  private def ordered(bits: Int): Long  = if bits < 0 then -(bits & 0x7fffffff).toLong - 1L else bits.toLong
  private def ordered(bits: Long): Long = if bits < 0 then -(bits & Long.MaxValue) - 1L else bits

  /** Whether `a` and `b` agree within `tolerance` relative to `scale` (at least 1): NaN and the
    * infinities must match exactly. */
  def near(a: Double, b: Double, tolerance: Double, scale: Double): Boolean =
    if a.isNaN || b.isNaN then a.isNaN && b.isNaN
    else if a.isInfinite || b.isInfinite then a == b
    else math.abs(a - b) <= tolerance * math.max(1.0, scale)

  /** Whether `x` is subnormal: not zero, and smaller than the smallest normal value. */
  def isSubnormal(x: Any): Boolean = x match
    case f: Float  => f != 0f && math.abs(f) < java.lang.Float.MIN_NORMAL
    case d: Double => d != 0.0 && math.abs(d) < java.lang.Double.MIN_NORMAL
    case _         => false

  /** `x`, or a zero of its sign if it is subnormal. */
  def flushed(x: Any): Any = x match
    case f: Float if isSubnormal(f)  => if f < 0f then -0f else 0f
    case d: Double if isSubnormal(d) => if d < 0.0 then -0.0 else 0.0
    case other                       => other

end FloatRules
