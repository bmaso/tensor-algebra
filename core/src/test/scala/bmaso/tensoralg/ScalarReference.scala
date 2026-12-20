package bmaso.tensoralg

/** The scalar-function language's semantics, written out plainly on host values, independently
  * of the executors' code: what every executor's `map` is checked against. Integers wrap by
  * computing exactly (in `Long` or `BigInt`) and keeping the low bits; division follows XLA's
  * results; floating-point `min` and `max` are spelled out case by case. */
object ScalarReference:

  /** The value of `formula` when parameter `k` is `operand(k)`, a host value, at the element
    * `at` (for positions). */
  def eval(formula: Scalar[?], operand: Int => Any, at: Index = Index.origin): Any =
    def go(s: Scalar[?]): Any = s match
      case p: ScalarParam[?]    => operand(p.index)
      case p: ScalarPosition    => at(p.dim).toInt
      case l: ScalarLiteral[?]  => l.value
      case u: ScalarUnary[?]    => unary(u.op, u.elemType.kind, go(u.a))
      case b: ScalarBinary[?]   => binary(b.op, b.elemType.kind, go(b.a), go(b.b))
      case c: ScalarCompare[?]  => Comparison.holds(c.a.elemType.kind, c.op, go(c.a), go(c.b))
      case sel: ScalarSelect[?] => if go(sel.p).asInstanceOf[Boolean] then go(sel.onTrue) else go(sel.onFalse)
      case c: ScalarCast[?]     => Cast.converter(c.a.elemType.kind, c.elemType.kind)(go(c.a))
    go(formula)

  /** The value of `formula`, as [[eval]], and the largest finite absolute value of any
    * floating-point value computed on the way, the operands included: the scale a formula's
    * rounding errors are relative to. */
  def evalWithScale(formula: Scalar[?], operand: Int => Any, at: Index = Index.origin): (Any, Double) =
    var scale = 0.0
    def note(v: Any): Any =
      v match
        case f: Float if !f.isNaN && !f.isInfinite  => scale = math.max(scale, math.abs(f.toDouble))
        case d: Double if !d.isNaN && !d.isInfinite => scale = math.max(scale, math.abs(d))
        case _                                      => ()
      v
    def go(s: Scalar[?]): Any = note(s match
      case p: ScalarParam[?]    => operand(p.index)
      case p: ScalarPosition    => at(p.dim).toInt
      case l: ScalarLiteral[?]  => l.value
      case u: ScalarUnary[?]    => unary(u.op, u.elemType.kind, go(u.a))
      case b: ScalarBinary[?]   => binary(b.op, b.elemType.kind, go(b.a), go(b.b))
      case c: ScalarCompare[?]  => Comparison.holds(c.a.elemType.kind, c.op, go(c.a), go(c.b))
      case sel: ScalarSelect[?] =>
        // both branches count: an executor may compute both
        val (t, f) = (go(sel.onTrue), go(sel.onFalse))
        if go(sel.p).asInstanceOf[Boolean] then t else f
      case c: ScalarCast[?] => Cast.converter(c.a.elemType.kind, c.elemType.kind)(go(c.a)))
    val value = go(formula)
    (value, scale)

  private def signBit(x: Double): Boolean = java.lang.Double.doubleToRawLongBits(x) < 0

  private def floatMin(a: Double, b: Double): Double =
    if a.isNaN || b.isNaN then Double.NaN
    else if a == b then (if signBit(a) then a else b) // equal: the same, or 0.0 and -0.0
    else if a < b then a
    else b

  private def floatMax(a: Double, b: Double): Double =
    if a.isNaN || b.isNaN then Double.NaN
    else if a == b then (if signBit(a) then b else a)
    else if a > b then a
    else b

  def unary(op: UnaryOp, kind: ElemKind, a: Any): Any = (kind, a) match
    case (ElemKind.U8, x: Int) =>
      op match
        case UnaryOp.Neg => (256 - x) % 256
        case UnaryOp.Abs => x
        case _           => fail(op, kind)
    case (ElemKind.I32, x: Int) =>
      op match
        case UnaryOp.Neg => (-x.toLong).toInt
        case UnaryOp.Abs => if x == Int.MinValue then x else math.abs(x)
        case _           => fail(op, kind)
    case (ElemKind.I64, x: Long) =>
      op match
        case UnaryOp.Neg => (-BigInt(x)).longValue
        case UnaryOp.Abs => BigInt(x).abs.longValue
        case _           => fail(op, kind)
    case (ElemKind.F32, x: Float) =>
      op match
        case UnaryOp.Neg => -x
        case UnaryOp.Abs => java.lang.Float.intBitsToFloat(java.lang.Float.floatToRawIntBits(x) & 0x7fffffff)
        case UnaryOp.Not => fail(op, kind)
        case other       => function(other, x.toDouble).toFloat
    case (ElemKind.F64, x: Double) =>
      op match
        case UnaryOp.Neg => -x
        case UnaryOp.Abs => java.lang.Double.longBitsToDouble(java.lang.Double.doubleToRawLongBits(x) & Long.MaxValue)
        case UnaryOp.Not => fail(op, kind)
        case other       => function(other, x)
    case (ElemKind.Bool, x: Boolean) if op == UnaryOp.Not => !x
    case _                                              => fail(op, kind)

  private def function(op: UnaryOp, x: Double): Double = op match
    case UnaryOp.Sqrt  => StrictMath.sqrt(x)
    case UnaryOp.Exp   => StrictMath.exp(x)
    case UnaryOp.Log   => StrictMath.log(x)
    case UnaryOp.Sin   => StrictMath.sin(x)
    case UnaryOp.Cos   => StrictMath.cos(x)
    case UnaryOp.Tanh  => StrictMath.tanh(x)
    case UnaryOp.Floor => StrictMath.floor(x)
    case other         => throw new IllegalArgumentException(s"$other isn't a function")

  def binary(op: BinaryOp, kind: ElemKind, a: Any, b: Any): Any = (kind, a, b) match
    case (ElemKind.U8, x: Int, y: Int) =>
      op match
        case BinaryOp.Add => (x + y) % 256
        case BinaryOp.Sub => Math.floorMod(x - y, 256)
        case BinaryOp.Mul => (x * y) % 256
        case BinaryOp.Div => if y == 0 then 255 else x / y
        case BinaryOp.Rem => if y == 0 then x else x % y
        case BinaryOp.Min => x.min(y)
        case BinaryOp.Max => x.max(y)
        case _            => fail(op, kind)
    case (ElemKind.I32, x: Int, y: Int) =>
      op match
        case BinaryOp.Add => (BigInt(x) + y).intValue
        case BinaryOp.Sub => (BigInt(x) - y).intValue
        case BinaryOp.Mul => (BigInt(x) * y).intValue
        case BinaryOp.Div => if y == 0 then -1 else (BigInt(x) / y).intValue // BigInt truncates; MIN / -1 wraps to MIN
        case BinaryOp.Rem => if y == 0 then x else (BigInt(x) % y).intValue
        case BinaryOp.Min => x.min(y)
        case BinaryOp.Max => x.max(y)
        case _            => fail(op, kind)
    case (ElemKind.I64, x: Long, y: Long) =>
      op match
        case BinaryOp.Add => (BigInt(x) + y).longValue
        case BinaryOp.Sub => (BigInt(x) - y).longValue
        case BinaryOp.Mul => (BigInt(x) * y).longValue
        case BinaryOp.Div => if y == 0L then -1L else (BigInt(x) / y).longValue
        case BinaryOp.Rem => if y == 0L then x else (BigInt(x) % y).longValue
        case BinaryOp.Min => x.min(y)
        case BinaryOp.Max => x.max(y)
        case _            => fail(op, kind)
    case (ElemKind.F32, x: Float, y: Float) =>
      op match
        case BinaryOp.Add => x + y
        case BinaryOp.Sub => x - y
        case BinaryOp.Mul => x * y
        case BinaryOp.Div => x / y
        case BinaryOp.Rem => x % y
        case BinaryOp.Min => floatMin(x.toDouble, y.toDouble).toFloat
        case BinaryOp.Max => floatMax(x.toDouble, y.toDouble).toFloat
        case BinaryOp.Pow => StrictMath.pow(x.toDouble, y.toDouble).toFloat
        case _            => fail(op, kind)
    case (ElemKind.F64, x: Double, y: Double) =>
      op match
        case BinaryOp.Add => x + y
        case BinaryOp.Sub => x - y
        case BinaryOp.Mul => x * y
        case BinaryOp.Div => x / y
        case BinaryOp.Rem => x % y
        case BinaryOp.Min => floatMin(x, y)
        case BinaryOp.Max => floatMax(x, y)
        case BinaryOp.Pow => StrictMath.pow(x, y)
        case _            => fail(op, kind)
    case (ElemKind.Bool, x: Boolean, y: Boolean) =>
      op match
        case BinaryOp.And => x && y
        case BinaryOp.Or  => x || y
        case BinaryOp.Xor => x != y
        case _            => fail(op, kind)
    case _ => fail(op, kind)

  /** The operations defined for each kind. */
  def unaryOps(kind: ElemKind): List[UnaryOp] = kind match
    case ElemKind.F32 | ElemKind.F64 => UnaryOp.values.toList.filterNot(_ == UnaryOp.Not)
    case ElemKind.Bool               => List(UnaryOp.Not)
    case _                           => List(UnaryOp.Neg, UnaryOp.Abs)

  def binaryOps(kind: ElemKind): List[BinaryOp] = kind match
    case ElemKind.F32 | ElemKind.F64 => List(BinaryOp.Add, BinaryOp.Sub, BinaryOp.Mul, BinaryOp.Div, BinaryOp.Rem, BinaryOp.Min, BinaryOp.Max, BinaryOp.Pow)
    case ElemKind.Bool               => List(BinaryOp.And, BinaryOp.Or, BinaryOp.Xor)
    case _                           => List(BinaryOp.Add, BinaryOp.Sub, BinaryOp.Mul, BinaryOp.Div, BinaryOp.Rem, BinaryOp.Min, BinaryOp.Max)

  /** Values at the edges of each kind: wrap-around, division by zero and -1, NaN, the
    * infinities, both zeros, subnormals and the functions' domain edges. */
  def edgeValues(kind: ElemKind): List[Any] = kind match
    case ElemKind.U8  => List(0, 1, 2, 7, 127, 128, 200, 254, 255)
    case ElemKind.I32 => List(0, 1, -1, 2, -2, 7, -7, 1000000, Int.MaxValue, Int.MinValue, Int.MinValue + 1)
    case ElemKind.I64 => List(0L, 1L, -1L, 3L, -3L, 1L << 40, Long.MaxValue, Long.MinValue, Long.MinValue + 1)
    case ElemKind.F32 =>
      List(0f, -0f, 1f, -1f, 0.5f, 2.5f, -2.5f, 3.7f, 100f, 1e30f, -1e-30f, Float.MinPositiveValue, Float.PositiveInfinity,
        Float.NegativeInfinity, Float.NaN)
    case ElemKind.F64 =>
      List(0.0, -0.0, 1.0, -1.0, 0.5, 2.5, -2.5, 3.7, 100.0, 1e300, -1e-300, Double.MinPositiveValue, Double.PositiveInfinity,
        Double.NegativeInfinity, Double.NaN)
    case ElemKind.Bool => List(false, true)

  private def fail(op: Any, kind: ElemKind): Nothing = throw new IllegalArgumentException(s"no $op for $kind")

end ScalarReference
