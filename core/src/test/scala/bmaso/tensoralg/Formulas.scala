package bmaso.tensoralg

import org.scalacheck.Gen

/** Random formulas of the scalar-function language, over random operand values, for property
  * tests on every executor. */
object Formulas:

  private val kinds = ElemKind.values.toList

  /** A random value of `kind`: an edge value, or one from a modest range. With `moderate`,
    * floating-point edge values are only those that can't overflow or be subnormal (NaN, the
    * infinities, both zeros and ordinary values). */
  def genValue(kind: ElemKind, moderate: Boolean = false): Gen[Any] =
    val ordinary: Gen[Any] = kind match
      case ElemKind.U8   => Gen.choose(0, 255)
      case ElemKind.I32  => Gen.choose(-1000, 1000)
      case ElemKind.I64  => Gen.choose(-100000L, 100000L)
      case ElemKind.F32  => Gen.choose(-50f, 50f)
      case ElemKind.F64  => Gen.choose(-50.0, 50.0)
      case ElemKind.Bool => Gen.oneOf(false, true)
    val edges = ScalarReference.edgeValues(kind).filter { v =>
      !moderate || (v match
        case f: Float  => f.isNaN || f.isInfinite || (math.abs(f) <= 100f && !FloatRules.isSubnormal(f))
        case d: Double => d.isNaN || d.isInfinite || (math.abs(d) <= 100.0 && !FloatRules.isSubnormal(d))
        case _         => true)
    }
    Gen.frequency(1 -> Gen.oneOf(edges), 3 -> ordinary)

  /** The operations at which a one-ulp difference in a floating-point argument can become a
    * large one: a jump (comparisons, casts to integers and `Bool`, `floor`, `%`), a pole or a
    * domain edge (`/`, `sqrt`, `log`, `pow`), or growth (`exp`). With `guarded`, their
    * floating-point arguments are operands or plain values, never computed values. */
  private def guardedUnary(op: UnaryOp): Boolean =
    Set(UnaryOp.Floor, UnaryOp.Sqrt, UnaryOp.Log, UnaryOp.Exp)(op)
  private def guardedBinary(op: BinaryOp): Boolean = Set(BinaryOp.Div, BinaryOp.Rem, BinaryOp.Pow)(op)
  private def floating(kind: ElemKind): Boolean = kind == ElemKind.F32 || kind == ElemKind.F64

  /** A random formula of element type `kind`, of the parameters `params`, at most `depth` deep;
    * with `guarded`, keeping computed floating-point values away from the operations above. */
  def genFormula(kind: ElemKind, params: List[Scalar[?]], depth: Int, guarded: Boolean = false): Gen[Scalar[Any]] =
    val et      = ElemType.of(kind).asInstanceOf[ElemType[Any]]
    val own     = params.filter(_.elemType.kind == kind)
    val literal = genValue(kind, guarded).map(v => new ScalarLiteral[Any](v, et): Scalar[Any])
    val leaves  = if own.isEmpty then literal else Gen.frequency(3 -> Gen.oneOf(own).map(_.asInstanceOf[Scalar[Any]]), 1 -> literal)
    if depth == 0 then leaves
    else
      def sub(k: ElemKind) = genFormula(k, params, depth - 1, guarded)
      // an argument of kind `k` for an operation that `guard`s it
      def arg(k: ElemKind, guard: Boolean) = if guarded && guard && floating(k) then genFormula(k, params, 0, guarded) else sub(k)
      val unary = Gen.oneOf(ScalarReference.unaryOps(kind)).flatMap(op => arg(kind, guardedUnary(op)).map(a => new ScalarUnary[Any](op, a)))
      val binary = Gen.oneOf(ScalarReference.binaryOps(kind)).flatMap { op =>
        Gen.oneOf(
          for a <- arg(kind, guardedBinary(op)); b <- arg(kind, guardedBinary(op)) yield new ScalarBinary[Any](op, a, b),
          arg(kind, guardedBinary(op)).map(a => new ScalarBinary[Any](op, a, a)) // a shared subexpression
        )
      }
      val select = for p <- sub(ElemKind.Bool); t <- sub(kind); f <- sub(kind) yield
        new ScalarSelect[Any](p.asInstanceOf[Scalar[Bool]], t, f)
      val cast = Gen.oneOf(kinds).flatMap(from => arg(from, !floating(kind)).map(a => new ScalarCast[Any](a, et): Scalar[Any]))
      val compare =
        for k <- Gen.oneOf(kinds); op <- Gen.oneOf(Comparison.values.toList); a <- arg(k, true); b <- arg(k, true)
        yield new ScalarCompare[Any](op, a, b).asInstanceOf[Scalar[Any]]
      val compound = if kind == ElemKind.Bool then Gen.oneOf(unary, binary, select, cast, compare) else Gen.oneOf(unary, binary, select, cast)
      Gen.frequency(1 -> leaves, 3 -> Gen.lzy(compound))

end Formulas
