package bmaso.tensoralg

/** One element of a tensor, symbolically: a parameter of a [[map]]'s formula, or something
  * computed from parameters. Calling `map`'s function builds a tree of these; it computes
  * nothing, and every executor translates the tree into its own code.
  *
  * {{{
  * map(u, prev, lap)((u, p, l) => u * 2.0 - p + l * 0.25)
  * }}}
  *
  * The operations follow the element type's rules, written out in the operations reference's
  * "The scalar-function language":
  *  - arithmetic (`+`, `-`, `*`, `/`, `%`, negation), `min`, `max` and `abs` on numbers, where
  *    integers wrap around and floating point is IEEE 754;
  *  - comparisons on every type, giving `Scalar[Bool]`;
  *  - `sqrt`, `exp`, `log`, `sin`, `cos`, `tanh`, `floor` and `pow` on `F32` and `F64`;
  *  - `&&`, `||`, `^`, `!` and `select` on `Bool`;
  *  - `cast` between any two types.
  *
  * Where a scalar is expected, a plain value can be given instead, of the element type's host
  * type; for `F32` and `F64` also a `Double`, `Float` or `Int`, rounded to the type, and for
  * `I64` also an `Int`. It is checked when the formula is built: `b + 300` is rejected for a
  * `U8` `b`. A plain value goes on the right of an operator: `u * 2.0`, not `2.0 * u`.
  *
  * A scalar used twice, through a `val`, is computed once per element.
  */
sealed abstract class Scalar[E] private[tensoralg] ():

  /** This scalar's element type. */
  def elemType: ElemType[E]

  /** The scalars this one is computed from. */
  private[tensoralg] def kids: List[Scalar[?]]

  // --- arithmetic --------------------------------------------------------------------------

  /** The sum: wraps around for integers. */
  final def +(b: Scalar[E] | LiteralOf[E])(using IsNumber[E]): Scalar[E] = binary(BinaryOp.Add, b)

  /** The difference: wraps around for integers. */
  final def -(b: Scalar[E] | LiteralOf[E])(using IsNumber[E]): Scalar[E] = binary(BinaryOp.Sub, b)

  /** The product: wraps around for integers. */
  final def *(b: Scalar[E] | LiteralOf[E])(using IsNumber[E]): Scalar[E] = binary(BinaryOp.Mul, b)

  /** The quotient. Integers truncate towards zero; dividing by zero gives -1 for `I32` and
    * `I64` and 255 for `U8`, and the most negative value divided by -1 is itself. */
  final def /(b: Scalar[E] | LiteralOf[E])(using IsNumber[E]): Scalar[E] = binary(BinaryOp.Div, b)

  /** The remainder of `/`, with the dividend's sign; floating point as C's `fmod`. A remainder
    * by zero is the dividend itself for integers, NaN for floating point. */
  final def %(b: Scalar[E] | LiteralOf[E])(using IsNumber[E]): Scalar[E] = binary(BinaryOp.Rem, b)

  /** The negation: wraps around for integers (for `U8`, `256 - x`). */
  final def unary_-(using IsNumber[E]): Scalar[E] = unary(UnaryOp.Neg)

  /** The smaller: NaN if either is NaN, and -0.0 is smaller than 0.0. */
  final def min(b: Scalar[E] | LiteralOf[E])(using IsNumber[E]): Scalar[E] = binary(BinaryOp.Min, b)

  /** The larger: NaN if either is NaN, and 0.0 is larger than -0.0. */
  final def max(b: Scalar[E] | LiteralOf[E])(using IsNumber[E]): Scalar[E] = binary(BinaryOp.Max, b)

  /** The absolute value. For integers it wraps: the most negative value is its own. */
  final def abs(using IsNumber[E]): Scalar[E] = unary(UnaryOp.Abs)

  // --- floating-point functions: StrictMath's, computed in F64 for F32 and rounded once ----

  /** The square root; NaN below zero, and -0.0 for -0.0. */
  final def sqrt(using IsFloat[E]): Scalar[E] = unary(UnaryOp.Sqrt)

  /** e to this power. */
  final def exp(using IsFloat[E]): Scalar[E] = unary(UnaryOp.Exp)

  /** The natural logarithm: -∞ at zero, NaN below. */
  final def log(using IsFloat[E]): Scalar[E] = unary(UnaryOp.Log)

  /** The sine, of an angle in radians. */
  final def sin(using IsFloat[E]): Scalar[E] = unary(UnaryOp.Sin)

  /** The cosine, of an angle in radians. */
  final def cos(using IsFloat[E]): Scalar[E] = unary(UnaryOp.Cos)

  /** The hyperbolic tangent. */
  final def tanh(using IsFloat[E]): Scalar[E] = unary(UnaryOp.Tanh)

  /** The largest whole number not greater than this one. */
  final def floor(using IsFloat[E]): Scalar[E] = unary(UnaryOp.Floor)

  /** This value to the power `b`, as `StrictMath.pow`. */
  final def pow(b: Scalar[E] | LiteralOf[E])(using IsFloat[E]): Scalar[E] = binary(BinaryOp.Pow, b)

  // --- comparisons, as the compare primitive's -----------------------------------------------

  /** Whether this equals `b`. Floating point is IEEE 754: NaN equals nothing, -0.0 equals 0.0. */
  final def ===(b: Scalar[E] | LiteralOf[E]): Scalar[Bool] = compare(Comparison.Eq, b)

  /** Whether this differs from `b`. */
  final def =!=(b: Scalar[E] | LiteralOf[E]): Scalar[Bool] = compare(Comparison.Ne, b)

  /** Whether this is less than `b`; `U8` compares unsigned, and `Bool` orders `false` first. */
  final def <(b: Scalar[E] | LiteralOf[E]): Scalar[Bool] = compare(Comparison.Lt, b)

  /** Whether this is at most `b`. */
  final def <=(b: Scalar[E] | LiteralOf[E]): Scalar[Bool] = compare(Comparison.Le, b)

  /** Whether this is greater than `b`. */
  final def >(b: Scalar[E] | LiteralOf[E]): Scalar[Bool] = compare(Comparison.Gt, b)

  /** Whether this is at least `b`. */
  final def >=(b: Scalar[E] | LiteralOf[E]): Scalar[Bool] = compare(Comparison.Ge, b)

  // --- conversion ----------------------------------------------------------------------------

  /** This value converted to element type `T`, by the `cast` primitive's rules: integers wrap
    * when narrowed; floating point to integer truncates and saturates, NaN to 0; to `Bool`,
    * whether the value isn't zero. A cast to this scalar's own type is the scalar itself. */
  final def cast[T](using et: ElemType[T]): Scalar[T] =
    if et.kind == elemType.kind then this.asInstanceOf[Scalar[T]]
    else new ScalarCast[T](this, et)

  // --- building ------------------------------------------------------------------------------

  private def binary(op: BinaryOp, b: Scalar[E] | LiteralOf[E]): Scalar[E] =
    new ScalarBinary[E](op, this, Scalar.operand(elemType, b))

  private def unary(op: UnaryOp): Scalar[E] = new ScalarUnary[E](op, this)

  private def compare(op: Comparison, b: Scalar[E] | LiteralOf[E]): Scalar[Bool] =
    new ScalarCompare[E](op, this, Scalar.operand(elemType, b))

end Scalar

/** The plain values a formula accepts where a `Scalar[E]` is expected: the host type, and for
  * floating point and `I64` also the narrower or wider Scala types, converted when the formula
  * is built. */
type LiteralOf[E] = E match
  case U8   => Int
  case I32  => Int
  case I64  => Long | Int
  case F32  => Float | Double | Int
  case F64  => Double | Float | Int
  case Bool => Boolean

/** Evidence that `E` is a number type: `U8`, `I32`, `I64`, `F32` or `F64`. */
sealed trait IsNumber[E]

/** The number types. */
object IsNumber:
  given u8: IsNumber[U8]   = new IsNumber[U8] {}
  given i32: IsNumber[I32] = new IsNumber[I32] {}
  given i64: IsNumber[I64] = new IsNumber[I64] {}
  given f32: IsNumber[F32] = new IsNumber[F32] {}
  given f64: IsNumber[F64] = new IsNumber[F64] {}

/** Evidence that `E` is a floating-point type: `F32` or `F64`. */
sealed trait IsFloat[E]

/** The floating-point types. */
object IsFloat:
  given f32: IsFloat[F32] = new IsFloat[F32] {}
  given f64: IsFloat[F64] = new IsFloat[F64] {}

/** The operations on `Bool` scalars, and making scalars from plain values. */
object Scalar:

  extension (p: Scalar[Bool])

    /** Whether both hold. */
    def &&(q: Scalar[Bool] | Boolean): Scalar[Bool] = new ScalarBinary[Bool](BinaryOp.And, p, operand(ElemType.bool, q))

    /** Whether either holds. */
    def ||(q: Scalar[Bool] | Boolean): Scalar[Bool] = new ScalarBinary[Bool](BinaryOp.Or, p, operand(ElemType.bool, q))

    /** Whether exactly one holds. */
    def ^(q: Scalar[Bool] | Boolean): Scalar[Bool] = new ScalarBinary[Bool](BinaryOp.Xor, p, operand(ElemType.bool, q))

    /** Whether this doesn't hold. */
    def unary_! : Scalar[Bool] = new ScalarUnary[Bool](UnaryOp.Not, p)

    /** `onTrue` where this holds, `onFalse` where it doesn't. With two plain values, nothing
      * gives the element type, so it is written: `p.select[F32](1.0, 0.0)`. */
    def select[E](onTrue: Scalar[E] | LiteralOf[E], onFalse: Scalar[E] | LiteralOf[E])(using et: ElemType[E]): Scalar[E] =
      new ScalarSelect[E](p, operand(et, onTrue), operand(et, onFalse))

  end extension

  /** `value` as a scalar of element type `et`: itself if it is one, otherwise a literal.
    * @throws IllegalArgumentException if a plain value isn't valid for `et`
    */
  private[tensoralg] def operand[E](et: ElemType[E], value: Any): Scalar[E] =
    value match
      case s: Scalar[?] => s.asInstanceOf[Scalar[E]]
      case v            => new ScalarLiteral[E](literal(et, v), et)

  /** A plain value converted to `et`'s host type.
    * @throws IllegalArgumentException if it isn't a valid value of `et`
    */
  private[tensoralg] def literal(et: ElemType[?], value: Any): Any =
    def invalid: Nothing = throw new IllegalArgumentException(s"$value is not a valid ${et.name}")
    (et.kind, value) match
      case (ElemKind.U8, v: Int)       => if v >= 0 && v <= 255 then v else invalid
      case (ElemKind.I32, v: Int)      => v
      case (ElemKind.I64, v: Long)     => v
      case (ElemKind.I64, v: Int)      => v.toLong
      case (ElemKind.F32, v: Float)    => v
      case (ElemKind.F32, v: Double)   => v.toFloat
      case (ElemKind.F32, v: Int)      => v.toFloat
      case (ElemKind.F64, v: Double)   => v
      case (ElemKind.F64, v: Float)    => v.toDouble
      case (ElemKind.F64, v: Int)      => v.toDouble
      case (ElemKind.Bool, v: Boolean) => v
      case _                           => invalid

end Scalar

/** The unary operations of the scalar-function language. */
private[tensoralg] enum UnaryOp(val name: String):
  case Neg   extends UnaryOp("-")
  case Abs   extends UnaryOp("abs")
  case Not   extends UnaryOp("!")
  case Sqrt  extends UnaryOp("sqrt")
  case Exp   extends UnaryOp("exp")
  case Log   extends UnaryOp("log")
  case Sin   extends UnaryOp("sin")
  case Cos   extends UnaryOp("cos")
  case Tanh  extends UnaryOp("tanh")
  case Floor extends UnaryOp("floor")

/** The binary operations of the scalar-function language, other than comparisons. */
private[tensoralg] enum BinaryOp(val name: String):
  case Add extends BinaryOp("+")
  case Sub extends BinaryOp("-")
  case Mul extends BinaryOp("*")
  case Div extends BinaryOp("/")
  case Rem extends BinaryOp("%")
  case Min extends BinaryOp("min")
  case Max extends BinaryOp("max")
  case Pow extends BinaryOp("pow")
  case And extends BinaryOp("&&")
  case Or  extends BinaryOp("||")
  case Xor extends BinaryOp("^")

/** The `index`-th operand's element, a parameter of a formula. */
private[tensoralg] final class ScalarParam[E](val index: Int, val elemType: ElemType[E]) extends Scalar[E]:
  private[tensoralg] def kids: List[Scalar[?]] = Nil

/** The current element's index along `dim`, from 0; 0 along a dimension outside the result's
  * support. See [[position]]. */
private[tensoralg] final class ScalarPosition(val dim: Dim) extends Scalar[I32]:
  def elemType: ElemType[I32]                  = ElemType.i32
  private[tensoralg] def kids: List[Scalar[?]] = Nil

/** A plain value: `value` is a valid host value of `elemType`. */
private[tensoralg] final class ScalarLiteral[E](val value: Any, val elemType: ElemType[E]) extends Scalar[E]:
  private[tensoralg] def kids: List[Scalar[?]] = Nil

private[tensoralg] final class ScalarUnary[E](val op: UnaryOp, val a: Scalar[E]) extends Scalar[E]:
  def elemType: ElemType[E]                    = a.elemType
  private[tensoralg] def kids: List[Scalar[?]] = List(a)

private[tensoralg] final class ScalarBinary[E](val op: BinaryOp, val a: Scalar[E], val b: Scalar[E]) extends Scalar[E]:
  def elemType: ElemType[E]                    = a.elemType
  private[tensoralg] def kids: List[Scalar[?]] = List(a, b)

private[tensoralg] final class ScalarCompare[E](val op: Comparison, val a: Scalar[E], val b: Scalar[E]) extends Scalar[Bool]:
  def elemType: ElemType[Bool]                 = ElemType.bool
  private[tensoralg] def kids: List[Scalar[?]] = List(a, b)

private[tensoralg] final class ScalarSelect[E](val p: Scalar[Bool], val onTrue: Scalar[E], val onFalse: Scalar[E])
    extends Scalar[E]:
  def elemType: ElemType[E]                    = onTrue.elemType
  private[tensoralg] def kids: List[Scalar[?]] = List(p, onTrue, onFalse)

private[tensoralg] final class ScalarCast[T](val a: Scalar[?], val elemType: ElemType[T]) extends Scalar[T]:
  private[tensoralg] def kids: List[Scalar[?]] = List(a)

/** A formula's nodes, each once, in dependency order (every node after the nodes it uses). */
private[tensoralg] object ScalarNodes:
  def inOrder(root: Scalar[?]): List[Scalar[?]] = inOrderAll(List(root))

  /** The nodes of several formulas, each once even where formulas share it, in dependency
    * order: the first formula's, then the nodes of the second it doesn't share, and so on. */
  def inOrderAll(roots: Seq[Scalar[?]]): List[Scalar[?]] =
    val seen  = new java.util.IdentityHashMap[Scalar[?], Unit]()
    val order = scala.collection.mutable.ArrayBuffer.empty[Scalar[?]]
    def visit(s: Scalar[?]): Unit =
      if !seen.containsKey(s) then
        seen.put(s, ())
        s.kids.foreach(visit)
        order += s
    roots.foreach(visit)
    order.toList

  /** `root` with each node `f` maps to a replacement replaced, and every node above a
    * replaced node rebuilt; nodes untouched by a replacement are kept, so shared nodes stay
    * shared. */
  def substitute(root: Scalar[?], f: Scalar[?] => Option[Scalar[?]]): Scalar[?] =
    substituteAll(List(root), f).head

  /** [[substitute]] over several formulas at once, so nodes they share stay shared. */
  def substituteAll(roots: List[Scalar[?]], f: Scalar[?] => Option[Scalar[?]]): List[Scalar[?]] =
    val done = new java.util.IdentityHashMap[Scalar[?], Scalar[?]]()
    def go(s: Scalar[?]): Scalar[?] =
      val known = done.get(s)
      if known != null then known
      else
        val out: Scalar[?] = f(s).getOrElse {
          val kids  = s.kids
          val nkids = kids.map(go)
          if kids.lazyZip(nkids).forall(_ eq _) then s
          else rebuild(s, nkids)
        }
        done.put(s, out)
        out
    roots.map(go)

  private def rebuild(s: Scalar[?], k: List[Scalar[?]]): Scalar[?] = s match
    case u: ScalarUnary[?]   => new ScalarUnary(u.op, k(0).asInstanceOf[Scalar[Any]])
    case b: ScalarBinary[?]  => new ScalarBinary(b.op, k(0).asInstanceOf[Scalar[Any]], k(1).asInstanceOf[Scalar[Any]])
    case c: ScalarCompare[?] => new ScalarCompare(c.op, k(0).asInstanceOf[Scalar[Any]], k(1).asInstanceOf[Scalar[Any]])
    case _: ScalarSelect[?]  =>
      new ScalarSelect(k(0).asInstanceOf[Scalar[Bool]], k(1).asInstanceOf[Scalar[Any]], k(2).asInstanceOf[Scalar[Any]])
    case c: ScalarCast[?]    => new ScalarCast(k(0), c.elemType)
    case other               => other // leaves have no kids
