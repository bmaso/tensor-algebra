package bmaso.tensoralg

/** How [[Expr.compare]] compares two elements.
  *
  * Integers compare exactly, and `U8` unsigned. Floating point follows IEEE 754: NaN is
  * unequal to everything, itself included, so only `Ne` holds for it; and -0.0 equals 0.0.
  * `Bool` orders `false` before `true`.
  *
  * The six cases are exported at package level, so `import bmaso.tensoralg.*` brings `Eq`,
  * `Ne`, `Lt`, `Le`, `Gt` and `Ge` into scope.
  */
enum Comparison(val name: String):
  case Eq extends Comparison("eq")
  case Ne extends Comparison("ne")
  case Lt extends Comparison("lt")
  case Le extends Comparison("le")
  case Gt extends Comparison("gt")
  case Ge extends Comparison("ge")

object Comparison:

  /** Whether `a op b` holds, for host values of an element of kind `kind`. */
  private[tensoralg] def holds(kind: ElemKind, op: Comparison, a: Any, b: Any): Boolean =
    kind match
      case ElemKind.F32 => floating(op, a.asInstanceOf[Float].toDouble, b.asInstanceOf[Float].toDouble)
      case ElemKind.F64 => floating(op, a.asInstanceOf[Double], b.asInstanceOf[Double])
      case ElemKind.I64 => ordered(op, java.lang.Long.compare(a.asInstanceOf[Long], b.asInstanceOf[Long]))
      case ElemKind.Bool =>
        ordered(op, java.lang.Boolean.compare(a.asInstanceOf[Boolean], b.asInstanceOf[Boolean]))
      case ElemKind.U8 | ElemKind.I32 =>
        ordered(op, java.lang.Integer.compare(a.asInstanceOf[Int], b.asInstanceOf[Int]))

  /** IEEE 754 comparisons: false for NaN, except `Ne`; -0.0 equals 0.0. */
  private def floating(op: Comparison, a: Double, b: Double): Boolean = op match
    case Eq => a == b
    case Ne => a != b
    case Lt => a < b
    case Le => a <= b
    case Gt => a > b
    case Ge => a >= b

  private def ordered(op: Comparison, c: Int): Boolean = op match
    case Eq => c == 0
    case Ne => c != 0
    case Lt => c < 0
    case Le => c <= 0
    case Gt => c > 0
    case Ge => c >= 0

end Comparison

export Comparison.{Eq, Ne, Lt, Le, Gt, Ge}
