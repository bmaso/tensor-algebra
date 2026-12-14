package bmaso.tensoralg

/** How [[Expr.reduce]] combines elements: `x.reduce(_Z)(Sum)`.
  *
  * A reduction is data, not code: a program records which one it uses, and each executor
  * supplies the arithmetic, using the element type's semantics (see [[ElemType]]):
  *
  *  - `Sum` and `Product` wrap around for integer types, as all integer arithmetic does, and
  *    follow IEEE 754 for floating-point types.
  *  - `Max` and `Min` follow `java.lang.Math` for floating-point types: NaN if any element is
  *    NaN, and -0.0 counts as smaller than +0.0.
  *
  * The four cases are exported at package level, so `import bmaso.tensoralg.*` brings `Sum`,
  * `Product`, `Max` and `Min` into scope. (`Product` then shadows `scala.Product` in that file;
  * write `scala.Product` if you need it.)
  *
  * Custom reductions are not here yet. When they come, a further case will hold the combining
  * function as an expression in an inspectable scalar-function language, which each executor
  * translates for itself (into a Scala function on the CPU, into kernel source on a GPU), so
  * that `reduce`'s signature doesn't change.
  *
  * @param name the name used in printouts: `sum`, `product`, `max`, `min`
  */
enum Reduction(val name: String):
  case Sum     extends Reduction("sum")
  case Product extends Reduction("product")
  case Max     extends Reduction("max")
  case Min     extends Reduction("min")

object Reduction:

  /** The identity of `op` for elements of kind `kind`, as a host value: what an element can be
    * combined with without changing it. 0 for `Sum`, 1 for `Product`, the lowest value (−∞ for
    * floating point, `false` for `Bool`) for `Max`, the highest for `Min`. `Bool` has no `Sum`
    * or `Product`; their identities are given as `false` and `true` for completeness.
    */
  private[tensoralg] def identity(op: Reduction, kind: ElemKind): Any =
    val et = ElemType.of(kind)
    (op, kind) match
      case (Sum, _)                 => et.zero
      case (Product, _)             => et.one
      case (Max, ElemKind.U8)       => 0
      case (Max, ElemKind.I32)      => Int.MinValue
      case (Max, ElemKind.I64)      => Long.MinValue
      case (Max, ElemKind.F32)      => Float.NegativeInfinity
      case (Max, ElemKind.F64)      => Double.NegativeInfinity
      case (Max, ElemKind.Bool)     => false
      case (Min, ElemKind.U8)       => 255
      case (Min, ElemKind.I32)      => Int.MaxValue
      case (Min, ElemKind.I64)      => Long.MaxValue
      case (Min, ElemKind.F32)      => Float.PositiveInfinity
      case (Min, ElemKind.F64)      => Double.PositiveInfinity
      case (Min, ElemKind.Bool)     => true

end Reduction

export Reduction.{Sum, Product, Max, Min}
