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

export Reduction.{Sum, Product, Max, Min}
