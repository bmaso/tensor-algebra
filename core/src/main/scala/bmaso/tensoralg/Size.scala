package bmaso.tensoralg

/** A size that is known only when a program is compiled: `val H = Size("h")`.
  *
  * Size variables are used in [[ShapeExpr]]s, e.g. `ShapeExpr(_X := H, _Y := W)`, and are
  * given values when a program is compiled for a particular problem size.
  *
  * A size variable's identity is the object itself, not its name: two calls to `Size("h")`
  * create two different variables. A [[Program]] rejects two different variables with the
  * same name, since sizes are bound by name.
  *
  * Size variables are assumed to be at least 1. One that turns out to be 1 simply drops out
  * of a shape's support when sizes are bound.
  */
final class Size private (val name: String):

  /** Gives this size variable a value, for a [[Sizing]]: `H := 100`. */
  def :=(value: Long): SizeBinding = SizeBinding(this, value)

  override def toString: String = name

/** Making size variables: `val H = Size("h")`. */
object Size:

  /** A new size variable.
    * @throws IllegalArgumentException if `name` is empty
    */
  def apply(name: String): Size =
    checkArg(name.nonEmpty, "a size variable needs a non-empty name")
    new Size(name)

/** A size variable paired with a value, as in `H := 100`. See [[Sizing]]. */
final case class SizeBinding(size: Size, value: Long):
  override def toString: String = s"${size.name} = $value"

/** A dimension paired with a size variable, as in `_X := H`. */
final case class SizeEntry(dim: Dim, size: Size):
  override def toString: String = s"${dim.name} := ${size.name}"

/** One dimension's size in a [[ShapeExpr]]: a number, or a size variable. */
enum SizeTerm:

  /** A number of elements, at least 1. */
  case Fixed(n: Long)

  /** A size variable, whose value is known when the program is compiled. */
  case Variable(size: Size)

  /** `3` or `h`. */
  override def toString: String = this match
    case Fixed(n)    => n.toString
    case Variable(s) => s.name
