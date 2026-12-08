package bmaso.tensoralg

import java.util.concurrent.atomic.AtomicLong

/** A node in a program graph: a description of a tensor value, not the value itself.
  *
  * Every node has an element type and a [[ShapeExpr]], which is inferred and checked when the
  * node is built, so a mismatch is reported where it is written. Building nodes computes
  * nothing; a [[Program]] collects them, and an executor runs them.
  *
  * Nodes are immutable and unique: each one built is a distinct node, compared by reference.
  * Using the same Scala value twice shares the node, so a grid used nine times is one node
  * with nine uses.
  *
  * The kinds of node are [[Input]] and [[Const]] (the leaves), and the operations added in
  * later slices.
  */
sealed abstract class Expr[E]:

  /** A unique number for this node, for caches and diagnostics. */
  val id: Long = Expr.nextId()

  /** This node's element type. */
  def elemType: ElemType[E]

  /** This node's shape, possibly involving size variables. */
  def shape: ShapeExpr

  /** The nodes this one is computed from; empty for leaves. */
  def children: List[Expr[?]]

  /** Labels this node for use as a program output, e.g. `next.named("next")`. */
  final def named(label: String): Named[E] = Named(label, this)

end Expr

object Expr:
  private val counter = new AtomicLong(0L)
  private def nextId(): Long = counter.getAndIncrement()

/** A named, typed placeholder for data supplied when a program runs.
  *
  * {{{
  * val H = Size("h")
  * val W = Size("w")
  * val grid = Input[U8]("grid", ShapeExpr(_X := H, _Y := W))
  * }}}
  */
final class Input[E] private (val name: String, val shape: ShapeExpr, val elemType: ElemType[E])
    extends Expr[E]:

  def children: List[Expr[?]] = Nil

  /** `Input("grid": u8{_X: h, _Y: w})`. */
  override def toString: String = s"Input(\"$name\": ${elemType.name}${shape.render})"

object Input:

  /** An input with a symbolic shape.
    * @throws IllegalArgumentException if `name` is empty
    */
  def apply[E](name: String, shape: ShapeExpr)(using et: ElemType[E]): Input[E] =
    require(name.nonEmpty, "an input needs a non-empty name")
    new Input(name, shape, et)

  /** An input with a concrete shape.
    * @throws IllegalArgumentException if `name` is empty
    */
  def apply[E](name: String, shape: Shape)(using et: ElemType[E]): Input[E] =
    apply[E](name, ShapeExpr.of(shape))

end Input

/** A tensor of fixed values that is part of the program.
  *
  * Constants have concrete shapes, and their values are range-checked when they are built.
  * They are held immutably on the JVM heap, so they are meant to be small: kernels, rule
  * tables, weights.
  *
  * {{{
  * val weights = Const.tabulate[U8](Shape(_X := 3, _Y := 3)) { i =>
  *   if i(_X) == 1 && i(_Y) == 1 then 1 else 2
  * }
  * }}}
  */
final class Const[E] private (
    val concreteShape: Shape,
    val elemType: ElemType[E],
    private val values: IArray[Any] // in layout order; each a valid host value of elemType
) extends Expr[E]:

  val shape: ShapeExpr = ShapeExpr.of(concreteShape)

  def children: List[Expr[?]] = Nil

  private val layout = Layout(concreteShape, 1)

  /** The constant's value at `i`.
    * @throws IndexOutOfBoundsException if `i` is not contained in the shape
    */
  def value(using et: ElemType[E])(i: Index): et.Host =
    // Safe: there is exactly one ElemType per element type, so `et` is `elemType`, and
    // every stored value was produced as a host value of it.
    values(layout.elementOffset(i).toInt).asInstanceOf[et.Host]

  /** The values in layout order (`_X` varying fastest), for printing and executors. */
  private[tensoralg] def valuesInLayoutOrder: IArray[Any] = values

  /** `Const(u8{_X: 3, _Y: 3})`. */
  override def toString: String = s"Const(${elemType.name}${shape.render})"

end Const

object Const:

  private val MaxLength: Long = Int.MaxValue - 8L

  /** A constant whose value at each index `i` is `f(i)`.
    * @throws IllegalArgumentException if `f` returns an invalid element value, or the
    *   constant has more elements than a JVM array can hold
    */
  def tabulate[E](shape: Shape)(using et: ElemType[E])(f: Index => et.Host): Const[E] =
    checkSize(shape)
    val values = shape.indices.map(i => et.check(f(i)): Any).toArray
    new Const(shape, et, IArray.unsafeFromArray(values))

  /** A constant holding `values`, in layout order (`_X` varying fastest).
    * @throws IllegalArgumentException if `values` does not have exactly `shape.elementCount`
    *   elements, or holds an invalid element value
    */
  def fromArray[E](shape: Shape)(using et: ElemType[E])(values: Array[et.Host]): Const[E] =
    checkSize(shape)
    require(
      values.length.toLong == shape.elementCount,
      s"$shape has ${shape.elementCount} elements, but ${values.length} values were given"
    )
    val checked = values.map(v => et.check(v): Any)
    new Const(shape, et, IArray.unsafeFromArray(checked))

  /** A single-element constant. */
  def scalar[E](using et: ElemType[E])(value: et.Host): Const[E] =
    tabulate[E](Shape.scalar)(_ => value)

  private def checkSize(shape: Shape): Unit =
    require(
      shape.elementCount <= MaxLength,
      s"a constant of $shape has more elements than a JVM array can hold"
    )

end Const

/** A program output with a label, made with `expr.named("label")`. */
final case class Named[E](label: String, expr: Expr[E]):
  require(label.nonEmpty, "an output label must not be empty")
