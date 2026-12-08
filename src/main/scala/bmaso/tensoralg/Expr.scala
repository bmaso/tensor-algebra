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
  * The kinds of node are [[Input]] and [[Const]] (the leaves), and operations such as
  * [[Translate]] and [[Slice]], which are built with methods on `Expr`: `g.translate(…)`,
  * `g.slice(…)`.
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

  // --- operations -------------------------------------------------------------------------

  /** Shifts this tensor's contents by `offset`, keeping its shape.
    *
    * The result's element at index `i` is this tensor's element at `i - offset`, or `fill`
    * where that index lies outside this tensor. A positive offset moves data towards higher
    * coordinates: `[1, 2, 3]` translated by `_X := 1` is `[0, 1, 2]`.
    *
    * Any offset is allowed. One at least as large as the size, or a non-zero offset along a
    * dimension where this tensor has size 1, gives a result of nothing but `fill`.
    *
    * @param fill the value for cells shifted in from outside; the element type's zero by
    *   default
    * @throws IllegalArgumentException if `fill` is not a valid element value
    */
  final def translate(using et: ElemType[E])(offset: Offset, fill: et.Host = et.zero): Expr[E] =
    new Translate[E](this, offset, et.check(fill))

  /** The part of this tensor starting at `from` with shape `size`, re-based so that its
    * coordinates start at 0.
    *
    * The result's element at index `i` is this tensor's element at `from + i`. A dimension
    * sliced to size 1 is not in the result's support, so slicing one row out of a matrix
    * gives a tensor along `_X` only.
    *
    * The slice must fit inside this tensor: `from(d) + size(d) <= size of this tensor along
    * d` for every dimension `d`. Where this tensor's size is a number, that is checked here;
    * where it is a size variable, it is checked when the program is compiled.
    *
    * @throws IllegalArgumentException if the slice does not fit along a dimension of known size
    */
  final def slice(from: Index, size: Shape): Expr[E] =
    val knownSize: Dim => Option[Long] = d =>
      shape(d) match {
        case SizeTerm.Fixed(n)    => Some(n)
        case SizeTerm.Variable(_) => None
      }
    Slice.misfitIn(from, size, knownSize).foreach(message => throw new IllegalArgumentException(message))
    new Slice[E](this, from, size)

  /** Checks that can only be made once every node's concrete shape is known.
    * @return a message describing the first problem found, if any
    */
  private[tensoralg] def checkSizes(bound: Expr[?] => Shape): Option[String] = None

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

/** This tensor shifted by an offset; see [[Expr.translate]]. */
final class Translate[E] private[tensoralg] (
    val input: Expr[E],
    val offset: Offset,
    private val fillValue: Any // a valid host value of the element type
) extends Expr[E]:

  def elemType: ElemType[E]    = input.elemType
  def shape: ShapeExpr         = input.shape
  def children: List[Expr[?]]  = List(input)

  /** The value for cells shifted in from outside. */
  def fill(using et: ElemType[E]): et.Host = fillValue.asInstanceOf[et.Host]

  /** The fill value, untyped, for printing and kernels. */
  private[tensoralg] def fillAny: Any = fillValue

  override def toString: String = s"Translate(${elemType.name}${shape.render} by ${offset.render})"

end Translate

/** A rectangular part of a tensor; see [[Expr.slice]]. */
final class Slice[E] private[tensoralg] (
    val input: Expr[E],
    val from: Index,
    val size: Shape
) extends Expr[E]:

  def elemType: ElemType[E]   = input.elemType
  val shape: ShapeExpr        = size.toExpr
  def children: List[Expr[?]] = List(input)

  override private[tensoralg] def checkSizes(bound: Expr[?] => Shape): Option[String] =
    val inputShape = bound(input)
    Slice.misfitIn(from, size, d => Some(inputShape(d)))

  override def toString: String = s"Slice(${elemType.name}${shape.render} from ${from.render})"

end Slice

private[tensoralg] object Slice:

  /** The first dimension along which a slice does not fit inside its input, as a message.
    *
    * @param inputSize the input's size along a dimension, if known
    */
  def misfitIn(from: Index, size: Shape, inputSize: Dim => Option[Long]): Option[String] =
    val dims = (from.support.toList ++ size.support.toList).distinct.sortBy(_.ordinal)
    dims.iterator.flatMap { d =>
      inputSize(d).filterNot(n => size(d) <= n && from(d) <= n - size(d)).map { n =>
        s"slice from ${from.render} size ${size.toExpr.render} does not fit inside its input, " +
          s"which has size $n along ${d.name}"
      }
    }.nextOption()

end Slice
