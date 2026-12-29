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
  * [[Translate]], [[Slice]], [[Broadcast]], [[Reshape]], [[Pivot]], [[Join]], [[Reduce]],
  * [[Cast]] and [[Gather]], which are built with methods on `Expr`: `g.translate(…)`, `g.slice(…)`, and so on.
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
    * The result's element at index `i` is this tensor's element at `from + i·step`: with the
    * default step, 1 along every dimension, a contiguous part; with a step of 2 along `_X`,
    * every other element along `_X`. `size` counts the result's elements. A dimension sliced
    * to size 1 is not in the result's support, so slicing one row out of a matrix gives a
    * tensor along `_X` only.
    *
    * The slice must fit inside this tensor: `from(d) + (size(d) - 1)·step(d) < size of this
    * tensor along d` for every dimension `d`. Where this tensor's size is a number, that is
    * checked here; where it is a size variable, it is checked when the program is compiled.
    *
    * @throws IllegalArgumentException if a step isn't positive, or the slice does not fit
    *   along a dimension of known size
    */
  final def slice(from: Index, size: Shape, step: Shape = Shape.ones): Expr[E] =
    val knownSize: Dim => Option[Long] = d =>
      shape(d) match {
        case SizeTerm.Fixed(n)    => Some(n)
        case SizeTerm.Variable(_) => None
      }
    Slice.misfitIn(from, size, step, knownSize).foreach(message => throw new IllegalArgumentException(message))
    new Slice[E](this, from, size, step)

  /** Repeats this tensor along the given dimensions, out to the given sizes.
    *
    * Each target size must be a whole multiple of this tensor's size along that dimension.
    * The result's element at `i` is this tensor's element at `i` with each broadcast
    * dimension's coordinate taken modulo this tensor's size along it:
    *
    * {{{
    * [1, 2, 3].broadcast(_Y := 2)   // 3×2: [1, 2, 3, 1, 2, 3]
    * [1, 2, 3].broadcast(_X := 6)   // [1, 2, 3, 1, 2, 3]
    * }}}
    *
    * Targets may be numbers or size variables. The multiple is checked here when both sizes
    * are numbers, and when the program is compiled otherwise.
    *
    * @throws IllegalArgumentException if a target number is less than 1, a dimension appears
    *   twice, or a target is known not to be a multiple of this tensor's size
    */
  final def broadcast(targets: (DimEntry | SizeEntry)*): Expr[E] =
    val pairs: List[(Dim, SizeTerm)] = targets.toList.map {
      case DimEntry(d, n) =>
        if n < 1 then throw new IllegalArgumentException(s"broadcast size along ${d.name} must be >= 1, got $n")
        (d, SizeTerm.Fixed(n))
      case SizeEntry(d, sz) => (d, SizeTerm.Variable(sz))
    }
    pairs.groupBy(_._1).find(_._2.size > 1).foreach { (d, _) =>
      throw new IllegalArgumentException(s"dimension ${d.name} is given more than once")
    }
    val sorted = pairs.sortBy(_._1.ordinal)
    sorted.foreach { (d, target) =>
      (shape(d), target) match
        case (SizeTerm.Fixed(n), SizeTerm.Fixed(m)) if m % n != 0 =>
          throw new IllegalArgumentException(Broadcast.notMultiple(sorted, d, n))
        case _ => ()
    }
    new Broadcast[E](this, sorted)

  /** The same elements, in the same layout order (`_X` varying fastest), with shape `to`.
    *
    * This tensor's shape must be concrete, and have the same number of elements as `to`.
    *
    * @throws IllegalArgumentException if this tensor's shape involves size variables, or the
    *   element counts differ
    */
  final def reshape(to: Shape): Expr[E] =
    val inShape = shape
      .bind(Map.empty)
      .getOrElse(throw new IllegalArgumentException(s"reshape needs an input of concrete shape, got ${shape.render}"))
    if inShape.elementCount != to.elementCount then
      throw new IllegalArgumentException(
        s"reshape to ${to.toExpr.render} has ${to.elementCount} elements, but its input has ${inShape.elementCount}"
      )
    new Reshape[E](this, to)

  /** Exchanges dimensions `d1` and `d2`: the result's element at `i` is this tensor's element
    * at `i` with the coordinates of `d1` and `d2` swapped. Pivoting `_X` and `_Y` transposes
    * a matrix; `pivot(d, d)` changes nothing.
    */
  final def pivot(d1: Dim, d2: Dim): Expr[E] = new Pivot[E](this, d1, d2)

  /** Places this tensor and `others`, in order, one after another along dimension `d`.
    *
    * The result's element at `i` comes from the part whose range along `d` contains `i(d)`,
    * with that coordinate re-based to the part. Joining along a dimension where every part has
    * size 1 *stacks* them (two 3×2 tensors joined along `_Z` give 3×2×2); joining along a
    * dimension where they are larger *concatenates* them (along `_X`, 6×2).
    *
    * Every part's size along `d` must be a number. Along every other dimension the parts must
    * have the same size: checked here when the sizes are numbers, and when the program is
    * compiled when size variables are involved. With no `others`, the result is this tensor.
    *
    * @throws IllegalArgumentException if a part's size along `d` is a size variable, or two
    *   parts have different numeric sizes along another dimension
    */
  final def join(d: Dim, others: Expr[E]*): Expr[E] =
    if others.isEmpty then this
    else
      val parts = this :: others.toList
      parts.zipWithIndex.foreach { (p, k) =>
        p.shape(d) match
          case SizeTerm.Variable(sz) =>
            throw new IllegalArgumentException(
              s"join along ${d.name} needs a known size along ${d.name}, but part ${k + 1} has size ${sz.name}"
            )
          case _ => ()
      }
      Join.otherDims(parts, d).foreach { other =>
        val fixed = parts.zipWithIndex.flatMap { (p, k) =>
          p.shape(other) match {
            case SizeTerm.Fixed(n)    => Some((k, n))
            case SizeTerm.Variable(_) => None
          }
        }
        fixed.find(_._2 != fixed.head._2).foreach { (k, n) =>
          throw new IllegalArgumentException(Join.mismatch(d, other, fixed.head._1, fixed.head._2.toString, k, n.toString))
        }
      }
      new Join[E](parts, d)

  /** Combines this tensor's elements along each of `dims` with `op`: `stack.reduce(_Z)(Sum)`.
    *
    * The result's element at `i` combines every element of this tensor whose coordinates
    * agree with `i` outside `dims`. Each reduced dimension has size 1 in the result, so it
    * drops out of the support, and the result lines up with this tensor for a later
    * `broadcast`. Reducing every dimension gives a scalar.
    *
    * Elements are combined in the element type, so integer sums and products wrap around;
    * [[cast]] to a wider type first for room. The CPU executor combines each result element's
    * inputs as a left fold, in layout order; other executors may combine them in a different
    * order, which can change floating-point results by rounding.
    *
    * Reducing a dimension where this tensor has size 1 changes nothing along it. With no
    * `dims`, the result is this tensor.
    *
    * @throws IllegalArgumentException if a dimension is named twice
    */
  final def reduce(dims: Dim*)(op: Reduction): Expr[E] =
    checkArg(
      elemType.kind != ElemKind.Bool || op == Reduction.Max || op == Reduction.Min,
      s"`reduce` with ${op.toString} isn't defined for bool: use Max for any, Min for all, or cast to an integer type to count"
    )
    if dims.isEmpty then this
    else
      dims.diff(dims.distinct).headOption.foreach { d =>
        checkArg(false, s"reduce names ${d.name} twice")
      }
      new Reduce[E](this, dims.toList, op)

  /** Each element combined with its neighbours in a window: `grid.reduceWindow(Shape(_X := 3,
    * _Y := 3))(Sum)` gives each cell the sum of the 3×3 block centred on it.
    *
    * The result's element at `i` combines, with `op`, this tensor's elements at
    * `i·step + offset + j` for every index `j` of the window, in the window's layout order;
    * positions outside this tensor read `fill`. With the default step, 1, the result has this
    * tensor's shape; a step greater than 1 gives one result per window, `⌈n / step⌉` along
    * each stepped dimension, so a 2 × 2 block sum is one operation.
    *
    * A [[Composite]]: its meaning is its decomposition, `windows(size, into, step, offset,
    * fill)` along scratch dimensions, then `reduce` over them. The CPU executor and the PJRT
    * executor implement it directly.
    *
    * @param size   the window's size along each dimension: any dimensions, in this tensor's
    *   support or not
    * @param step   how far apart successive windows start; 1 along every dimension by default
    * @param offset where each window starts relative to its position; by default centred,
    *   `-(size - 1) / 2`, which needs an odd size along every dimension
    * @param fill   what positions outside this tensor read; by default the identity of `op` (0
    *   for `Sum`, 1 for `Product`, the lowest value for `Max`, the highest for `Min`), so that
    *   they count for nothing
    * @param op     how elements are combined, with `reduce`'s semantics
    * @throws IllegalArgumentException if the window has an even size along a dimension and no
    *   offset is given, `fill` isn't a valid element value, `op` is `Sum` or `Product` for
    *   `Bool`, or a step is greater than 1 and this tensor has a size variable
    */
  final def reduceWindow(using et: ElemType[E])(
      size: Shape,
      step: Shape = Shape.ones,
      offset: Option[Offset] = None,
      fill: Option[et.Host] = None
  )(op: Reduction): Expr[E] =
    checkArg(
      elemType.kind != ElemKind.Bool || op == Reduction.Max || op == Reduction.Min,
      s"`reduceWindow` with ${op.toString} isn't defined for bool: use Max for any, Min for all, or cast to an integer type to count"
    )
    val dims = (size.support.toList ++ step.support.toList ++ offset.toList.flatMap(_.support.toList)).distinct.sortBy(_.ordinal)
    if dims.isEmpty then this
    else
      val at = offset.getOrElse {
        dims.find(d => size(d) % 2 == 0).foreach { d =>
          checkArg(false, s"reduceWindow needs an offset for a window of even size ${size(d)} along ${d.name}")
        }
        Offset(dims.map(d => d := -(size(d) - 1) / 2)*)
      }
      val f      = fill.map(et.check).getOrElse(Reduction.identity(op, elemType.kind)).asInstanceOf[et.Host]
      val params = ReduceWindowParams(size, step, at, dims, f, op)
      // the window's elements along the lowest dimensions this tensor and the window don't use
      val taken   = shape.entries.map(_._1).toSet ++ dims
      val scratch = Iterator.iterate(0L)(_ + 1).map(Dim(_)).filterNot(taken).take(dims.size).toList
      val into    = dims.zip(scratch).toMap
      val decomposition =
        try this.windows(size, into, step, Some(at), f).reduce(scratch*)(op)
        catch case e: IllegalArgumentException => throw new IllegalArgumentException(e.getMessage.replace("windows", "reduceWindow"))
      new Composite[E](params, List(this), decomposition)

  /** This tensor's elements converted to element type `T`: `counts.cast[I32]`.
    *
    *  - Widening an integer (`U8` to `I32` or `I64`, `I32` to `I64`) is exact.
    *  - Narrowing an integer keeps its low bits, wrapping around: 300 becomes 44 as `U8`, and
    *    -1 becomes 255.
    *  - An integer becomes the nearest floating-point value.
    *  - `F32` to `F64` is exact; `F64` to `F32` rounds to nearest, and is ±∞ out of range.
    *  - A floating-point value becomes an integer by truncating towards zero and saturating:
    *    NaN becomes 0, and values out of range become the type's minimum or maximum. As `U8`,
    *    300.7 becomes 255 and -3.2 becomes 0.
    *
    * Casting to this tensor's own element type gives this tensor.
    */
  final def cast[T](using et: ElemType[T]): Expr[T] =
    if et.kind == elemType.kind then this.asInstanceOf[Expr[T]] // one ElemType per kind
    else new Cast[T](this, et)

  /** Looks up `indices` in this tensor, the *table*: the result has the indices' shape and
    * this tensor's element type, and its element at `i` is this tensor's element at
    * `indices(i)`.
    *
    * The table lies along at most one dimension, any one; a scalar is a table of one entry.
    * Its size may be a size variable. Indices are integers (`U8`, `I32` or `I64`); an index
    * that is negative or at least the table's size is handled by `outOfBounds`: the element
    * type's zero by default, another value with `OutOfBounds.Fill(v)`, or the nearest end of
    * the table with `OutOfBounds.Clamp`.
    *
    * With an encoding step first, a lookup applies any rule to small neighbourhoods. One
    * generation of an elementary cellular automaton is
    * {{{
    * rule.gather(cells.crossCorrelate(Const.fromArray[U8](Shape(_X := 3))(Array(4, 2, 1))))
    * }}}
    * where each cell's code is `4·left + 2·centre + right`, and `rule` has 8 entries.
    *
    * @throws IllegalArgumentException if the table lies along more than one dimension, or a
    *   fill value is not a valid element value
    */
  final def gather[I](using et: ElemType[E])(
      indices: Expr[I],
      outOfBounds: OutOfBounds[et.Host] = OutOfBounds.Fill(et.zero)
  )(using indexType: IndexType[I]): Expr[E] =
    checkArg(
      shape.entries.size <= 1,
      s"gather needs a table along at most one dimension, but its shape is ${shape.render}"
    )
    val policy = outOfBounds match
      case OutOfBounds.Fill(v) => OutOfBounds.Fill(et.check(v))
      case OutOfBounds.Clamp   => OutOfBounds.Clamp
    new Gather[E](this, indices, indexType.kind, policy)

  /** Compares this tensor with `other`, element by element: true where `this(i) op other(i)`
    * holds. `n.compare(Eq, 3)` is true where `n` is 3; `===`, `=!=`, `<`, `<=`, `>` and `>=`
    * are shorter forms.
    *
    * Integers compare exactly, and `U8` unsigned. Floating point follows IEEE 754: NaN is
    * unequal to everything, itself included, and -0.0 equals 0.0. `Bool` orders `false` first.
    *
    * `other` is a tensor of the same element type and shape, or a plain value, which takes
    * this tensor's shape and element type: see the guide's "Plain values in operations".
    *
    * @throws IllegalArgumentException if a plain value isn't valid for the element type, or
    *   the shapes differ along a dimension of known size (size variables are checked when the
    *   program is compiled)
    */
  final def compare(op: Comparison, other: Expr[E] | HostOf[E]): Expr[Bool] =
    val b = Expr.operand(this, elemType, other)
    Elementwise.mismatch("compare", List(this, b)).foreach(message => throw new IllegalArgumentException(message))
    new Compare[E](this, b, op)

  /** True where this tensor equals `other`: `compare(Eq, other)`. */
  final def ===(other: Expr[E] | HostOf[E]): Expr[Bool] = compare(Comparison.Eq, other)

  /** True where this tensor differs from `other`: `compare(Ne, other)`. */
  final def =!=(other: Expr[E] | HostOf[E]): Expr[Bool] = compare(Comparison.Ne, other)

  /** True where this tensor is less than `other`: `compare(Lt, other)`. */
  final def <(other: Expr[E] | HostOf[E]): Expr[Bool] = compare(Comparison.Lt, other)

  /** True where this tensor is at most `other`: `compare(Le, other)`. */
  final def <=(other: Expr[E] | HostOf[E]): Expr[Bool] = compare(Comparison.Le, other)

  /** True where this tensor is greater than `other`: `compare(Gt, other)`. */
  final def >(other: Expr[E] | HostOf[E]): Expr[Bool] = compare(Comparison.Gt, other)

  /** True where this tensor is at least `other`: `compare(Ge, other)`. */
  final def >=(other: Expr[E] | HostOf[E]): Expr[Bool] = compare(Comparison.Ge, other)

  /** Checks that can only be made once every node's concrete shape is known.
    * @return a message describing the first problem found, if any
    */
  private[tensoralg] def checkSizes(bound: Expr[?] => Shape): Option[String] = None

end Expr

/** Node identities. Nodes are built with [[Input]], [[Const]] and the operations on [[Expr]]. */
object Expr:
  private val counter = new AtomicLong(0L)
  private def nextId(): Long = counter.getAndIncrement()

  extension (p: Expr[Bool])

    /** `onTrue`'s element where this condition is true, and `onFalse`'s where it is false:
      * `(n === 3).select(1, 0)`.
      *
      * `onTrue` and `onFalse` are tensors of this condition's shape, or plain values, which
      * take its shape; their element type is the result's. With two plain values, nothing gives
      * the element type, so it is written: `p.select[U8](1, 0)`. See the guide's "Plain values
      * in operations".
      *
      * @throws IllegalArgumentException if a plain value isn't valid for the element type, or
      *   the shapes differ along a dimension of known size (size variables are checked when the
      *   program is compiled)
      */
    def select[E](onTrue: Expr[E] | HostOf[E], onFalse: Expr[E] | HostOf[E])(using et: ElemType[E]): Expr[E] =
      val t = operand(p, et, onTrue)
      val f = operand(p, et, onFalse)
      Elementwise.mismatch("select", List(p, t, f)).foreach(message => throw new IllegalArgumentException(message))
      new Select[E](p, t, f)

  end extension

  /** `value` as a tensor: itself if it is one, otherwise a plain value of element type `et`,
    * as a scalar constant broadcast to `like`'s shape.
    * @throws IllegalArgumentException if a plain value isn't valid for `et`
    */
  private[tensoralg] def operand[E](like: Expr[?], et: ElemType[E], value: Expr[E] | HostOf[E]): Expr[E] =
    value match
      case e: Expr[?] => e.asInstanceOf[Expr[E]]
      case v          => plain(like, et, v)

  /** A plain value of element type `et`, as a scalar constant broadcast to `like`'s shape. */
  private[tensoralg] def plain[E](like: Expr[?], et: ElemType[E], value: Any): Expr[E] =
    val c       = Const.scalar[E](using et)(value.asInstanceOf[et.Host])
    val targets = like.shape.entries.map {
      case (d, SizeTerm.Fixed(n))     => d := n
      case (d, SizeTerm.Variable(sz)) => d := sz
    }
    if targets.isEmpty then c else c.broadcast(targets*)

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

/** Making inputs, with a symbolic or a concrete shape. */
object Input:

  /** An input with a symbolic shape.
    * @throws IllegalArgumentException if `name` is empty
    */
  def apply[E](name: String, shape: ShapeExpr)(using et: ElemType[E]): Input[E] =
    checkArg(name.nonEmpty, "an input needs a non-empty name")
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

/** Making constants: from a function of the index, from an array, or a single value. */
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
    checkArg(
      values.length.toLong == shape.elementCount,
      s"$shape has ${shape.elementCount} elements, but ${values.length} values were given"
    )
    val checked = values.map(v => et.check(v): Any)
    new Const(shape, et, IArray.unsafeFromArray(checked))

  /** A single-element constant. */
  def scalar[E](using et: ElemType[E])(value: et.Host): Const[E] =
    tabulate[E](Shape.scalar)(_ => value)

  private def checkSize(shape: Shape): Unit =
    checkArg(
      shape.elementCount <= MaxLength,
      s"a constant of $shape has more elements than a JVM array can hold"
    )

end Const

/** A program output with a label, made with `expr.named("label")`. */
final case class Named[E](label: String, expr: Expr[E]):
  checkArg(label.nonEmpty, "an output label must not be empty")

/** This tensor shifted by an offset; see [[Expr.translate]].
  *
  * @param input  the tensor shifted
  * @param offset the shift along each dimension
  */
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

/** A rectangular part of a tensor; see [[Expr.slice]].
  *
  * @param input the tensor sliced
  * @param from  where the part starts
  * @param size  the part's shape
  * @param step  the distance between the input's elements taken, along each dimension
  */
final class Slice[E] private[tensoralg] (
    val input: Expr[E],
    val from: Index,
    val size: Shape,
    val step: Shape = Shape.ones
) extends Expr[E]:

  def elemType: ElemType[E]   = input.elemType
  val shape: ShapeExpr        = size.toExpr
  def children: List[Expr[?]] = List(input)

  override private[tensoralg] def checkSizes(bound: Expr[?] => Shape): Option[String] =
    val inputShape = bound(input)
    Slice.misfitIn(from, size, step, d => Some(inputShape(d)))

  /** Whether the step is 1 along every dimension. */
  def contiguous: Boolean = step.support.isEmpty

  override def toString: String = s"Slice(${elemType.name}${shape.render} from ${from.render})"

end Slice

private[tensoralg] object Slice:

  /** The first dimension along which a slice does not fit inside its input, as a message.
    *
    * @param inputSize the input's size along a dimension, if known
    */
  def misfitIn(from: Index, size: Shape, step: Shape, inputSize: Dim => Option[Long]): Option[String] =
    val dims = (from.support.toList ++ size.support.toList ++ step.support.toList).distinct.sortBy(_.ordinal)
    val what =
      if step.support.isEmpty then s"slice from ${from.render} size ${size.toExpr.render}"
      else s"slice from ${from.render} size ${size.toExpr.render} step ${step.toExpr.render}"
    dims.iterator.flatMap { d =>
      // the element after the last one taken: from + (size - 1)·step + 1, without overflow
      inputSize(d).filterNot(n => from(d) < n && (size(d) - 1) <= (n - 1 - from(d)) / step(d)).map { n =>
        s"$what does not fit inside its input, which has size $n along ${d.name}"
      }
    }.nextOption()

end Slice

/** This tensor repeated along some dimensions; see [[Expr.broadcast]].
  *
  * @param input   the tensor repeated
  * @param targets each broadcast dimension and its size, ascending by dimension
  */
final class Broadcast[E] private[tensoralg] (
    val input: Expr[E],
    val targets: List[(Dim, SizeTerm)] // ascending by dimension
) extends Expr[E]:

  def elemType: ElemType[E]   = input.elemType
  def children: List[Expr[?]] = List(input)

  val shape: ShapeExpr =
    val targetDims = targets.map(_._1).toSet
    ShapeExpr.fromEntries(input.shape.entries.filterNot(e => targetDims(e._1)) ++ targets)

  /** The broadcast dimensions. */
  def dims: List[Dim] = targets.map(_._1)

  /** `{_X: h, _Y: 2}`. */
  private[tensoralg] def renderTargets: String = Broadcast.render(targets)

  override private[tensoralg] def checkSizes(bound: Expr[?] => Shape): Option[String] =
    val in  = bound(input)
    val out = bound(this)
    targets.iterator.collectFirst {
      case (d, _) if out(d) % in(d) != 0 => Broadcast.notMultiple(targets, d, in(d))
    }

  override def toString: String = s"Broadcast(${elemType.name}${shape.render} to $renderTargets)"

end Broadcast

private[tensoralg] object Broadcast:

  def render(targets: List[(Dim, SizeTerm)]): String =
    targets.map((d, t) => s"${d.name}: $t").mkString("{", ", ", "}")

  def notMultiple(targets: List[(Dim, SizeTerm)], d: Dim, inputSize: Long): String =
    s"broadcast to ${render(targets)} needs a multiple of the input's size $inputSize along ${d.name}"

end Broadcast

/** The same elements with a different shape; see [[Expr.reshape]].
  *
  * @param input the tensor reshaped
  * @param to    the new shape
  */
final class Reshape[E] private[tensoralg] (val input: Expr[E], val to: Shape) extends Expr[E]:

  def elemType: ElemType[E]   = input.elemType
  val shape: ShapeExpr        = to.toExpr
  def children: List[Expr[?]] = List(input)

  override def toString: String = s"Reshape(${elemType.name}${shape.render})"

end Reshape

/** A tensor with two dimensions exchanged; see [[Expr.pivot]].
  *
  * @param input the tensor pivoted
  * @param d1    one dimension exchanged
  * @param d2    the other
  */
final class Pivot[E] private[tensoralg] (val input: Expr[E], val d1: Dim, val d2: Dim) extends Expr[E]:

  def elemType: ElemType[E]   = input.elemType
  def children: List[Expr[?]] = List(input)

  /** The dimension that `d` becomes. */
  private[tensoralg] def swap(d: Dim): Dim = if d == d1 then d2 else if d == d2 then d1 else d

  val shape: ShapeExpr = ShapeExpr.fromEntries(input.shape.entries.map((d, t) => (swap(d), t)))

  override def toString: String = s"Pivot(${elemType.name}${shape.render}, ${d1.name} <-> ${d2.name})"

end Pivot

/** Tensors placed one after another along a dimension; see [[Expr.join]].
  *
  * @param parts the tensors, in order, at least two
  * @param dim   the dimension they are placed along
  */
final class Join[E] private[tensoralg] (val parts: List[Expr[E]], val dim: Dim) extends Expr[E]:

  def elemType: ElemType[E]   = parts.head.elemType
  def children: List[Expr[?]] = parts

  val shape: ShapeExpr =
    val total = parts.map { p =>
      p.shape(dim) match {
        case SizeTerm.Fixed(n)    => n
        case SizeTerm.Variable(_) => 0L // excluded when the node is built
      }
    }.sum
    val others = Join.otherDims(parts, dim).map(d => (d, parts.head.shape(d)))
    ShapeExpr.fromEntries(others :+ (dim, SizeTerm.Fixed(total)))

  override private[tensoralg] def checkSizes(bound: Expr[?] => Shape): Option[String] =
    val first = bound(parts.head)
    def describe(p: Expr[?], d: Dim, n: Long): String = p.shape(d) match
      case SizeTerm.Variable(sz) => s"${sz.name} = $n"
      case SizeTerm.Fixed(_)     => n.toString
    Join.otherDims(parts, dim).iterator.flatMap { d =>
      parts.zipWithIndex.tail.iterator.collect {
        case (p, k) if bound(p)(d) != first(d) =>
          Join.mismatch(dim, d, 0, describe(parts.head, d, first(d)), k, describe(p, d, bound(p)(d)))
      }
    }.nextOption()

  override def toString: String = s"Join(${elemType.name}${shape.render} along ${dim.name})"

end Join

private[tensoralg] object Join:

  /** Every dimension other than `d` in any part's declared support, ascending. */
  def otherDims(parts: List[Expr[?]], d: Dim): List[Dim] =
    parts.flatMap(_.shape.declaredSupport.toList).distinct.filterNot(_ == d).sortBy(_.ordinal)

  /** The message for parts `a` and `b` (numbered from 0 here, from 1 in the message). */
  def mismatch(d: Dim, other: Dim, a: Int, aSize: String, b: Int, bSize: String): String =
    s"join along ${d.name} needs every part to have the same size along ${other.name}, " +
      s"but part ${a + 1} has $aSize and part ${b + 1} has $bSize"

end Join

/** The parameters of a [[Composite]], one kind per composite, which executors read to
  * implement it directly. */
private[tensoralg] sealed trait CompositeParams:
  /** The composite's name, such as `reduceWindow`. */
  def name: String

  /** The parameters as `show` prints them. */
  def describe: String

/** [[Expr.reduceWindow]]'s parameters.
  *
  * @param dims the windowed dimensions: those of the size, step or offset
  * @param fill a valid host value of the element type
  */
private[tensoralg] final case class ReduceWindowParams(
    size: Shape,
    step: Shape,
    offset: Offset,
    dims: List[Dim],
    fill: Any,
    op: Reduction
) extends CompositeParams:
  val name = "reduceWindow"

  def describe: String =
    val stepped = if step.support.isEmpty then "" else s" step ${step.toExpr.render}"
    s"size ${size.toExpr.render}$stepped offset ${offset.render} fill $fill with ${op.name}"

  /** For each window element `j`, in the window's layout order, the offset translating the
    * input so that its element at `i + offset + j` lands at `i`: `-(offset + j)`. The step
    * then takes every `step`-th result. */
  def shifts: List[Offset] =
    val window = Shape(dims.map(d => d := size(d))*)
    window.indices.toList.map(j => Offset(dims.map(d => d := -(offset(d) + j(d)))*))

  /** Whether any step is greater than 1. */
  def stepped: Boolean = step.support.nonEmpty

/** [[Derived.crossCorrelate]]'s parameters.
  *
  * @param kernel the kernel's shape, whose support is the correlated dimensions
  * @param offset where the kernel starts relative to each result index
  * @param fill   the input's value beyond its edges, a valid host value; the zero with `wrap`
  * @param wrap   whether the input wraps around its edges instead
  */
private[tensoralg] final case class CrossCorrelateParams(kernel: Shape, offset: Offset, fill: Any, wrap: Boolean)
    extends CompositeParams:
  val name = "crossCorrelate"

  def describe: String =
    s"kernel ${kernel.toExpr.render} offset ${offset.render} " + (if wrap then "wrap" else s"fill $fill")

  /** The correlated dimensions: the kernel's, and any the offset moves along. */
  def dims: List[Dim] = (kernel.support.toList ++ offset.support.toList).distinct.sortBy(_.ordinal)

  /** The margins a wrapped border needs before and after each correlated dimension. */
  def margins: (Offset, Offset) =
    (Offset(dims.map(d => d := math.max(0L, -offset(d)))*), Offset(dims.map(d => d := math.max(0L, offset(d) + kernel(d) - 1))*))

/** [[Derived.wrapped]]'s parameters: the margins at the start and end of each bordered
  * dimension, in ascending order.
  */
private[tensoralg] final case class WrappedParams(before: Offset, after: Offset, dims: List[Dim]) extends CompositeParams:
  val name = "wrapped"

  def describe: String = s"before ${before.render} after ${after.render}"

/** A named composition of core operations: see the design principles. Its meaning is its
  * `decomposition`, an expression of core operations over its `operands`; an executor either
  * implements it directly, reading its `params`, or compiles the decomposition instead. Its
  * children are its operands only, so a program's nodes include the decomposition only where
  * an executor expands it.
  *
  * Built by the composite's own function, such as [[Expr.reduceWindow]], which builds and so
  * checks the decomposition: the composite's shape and errors are its decomposition's.
  */
final class Composite[E] private[tensoralg] (
    private[tensoralg] val params: CompositeParams,
    val operands: List[Expr[?]],
    val decomposition: Expr[E]
) extends Expr[E]:

  /** The composite's name, such as `reduceWindow`. */
  def name: String = params.name

  def elemType: ElemType[E]   = decomposition.elemType
  def shape: ShapeExpr        = decomposition.shape
  def children: List[Expr[?]] = operands

  override def toString: String = s"Composite($name ${elemType.name}${shape.render})"

end Composite

/** Two tensors compared element by element; see [[Expr.compare]].
  *
  * @param a  the left operand
  * @param b  the right operand, of the same element type and shape
  * @param op the comparison
  */
final class Compare[E] private[tensoralg] (val a: Expr[E], val b: Expr[E], val op: Comparison) extends Expr[Bool]:

  def elemType: ElemType[Bool] = ElemType.bool
  def shape: ShapeExpr         = a.shape
  def children: List[Expr[?]]  = List(a, b)

  override private[tensoralg] def checkSizes(bound: Expr[?] => Shape): Option[String] =
    Elementwise.boundMismatch("compare", List(a, b), bound)

  override def toString: String = s"Compare(${a.elemType.name}${shape.render} ${op.name})"

end Compare

/** One of two tensors' elements, chosen by a condition; see `Expr.select`.
  *
  * @param p       the condition
  * @param onTrue  the elements where it is true
  * @param onFalse the elements where it is false, of the same element type and shape
  */
final class Select[E] private[tensoralg] (val p: Expr[Bool], val onTrue: Expr[E], val onFalse: Expr[E])
    extends Expr[E]:

  def elemType: ElemType[E]   = onTrue.elemType
  def shape: ShapeExpr        = p.shape
  def children: List[Expr[?]] = List(p, onTrue, onFalse)

  override private[tensoralg] def checkSizes(bound: Expr[?] => Shape): Option[String] =
    Elementwise.boundMismatch("select", List(p, onTrue, onFalse), bound)

  override def toString: String = s"Select(${elemType.name}${shape.render})"

end Select

/** The shape checks of element-wise operations, whose operands must all have one shape. */
private[tensoralg] object Elementwise:

  private val names = List("the condition", "the true operand", "the false operand")

  private def describe(op: String, k: Int): String =
    if op == "select" then names(k) else if k == 0 then "the left operand" else "the right operand"

  /** A message if two operands have different numeric sizes along some dimension. */
  def mismatch(op: String, operands: List[Expr[?]]): Option[String] =
    labelledMismatch(op, operands.zipWithIndex.map((e, k) => (e, describe(op, k))))

  /** As [[mismatch]], with each operand's description for the message. */
  def labelledMismatch(op: String, operands: List[(Expr[?], String)]): Option[String] =
    val dims = operands.flatMap(_._1.shape.declaredSupport.toList).distinct.sortBy(_.ordinal)
    dims.iterator.flatMap { d =>
      val sizes = operands.map((e, _) => e.shape(d))
      sizes.zipWithIndex.tail.iterator.collect {
        case (SizeTerm.Fixed(n), k) if (sizes.head match { case SizeTerm.Fixed(m) => m != n; case _ => false }) =>
          message(op, d, operands.head._2, sizes.head.toString, operands(k)._2, n.toString)
      }
    }.nextOption() // sizes involving size variables are checked when the program is compiled

  /** A message if two operands have different sizes once size variables are bound. */
  def boundMismatch(op: String, operands: List[Expr[?]], bound: Expr[?] => Shape): Option[String] =
    labelledBoundMismatch(op, operands.zipWithIndex.map((e, k) => (e, describe(op, k))), bound)

  /** As [[boundMismatch]], with each operand's description for the message. */
  def labelledBoundMismatch(op: String, operands: List[(Expr[?], String)], bound: Expr[?] => Shape): Option[String] =
    val shapes = operands.map((e, _) => bound(e))
    val dims   = shapes.flatMap(_.support.toList).distinct.sortBy(_.ordinal)
    dims.iterator.flatMap { d =>
      shapes.zipWithIndex.tail.iterator.collect {
        case (s, k) if s(d) != shapes.head(d) =>
          message(op, d, operands.head._2, shapes.head(d).toString, operands(k)._2, s(d).toString)
      }
    }.nextOption()

  private def message(op: String, d: Dim, a: String, aSize: String, b: String, bSize: String): String =
    s"$op needs its operands to have the same shape, but $a has size $aSize along ${d.name} " +
      s"and $b has $bSize"

end Elementwise

/** Each element computed from its operands' elements at the same index by a formula; see
  * [[map]].
  *
  * @param operands the tensors whose elements are the formula's parameters, by parameter
  *   index; those whose shape has no support (scalar operands) apply to every element. A
  *   blocked operand as written stands for one operand per block element the formula uses,
  *   each a slice of it at that element, so executors see only tensors
  * @param formulas one formula per element of the result block, of the operands'
  *   [[ScalarParam]]s, in the order of `result.indices`, sharing their common nodes; one
  *   formula for a map whose formula returns a scalar
  * @param result   the result block's shape, whose dimensions the result adds to the
  *   operands'; [[Shape.ones]] for a map whose formula returns a scalar
  * @param written  the operands as written in the `map`, for printing
  * @param origins  for each parameter index, the written operand it comes from, and for a
  *   block element, its index in the block
  */
final class Mapped[R] private[tensoralg] (
    val operands: List[Expr[?]],
    val formulas: IArray[Scalar[R]],
    val result: Shape,
    val written: List[Expr[?] | Blocked[?]],
    val origins: IArray[(Int, Option[Index])]
) extends Expr[R]:

  def elemType: ElemType[R] = formulas(0).elemType

  /** The first formula: the only one, for a map whose formula returns a scalar. */
  private[tensoralg] def formula: Scalar[R] = formulas(0)

  /** Whether the formula returned a block of more than one element. */
  private[tensoralg] def blockValued: Boolean = formulas.length > 1

  /** The operands, then any blocked operand as written that the operands are slices of, so a
    * program's nodes include what `show` prints. */
  def children: List[Expr[?]] =
    (operands ++ written.collect { case b: Blocked[?] => b.expr }).distinct

  /** The operands that aren't scalar, with their descriptions for messages. */
  private[tensoralg] def shaped: List[(Expr[?], String)] =
    operands.zipWithIndex.collect { case (e, k) if !Mapped.isScalar(e) => (e, s"operand ${origins(k)._1 + 1}") }

  /** The shape iterated over: the operands', without the result block's dimensions. */
  private[tensoralg] val iterated: ShapeExpr = shaped.headOption.fold(ShapeExpr.scalar)(_._1.shape)

  val shape: ShapeExpr =
    ShapeExpr.fromEntries(iterated.entries ++ result.support.toList.map(d => (d, SizeTerm.Fixed(result(d)))))

  /** The dimensions the formulas read positions along. */
  private[tensoralg] lazy val positions: List[Dim] =
    ScalarNodes.inOrderAll(formulas.toSeq).collect { case p: ScalarPosition => p.dim }.distinct

  /** The name each parameter is printed as: the written operand's letter, and for a block
    * element its index, `a(_U := 1, _V := 1)`. */
  private[tensoralg] def paramName(k: Int): String =
    val (w, at) = origins(k)
    val letter  = ScalarPrinter.letter(w)
    // every block dimension, coordinates of 0 included
    val dims = written(w) match
      case b: Blocked[?] => b.expr.shape.entries.map(_._1).filterNot(b.over)
      case _             => Nil
    at.fold(letter)(i => s"$letter(${dims.map(d => s"${d.name} := ${i(d)}").mkString(", ")})")

  override private[tensoralg] def checkSizes(bound: Expr[?] => Shape): Option[String] =
    Elementwise.labelledBoundMismatch("map", shaped, bound).orElse {
      val out = bound(this)
      positions.find(d => out(d) > Int.MaxValue).map { d =>
        s"position along ${d.name} needs a size of at most ${Int.MaxValue}, but the result has ${out(d)}"
      }
    }

  override def toString: String = s"Mapped(${elemType.name}${shape.render})"

end Mapped

private[tensoralg] object Mapped:

  /** The most operands a `map` is written with. */
  val MaxOperands = 10

  /** Whether `e` is a scalar operand: its declared shape has no support. */
  def isScalar(e: Expr[?]): Boolean = e.shape.entries.isEmpty

  /** A `map` of plain operands, each the parameter of its index, with `formula` used as is:
    * for building formulas directly, as the tests do. */
  def plain[R](operands: List[Expr[?]], formula: Scalar[R]): Mapped[R] =
    new Mapped[R](operands, IArray(formula), Shape.ones, operands, IArray.from(operands.indices.map(k => (k, None))))

  /** A `map` of `written` operands by the formula `f` builds from their arguments: a
    * [[Scalar]] for a tensor, a [[Block]] for a blocked tensor. The formula returns a scalar,
    * or a block whose dimensions the result adds.
    * @throws IllegalArgumentException if a blocked operand's block has sizes that aren't
    *   known or too many elements, the operands that aren't scalar have different sizes along
    *   a dimension of known size, the formula uses `position` with only scalar operands, or a
    *   result block has a dimension the result is iterated over, more than
    *   [[Block.MaxResults]] elements, or elements of different types
    */
  def build[R](written: List[Expr[?] | Blocked[?]], f: List[Any] => Scalar[R] | Block[R]): Expr[R] =
    checkArg(written.nonEmpty && written.size <= MaxOperands, s"map takes 1 to $MaxOperands operands")
    val operands = scala.collection.mutable.ArrayBuffer.empty[Expr[?]]
    val origins  = scala.collection.mutable.ArrayBuffer.empty[(Int, Option[Index])]
    def param(e: Expr[?], origin: (Int, Option[Index])): Scalar[?] =
      val p = new ScalarParam(operands.size, e.elemType)
      operands += e
      origins += origin
      p
    val args: List[Any] = written.zipWithIndex.map {
      case (b: Blocked[?], k) => block(b, k, param)
      case (e: Expr[?], k)    => param(e, (k, None))
    }
    val resultAndBuilt: (Shape, List[Scalar[R]]) = f(args) match
      case b: Block[?] =>
        val blk = b.asInstanceOf[Block[R]]
        checkArg(
          blk.shape.elementCount <= Block.MaxResults,
          s"a map's result block has at most ${Block.MaxResults} elements, but this one has ${blk.shape.elementCount}"
        )
        val elems = blk.shape.indices.map(blk.at).toList
        elems.find(_.elemType != elems.head.elemType).foreach { e =>
          checkArg(false, s"a map's result block needs one element type, but it has ${elems.head.elemType.name} and ${e.elemType.name}")
        }
        (blk.shape, elems)
      case s: Scalar[?] => (Shape.ones, List(s.asInstanceOf[Scalar[R]]))
    val (result, built) = resultAndBuilt
    // only the parameters the formulas use, renumbered in the order of the operands as
    // written (block elements are made as the formula asks for them, after the tensors'
    // parameters); formulas that use none keep the first operand, for its shape
    val used = ScalarNodes.inOrderAll(built).collect { case p: ScalarParam[?] => p.index }.distinct
      .sortBy(k => (origins(k)._1, k)) match
      case Nil if operands.nonEmpty => List(0)
      case us                       => us
    val formulas =
      if used == operands.indices.toList then built
      else
        val renumber = used.zipWithIndex.toMap
        ScalarNodes.substituteAll(built, {
          case p: ScalarParam[?] => Some(new ScalarParam(renumber(p.index), p.elemType))
          case _                 => None
        }).asInstanceOf[List[Scalar[R]]]
    val iterated = used.map(operands).find(!isScalar(_)).fold(List.empty[Dim])(_.shape.entries.map(_._1))
    iterated.find(result.support.contains).foreach { d =>
      checkArg(false, s"a map's result block needs dimensions of its own, but ${d.name} is one the map iterates over")
    }
    val m = new Mapped[R](used.map(operands), IArray.from(formulas), result, written, IArray.from(used.map(origins)))
    Elementwise.labelledMismatch("map", m.shaped).foreach(message => throw new IllegalArgumentException(message))
    checkArg(
      m.positions.isEmpty || m.shaped.nonEmpty,
      "position needs a map whose result has a shape; this map's operands are all scalars"
    )
    m

  /** `n` tensors from one pass of a `map` of `written` operands, whose formula `f` gives `n`
    * results of one type: a block-valued `map` along the lowest dimension no operand uses,
    * then a slice of it at each result's index.
    * @throws IllegalArgumentException as [[build]] does, or if the map's sizes aren't known
    */
  def several[R](written: List[Expr[?] | Blocked[?]], n: Int, f: List[Any] => List[Scalar[R]]): List[Expr[R]] =
    val exprs   = written.map { case b: Blocked[?] => b.expr; case e: Expr[?] => e }
    val scratch = Derived.scratchDims(1, exprs*).head
    val m = build[R](written, args => {
      val results = f(args)
      Block(scratch)(results*)
    }).asInstanceOf[Mapped[R]]
    val sizes = m.iterated.entries.map {
      case (d, SizeTerm.Fixed(k)) => d := k
      case (d, SizeTerm.Variable(sz)) =>
        checkArg(false, s"map$n needs its sizes known, but the map has size ${sz.name} along ${d.name}")
        d := 1L
    }
    (0 until n).toList.map(k => m.slice(Index(scratch := k.toLong), Shape(sizes*)))

  /** The block a blocked operand gives the formula: its elements made on demand, each a new
    * parameter for the operand at that element. */
  private def block(b: Blocked[?], k: Int, param: (Expr[?], (Int, Option[Index])) => Scalar[?]): Block[Any] =
    val x       = b.expr.asInstanceOf[Expr[Any]]
    val entries = x.shape.entries.filterNot((d, _) => b.over(d))
    val sizes = entries.map {
      case (d, SizeTerm.Fixed(n)) => d := n
      case (d, SizeTerm.Variable(sz)) =>
        checkArg(false, s"a block's sizes must be known, but operand ${k + 1} has size ${sz.name} along ${d.name}")
        d := 1L
    }
    val shape = Shape(sizes*)
    checkArg(
      shape.elementCount <= Block.MaxElements,
      s"a block of ${shape.elementCount} elements is too large for a formula (at most ${Block.MaxElements}): " +
        "iterate over more of its dimensions"
    )
    new Block[Any](shape, i => param(element(x, i, shape), (k, Some(i))).asInstanceOf[Scalar[Any]])

  /** `x` at index `i` along the block's dimensions `blockShape`, as a tensor of the other
    * dimensions. Where `x` is joined along a block dimension, the part `i` falls in is taken,
    * so a block of [[windows]] reads each element's translation itself; a block dimension
    * left is sliced, which needs `x`'s sizes to be known.
    */
  private def element(x: Expr[Any], i: Index, blockShape: Shape): Expr[Any] =
    x match
      case j: Join[?] if blockShape.support.contains(j.dim) =>
        val parts  = j.parts.asInstanceOf[List[Expr[Any]]]
        val sizes  = parts.map(p => p.shape(j.dim) match { case SizeTerm.Fixed(n) => n; case _ => 1L })
        val starts = sizes.scanLeft(0L)(_ + _)
        val k      = starts.lastIndexWhere(_ <= i(j.dim), sizes.size - 1)
        val rest   = Index(i.support.toList.map(d => d := (if d == j.dim then i(d) - starts(k) else i(d)))*)
        val inner  = Shape(blockShape.support.toList.map(d => d := (if d == j.dim then sizes(k) else blockShape(d)))*)
        element(parts(k), rest, inner)
      case _ =>
        val left = blockShape.support.toList.filter(d => x.shape.entries.exists(_._1 == d))
        if left.isEmpty then x
        else
          val size = Shape(x.shape.entries.map {
            case (d, _) if left.contains(d) => d := 1L
            case (d, SizeTerm.Fixed(n))     => d := n
            case (d, SizeTerm.Variable(sz)) =>
              checkArg(false, s"a block of this tensor needs its sizes known, but it has size ${sz.name} along ${d.name}")
              d := 1L
          }*)
          x.slice(Index(left.map(d => d := i(d))*), size)

end Mapped

/** This tensor's elements combined along some dimensions; see [[Expr.reduce]].
  *
  * @param input the tensor reduced
  * @param dims  the dimensions reduced, as given
  * @param op    how elements are combined
  */
final class Reduce[E] private[tensoralg] (val input: Expr[E], val dims: List[Dim], val op: Reduction)
    extends Expr[E]:

  def elemType: ElemType[E]   = input.elemType
  def children: List[Expr[?]] = List(input)

  val shape: ShapeExpr = ShapeExpr.fromEntries(input.shape.entries.filterNot((d, _) => dims.contains(d)))

  override def toString: String =
    s"Reduce(${elemType.name}${shape.render} over ${dims.map(_.name).mkString(", ")} with ${op.name})"

end Reduce

/** This tensor's elements converted to another element type; see [[Expr.cast]].
  *
  * @param input    the tensor converted
  * @param elemType the element type converted to
  */
final class Cast[T] private[tensoralg] (val input: Expr[?], val elemType: ElemType[T]) extends Expr[T]:

  def shape: ShapeExpr        = input.shape
  def children: List[Expr[?]] = List(input)

  override def toString: String = s"Cast(${elemType.name}${shape.render} from ${input.elemType.name})"

end Cast

private[tensoralg] object Cast:

  /** The conversion of one host value of kind `from` to one of kind `to`; see [[Expr.cast]]. */
  def converter(from: ElemKind, to: ElemKind): Any => Any =
    def fromInteger(v: Long): Any = to match
      case ElemKind.U8  => (v & 0xffL).toInt
      case ElemKind.I32 => v.toInt
      case ElemKind.I64 => v
      case ElemKind.F32 => v.toFloat // nearest, also for an Int: int to long is exact
      case ElemKind.F64 => v.toDouble
      case ElemKind.Bool => v != 0L
    def fromFloating(v: Double): Any = to match
      case ElemKind.U8  => if v.isNaN then 0 else math.max(0.0, math.min(255.0, v)).toInt
      case ElemKind.I32 => v.toInt // truncates, saturates, NaN to 0
      case ElemKind.I64 => v.toLong
      case ElemKind.F32 => v.toFloat
      case ElemKind.F64 => v
      case ElemKind.Bool => v != 0.0 // NaN is true, -0.0 false
    from match
      case ElemKind.U8 | ElemKind.I32 => x => fromInteger(x.asInstanceOf[Int].toLong)
      case ElemKind.I64               => x => fromInteger(x.asInstanceOf[Long])
      case ElemKind.F32               => x => fromFloating(x.asInstanceOf[Float].toDouble) // exact
      case ElemKind.F64               => x => fromFloating(x.asInstanceOf[Double])
      case ElemKind.Bool              => x => fromInteger(if x.asInstanceOf[Boolean] then 1L else 0L)

end Cast

/** A lookup of indices in a table; see [[Expr.gather]].
  *
  * @param table       the table, along at most one dimension
  * @param indices     the positions looked up
  * @param indexKind   the indices' element kind: `U8`, `I32` or `I64`
  * @param outOfBounds what a position outside the table gives
  */
final class Gather[E] private[tensoralg] (
    val table: Expr[E],
    val indices: Expr[?],
    val indexKind: ElemKind, // U8, I32 or I64, from the IndexType evidence
    val outOfBounds: OutOfBounds[Any]
) extends Expr[E]:

  def elemType: ElemType[E]   = table.elemType
  def shape: ShapeExpr        = indices.shape
  def children: List[Expr[?]] = List(table, indices)

  /** The dimension the table lies along, if it isn't a scalar. */
  private[tensoralg] def tableDim: Option[Dim] = table.shape.entries.headOption.map(_._1)

  override def toString: String = s"Gather(${elemType.name}${shape.render}, ${outOfBounds.render})"

end Gather
