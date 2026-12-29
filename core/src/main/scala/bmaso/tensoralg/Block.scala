package bmaso.tensoralg

/** An operand of [[map]] iterated over the dimensions `over`: at each position, the formula
  * receives the small tensor of `expr`'s other dimensions there, as a [[Block]]. Made with
  * [[over]].
  */
final class Blocked[E] private[tensoralg] (val expr: Expr[E], val over: Set[Dim]):
  override def toString: String = s"Blocked($expr over ${over.toList.sortBy(_.ordinal).map(_.name).mkString(", ")})"

extension [E](x: Expr[E])

  /** This tensor as an operand of [[map]] iterated over `dims`: the formula runs once for each
    * position in `dims`, and receives, as a [[Block]], this tensor's other dimensions at that
    * position.
    *
    * {{{
    * val near = u.windows(Shape(_X := 3, _Y := 3), into = Map(_X -> _U, _Y -> _V))
    * map(near.over(_X, _Y), prev) { (near, prev) => near.dot(Laplacian) - prev }
    * }}}
    *
    * @throws IllegalArgumentException if no dimension is given
    */
  def over(dims: Dim*): Blocked[E] =
    checkArg(dims.nonEmpty, "over needs at least one dimension")
    new Blocked[E](x, dims.toSet)

/** A small tensor inside a [[map]]'s formula: symbolic, like [[Scalar]], with a shape known
  * when the formula is built. A blocked operand gives one at each position: `near(_U := 1,
  * _V := 1)` is the element at that index of the block, and `near.dot(weights)` the weighted
  * sum of its elements.
  *
  * Everything about a block is fixed when the formula is built: its shape, and the indices it
  * is read at. So every operation unrolls into the formula's scalar operations, and a block
  * operand costs a read for each element the formula uses, and nothing for the others.
  *
  * Folds (`reduce`, `sum`, `max`, `min`, `dot`) combine elements in layout order, `_X` fastest,
  * from the left; their operators are the scalar language's, so `max` and `min` treat NaN as
  * they do in formulas.
  */
final class Block[E] private[tensoralg] (val shape: Shape, elem: Index => Scalar[E]):

  private val made = scala.collection.mutable.HashMap.empty[String, Scalar[E]]

  /** The element at `i`, made once. Precondition: `i` lies inside the block. */
  private[tensoralg] def at(i: Index): Scalar[E] = made.getOrElseUpdate(i.render, elem(i))

  /** The element at an index of this block: `near(_U := 1, _V := 1)`. A dimension not given is
    * at 0.
    * @throws IllegalArgumentException if the index lies outside the block
    */
  def apply(index: DimEntry*): Scalar[E] =
    val i = Index(index*)
    checkArg(
      i.support.forall(d => shape.support.contains(d)) && shape.contains(i),
      s"a block index ${i.render} lies outside the block ${shape.toExpr.render}"
    )
    at(i)

  /** Each element replaced by `f` of it. */
  def map[R](f: Scalar[E] => Scalar[R]): Block[R] = new Block[R](shape, i => f(at(i)))

  /** Corresponding elements of this block and `that` combined by `f`. `that` is another block
    * of the same shape, or a constant of that shape, whose values become literals.
    * @throws IllegalArgumentException if the shapes differ
    */
  def zip[B, R](that: Block[B] | Const[B])(f: (Scalar[E], Scalar[B]) => Scalar[R]): Block[R] =
    val other: Block[B] = Block.of(that)
    checkArg(
      other.shape == shape,
      s"zip needs blocks of the same shape, but they are ${shape.toExpr.render} and ${other.shape.toExpr.render}"
    )
    new Block[R](shape, i => f(at(i), other.at(i)))

  /** This block's elements combined along `dims` by `op`: a block of the other dimensions.
    * @throws IllegalArgumentException if no dimension is given
    */
  def reduce(dims: Dim*)(op: Reduction)(using IsNumber[E]): Block[E] =
    checkArg(dims.nonEmpty, "reduce needs at least one dimension")
    val folded = dims.toSet
    val kept   = Shape(shape.support.toList.filterNot(folded).map(d => d := shape(d))*)
    val group  = Shape(shape.support.toList.filter(folded).map(d => d := shape(d))*)
    new Block[E](kept, r => Block.fold(group.indices.map(g => at(Block.merge(r, g))).toList, op))

  /** The sum of every element. */
  def sum(using IsNumber[E]): Scalar[E] = Block.fold(shape.indices.map(at).toList, Reduction.Sum)

  /** The largest element: NaN if any is NaN. */
  def max(using IsNumber[E]): Scalar[E] = Block.fold(shape.indices.map(at).toList, Reduction.Max)

  /** The smallest element: NaN if any is NaN. */
  def min(using IsNumber[E]): Scalar[E] = Block.fold(shape.indices.map(at).toList, Reduction.Min)

  /** The sum of the products of corresponding elements of this block and `weights`, a block
    * or constant of the same shape.
    * @throws IllegalArgumentException if the shapes differ
    */
  def dot(weights: Block[E] | Const[E])(using IsNumber[E]): Scalar[E] = zip(weights)(_ * _).sum

  /** The part of this block starting at `from`, with shape `size`.
    * @throws IllegalArgumentException if it doesn't fit inside the block
    */
  def slice(from: Index, size: Shape): Block[E] =
    Slice.misfitIn(from, size, Shape.ones, d => Some(shape(d))).foreach { _ =>
      checkArg(false, s"a block slice from ${from.render} size ${size.toExpr.render} does not fit inside the block ${shape.toExpr.render}")
    }
    new Block[E](size, i => at(Index((from.support.toList ++ i.support.toList).distinct.map(d => d := from(d) + i(d))*)))

  override def toString: String = s"Block(${shape.toExpr.render})"

end Block

object Block:

  /** The most elements a block may have. */
  val MaxElements = 1024

  /** The most elements a block a formula returns may have: each is a formula of its own. */
  val MaxResults = 64

  /** A block of `elems` along `d`, for computing with inside a formula:
    * `Block(_U)(a, b, c).dot(weights)`.
    * @throws IllegalArgumentException if there are no elements
    */
  def apply[E](d: Dim)(elems: Scalar[E]*): Block[E] =
    checkArg(elems.nonEmpty, "a block needs at least one element")
    val es = elems.toIndexedSeq
    new Block[E](Shape(d := es.size.toLong), i => es(i(d).toInt))

  /** A block of `shape`, each element `f` of its index, for returning from a formula with
    * several dimensions of results: `Block.tabulate(Shape(_F := 2, _G := 3))(i => …)`.
    * @throws IllegalArgumentException if `shape` has more than [[MaxElements]] elements
    */
  def tabulate[E](shape: Shape)(f: Index => Scalar[E]): Block[E] =
    checkArg(
      shape.elementCount <= MaxElements,
      s"a block of ${shape.elementCount} elements is too large for a formula (at most $MaxElements)"
    )
    new Block[E](shape, f)

  private[tensoralg] def of[E](b: Block[E] | Const[E]): Block[E] = b match
    case c: Const[?] =>
      val k      = c.asInstanceOf[Const[E]]
      val values = k.valuesInLayoutOrder
      val shape  = k.concreteShape
      val layout = Layout(shape, 1)
      new Block[E](shape, i => new ScalarLiteral[E](values(layout.elementOffset(i).toInt), k.elemType))
    case blk: Block[?] => blk.asInstanceOf[Block[E]]

  private def merge(a: Index, b: Index): Index =
    Index((a.support.toList.map(d => d := a(d)) ++ b.support.toList.map(d => d := b(d)))*)

  private def fold[E](elems: List[Scalar[E]], op: Reduction)(using IsNumber[E]): Scalar[E] =
    elems.reduceLeft { (a, b) =>
      op match
        case Reduction.Sum     => a + b
        case Reduction.Product => a * b
        case Reduction.Max     => a.max(b)
        case Reduction.Min     => a.min(b)
    }

end Block

/** The argument a [[map]]'s formula receives for an operand of type `O`: a [[Block]] for a
  * blocked operand, a [[Scalar]] for a tensor. */
type ArgOf[O] = O match
  case Blocked[e] => Block[e]
  case Expr[e]    => Scalar[e]

/** Inside a [[map]]'s formula: the current element's index along `d`, from 0, as an `I32`;
  * 0 along a dimension outside the result's support. It replaces coordinate grids: walls,
  * masks and sources can be computed from positions, with no memory.
  *
  * {{{
  * map(u)(v => (position(_X) < 10).select(v, 0f))
  * }}}
  */
def position(d: Dim): Scalar[I32] = new ScalarPosition(d)
