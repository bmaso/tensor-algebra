package bmaso.tensoralg

/** Derived operations: functions built from the primitive operations, adding no new kinds of
  * node.
  *
  * They are written like the primitives (`grid.crossCorrelate(kernel)`, `a.matmul(b)`), but
  * build several nodes each, so a program's `show` and an executor's `explain` print their
  * expansion. Some of those nodes use *scratch dimensions*: the lowest dimensions that none of
  * the operands use.
  */
extension [E](m: Expr[E])

  /** The cross-correlation of this tensor with `kernel`: at every index `i`,
    *
    * {{{
    * c(i) = Σ over kernel indices j:  this(i + j - anchor) · kernel(j)
    * }}}
    *
    * with this tensor taken as `fill` outside its bounds. The kernel is not flipped (that would
    * be convolution), and the result has this tensor's shape. The correlated dimensions are the
    * kernel's support, so a 1-D, 2-D or 3-D kernel works the same way; along other dimensions
    * each slice of this tensor is correlated separately.
    *
    * Elements are multiplied and summed in the element type, so integer results wrap around.
    *
    * Built from `translate` (one translation of this tensor per kernel element, except the
    * anchor's, which is this tensor itself), `join` along a scratch dimension, the kernel
    * reshaped along that dimension and broadcast, a second `join`, and `reduce` with `Product`
    * and then `Sum`.
    *
    * @param kernel its shape must be concrete; its values may be an [[Input]]'s, supplied
    *   when the program runs
    * @param anchor the kernel index lined up with each result index; by default the kernel's
    *   centre, which needs an odd size along every dimension
    * @param fill this tensor's value outside its bounds; the element type's zero by default
    * @throws IllegalArgumentException if the kernel's shape involves size variables, an even
    *   size leaves no centre and no anchor is given, or the anchor lies outside the kernel
    */
  def crossCorrelate(using et: ElemType[E])(
      kernel: Expr[E],
      anchor: Option[Index] = None,
      fill: et.Host = et.zero
  ): Expr[E] =
    checkArg(
      kernel.shape.isConcrete,
      s"crossCorrelate needs a kernel of known size, but its shape is ${kernel.shape.render}"
    )
    val ks = kernel.shape.bind(Map.empty).toOption.get
    val at = anchor.getOrElse {
      ks.support.find(d => ks(d) % 2 == 0).foreach { d =>
        checkArg(false, s"crossCorrelate needs an anchor for a kernel of even size ${ks(d)} along ${d.name}")
      }
      Index(ks.support.toList.map(d => d := ks(d) / 2)*)
    }
    checkArg(
      at.support.forall(d => at(d) < ks(d)),
      s"crossCorrelate's anchor ${at.render} lies outside the kernel ${ks.toExpr.render}"
    )
    val List(stackDim, pairDim) = Derived.scratchDims(2, m, kernel): @unchecked

    val dims  = ks.support.toList
    val terms = ks.indices.toList.map { j =>
      val offset = Offset(dims.map(d => d := at(d) - j(d))*)
      if offset == Offset.zero then m else m.translate(offset, fill)
    }
    val stack  = terms.head.join(stackDim, terms.tail*)
    val flat   = kernel.reshape(Shape(stackDim := terms.size.toLong))
    val spread = if m.shape.entries.isEmpty then flat else flat.broadcast(Derived.targets(m.shape)*)
    stack.join(pairDim, spread).reduce(pairDim)(Product).reduce(stackDim)(Sum)

  /** The matrix product of this tensor and `b`, with rows along `_Y` and columns along `_X`:
    * this tensor is K along `_X` and N along `_Y`, `b` is M along `_X` and K along `_Y`, and the
    * result is M along `_X` and N along `_Y`.
    *
    * Built from `pivot` (moving the shared dimension K to a scratch dimension), `broadcast` to
    * the result's size, `join` along a second scratch dimension, and `reduce` with `Product` and
    * then `Sum`. The pivots, broadcasts and join are views on the CPU.
    *
    * @throws IllegalArgumentException if either tensor has a dimension other than `_X` and
    *   `_Y`, or the shared sizes are different numbers. (Different size variables are found
    *   when the program is compiled, reported by the join.)
    */
  def matmul(b: Expr[E]): Expr[E] =
    for (t, which) <- List((m, "the left"), (b, "the right")) do
      t.shape.entries.map(_._1).find(d => d != _X && d != _Y).foreach { d =>
        checkArg(false, s"matmul needs matrices along _X and _Y, but $which one has dimension ${d.name}")
      }
    (m.shape(_X), b.shape(_Y)) match
      case (SizeTerm.Fixed(k1), SizeTerm.Fixed(k2)) =>
        checkArg(
          k1 == k2,
          s"matmul needs the left matrix's size along _X to equal the right one's along _Y, but they are $k1 and $k2"
        )
      case _ => ()
    val List(shared, pairDim) = Derived.scratchDims(2, m, b): @unchecked
    val a2 = m.pivot(_X, shared).broadcast(Derived.targets(b.shape, _X)*)
    val b2 = b.pivot(_Y, shared).broadcast(Derived.targets(m.shape, _Y)*)
    a2.join(pairDim, b2).reduce(pairDim)(Product).reduce(shared)(Sum)

end extension

private[tensoralg] object Derived:

  /** The lowest `n` dimensions that none of `operands` uses. */
  def scratchDims(n: Int, operands: Expr[?]*): List[Dim] =
    val used = operands.flatMap(_.shape.entries.map(_._1)).toSet
    Iterator.iterate(0L)(_ + 1).map(Dim(_)).filterNot(used).take(n).toList

  /** Broadcast targets reproducing `shape` along `dims` (all of its dimensions by default). */
  def targets(shape: ShapeExpr, dims: Dim*): List[DimEntry | SizeEntry] =
    shape.entries
      .filter((d, _) => dims.isEmpty || dims.contains(d))
      .map[DimEntry | SizeEntry] {
        case (d, SizeTerm.Fixed(n))     => d := n
        case (d, SizeTerm.Variable(sz)) => d := sz
      }

end Derived
