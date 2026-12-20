package bmaso.tensoralg

/** Helpers: functions built from the core operations, adding no new kinds of node (see the
  * design principles).
  *
  * They are written like the core operations (`grid.crossCorrelate(kernel)`, `a.matmul(b)`,
  * `u.windows(…)`), but build several nodes each, so a program's `show` and an executor's
  * `explain` print their expansion. Some of those nodes use *scratch dimensions*: the lowest
  * dimensions that none of the operands use.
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

  /** This tensor's windows, each window's elements along new dimensions: each element's
    * neighbourhood, or each tile.
    *
    * Each dimension `d` that `into` maps is *windowed*. Along `d` the result has one position
    * per window, `⌈n / step(d)⌉` of them for a size `n`; along `into(d)` it has the window's
    * `size(d)` elements. The element at position `p` along `d` and index `j` along `into(d)` is
    * this tensor's element at `p·step(d) + offset(d) + j` along `d`, every other coordinate
    * unchanged, or `fill` where that lies outside this tensor.
    *
    * {{{
    * // each cell's 3 × 3 neighbourhood, centred, zero outside the grid
    * u.windows(Shape(_X := 3, _Y := 3), into = Map(_X -> _U, _Y -> _V))
    * // non-overlapping 2 × 2 tiles
    * f.windows(Shape(_X := 2, _Y := 2), into = Map(_X -> _U, _Y -> _V),
    *           step = Shape(_X := 2, _Y := 2), offset = Some(Offset.zero))
    * }}}
    *
    * Built from `translate` (one translation per window element, by `-(offset + j)`), `slice`
    * with a step where a step is greater than 1, and `join` along the `into` dimensions: all
    * views on the CPU, and fused by XLA on PJRT. A slice of the result at one window element
    * is that element's translation, so a [[Block]] of windows reads each element it uses once.
    *
    * @param size   the window's size along each windowed dimension (1 where not given)
    * @param into   each windowed dimension, and the new dimension its windows' elements go along
    * @param step   how far apart successive windows start; 1 along every dimension by default
    * @param offset where each window starts relative to its position; by default centred,
    *   `-(size - 1) / 2`, which needs an odd size along every windowed dimension
    * @param fill   the value outside this tensor; the element type's zero by default
    * @throws IllegalArgumentException if `into` is empty, `size`, `step` or `offset` name a
    *   dimension `into` doesn't, an `into` dimension is one this tensor uses or another
    *   windowed or `into` dimension, a size is even and no offset is given, or a step is
    *   greater than 1 and this tensor has a size variable
    */
  def windows(using et: ElemType[E])(
      size: Shape,
      into: Map[Dim, Dim],
      step: Shape = Shape.ones,
      offset: Option[Offset] = None,
      fill: et.Host = et.zero
  ): Expr[E] =
    checkArg(into.nonEmpty, "windows needs at least one windowed dimension in into")
    val dims = into.keys.toList.sortBy(_.ordinal)
    val named = List(("size", size.support.toList), ("step", step.support.toList)) ++
      offset.toList.map(o => ("offset", o.support.toList))
    for (what, ds) <- named; d <- ds if !into.contains(d) do
      checkArg(false, s"windows needs an into dimension for every windowed dimension, but $what names ${d.name}, which has none")
    val used = m.shape.entries.map(_._1).toSet
    for d <- dims do
      val u = into(d)
      checkArg(!used(u), s"windows can't put ${d.name}'s windows along ${u.name}, which the tensor already uses")
      checkArg(!into.contains(u), s"windows can't put ${d.name}'s windows along ${u.name}, which is also windowed")
      checkArg(dims.count(into(_) == u) == 1, s"windows can't put two dimensions' windows along ${u.name}")
    val start: Dim => Long = offset match
      case Some(o) => d => o(d)
      case None =>
        dims.find(d => size(d) % 2 == 0).foreach { d =>
          checkArg(false, s"windows needs an offset for a window of even size ${size(d)} along ${d.name}")
        }
        d => -(size(d) - 1) / 2
    val stepped = step.support.nonEmpty
    val full: Option[Shape] =
      if !stepped then None
      else
        Some(Shape(m.shape.entries.map {
          case (d, SizeTerm.Fixed(n)) => d := (if step(d) > 1 then (n + step(d) - 1) / step(d) else n)
          case (d, SizeTerm.Variable(sz)) =>
            checkArg(false, s"windows with a step needs known sizes, but the tensor has size ${sz.name} along ${d.name}")
            d := 1L
        }*))
    def element(j: Map[Dim, Long]): Expr[E] =
      val shift      = Offset(dims.map(d => d := -(start(d) + j(d)))*)
      val translated = if shift == Offset.zero then m else m.translate(shift, fill)
      full.fold(translated)(sz => translated.slice(Index.origin, sz, step))
    def build(ds: List[Dim], j: Map[Dim, Long]): Expr[E] = ds match
      case Nil => element(j)
      case d :: rest =>
        val parts = (0L until size(d)).toList.map(k => build(rest, j + (d -> k)))
        parts.head.join(into(d), parts.tail*)
    build(dims, Map.empty)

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
