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
    * c(i) = Σ over kernel indices j:  this(i + offset + j) · kernel(j)
    * }}}
    *
    * with this tensor taken as `fill` outside its bounds, or, with `wrap`, wrapping around its
    * edges as on a torus. The kernel is not flipped (that would be convolution), and the result
    * has this tensor's shape. The correlated dimensions are the kernel's support, so a 1-D,
    * 2-D or 3-D kernel works the same way; along other dimensions each slice of this tensor is
    * correlated separately.
    *
    * Elements are multiplied and summed in the element type, so integer results wrap around;
    * the sum is a left fold over the kernel's indices in layout order.
    *
    * A composite. Its meaning, and the fallback of an executor that doesn't implement it, is
    * built from `translate` (one translation of this tensor per kernel element, except the one
    * at offset 0, which is this tensor itself), `join` along a scratch dimension, the kernel
    * reshaped along that dimension and broadcast, a second `join`, and `reduce` with `Product`
    * and then `Sum`; with `wrap`, of this tensor [[wrapped]] by the kernel's reach, and sliced
    * back to this tensor's shape.
    *
    * @param kernel its shape must be concrete; its values may be an [[Input]]'s, supplied
    *   when the program runs
    * @param offset where the kernel starts relative to each result index; by default centred,
    *   `-(size - 1) / 2`, which needs an odd size along every dimension
    * @param fill this tensor's value outside its bounds; the element type's zero by default
    * @param wrap whether this tensor wraps around its edges instead, which needs its sizes
    *   known and the kernel to reach at most the size beyond each edge
    * @throws IllegalArgumentException if the kernel's shape involves size variables, an even
    *   size leaves no centre and no offset is given, or `wrap` is given with another fill, with
    *   sizes not known, or with a kernel reaching too far
    */
  def crossCorrelate(using et: ElemType[E])(
      kernel: Expr[E],
      offset: Option[Offset] = None,
      fill: et.Host = et.zero,
      wrap: Boolean = false
  ): Expr[E] =
    checkArg(
      kernel.shape.isConcrete,
      s"crossCorrelate needs a kernel of known size, but its shape is ${kernel.shape.render}"
    )
    val ks = kernel.shape.bind(Map.empty).toOption.get
    val at = offset.getOrElse {
      ks.support.find(d => ks(d) % 2 == 0).foreach { d =>
        checkArg(false, s"crossCorrelate needs an offset for a kernel of even size ${ks(d)} along ${d.name}")
      }
      Offset(ks.support.toList.map(d => d := -(ks(d) - 1) / 2)*)
    }
    checkArg(!wrap || fill == et.zero, "crossCorrelate wraps around or fills beyond the edges, not both")
    val checked = et.check(fill)
    val params  = CrossCorrelateParams(ks, at, checked, wrap)
    val decomposition =
      if !wrap then Derived.correlation(m, kernel, ks, at, checked)
      else
        m.shape.entries.collectFirst { case (d, SizeTerm.Variable(sz)) => (d, sz) }.foreach { (d, sz) =>
          checkArg(false, s"crossCorrelate with wrap needs known sizes, but the tensor has size ${sz.name} along ${d.name}")
        }
        val full = Shape(m.shape.entries.collect { case (d, SizeTerm.Fixed(n)) => d := n }*)
        val (before, after) = params.margins
        for d <- params.dims do
          val reach = math.max(before(d), after(d))
          checkArg(
            reach <= full(d),
            s"a kernel that wraps around can reach at most the tensor's size beyond an edge, but along ${d.name} it reaches $reach cells and the size is ${full(d)}"
          )
        val inside = Derived.correlation(m.wrapped(before, after), kernel, ks, at, checked)
        inside.slice(Index(params.dims.map(d => d := before(d))*), full)
    new Composite[E](params, List(m, kernel), decomposition)

  /** This tensor's windows, each window's elements along new dimensions: each element's
    * neighbourhood, or each tile.
    *
    * Each dimension `d` that `into` maps is *windowed*. Along `d` the result has one position
    * per window, `⌈n / step(d)⌉` of them for a size `n`; along `into(d)` it has the window's
    * `size(d)` elements. The element at position `p` along `d` and index `j` along `into(d)` is
    * this tensor's element at `p·step(d) + offset(d) + j` along `d`, every other coordinate
    * unchanged, or `fill` where that lies outside this tensor. With `wrap`, that position is
    * taken modulo the size along `d` instead, so the windows at one edge reach around to the
    * other, as on a torus.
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
    * views on the CPU, and fused by XLA on PJRT. When wrapping, the tensor is first given a
    * border by [[wrapped]], as wide as the windows reach beyond each edge, and each window
    * element is a `slice` of that one bordered tensor. A slice of the result at one window
    * element is that element's translation or slice, so a [[Block]] of windows reads each
    * element it uses once.
    *
    * @param size   the window's size along each windowed dimension (1 where not given)
    * @param into   each windowed dimension, and the new dimension its windows' elements go along
    * @param step   how far apart successive windows start; 1 along every dimension by default
    * @param offset where each window starts relative to its position; by default centred,
    *   `-(size - 1) / 2`, which needs an odd size along every windowed dimension
    * @param fill   the value outside this tensor; the element type's zero by default
    * @param wrap   whether windows wrap around at the edges instead of reaching beyond them;
    *   false by default
    * @throws IllegalArgumentException if `into` is empty, `size`, `step` or `offset` name a
    *   dimension `into` doesn't, an `into` dimension is one this tensor uses or another
    *   windowed or `into` dimension, a size is even and no offset is given, a step is
    *   greater than 1 or `wrap` is set and this tensor has a size variable, both `wrap` and a
    *   `fill` other than zero are given, or, wrapping, a window reaches further beyond an edge
    *   than the tensor's size
    */
  def windows(using et: ElemType[E])(
      size: Shape,
      into: Map[Dim, Dim],
      step: Shape = Shape.ones,
      offset: Option[Offset] = None,
      fill: et.Host = et.zero,
      wrap: Boolean = false
  ): Expr[E] =
    checkArg(into.nonEmpty, "windows needs at least one windowed dimension in into")
    checkArg(!wrap || fill == et.zero, "windows can't both wrap around and fill beyond the edges")
    if wrap then
      m.shape.entries.collectFirst { case (d, SizeTerm.Variable(sz)) => (d, sz) }.foreach { (d, sz) =>
        checkArg(false, s"windows that wrap around need known sizes, but the tensor has size ${sz.name} along ${d.name}")
      }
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
    // wrapping: one border around the tensor, as wide as the windows reach beyond each edge,
    // and each window element a slice of it
    lazy val bordered: (Expr[E], Offset) =
      val known = m.shape.entries.collect { case (d, SizeTerm.Fixed(n)) => d -> n }.toMap
      val before = Offset(dims.map(d => d := math.max(0L, -start(d)))*)
      val after  = Offset(dims.map(d => d := math.max(0L, start(d) + size(d) - 1))*)
      dims.foreach { d =>
        val reach = math.max(before(d), after(d))
        val n     = known.getOrElse(d, 1L)
        checkArg(
          reach <= n,
          s"windows that wrap around can be at most as wide as the tensor, but along ${d.name} the window needs $reach cells beyond an edge and the size is $n"
        )
      }
      (m.wrapped(before, after), before)
    def element(j: Map[Dim, Long]): Expr[E] =
      if wrap then
        val (b, before) = bordered
        val origin = Index(dims.map(d => d := before(d) + start(d) + j(d))*)
        val counts = Shape(m.shape.entries.collect { case (d, SizeTerm.Fixed(n)) =>
          d := (if dims.contains(d) && step(d) > 1 then (n + step(d) - 1) / step(d) else n)
        }*)
        b.slice(origin, counts, step)
      else
        val shift      = Offset(dims.map(d => d := -(start(d) + j(d)))*)
        val translated = if shift == Offset.zero then m else m.translate(shift, fill)
        full.fold(translated)(sz => translated.slice(Index.origin, sz, step))
    def build(ds: List[Dim], j: Map[Dim, Long]): Expr[E] = ds match
      case Nil => element(j)
      case d :: rest =>
        val parts = (0L until size(d)).toList.map(k => build(rest, j + (d -> k)))
        parts.head.join(into(d), parts.tail*)
    build(dims, Map.empty)

  /** This tensor shifted cyclically by `offset`: the element at `i` is this tensor's element
    * at `(i − offset) mod n` along each dimension the offset names, for a size `n` along it.
    * What is shifted off one end comes back at the other, as on a torus.
    *
    * {{{
    * // v = [1, 2, 3, 4]
    * v.roll(Offset(_X := 1))    // [4, 1, 2, 3]
    * v.roll(Offset(_X := -1))   // [2, 3, 4, 1]
    * }}}
    *
    * Offsets may be negative or larger than the size: they are taken modulo it, so a multiple
    * of the size, like 0, leaves this tensor unchanged. A dimension outside this tensor's
    * support has size 1, so shifting along it changes nothing.
    *
    * Built from two `slice`s per shifted dimension, swapped and joined back along it: views on
    * the CPU, and a slice and a concatenation on PJRT, which XLA fuses.
    *
    * @throws IllegalArgumentException if this tensor has a size variable
    */
  def roll(offset: Offset): Expr[E] =
    m.shape.entries.collectFirst { case (d, SizeTerm.Variable(sz)) => (d, sz) }.foreach { (d, sz) =>
      checkArg(false, s"roll needs known sizes, but the tensor has size ${sz.name} along ${d.name}")
    }
    val full = Shape(m.shape.entries.collect { case (d, SizeTerm.Fixed(n)) => d := n }*)
    offset.support.toList.sortBy(_.ordinal).foldLeft(m) { (t, d) =>
      val n = full(d)
      val s = Math.floorMod(offset(d), n)
      if s == 0 then t
      else
        // the last s elements along d, then the first n − s
        val tail = t.slice(Index(d := n - s), Shape((full.support.toList.filter(_ != d).map(e => e := full(e)) :+ (d := s))*))
        val head = t.slice(Index.origin, Shape((full.support.toList.filter(_ != d).map(e => e := full(e)) :+ (d := n - s))*))
        tail.join(d, head)
    }

  /** This tensor with a border copied from its opposite edges: along each dimension `d` that
    * the margins name, `before(d)` more elements at the start and `after(d)` more at the end.
    * Along `d`, for a size `n`, the result's element at `i` is this tensor's element at
    * `(i − before(d)) mod n`, every other coordinate unchanged, so the border holds what lies
    * beyond each edge on a torus.
    *
    * {{{
    * // v = [1, 2, 3, 4]
    * v.wrapped(Offset(_X := 1), Offset(_X := 2))   // [4, 1, 2, 3, 4, 1, 2]
    * v.wrapped(Offset(_X := 1))                    // [4, 1, 2, 3, 4, 1]
    * }}}
    *
    * Windows and convolutions inside the border then see the grid as a torus without wrapping
    * each of their elements: `windows(wrap = true)` is built this way.
    *
    * A [[Composite]]: its meaning is its decomposition, three parts per bordered dimension
    * joined along it, a `slice` of the last `before(d)` elements, the tensor, and a `slice` of
    * the first `after(d)`, a margin of 0 leaving its part out. The CPU executor expands it, into
    * views that cost no memory. The PJRT executor writes the concatenations and then an
    * `optimization_barrier`, so that XLA builds the border once and fuses the slices taken of
    * it into their users, rather than rewriting each slice into concatenations of its own.
    *
    * @param before the margin at the start of each dimension; a dimension it doesn't name has
    *   none
    * @param after  the margin at the end of each dimension, likewise
    * @throws IllegalArgumentException if this tensor has a size variable, a margin is
    *   negative, or a margin is larger than the size along its dimension
    */
  def wrapped(before: Offset, after: Offset): Expr[E] =
    m.shape.entries.collectFirst { case (d, SizeTerm.Variable(sz)) => (d, sz) }.foreach { (d, sz) =>
      checkArg(false, s"wrapped needs known sizes, but the tensor has size ${sz.name} along ${d.name}")
    }
    val dims = (before.support ++ after.support).toList.distinct.sortBy(_.ordinal)
    val full = Shape(m.shape.entries.collect { case (d, SizeTerm.Fixed(n)) => d := n }*)
    for d <- dims; (which, margin) <- List(("before", before(d)), ("after", after(d))) do
      checkArg(margin >= 0, s"wrapped needs margins of at least 0, but the margin $which ${d.name} is $margin")
      checkArg(
        margin <= full(d),
        s"wrapped's margins can be at most the size along each dimension, but the margin $which ${d.name} is $margin and the size is ${full(d)}"
      )
    val decomposition = dims.foldLeft((m, full)) { case ((t, sizes), d) =>
      val n = sizes(d)
      def part(from: Long, count: Long): Expr[E] =
        t.slice(Index(d := from), Shape((sizes.support.toList.filter(_ != d).map(e => e := sizes(e)) :+ (d := count))*))
      val parts =
        (if before(d) > 0 then List(part(n - before(d), before(d))) else Nil) ++ List(t) ++
          (if after(d) > 0 then List(part(0, after(d))) else Nil)
      val grown = Shape((sizes.support.toList.filter(_ != d).map(e => e := sizes(e)) :+ (d := before(d) + n + after(d)))*)
      (if parts.size == 1 then t else parts.head.join(d, parts.tail*), grown)
    }._1
    val bordered = dims.filter(d => before(d) > 0 || after(d) > 0)
    if bordered.isEmpty then m
    else new Composite[E](WrappedParams(before, after, bordered), List(m), decomposition)

  /** This tensor with the same border copied from its opposite edges at both ends: `margin(d)`
    * more elements at the start and at the end of each dimension `d` it names. See
    * [[wrapped(before:bmaso\.tensoralg\.Offset,after:bmaso\.tensoralg\.Offset)* the two-margin form]].
    *
    * @throws IllegalArgumentException as the two-margin form does
    */
  def wrapped(margin: Offset): Expr[E] = wrapped(margin, margin)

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

  /** `crossCorrelate`'s expansion without wrapping: `m` correlated with `kernel`, of shape
    * `ks`, starting at `at`, filled with `fill` beyond the edges. */
  def correlation[E](m: Expr[E], kernel: Expr[E], ks: Shape, at: Offset, fill: Any): Expr[E] =
    val List(stackDim, pairDim) = scratchDims(2, m, kernel): @unchecked
    val dims  = ks.support.toList
    val terms = ks.indices.toList.map { j =>
      val shift = Offset((dims ++ at.support.toList).distinct.map(d => d := -(at(d) + j(d)))*)
      if shift == Offset.zero then m else new Translate[E](m, shift, fill)
    }
    val stack  = terms.head.join(stackDim, terms.tail*)
    val flat   = kernel.reshape(Shape(stackDim := terms.size.toLong))
    val spread = if m.shape.entries.isEmpty then flat else flat.broadcast(targets(m.shape)*)
    stack.join(pairDim, spread).reduce(pairDim)(Product).reduce(stackDim)(Sum)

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
