package bmaso.tensoralg

import org.scalacheck.Gen

import Generators.{genDistinctDims, genShape}

/** Random chains of operations, described as data so that a chain can be applied both to a
  * program and to [[ReferenceModel]]: shared by the CPU executor's properties and the
  * differential tests of other executors. */
object Chains:

  /** Mostly small offsets along the shape's dimensions, sometimes along others, sometimes extreme. */
  def genOffset(s: Shape): Gen[Offset] =
    val small = Gen.choose(-6L, 6L)
    val value = Gen.frequency(8 -> small, 1 -> Gen.oneOf(Long.MinValue, Long.MaxValue, -1000L, 1000L))
    val dims  = Gen.frequency(4 -> Gen.const(s.support.toList), 1 -> genDistinctDims(3))
    for
      ds   <- dims
      some <- Gen.someOf(ds)
      vs   <- Gen.listOfN(some.size, value)
    yield Offset(some.toList.zip(vs).map((d, v) => d := v)*)

  /** A slice that fits inside `s`: a start and a size in every dimension of its support. */
  def genSlice(s: Shape): Gen[(Index, Shape)] =
    val perDim = s.support.toList.map { d =>
      for
        start <- Gen.choose(0L, s(d) - 1)
        size  <- Gen.choose(1L, s(d) - start)
      yield (d := start, d := size)
    }
    Gen.sequence[List[(DimEntry, DimEntry)], (DimEntry, DimEntry)](perDim).map { pairs =>
      (Index(pairs.map(_._1)*), Shape(pairs.map(_._2)*))
    }

  /** One index operation, described as data so it can be applied both to a program and to
    * the reference model. */
  enum Step:
    case SliceS(from: Index, size: Shape)
    case BroadcastS(targets: List[(Dim, Long)])
    case PivotS(d1: Dim, d2: Dim)
    case ReshapeS(to: Shape)
    case TranslateS(offset: Offset)
    /** Rotate along `d` by `cut`: the slice from `cut` joined with the slice before it. */
    case RollS(d: Dim, cut: Long)
    /** Join with a translation of itself along `d`. */
    case StackS(d: Dim, offset: Offset)
    case ReduceS(dims: List[Dim], op: Reduction)
    /** Where the tensor compares by `op` with the plain value `threshold` (an `I64`, cast to
      * the element type), itself; elsewhere a translation of itself. */
    case CompareSelectS(op: Comparison, threshold: Long, offset: Offset)
    /** A windowed reduction with an odd-sized window, anchored at its centre. */
    case WindowS(window: Shape, op: Reduction)
    /** A `map` of the tensor and a translation of it, combined by `op`: a stencil's shape. */
    case MapS(op: BinaryOp, offset: Offset)

  /** `s` with size `n` along `d`. */
  def withSize(s: Shape, d: Dim, n: Long): Shape =
    Shape(((s.support.toList :+ d).distinct).map(x => x := (if x == d then n else s(x)))*)

  /** `i` with coordinate `c` along `d`. */
  def withCoord(i: Index, d: Dim, c: Long): Index =
    Index(((i.support.toList :+ d).distinct).map(x => x := (if x == d then c else i(x)))*)

  /** `step` applied to `e`, whose shape is `s`. */
  def applyExpr[E](e: Expr[E], s: Shape, step: Step)(using ElemType[E]): Expr[E] = step match
    case Step.SliceS(from, size)  => e.slice(from, size)
    case Step.BroadcastS(targets) => e.broadcast(targets.map((d, n) => d := n)*)
    case Step.PivotS(d1, d2)      => e.pivot(d1, d2)
    case Step.ReshapeS(to)        => e.reshape(to)
    case Step.TranslateS(offset)  => e.translate(offset)
    case Step.RollS(d, cut) =>
      e.slice(Index(d := cut), withSize(s, d, s(d) - cut)).join(d, e.slice(Index.origin, withSize(s, d, cut)))
    case Step.StackS(d, offset) => e.join(d, e.translate(offset))
    case Step.ReduceS(dims, op) => e.reduce(dims*)(op)
    case Step.CompareSelectS(op, threshold, offset) =>
      val et = summon[ElemType[E]]
      val t  = ReferenceModel.cast(ElemKind.I64, et.kind, threshold).asInstanceOf[HostOf[E]]
      e.compare(op, t).select(e, e.translate(offset))
    case Step.WindowS(window, op) => e.reduceWindow(window)(op)
    case Step.MapS(op, offset) =>
      Mapped.build[E](List(e, e.translate(offset)), ps => new ScalarBinary[E](op, ps(0).asInstanceOf[Scalar[E]], ps(1).asInstanceOf[Scalar[E]]))

  /** The shape after `step`. */
  def nextShape(s: Shape, step: Step): Shape = step match
    case Step.SliceS(_, size) => size
    case Step.BroadcastS(targets) =>
      val dims = targets.map(_._1).toSet
      Shape((s.support.toList.filterNot(dims).map(d => d := s(d)) ++ targets.map((d, n) => d := n))*)
    case Step.PivotS(d1, d2) =>
      def swap(d: Dim): Dim = if d == d1 then d2 else if d == d2 then d1 else d
      Shape(s.support.toList.map(d => swap(d) := s(d))*)
    case Step.ReshapeS(to)      => to
    case Step.TranslateS(_)     => s
    case Step.RollS(_, _)       => s
    case Step.StackS(d, _)      => withSize(s, d, s(d) * 2)
    case Step.ReduceS(dims, _)  => Shape(s.support.toList.filterNot(dims.contains).map(d => d := s(d))*)
    case Step.CompareSelectS(_, _, _) => s
    case Step.WindowS(_, _)           => s
    case Step.MapS(_, _)              => s

  /** The element type's arithmetic for `op`, on host values. */
  def combiner[E](op: Reduction)(using et: ElemType[E]): (et.Host, et.Host) => et.Host = op match
    case Reduction.Sum     => et.add
    case Reduction.Product => et.mul
    case Reduction.Max     => et.max
    case Reduction.Min     => et.min

  def applyReference[E](using et: ElemType[E])(s: Shape, f: Index => et.Host, step: Step, zero: et.Host): Index => et.Host =
    step match
      case Step.SliceS(from, _)    => ReferenceModel.slice(f, from)
      case Step.BroadcastS(_)      => ReferenceModel.broadcast(s, f)
      case Step.PivotS(d1, d2)     => ReferenceModel.pivot(f, d1, d2)
      case Step.ReshapeS(to)       => ReferenceModel.reshape(s, f, to)
      case Step.TranslateS(offset) => ReferenceModel.translate(s, f, offset, zero)
      case Step.RollS(d, cut)      => i => f(withCoord(i, d, (i(d) + cut) % s(d)))
      case Step.StackS(d, offset)  => ReferenceModel.join(d, List((s, f), (s, ReferenceModel.translate(s, f, offset, zero))))
      case Step.ReduceS(dims, op)  => ReferenceModel.reduce(s, f, dims.toSet, combiner[E](op))
      case Step.CompareSelectS(op, threshold, offset) =>
        val t = ReferenceModel.cast(ElemKind.I64, et.kind, threshold).asInstanceOf[et.Host]
        ReferenceModel.select(
          ReferenceModel.compare(f, (_: Index) => t, et.kind, op),
          f,
          ReferenceModel.translate(s, f, offset, zero)
        )
      case Step.WindowS(window, op) =>
        val centre = Index(window.support.toList.map(d => d := window(d) / 2)*)
        val fill   = Reduction.identity(op, et.kind).asInstanceOf[et.Host]
        ReferenceModel.reduceWindow(s, f, window, centre, fill, combiner[E](op))
      case Step.MapS(op, offset) =>
        val shifted = ReferenceModel.translate(s, f, offset, zero)
        i => ScalarReference.binary(op, et.kind, f(i), shifted(i)).asInstanceOf[et.Host]

  val smallDims = List(_X, _Y, _Z, _W)

  def genStep(s: Shape): Gen[Step] =
    val slice = genSlice(s).map((from, size) => Step.SliceS(from, size))
    val broadcast =
      for
        dims    <- Gen.choose(1, 2).flatMap(n => Gen.pick(n, (s.support.toList ++ smallDims).distinct))
        factors <- Gen.listOfN(dims.size, Gen.choose(1L, 3L))
      yield
        val growth = factors.product
        val fs     = if s.elementCount * growth > 600 then factors.map(_ => 1L) else factors
        Step.BroadcastS(dims.toList.zip(fs).map((d, k) => (d, s(d) * k)).sortBy(_._1.ordinal))
    val pivot =
      val dims = (s.support.toList ++ smallDims).distinct
      for d1 <- Gen.oneOf(dims); d2 <- Gen.oneOf(dims) yield Step.PivotS(d1, d2)
    val reshape =
      // split the element count into up to three factors along small dimensions
      def split(n: Long, dims: List[Dim]): Gen[List[(Dim, Long)]] = dims match
        case Nil       => Gen.const(Nil)
        case d :: Nil  => Gen.const(List(d -> n))
        case d :: rest =>
          Gen.oneOf((1L to n).filter(n % _ == 0)).flatMap(k => split(n / k, rest).map((d -> k) :: _))
      for
        k     <- Gen.choose(1, 3)
        dims  <- Gen.pick(k, List(_X, _Y, _Z, _P))
        sizes <- split(s.elementCount, dims.toList.sortBy(_.ordinal))
      yield Step.ReshapeS(Shape(sizes.map((d, n) => d := n)*))
    val translate =
      Gen.listOfN(s.order, Gen.choose(-3L, 3L)).map { amounts =>
        Step.TranslateS(Offset(s.support.toList.zip(amounts).map((d, a) => d := a)*))
      }
    val rollable = s.support.toList.filter(d => s(d) >= 2)
    val roll =
      if rollable.isEmpty then translate
      else for d <- Gen.oneOf(rollable); cut <- Gen.choose(1L, s(d) - 1) yield Step.RollS(d, cut)
    val stack =
      if s.elementCount * 2 > 600 then translate
      else
        for
          d       <- Gen.oneOf((s.support.toList ++ smallDims).distinct)
          amounts <- Gen.listOfN(s.order, Gen.choose(-2L, 2L))
        yield Step.StackS(d, Offset(s.support.toList.zip(amounts).map((x, a) => x := a)*))
    val reduce =
      for
        dims <- Gen.someOf((s.support.toList ++ smallDims).distinct).map(_.toList)
        op   <- Gen.oneOf(Reduction.values.toList)
      yield Step.ReduceS(dims, op)
    val compareSelect =
      for
        op      <- Gen.oneOf(Comparison.values.toList)
        t       <- Gen.choose(-3L, 300L)
        amounts <- Gen.listOfN(s.order, Gen.choose(-2L, 2L))
      yield Step.CompareSelectS(op, t, Offset(s.support.toList.zip(amounts).map((d, a) => d := a)*))
    val window =
      for
        dims  <- Gen.choose(1, 2).flatMap(n => Gen.pick(n, (s.support.toList ++ smallDims).distinct))
        sizes <- Gen.listOfN(dims.size, Gen.oneOf(1L, 3L))
        op    <- Gen.oneOf(Reduction.values.toList)
      yield Step.WindowS(Shape(dims.toList.zip(sizes).map((d, n) => d := n)*), op)
    val mapped =
      for
        op      <- Gen.oneOf(BinaryOp.Add, BinaryOp.Mul, BinaryOp.Min, BinaryOp.Max)
        amounts <- Gen.listOfN(s.order, Gen.choose(-2L, 2L))
      yield Step.MapS(op, Offset(s.support.toList.zip(amounts).map((d, a) => d := a)*))
    Gen.oneOf(slice, broadcast, pivot, reshape, translate, roll, stack, reduce, compareSelect, window, mapped)

  def genChain(s: Shape, length: Int): Gen[List[Step]] =
    if length == 0 then Gen.const(Nil)
    else genStep(s).flatMap(step => genChain(nextShape(s, step), length - 1).map(step :: _))

  val genStart: Gen[(Shape, List[Step])] =
    for
      s     <- genShape
      n     <- Gen.choose(1, 5)
      steps <- genChain(s, n)
    yield (s, steps)

end Chains
