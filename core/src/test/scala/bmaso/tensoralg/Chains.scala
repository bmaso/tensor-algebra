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

  /** A strided slice that fits inside `s`: a start, a size and a step of 1 to 3 in every
    * dimension of its support. */
  def genStride(s: Shape): Gen[(Index, Shape, Shape)] =
    val perDim = s.support.toList.map { d =>
      for
        step  <- Gen.choose(1L, 3L)
        start <- Gen.choose(0L, s(d) - 1)
        size  <- Gen.choose(1L, (s(d) - 1 - start) / step + 1)
      yield (d := start, d := size, d := step)
    }
    Gen.sequence[List[(DimEntry, DimEntry, DimEntry)], (DimEntry, DimEntry, DimEntry)](perDim).map { ts =>
      (Index(ts.map(_._1)*), Shape(ts.map(_._2)*), Shape(ts.map(_._3)*))
    }

  /** One index operation, described as data so it can be applied both to a program and to
    * the reference model. */
  enum Step:
    case SliceS(from: Index, size: Shape)
    /** A slice with a step. */
    case StrideS(from: Index, size: Shape, step: Shape)
    /** A map of windows of the tensor as a block: each window's elements weighted by `weights`
      * (one per element, in layout order) and summed, then the larger of that and the
      * window's first element. */
    case BlockS(window: Shape, step: Shape, offset: Offset, weights: List[Long])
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
    /** A windowed reduction, with a step and an offset; `dims` are the windowed dimensions. */
    case WindowS(window: Shape, step: Shape, offset: Offset, dims: List[Dim], op: Reduction)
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
    case Step.StrideS(from, size, step) => e.slice(from, size, step)
    case Step.BlockS(window, step, offset, weights) =>
      val et      = summon[ElemType[E]]
      val wds     = blockDims(window, step, offset)
      val taken   = e.shape.entries.map(_._1).toSet ++ wds ++ smallDims
      val scratch = Iterator.iterate(0L)(_ + 1).map(Dim(_)).filterNot(taken).take(wds.size).toList
      val into    = scratch.zip(wds).map((u, d) => d -> u).toMap
      val blockShape = Shape(wds.map(d => into(d) := window(d))*)
      val w = Const.tabulate[E](blockShape)(using et) { i =>
        ReferenceModel.cast(ElemKind.I64, et.kind, weights(blockShape.indices.indexOf(i))).asInstanceOf[et.Host]
      }
      val blocks = e.windows(window, into, step, Some(offset))
      val over   = (smallDims ++ s.support.toList ++ wds).distinct.filterNot(into.values.toSet)
      Mapped.build[E](List(blocks.over(over*)), args => blockFormula(args.head.asInstanceOf[Block[E]], w))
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
    case Step.WindowS(window, step, offset, _, op) => e.reduceWindow(window, step, Some(offset))(op)
    case Step.MapS(op, offset) =>
      Mapped.build[E](List(e, e.translate(offset)), ps => new ScalarBinary[E](op, ps(0).asInstanceOf[Scalar[E]], ps(1).asInstanceOf[Scalar[E]]))

  /** BlockS's formula: the weighted sum, or the first element where larger. */
  def blockFormula[E](b: Block[E], w: Const[E]): Scalar[E] =
    given IsNumber[E] = (w.elemType.kind match
      case ElemKind.U8  => IsNumber.u8
      case ElemKind.I32 => IsNumber.i32
      case ElemKind.I64 => IsNumber.i64
      case ElemKind.F32 => IsNumber.f32
      case ElemKind.F64 => IsNumber.f64
      case ElemKind.Bool => throw new IllegalArgumentException("a block step needs numbers")
    ).asInstanceOf[IsNumber[E]]
    b.dot(w).max(b.at(Index.origin))

  /** The dimensions BlockS windows. */
  def blockDims(window: Shape, step: Shape, offset: Offset): List[Dim] =
    val dims = window.support.toList ++ step.support.toList ++ offset.support.toList
    (if dims.isEmpty then List(_X) else dims).distinct.sortBy(_.ordinal)

  /** The shape after `step`. */
  def nextShape(s: Shape, step: Step): Shape = step match
    case Step.SliceS(_, size) => size
    case Step.StrideS(_, size, _) => size
    case Step.BlockS(window, st, offset, _) =>
      val wds = blockDims(window, st, offset)
      Shape((s.support.toList ++ wds).distinct.map(d => d := (if wds.contains(d) then (s(d) + st(d) - 1) / st(d) else s(d)))*)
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
    case Step.WindowS(_, st, _, dims, _) =>
      Shape((s.support.toList ++ dims).distinct.map(d => d := (s(d) + st(d) - 1) / st(d))*)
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
      case Step.StrideS(from, _, step) =>
        i => f(Index((i.support.toList ++ from.support.toList).distinct.map(d => d := from(d) + i(d) * step(d))*))
      case Step.BlockS(window, st, offset, weights) =>
        val wds        = blockDims(window, st, offset)
        val blockShape = Shape(wds.map(d => d := window(d))*)
        val kind       = et.kind
        i =>
          def at(j: Index): Any =
            val src = (s.support.toList ++ wds).distinct.map { d =>
              if wds.contains(d) then d -> (i(d) * st(d) + offset(d) + j(d)) else d -> i(d)
            }
            if src.forall((d, c) => c >= 0 && c < s(d)) then f(Index(src.map((d, c) => d := c)*)) else zero
          val terms = blockShape.indices.toList.zipWithIndex.map { (j, k) =>
            ScalarReference.binary(BinaryOp.Mul, kind, at(j), ReferenceModel.cast(ElemKind.I64, kind, weights(k)))
          }
          val sum = terms.reduceLeft((a, b) => ScalarReference.binary(BinaryOp.Add, kind, a, b))
          ScalarReference.binary(BinaryOp.Max, kind, sum, at(Index.origin)).asInstanceOf[et.Host]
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
      case Step.WindowS(window, st, offset, dims, op) =>
        // at i: the fold, in the window's layout order, of f(i·step + offset + j)
        val fill = Reduction.identity(op, et.kind).asInstanceOf[et.Host]
        val win  = Shape(dims.map(d => d := window(d))*)
        i =>
          win.indices.toList.map { j =>
            val coords = (s.support.toList ++ dims).distinct.map(d => d -> (i(d) * st(d) + offset(d) + j(d)))
            if coords.forall((d, c) => c >= 0 && c < s(d)) then f(Index(coords.map((d, c) => d := c)*)) else fill
          }.reduceLeft(combiner[E](op))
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
        ds       = dims.toList.sortBy(_.ordinal)
        sizes   <- Gen.listOfN(ds.size, Gen.choose(1L, 3L))
        steps   <- Gen.listOfN(ds.size, Gen.frequency(3 -> Gen.const(1L), 1 -> Gen.const(2L)))
        offsets <- Gen.listOfN(ds.size, Gen.choose(-3L, 1L))
        op      <- Gen.oneOf(Reduction.values.toList)
      yield Step.WindowS(
        Shape(ds.zip(sizes).map((d, n) => d := n)*),
        Shape(ds.zip(steps).map((d, n) => d := n)*),
        Offset(ds.zip(offsets).map((d, o) => d := o)*),
        ds,
        op
      )
    val mapped =
      for
        op      <- Gen.oneOf(BinaryOp.Add, BinaryOp.Mul, BinaryOp.Min, BinaryOp.Max)
        amounts <- Gen.listOfN(s.order, Gen.choose(-2L, 2L))
      yield Step.MapS(op, Offset(s.support.toList.zip(amounts).map((d, a) => d := a)*))
    val stride = genStride(s).map((from, size, step) => Step.StrideS(from, size, step))
    val block =
      for
        dims    <- Gen.choose(1, 2).flatMap(n => Gen.pick(n, (s.support.toList ++ smallDims).distinct))
        ds       = dims.toList.sortBy(_.ordinal)
        sizes   <- Gen.listOfN(ds.size, Gen.choose(1L, 3L))
        steps   <- Gen.listOfN(ds.size, Gen.frequency(3 -> Gen.const(1L), 1 -> Gen.const(2L)))
        offsets <- Gen.listOfN(ds.size, Gen.choose(-2L, 1L))
        weights <- Gen.listOfN(sizes.product.toInt, Gen.choose(-2L, 3L))
      yield Step.BlockS(
        Shape(ds.zip(sizes).map((d, n) => d := n)*),
        Shape(ds.zip(steps).map((d, n) => d := n)*),
        // each windowed dimension is named by the offset, so the step's and the size's 1s
        // still window it
        Offset(ds.zip(offsets).map((d, o) => d := o)*),
        weights
      )
    Gen.oneOf(slice, broadcast, pivot, reshape, translate, roll, stack, reduce, compareSelect, window, mapped, stride, block)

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
