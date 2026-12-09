package bmaso.tensoralg

import munit.ScalaCheckSuite
import cats.effect.IO
import org.scalacheck.{Gen, Prop}
import org.scalacheck.Prop.forAll

import Generators.genShape
import OperationTesting.{bits, resultAsSync, resultSync}

/** The CPU kernels agree with [[ReferenceModel]] on random shapes and arguments. Chains of
  * operations are run twice: with views wherever possible, and with every view materialized. */
class OperationsPropertiesSpec extends ScalaCheckSuite:

  /** A distinctive value for every index of a shape. */
  private def code(s: Shape, i: Index): Long =
    s.support.foldLeft(11L)((acc, d) => acc * 37 + i(d))

  /** Mostly small offsets along the shape's dimensions, sometimes along others, sometimes extreme. */
  private def genOffset(s: Shape): Gen[Offset] =
    val small = Gen.choose(-6L, 6L)
    val value = Gen.frequency(8 -> small, 1 -> Gen.oneOf(Long.MinValue, Long.MaxValue, -1000L, 1000L))
    val dims  = Gen.frequency(4 -> Gen.const(s.support.toList), 1 -> Generators.genDistinctDims(3))
    for
      ds   <- dims
      some <- Gen.someOf(ds)
      vs   <- Gen.listOfN(some.size, value)
    yield Offset(some.toList.zip(vs).map((d, v) => d := v)*)

  /** A slice that fits inside `s`: a start and a size in every dimension of its support. */
  private def genSlice(s: Shape): Gen[(Index, Shape)] =
    val perDim = s.support.toList.map { d =>
      for
        start <- Gen.choose(0L, s(d) - 1)
        size  <- Gen.choose(1L, s(d) - start)
      yield (d := start, d := size)
    }
    Gen.sequence[List[(DimEntry, DimEntry)], (DimEntry, DimEntry)](perDim).map { pairs =>
      (Index(pairs.map(_._1)*), Shape(pairs.map(_._2)*))
    }

  property("translate (u8) agrees with the reference model"):
    forAll(genShape.flatMap(s => genOffset(s).map((s, _))), Gen.choose(0, 255)) { case ((s, offset), fill) =>
      val values: Index => Int = i => (code(s, i) & 0xff).toInt
      val actual   = resultSync[U8](s)(values)(_.translate(offset, fill = fill))
      val expected = ReferenceModel.toList(s, ReferenceModel.translate(s, values, offset, fill))
      assertEquals(actual, expected)
    }

  property("translate (f64) agrees with the reference model"):
    forAll(genShape.flatMap(s => genOffset(s).map((s, _))), Gen.choose(-100.0, 100.0)) { case ((s, offset), fill) =>
      val values: Index => Double = i => code(s, i).toDouble / 3.0
      val actual   = resultSync[F64](s)(values)(_.translate(offset, fill = fill))
      val expected = ReferenceModel.toList(s, ReferenceModel.translate(s, values, offset, fill))
      assertEquals(actual, expected)
    }

  property("slice (u8) agrees with the reference model"):
    forAll(genShape.flatMap(s => genSlice(s).map((s, _)))) { case (s, (from, size)) =>
      val values: Index => Int = i => (code(s, i) & 0xff).toInt
      val actual   = resultSync[U8](s)(values)(_.slice(from, size))
      val expected = ReferenceModel.toList(size, ReferenceModel.slice(values, from))
      assertEquals(actual, expected)
    }

  property("slice (f64) agrees with the reference model"):
    forAll(genShape.flatMap(s => genSlice(s).map((s, _)))) { case (s, (from, size)) =>
      val values: Index => Double = i => code(s, i).toDouble / 7.0
      val actual   = resultSync[F64](s)(values)(_.slice(from, size))
      val expected = ReferenceModel.toList(size, ReferenceModel.slice(values, from))
      assertEquals(actual, expected)
    }

  property("translating by d and then by -d restores elements that stay inside"):
    val small = Gen.choose(-3L, 3L)
    forAll(genShape.flatMap(s => Gen.listOfN(s.order, small).map((s, _)))) { case (s, amounts) =>
      val forward  = Offset(s.support.toList.zip(amounts).map((d, a) => d := a)*)
      val backward = Offset(s.support.toList.zip(amounts).map((d, a) => d := -a)*)
      val values: Index => Long = i => code(s, i)
      val result =
        resultSync[I64](s)(values)(_.translate(forward, fill = -1L).translate(backward, fill = -1L))
      // An element survives both shifts exactly when its index shifted by d is inside.
      val expected = s.indices.map { i =>
        val survives = s.support.toList.zip(amounts).forall((d, a) => i(d) + a >= 0 && i(d) + a < s(d))
        if survives then code(s, i) else -1L
      }.toList
      assertEquals(result, expected)
    }

  // --- random chains of index operations ----------------------------------------------------

  /** One index operation, described as data so it can be applied both to a program and to
    * the reference model. */
  private enum Step:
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

  /** `s` with size `n` along `d`. */
  private def withSize(s: Shape, d: Dim, n: Long): Shape =
    Shape(((s.support.toList :+ d).distinct).map(x => x := (if x == d then n else s(x)))*)

  /** `i` with coordinate `c` along `d`. */
  private def withCoord(i: Index, d: Dim, c: Long): Index =
    Index(((i.support.toList :+ d).distinct).map(x => x := (if x == d then c else i(x)))*)

  /** `step` applied to `e`, whose shape is `s`. */
  private def applyExpr[E](e: Expr[E], s: Shape, step: Step)(using ElemType[E]): Expr[E] = step match
    case Step.SliceS(from, size)  => e.slice(from, size)
    case Step.BroadcastS(targets) => e.broadcast(targets.map((d, n) => d := n)*)
    case Step.PivotS(d1, d2)      => e.pivot(d1, d2)
    case Step.ReshapeS(to)        => e.reshape(to)
    case Step.TranslateS(offset)  => e.translate(offset)
    case Step.RollS(d, cut) =>
      e.slice(Index(d := cut), withSize(s, d, s(d) - cut)).join(d, e.slice(Index.origin, withSize(s, d, cut)))
    case Step.StackS(d, offset) => e.join(d, e.translate(offset))
    case Step.ReduceS(dims, op) => e.reduce(dims*)(op)

  /** The shape after `step`. */
  private def nextShape(s: Shape, step: Step): Shape = step match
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

  /** The element type's arithmetic for `op`, on host values. */
  private def combiner[E](op: Reduction)(using et: ElemType[E]): (et.Host, et.Host) => et.Host = op match
    case Reduction.Sum     => et.add
    case Reduction.Product => et.mul
    case Reduction.Max     => et.max
    case Reduction.Min     => et.min

  private def applyReference[E](using et: ElemType[E])(s: Shape, f: Index => et.Host, step: Step, zero: et.Host): Index => et.Host =
    step match
      case Step.SliceS(from, _)    => ReferenceModel.slice(f, from)
      case Step.BroadcastS(_)      => ReferenceModel.broadcast(s, f)
      case Step.PivotS(d1, d2)     => ReferenceModel.pivot(f, d1, d2)
      case Step.ReshapeS(to)       => ReferenceModel.reshape(s, f, to)
      case Step.TranslateS(offset) => ReferenceModel.translate(s, f, offset, zero)
      case Step.RollS(d, cut)      => i => f(withCoord(i, d, (i(d) + cut) % s(d)))
      case Step.StackS(d, offset)  => ReferenceModel.join(d, List((s, f), (s, ReferenceModel.translate(s, f, offset, zero))))
      case Step.ReduceS(dims, op)  => ReferenceModel.reduce(s, f, dims.toSet, combiner[E](op))

  private val smallDims = List(_X, _Y, _Z, _W)

  private def genStep(s: Shape): Gen[Step] =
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
    Gen.oneOf(slice, broadcast, pivot, reshape, translate, roll, stack, reduce)

  private def genChain(s: Shape, length: Int): Gen[List[Step]] =
    if length == 0 then Gen.const(Nil)
    else genStep(s).flatMap(step => genChain(nextShape(s, step), length - 1).map(step :: _))

  private val genStart: Gen[(Shape, List[Step])] =
    for
      s     <- genShape
      n     <- Gen.choose(1, 5)
      steps <- genChain(s, n)
    yield (s, steps)

  private def checkChain[E](s: Shape, steps: List[Step])(using et: ElemType[E])(values: Index => et.Host): Unit =
    def program(e: Expr[E]): Expr[E] =
      steps.foldLeft((e, s)) { case ((acc, shape), step) => (applyExpr(acc, shape, step), nextShape(shape, step)) }._1
    val (finalShape, reference) = steps.foldLeft((s, values)) { case ((shape, f), step) =>
      (nextShape(shape, step), applyReference[E](shape, f, step, et.zero))
    }
    val expected = ReferenceModel.toList(finalShape, reference)
    assertEquals(bits(resultSync[E](s)(values)(program)), bits(expected), s"views, steps: $steps")
    assertEquals(bits(resultSync[E](s, materializing)(values)(program)), bits(expected), s"materialized, steps: $steps")
    assertEquals(bits(resultSync[E](s, chunked)(values)(program)), bits(expected), s"chunked, steps: $steps")

  private val materializing = CpuExecutor.resourceWith[IO](StoragePolicy.materializeAll)

  /** Views, computed in chunks of 7 elements, so that most tensors span many chunks. */
  private val chunked = CpuExecutor.resourceWith[IO](StoragePolicy.viewWherePossible, chunkElements = 7L)

  property("random chains of index operations (u8) agree with the reference model"):
    forAll(genStart) { (s, steps) =>
      checkChain[U8](s, steps)(i => (code(s, i) & 0xff).toInt)
    }

  property("random chains of index operations (f64) agree with the reference model"):
    forAll(genStart) { (s, steps) =>
      checkChain[F64](s, steps)(i => code(s, i).toDouble / 7.0)
    }

  // --- joins --------------------------------------------------------------------------------

  /** Cut points splitting `n` into one or more non-empty pieces. */
  private def genCuts(n: Long): Gen[List[Long]] =
    Gen.someOf(1L until n).map(cs => (0L :: cs.toList.sorted) :+ n)

  property("splitting along a dimension and joining the pieces again restores the tensor"):
    val gen =
      for
        s    <- genShape.suchThat(_.order > 0)
        d    <- Gen.oneOf(s.support.toList)
        cuts <- genCuts(s(d))
      yield (s, d, cuts)
    forAll(gen) { (s, d, cuts) =>
      val values = (i: Index) => code(s, i)
      def split(e: Expr[I64]): Expr[I64] =
        val pieces = cuts.zip(cuts.tail).map((a, b) => e.slice(Index(d := a), withSize(s, d, b - a)))
        pieces.head.join(d, pieces.tail*)
      val expected = ReferenceModel.toList(s, values)
      assertEquals(resultSync[I64](s)(values)(split), expected)
      assertEquals(resultSync[I64](s, materializing)(values)(split), expected)
    }

  property("random joins of translations agree with the reference model"):
    val gen =
      for
        s       <- genShape
        d       <- Gen.oneOf((s.support.toList ++ smallDims).distinct)
        k       <- Gen.choose(1, 4)
        offsets <- Gen.listOfN(k, Gen.listOfN(s.order, Gen.choose(-3L, 3L)))
      yield (s, d, offsets.map(as => Offset(s.support.toList.zip(as).map((x, a) => x := a)*)))
    forAll(gen) { (s, d, offsets) =>
      val values = (i: Index) => (code(s, i) & 0xff).toInt
      def joined(e: Expr[U8]): Expr[U8] =
        val parts = offsets.map(o => e.translate(o))
        parts.head.join(d, parts.tail*)
      val expected = ReferenceModel.toList(
        withSize(s, d, s(d) * offsets.size),
        ReferenceModel.join(d, offsets.map(o => (s, ReferenceModel.translate(s, values, o, 0))))
      )
      assertEquals(resultSync[U8](s)(values)(joined), expected)
      assertEquals(resultSync[U8](s, materializing)(values)(joined), expected)
    }

  // --- reduce -------------------------------------------------------------------------------

  /** A shape and some dimensions to reduce: in its support, outside it, or none. */
  private val genReduce: Gen[(Shape, List[Dim], Reduction)] =
    for
      s    <- genShape
      dims <- Gen.someOf((s.support.toList ++ smallDims).distinct).map(_.toList)
      op   <- Gen.oneOf(Reduction.values.toList)
    yield (s, dims, op)

  property("reduce (u8, f64) agrees with the reference model"):
    forAll(genReduce) { (s, dims, op) =>
      val u8: Index => Int     = i => (code(s, i) & 0xff).toInt
      val f64: Index => Double = i => code(s, i).toDouble / 7.0
      val out                  = nextShape(s, Step.ReduceS(dims, op))
      for (executor, how) <- List((CpuExecutor.resource[IO], "views"), (materializing, "materialized"), (chunked, "chunked")) do
        assertEquals(
          resultSync[U8](s, executor)(u8)(_.reduce(dims*)(op)),
          ReferenceModel.toList(out, ReferenceModel.reduce(s, u8, dims.toSet, combiner[U8](op))),
          how
        )
        assertEquals(
          bits(resultSync[F64](s, executor)(f64)(_.reduce(dims*)(op))),
          bits(ReferenceModel.toList(out, ReferenceModel.reduce(s, f64, dims.toSet, combiner[F64](op)))),
          how
        )
    }

  property("reducing some dimensions and then the rest equals reducing them all at once (i64)"):
    val gen =
      for
        (s, dims, op) <- genReduce
        firstCount    <- Gen.choose(0, dims.size)
      yield (s, dims.take(firstCount), dims.drop(firstCount), op)
    forAll(gen) { (s, first, rest, op) =>
      val values = (i: Index) => code(s, i) * 1000003L
      assertEquals(
        resultSync[I64](s)(values)(_.reduce(first*)(op).reduce(rest*)(op)),
        resultSync[I64](s)(values)(_.reduce((first ++ rest)*)(op))
      )
    }

  property("the sum of a join is the sum of its parts' sums (i64)"):
    val gen =
      for
        s <- genShape.suchThat(_.order > 0)
        d <- Gen.oneOf(s.support.toList)
        cuts <- Gen.someOf(1L until s(d)).map(cs => (0L :: cs.toList.sorted) :+ s(d))
      yield (s, d, cuts)
    forAll(gen) { (s, d, cuts) =>
      val values = (i: Index) => code(s, i) * 7919L
      val all    = s.support.toList
      def sumOfSums(e: Expr[I64]): Expr[I64] =
        val pieces = cuts.zip(cuts.tail).map((a, b) => e.slice(Index(d := a), withSize(s, d, b - a)).reduce(all*)(Sum))
        pieces.head.join(_P, pieces.tail*).reduce(_P)(Sum)
      assertEquals(resultSync[I64](s)(values)(sumOfSums), resultSync[I64](s)(values)(_.reduce(all*)(Sum)))
    }

  // --- crossCorrelate -----------------------------------------------------------------------

  /** A tensor shape, a kernel shape of 1 to 3 dimensions with sizes 1 to 3, an anchor in it,
    * and a fill value. */
  private val genCorrelation: Gen[(Shape, Shape, Index, Long)] =
    for
      s      <- genShape
      kDims  <- Gen.choose(1, 3).flatMap(n => Gen.pick(n, (s.support.toList ++ smallDims).distinct))
      kSizes <- Gen.listOfN(kDims.size, Gen.choose(1L, 3L))
      ks      = Shape(kDims.toList.zip(kSizes).map((d, n) => d := n)*)
      anchor <- Gen.sequence[List[DimEntry], DimEntry](ks.support.toList.map(d => Gen.choose(0L, ks(d) - 1).map(d := _)))
      fill   <- Gen.choose(-3L, 3L)
    yield (s, ks, Index(anchor*), fill)

  property("crossCorrelate agrees with the reference model (i64, f64), viewed and materialized"):
    forAll(genCorrelation) { (s, ks, anchor, fill) =>
      val values = (i: Index) => code(s, i) % 1000
      val kernel = (j: Index) => code(ks, j) % 7 - 3
      val i64Expected = ReferenceModel.toList(
        s,
        ReferenceModel.crossCorrelate[Long](s, values, ks, kernel, anchor, fill, _ + _, _ * _)
      )
      val f64Expected = ReferenceModel.toList(
        s,
        ReferenceModel.crossCorrelate[Double](
          s, i => values(i) / 7.0, ks, j => kernel(j) / 3.0, anchor, fill.toDouble, _ + _, _ * _
        )
      )
      val i64Kernel = Const.tabulate[I64](ks)(kernel)
      val f64Kernel = Const.tabulate[F64](ks)(j => kernel(j) / 3.0)
      for (executor, how) <- List((CpuExecutor.resource[IO], "views"), (materializing, "materialized"), (chunked, "chunked")) do
        assertEquals(
          resultSync[I64](s, executor)(values)(_.crossCorrelate(i64Kernel, Some(anchor), fill)),
          i64Expected,
          how
        )
        assertEquals(
          bits(resultSync[F64](s, executor)(i => values(i) / 7.0)(_.crossCorrelate(f64Kernel, Some(anchor), fill.toDouble))),
          bits(f64Expected),
          how
        )
    }

  // --- gather -------------------------------------------------------------------------------

  /** An index shape, a table of 1 to 10 entries along some dimension (sometimes a join of two
    * constants), and a policy. */
  private val genGather: Gen[(Shape, Long, Dim, Boolean, OutOfBounds[Int])] =
    for
      s      <- genShape
      n      <- Gen.choose(1L, 10L)
      dim    <- Gen.oneOf(_X, _Y, _P)
      joined <- Gen.oneOf(false, true)
      policy <- Gen.oneOf(OutOfBounds.Fill(0), OutOfBounds.Fill(-7), OutOfBounds.Clamp)
    yield (s, n, dim, joined, policy)

  private def checkGather[I](using ei: ElemType[I], it: IndexType[I])(
      lowest: Long,
      toHost: Long => ei.Host
  ): Prop =
    forAll(genGather) { (s, n, dim, joined, policy) =>
      val entry = (k: Long) => (k * 37 + 5).toInt
      val table: Expr[I32] =
        if joined && n > 1 then
          val cut = n / 2
          Const.tabulate[I32](Shape(dim := cut))(i => entry(i(dim)))
            .join(dim, Const.tabulate[I32](Shape(dim := n - cut))(i => entry(cut + i(dim))))
        else Const.tabulate[I32](Shape(dim := n))(i => entry(i(dim)))
      val span     = n + 3 - lowest + 1
      val indices  = (i: Index) => lowest + Math.floorMod(code(s, i), span)
      val expected = ReferenceModel.toList(s, ReferenceModel.gather(indices, n, entry, policy))
      for (executor, how) <- List((CpuExecutor.resource[IO], "views"), (materializing, "materialized"), (chunked, "chunked")) do
        assertEquals(
          resultAsSync[I, I32](s, executor)(i => toHost(indices(i)))(ix => table.gather(ix, policy)),
          expected,
          s"${ei.name} indices, $how"
        )
    }

  property("gather agrees with the reference model, for every index type"):
    Prop.all(
      checkGather[U8](0L, _.toInt),
      checkGather[I32](-3L, _.toInt),
      checkGather[I64](-3L, identity)
    )

  // --- cast ---------------------------------------------------------------------------------

  /** Values of every element type, including edge cases, for casting. */
  private val genU8: Gen[Int]     = Gen.choose(0, 255)
  private val genI32: Gen[Int]    = Gen.oneOf(Gen.choose(Int.MinValue, Int.MaxValue), Gen.oneOf(0, -1, 255, 256, Int.MinValue, Int.MaxValue))
  private val genI64: Gen[Long]   = Gen.oneOf(Gen.choose(Long.MinValue, Long.MaxValue), Gen.oneOf(0L, -1L, 1L << 53, (1L << 53) + 1, Long.MinValue, Long.MaxValue))
  private val specials            = List(0.0, -0.0, 0.5, -0.5, 255.5, 256.0, -1.0, 1e10, -1e10, 3e9, 1e19, -1e19, 1e40, -1e40)
  private val genF64: Gen[Double] =
    Gen.oneOf(Gen.choose(-1e20, 1e20), Gen.choose(-300.0, 300.0), Gen.oneOf(specials ++ List(Double.NaN, Double.PositiveInfinity, Double.NegativeInfinity)))
  private val genF32: Gen[Float]  = genF64.map(_.toFloat)

  /** Casting values of `A` drawn from `gen` to every element type agrees with the reference. */
  private def castsFrom[A](using ea: ElemType[A])(gen: Gen[ea.Host]): Prop =
    def to[B](using eb: ElemType[B]): Prop =
      forAll(Gen.listOfN(8, gen)) { xs =>
        val actual   = resultAsSync[A, B](Shape(_X := 8))(i => xs(i(_X).toInt))(_.cast[B])
        val expected = xs.map(x => ReferenceModel.cast(ea.kind, eb.kind, x))
        assertEquals(bits(actual), bits(expected), s"${ea.name} to ${eb.name}: $xs")
      }
    Prop.all(to[U8], to[I32], to[I64], to[F32], to[F64])

  property("cast agrees with the reference model, for every pair of element types"):
    Prop.all(castsFrom[U8](genU8), castsFrom[I32](genI32), castsFrom[I64](genI64), castsFrom[F32](genF32), castsFrom[F64](genF64))

  property("widening an integer and narrowing it back gives the original"):
    forAll(genU8, genI32) { (u, i) =>
      val one = Shape(_X := 1)
      assertEquals(resultAsSync[U8, U8](one)(_ => u)(_.cast[I32].cast[U8]), List(u))
      assertEquals(resultAsSync[U8, U8](one)(_ => u)(_.cast[I64].cast[U8]), List(u))
      assertEquals(resultAsSync[I32, I32](one)(_ => i)(_.cast[I64].cast[I32]), List(i))
    }

end OperationsPropertiesSpec
