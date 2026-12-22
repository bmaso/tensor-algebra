package bmaso.tensoralg

import munit.ScalaCheckSuite
import cats.effect.IO
import org.scalacheck.{Gen, Prop}
import org.scalacheck.Prop.forAll

import Chains.*
import Generators.genShape
import OperationTesting.{bits, resultAsSync, resultSync}

/** The CPU kernels agree with [[ReferenceModel]] on random shapes and arguments. Chains of
  * operations are run twice: with views wherever possible, and with every view materialized. */
class OperationsPropertiesSpec extends ScalaCheckSuite:

  /** A distinctive value for every index of a shape. */
  private def code(s: Shape, i: Index): Long =
    s.support.foldLeft(11L)((acc, d) => acc * 37 + i(d))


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

  /** The offset of a kernel lined up at `anchor`: `-anchor`. */
  private def offsetOf(anchor: Index): Offset = Offset(anchor.support.toList.map(d => d := -anchor(d))*)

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
          resultSync[I64](s, executor)(values)(_.crossCorrelate(i64Kernel, Some(offsetOf(anchor)), fill)),
          i64Expected,
          how
        )
        assertEquals(
          bits(resultSync[F64](s, executor)(i => values(i) / 7.0)(_.crossCorrelate(f64Kernel, Some(offsetOf(anchor)), fill.toDouble))),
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
