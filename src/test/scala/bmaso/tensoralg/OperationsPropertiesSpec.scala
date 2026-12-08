package bmaso.tensoralg

import munit.ScalaCheckSuite
import org.scalacheck.Gen
import org.scalacheck.Prop.forAll

import Generators.genShape
import OperationTesting.resultSync

/** The CPU kernels agree with [[ReferenceModel]] on random shapes and arguments. */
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

  private def applyExpr[E](e: Expr[E], step: Step)(using ElemType[E]): Expr[E] = step match
    case Step.SliceS(from, size)  => e.slice(from, size)
    case Step.BroadcastS(targets) => e.broadcast(targets.map((d, n) => d := n)*)
    case Step.PivotS(d1, d2)      => e.pivot(d1, d2)
    case Step.ReshapeS(to)        => e.reshape(to)
    case Step.TranslateS(offset)  => e.translate(offset)

  /** The shape after `step`. */
  private def nextShape(s: Shape, step: Step): Shape = step match
    case Step.SliceS(_, size) => size
    case Step.BroadcastS(targets) =>
      val dims = targets.map(_._1).toSet
      Shape((s.support.toList.filterNot(dims).map(d => d := s(d)) ++ targets.map((d, n) => d := n))*)
    case Step.PivotS(d1, d2) =>
      def swap(d: Dim): Dim = if d == d1 then d2 else if d == d2 then d1 else d
      Shape(s.support.toList.map(d => swap(d) := s(d))*)
    case Step.ReshapeS(to)  => to
    case Step.TranslateS(_) => s

  private def applyReference[A](s: Shape, f: Index => A, step: Step, zero: A): Index => A = step match
    case Step.SliceS(from, _)    => ReferenceModel.slice(f, from)
    case Step.BroadcastS(_)      => ReferenceModel.broadcast(s, f)
    case Step.PivotS(d1, d2)     => ReferenceModel.pivot(f, d1, d2)
    case Step.ReshapeS(to)       => ReferenceModel.reshape(s, f, to)
    case Step.TranslateS(offset) => ReferenceModel.translate(s, f, offset, zero)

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
    Gen.oneOf(slice, broadcast, pivot, reshape, translate)

  private def genChain(s: Shape, length: Int): Gen[List[Step]] =
    if length == 0 then Gen.const(Nil)
    else genStep(s).flatMap(step => genChain(nextShape(s, step), length - 1).map(step :: _))

  private val genStart: Gen[(Shape, List[Step])] =
    for
      s     <- genShape
      n     <- Gen.choose(1, 5)
      steps <- genChain(s, n)
    yield (s, steps)

  private def checkChain[E](s: Shape, steps: List[Step], zero: Any)(using et: ElemType[E])(values: Index => et.Host): Unit =
    val actual = resultSync[E](s)(values)(e => steps.foldLeft(e)((acc, step) => applyExpr(acc, step)))
    val (finalShape, reference) = steps.foldLeft((s, values)) { case ((shape, f), step) =>
      (nextShape(shape, step), applyReference(shape, f, step, zero.asInstanceOf[et.Host]))
    }
    assertEquals(actual, ReferenceModel.toList(finalShape, reference), s"steps: $steps")

  property("random chains of index operations (u8) agree with the reference model"):
    forAll(genStart) { (s, steps) =>
      checkChain[U8](s, steps, 0)(i => (code(s, i) & 0xff).toInt)
    }

  property("random chains of index operations (f64) agree with the reference model"):
    forAll(genStart) { (s, steps) =>
      checkChain[F64](s, steps, 0.0)(i => code(s, i).toDouble / 7.0)
    }

end OperationsPropertiesSpec
