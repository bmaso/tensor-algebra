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

end OperationsPropertiesSpec
