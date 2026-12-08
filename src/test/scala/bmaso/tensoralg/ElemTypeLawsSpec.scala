package bmaso.tensoralg

import munit.ScalaCheckSuite
import org.scalacheck.Gen
import org.scalacheck.Prop.forAll

/** Algebraic properties of element-type arithmetic, checked for every element type. */
class ElemTypeLawsSpec extends ScalaCheckSuite:

  // --- integer types ----------------------------------------------------------------------

  private def integerLaws[E](et: ElemType[E], gen: Gen[et.Host]): Unit =
    val n = et.name

    property(s"$n: add is associative and commutative"):
      forAll(gen, gen, gen) { (a, b, c) =>
        assertEquals(et.add(et.add(a, b), c), et.add(a, et.add(b, c)))
        assertEquals(et.add(a, b), et.add(b, a))
      }

    property(s"$n: mul is associative and commutative"):
      forAll(gen, gen, gen) { (a, b, c) =>
        assertEquals(et.mul(et.mul(a, b), c), et.mul(a, et.mul(b, c)))
        assertEquals(et.mul(a, b), et.mul(b, a))
      }

    property(s"$n: zero and one are identities"):
      forAll(gen) { a =>
        assertEquals(et.add(a, et.zero), a)
        assertEquals(et.mul(a, et.one), a)
      }

    property(s"$n: mul distributes over add"):
      forAll(gen, gen, gen) { (a, b, c) =>
        assertEquals(et.mul(a, et.add(b, c)), et.add(et.mul(a, b), et.mul(a, c)))
      }

    property(s"$n: min and max are associative, commutative and idempotent"):
      forAll(gen, gen, gen) { (a, b, c) =>
        assertEquals(et.min(et.min(a, b), c), et.min(a, et.min(b, c)))
        assertEquals(et.max(et.max(a, b), c), et.max(a, et.max(b, c)))
        assertEquals(et.min(a, b), et.min(b, a))
        assertEquals(et.max(a, b), et.max(b, a))
        assertEquals(et.min(a, a), a)
        assertEquals(et.max(a, a), a)
      }

    property(s"$n: ordering agrees with min and max"):
      forAll(gen, gen) { (a, b) =>
        val aFirst = et.ordering.lteq(a, b)
        assertEquals(et.min(a, b), if aFirst then a else b)
        assertEquals(et.max(a, b), if aFirst then b else a)
      }

    property(s"$n: results of valid operands are valid"):
      forAll(gen, gen) { (a, b) =>
        assert(et.isValid(et.add(a, b)))
        assert(et.isValid(et.mul(a, b)))
        assert(et.isValid(et.min(a, b)))
        assert(et.isValid(et.max(a, b)))
      }

  end integerLaws

  integerLaws(ElemType.u8, Gen.choose(0, 255))
  integerLaws(ElemType.i32, Gen.choose(Int.MinValue, Int.MaxValue))
  integerLaws(ElemType.i64, Gen.choose(Long.MinValue, Long.MaxValue))

  // --- floating-point types ---------------------------------------------------------------
  // Floating-point addition and multiplication are not associative, so only commutativity
  // and identities are checked. Generators are finite, so NaN never arises.

  private def floatLaws[E](et: ElemType[E], gen: Gen[et.Host]): Unit =
    val n = et.name

    property(s"$n: add, mul, min and max are commutative"):
      forAll(gen, gen) { (a, b) =>
        assertEquals(et.add(a, b), et.add(b, a))
        assertEquals(et.mul(a, b), et.mul(b, a))
        assertEquals(et.min(a, b), et.min(b, a))
        assertEquals(et.max(a, b), et.max(b, a))
      }

    property(s"$n: zero and one are identities"):
      forAll(gen) { a =>
        assertEquals(et.add(a, et.zero), a)
        assertEquals(et.mul(a, et.one), a)
      }

  end floatLaws

  floatLaws(ElemType.f32, Gen.choose(-1.0e6f, 1.0e6f))
  floatLaws(ElemType.f64, Gen.choose(-1.0e12, 1.0e12))

end ElemTypeLawsSpec
