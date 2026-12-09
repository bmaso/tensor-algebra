package bmaso.tensoralg

import munit.ScalaCheckSuite
import org.scalacheck.Prop.forAll

import Generators.*

class ShapePropertiesSpec extends ScalaCheckSuite:

  // --- Shape ----------------------------------------------------------------------------

  property("construction does not depend on entry order"):
    forAll(withShuffle(genShapeEntries)) { (entries, shuffled) =>
      assertEquals(Shape(entries*), Shape(shuffled*))
    }

  property("two shapes are equal exactly when they agree in every dimension"):
    forAll(genShape, genShape) { (a, b) =>
      val dims  = (a.support.toList ++ b.support.toList).distinct
      val agree = dims.forall(d => a(d) == b(d))
      assertEquals(a == b, agree)
    }

  property("equal shapes have equal hash codes"):
    forAll(withShuffle(genShapeEntries)) { (entries, shuffled) =>
      assertEquals(Shape(entries*).hashCode, Shape(shuffled*).hashCode)
    }

  property("the support is ascending and every size in it is greater than 1"):
    forAll(genShape) { s =>
      val dims = s.support.toList
      assertEquals(dims, dims.sorted)
      assert(dims.forall(d => s(d) > 1))
    }

  property("order <= dimensionality"):
    forAll(genShape)(s => assert(s.order.toLong <= s.dimensionality))

  property("compact exactly when the support is _X, _Y, ... with no gaps"):
    forAll(genShape) { s =>
      val noGaps = s.support.toList == (0 until s.order).map(n => Dim(n.toLong)).toList
      assertEquals(s.isCompact, noGaps)
    }

  property("compacted is compact, idempotent, and keeps order and element count"):
    forAll(genShape) { s =>
      val c = s.compacted
      assert(c.isCompact)
      assertEquals(c.compacted, c)
      assertEquals(c.order, s.order)
      assertEquals(c.elementCount, s.elementCount)
    }

  property("indices yields elementCount distinct indices, all contained in the shape"):
    forAll(genShape) { s =>
      val all = s.indices.toList
      assertEquals(all.size.toLong, s.elementCount)
      assertEquals(all.distinct.size, all.size)
      assert(all.forall(s.contains))
    }

  // --- Index ----------------------------------------------------------------------------

  property("index construction does not depend on entry order"):
    forAll(withShuffle(genIndexEntries)) { (entries, shuffled) =>
      val a = Index(entries*)
      val b = Index(shuffled*)
      assertEquals(a, b)
      assertEquals(a.hashCode, b.hashCode)
    }

  property("two indices are equal exactly when they agree in every dimension"):
    forAll(genIndex, genIndex) { (a, b) =>
      val dims = (a.support.toList ++ b.support.toList).distinct
      assertEquals(a == b, dims.forall(d => a(d) == b(d)))
    }

  property("the index support holds exactly the non-zero coordinates"):
    forAll(genIndexEntries) { entries =>
      val i = Index(entries*)
      assertEquals(i.support.toList, entries.filter(_.value != 0).map(_.dim).sortBy(_.ordinal))
    }

end ShapePropertiesSpec
