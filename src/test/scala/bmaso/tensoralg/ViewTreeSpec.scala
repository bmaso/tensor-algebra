package bmaso.tensoralg

import munit.FunSuite

/** View trees on their own: no memory, no executor. */
class ViewTreeSpec extends FunSuite:

  // three stand-in root nodes, each a dense 2×3 tensor
  private val a = Input[U8]("a", Shape(_X := 2, _Y := 3))
  private val b = Input[U8]("b", Shape(_X := 2, _Y := 3))
  private val c = Input[U8]("c", Shape(_X := 2, _Y := 3))
  private def dense(e: Expr[?]): ViewTree = Strided(e, ViewShape.dense(Shape(_X := 2, _Y := 3)))

  private val stacked = ViewTree.join(_Z, Shape(_X := 2, _Y := 3, _Z := 3), List(dense(a), dense(b), dense(c)))

  private def starts(t: ViewTree): List[Long] = t match
    case Joined(_, _, parts) => parts.map(_._1)
    case Strided(_, _)       => Nil

  test("a join's parts start one after another"):
    assertEquals(starts(stacked), List(0L, 1L, 2L))
    assertEquals(stacked.shape, Shape(_X := 2, _Y := 3, _Z := 3))
    assertEquals(stacked.roots, List(a, b, c))

  test("a join of joins along the same dimension is flattened"):
    val ab  = ViewTree.join(_Z, Shape(_X := 2, _Y := 3, _Z := 2), List(dense(a), dense(b)))
    val all = ViewTree.join(_Z, Shape(_X := 2, _Y := 3, _Z := 3), List(ab, dense(c)))
    assertEquals(starts(all), List(0L, 1L, 2L))
    assertEquals(all.roots, List(a, b, c))

  test("a join along a different dimension nests"):
    val ab     = ViewTree.join(_Z, Shape(_X := 2, _Y := 3, _Z := 2), List(dense(a), dense(b)))
    val nested = ViewTree.join(_W, Shape(_X := 2, _Y := 3, _Z := 2, _W := 2), List(ab, ab))
    nested match
      case Joined(d, _, parts) =>
        assertEquals(d, _W)
        assert(parts.forall(_._2.isInstanceOf[Joined]))
      case other => fail(s"expected a join, got $other")
    assertEquals(nested.roots, List(a, b))

  test("slicing within one part gives that part's own view"):
    val one = ViewTree.slice(stacked, Index(_Z := 1), Shape(_X := 2, _Y := 3))
    one match
      case Strided(root, layout) =>
        assertEquals(root, b)
        assertEquals(layout.base, 0L)
      case other => fail(s"expected a strided view, got $other")

  test("slicing across parts keeps the overlapping parts, with shifted starts"):
    val two = ViewTree.slice(stacked, Index(_Y := 1, _Z := 1), Shape(_X := 2, _Y := 2, _Z := 2))
    assertEquals(starts(two), List(0L, 1L))
    assertEquals(two.roots, List(b, c))
    assertEquals(two.shape, Shape(_X := 2, _Y := 2, _Z := 2))

  test("pivoting a join moves the join dimension and pivots each part"):
    val p = ViewTree.pivot(stacked, _X, _Z, Shape(_X := 3, _Y := 3, _Z := 2))
    p match
      case Joined(d, shape, parts) =>
        assertEquals(d, _X)
        assertEquals(shape, Shape(_X := 3, _Y := 3, _Z := 2))
        assertEquals(parts.map(_._2.shape), List.fill(3)(Shape(_Y := 3, _Z := 2)))
      case other => fail(s"expected a join, got $other")

  test("broadcasting a join from size 1 broadcasts each part"):
    val bc = ViewTree.broadcastFromOne(stacked, Shape(_X := 2, _Y := 3, _Z := 3, _W := 4))
    bc match
      case Joined(_, _, parts) =>
        assertEquals(parts.map(_._2.shape), List.fill(3)(Shape(_X := 2, _Y := 3, _W := 4)))
      case other => fail(s"expected a join, got $other")

  test("a join can't be reshaped as a view"):
    assertEquals(ViewTree.reshape(stacked, Shape(_X := 18)), None)
    assert(ViewTree.reshape(dense(a), Shape(_X := 6)).isDefined)

end ViewTreeSpec
