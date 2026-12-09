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
    case _                   => Nil // not a join: no parts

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

  // --- masked views (translate) -------------------------------------------------------------

  private val s23  = Shape(_X := 2, _Y := 3)
  private val da   = dense(a)
  private val fill = FillValue.of(ElemType[U8], 0)
  private val m1   = ViewTree.translate(da, s23, Offset(_X := 1), fill) // a shifted one along _X

  test("a translate is a masked view; a zero offset is the input itself"):
    m1 match
      case Masked(inner, shape, offset, _) =>
        assert(inner eq da)
        assertEquals(shape, s23)
        assertEquals(offset, Offset(_X := 1))
      case other => fail(s"expected a masked view, got $other")
    assert(ViewTree.translate(da, s23, Offset.zero, fill) eq da)

  test("an offset at least as large as the size leaves nothing but fill"):
    assert(ViewTree.translate(da, s23, Offset(_X := 2), fill).isInstanceOf[Filled])
    assert(ViewTree.translate(da, s23, Offset(_Y := Long.MinValue), fill).isInstanceOf[Filled])
    assert(ViewTree.translate(da, s23, Offset(_Z := 1), fill).isInstanceOf[Filled]) // along a dimension of size 1
    assertEquals(ViewTree.translate(da, s23, Offset(_Z := 1), fill).roots, Nil)

  test("a slice of a masked view inside the input loses its mask"):
    ViewTree.slice(m1, Index(_X := 1), Shape(_Y := 3)) match
      case Strided(root, _) => assertEquals(root, a)
      case other            => fail(s"expected a strided view, got $other")

  test("a slice of a masked view outside the input is all fill"):
    assert(ViewTree.slice(m1, Index.origin, Shape(_Y := 3)).isInstanceOf[Filled])

  test("a slice of a masked view across its edge keeps a smaller mask"):
    ViewTree.slice(m1, Index(_Y := 1), Shape(_X := 2, _Y := 2)) match
      case Masked(inner, shape, offset, _) =>
        assertEquals(inner.shape, Shape(_Y := 2))
        assertEquals(shape, Shape(_X := 2, _Y := 2))
        assertEquals(offset, Offset(_X := 1))
      case other => fail(s"expected a masked view, got $other")

  test("pivots and broadcasts of a masked view"):
    ViewTree.pivot(m1, _X, _Y, Shape(_X := 3, _Y := 2)) match
      case Masked(inner, _, offset, _) =>
        assertEquals(offset, Offset(_Y := 1))
        assertEquals(inner.shape, Shape(_X := 3, _Y := 2))
      case other => fail(s"expected a masked view, got $other")
    ViewTree.broadcastFromOne(m1, Shape(_X := 2, _Y := 3, _Z := 4)) match
      case Masked(inner, shape, _, _) =>
        assertEquals(inner.shape, Shape(_X := 2, _Y := 3, _Z := 4))
        assertEquals(shape, Shape(_X := 2, _Y := 3, _Z := 4))
      case other => fail(s"expected a masked view, got $other")

  test("a masked view can't be reshaped as a view; an all-fill one can"):
    assertEquals(ViewTree.reshape(m1, Shape(_X := 6)), None)
    assert(ViewTree.reshape(Filled(s23, fill), Shape(_X := 6)).exists(_.isInstanceOf[Filled]))

  // --- tiled views (repeats) -----------------------------------------------------------------

  private val t6 = ViewTree.broadcast(da, s23, Shape(_X := 6, _Y := 3)) // a repeated 3 times along _X

  test("a repeat is a tiled view"):
    t6 match
      case Tiled(inner, shape, phase) =>
        assert(inner eq da)
        assertEquals(shape, Shape(_X := 6, _Y := 3))
        assertEquals(phase, Offset.zero)
      case other => fail(s"expected a tiled view, got $other")

  test("a slice within one tile is a plain view; across tiles it keeps a phase"):
    assert(ViewTree.slice(t6, Index(_X := 2), Shape(_X := 2, _Y := 3)).isInstanceOf[Strided])
    ViewTree.slice(t6, Index(_X := 3), Shape(_X := 2, _Y := 3)) match
      case Tiled(_, _, phase) => assertEquals(phase, Offset(_X := 1))
      case other              => fail(s"expected a tiled view, got $other")

  test("a repeat of whole tiles merges; a repeat of a partial tiling nests"):
    ViewTree.tile(t6, Shape(_X := 12, _Y := 3)) match
      case Tiled(inner, _, _) => assert(inner eq da)
      case other              => fail(s"expected a tiled view, got $other")
    val partial = ViewTree.slice(t6, Index(_X := 1), Shape(_X := 3, _Y := 3))
    ViewTree.tile(partial, Shape(_X := 6, _Y := 3)) match
      case Tiled(inner, _, _) => assert(inner eq partial)
      case other              => fail(s"expected a tiled view, got $other")

  test("pivots and broadcasts of a tiled view"):
    ViewTree.pivot(t6, _X, _Y, Shape(_X := 3, _Y := 6)) match
      case Tiled(inner, _, _) => assertEquals(inner.shape, Shape(_X := 3, _Y := 2))
      case other              => fail(s"expected a tiled view, got $other")
    assertEquals(ViewTree.broadcast(da, s23, Shape(_X := 4, _Y := 3, _Z := 2)).shape, Shape(_X := 4, _Y := 3, _Z := 2))
    assertEquals(ViewTree.reshape(t6, Shape(_X := 18)), None)

end ViewTreeSpec
