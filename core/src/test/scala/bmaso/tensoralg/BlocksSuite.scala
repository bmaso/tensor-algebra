package bmaso.tensoralg

import cats.effect.{IO, Resource}
import cats.syntax.all.*
import org.scalacheck.Gen
import org.scalacheck.rng.Seed

/** The tests of positions, windows and blocks in `map` that every executor must pass: each
  * against values computed straight from the definitions; the errors; printing; and the wave
  * equation's step, written as in the design, against a plain Scala loop.
  */
abstract class BlocksSuite(executor: Resource[IO, Executor[IO]], bothWays: Boolean = false)
    extends OperationSuite(executor, bothWays):

  import BlocksSuite.*

  /** The values of `e`, which needs no inputs, in layout order. */
  def values(e: Expr[?]): IO[List[Any]] =
    executor.use(_.compile(Program("p")(EmptyTuple)(_ => e), Sizing.empty).flatMap { c =>
      c.run(EmptyTuple).use { out =>
        val t = out.asInstanceOf[HostTensor[Any]]
        IO(t.toArray(using t.elemType).toList)
      }
    })

  // --- positions -----------------------------------------------------------------------------

  test("position along each dimension, cast to F32 and to U8"):
    val g = grid(3, 2)
    values(map(g)(a => position(_X).cast[F32] * 10 + position(_Y).cast[F32] + a * 0)).map { vs =>
      assertEquals(vs, List(0f, 10f, 20f, 1f, 11f, 21f))
    } *> values(map(g)(_ => position(_Y).cast[U8] * 3)).map(vs => assertEquals(vs, List(0, 0, 0, 3, 3, 3)))

  test("position agrees with the reference interpreter"):
    val g = grid(4, 3)
    val m = map(g)(a => a + (position(_X) * 3 - position(_Y)).cast[F32]).asInstanceOf[Mapped[F32]]
    val expected = Shape(_X := 4, _Y := 3).indices.toList.map { i =>
      ScalarReference.eval(m.formula, _ => gridValues(4, 3)((i(_X) + 4 * i(_Y)).toInt), i)
    }
    values(m).map(vs => assertEquals(vs, expected))

  test("position along a dimension outside the support is 0"):
    values(map(grid(3, 2))(a => position(_Z).cast[F32] + a)).map(vs => assertEquals(vs, gridValues(3, 2).toList))

  test("position across many rows and evaluation blocks, through a view"):
    val g = Const.tabulate[I32](Shape(_X := 3, _Y := 1500))(i => (i(_X) + 7 * i(_Y)).toInt).pivot(_X, _Y)
    values(map(g)(a => a - position(_Y) - position(_X) * 7)).map(vs => assertEquals(vs.distinct, List(0)))

  test("position needs a map whose result has a shape"):
    val e = intercept[IllegalArgumentException](map(Const.scalar[I32](1))(a => a + position(_X)))
    assertEquals(e.getMessage, "position needs a map whose result has a shape; this map's operands are all scalars")

  test("position along a dimension too large for I32 is rejected when compiling"):
    val n = Size("n")
    val x = Input[U8]("x", ShapeExpr(_X := n))
    val p = Program("p")(x)(x => map(x)(a => a + position(_X).cast[U8]))
    executor.use(_.compile(p, Sizing(n := 3000000000L)).intercept[CompileException]).map { e =>
      assert(e.getMessage.contains("position along _X needs a size of at most 2147483647, but the result has 3000000000"), e.getMessage)
    }

  // --- windows -------------------------------------------------------------------------------

  test("windows of every size, step and offset, along one and two dimensions, agree with the definition"):
    val cases =
      for
        sx <- List(1L, 2L, 3L)
        sy <- List(1L, 3L)
        tx <- List(1L, 2L, 3L)
        ty <- List(1L, 2L)
        ox <- List(-2L, -1L, 0L, 1L)
        oy <- List(-1L, 0L)
      yield (sx, sy, tx, ty, ox, oy)
    val w = 5
    val h = 4
    cases.traverse_ { case (sx, sy, tx, ty, ox, oy) =>
      val win = grid(w, h).windows(
        Shape(_X := sx, _Y := sy), into = Map(_X -> _U, _Y -> _V),
        step = Shape(_X := tx, _Y := ty), offset = Some(Offset(_X := ox, _Y := oy)), fill = -1f
      )
      val out = Shape(_X := (w + tx - 1) / tx, _Y := (h + ty - 1) / ty, _U := sx, _V := sy)
      val expected = out.indices.toList.map { i =>
        val x = i(_X) * tx + ox + i(_U)
        val y = i(_Y) * ty + oy + i(_V)
        if x >= 0 && x < w && y >= 0 && y < h then (x + 10 * y).toFloat else -1f
      }
      values(win).map(vs => assertEquals(vs, expected, s"size ($sx, $sy) step ($tx, $ty) offset ($ox, $oy)"))
    }

  test("a windowed dimension outside the support, and the centred default"):
    val v = Const.fromArray[I32](Shape(_X := 3))(Array(1, 2, 3))
    values(v.windows(Shape(_X := 3, _Y := 3), into = Map(_X -> _U, _Y -> _V))).map { vs =>
      // along _Y only the middle row is inside
      val expected = for v_ <- 0 until 3; u <- 0 until 3; x <- 0 until 3 yield
        val src = x - 1 + u
        if v_ == 1 && src >= 0 && src < 3 then src + 1 else 0
      assertEquals(vs, expected.toList)
    }

  test("windows of a tensor with size variables, at step 1"):
    val n = Size("n")
    val x = Input[I32]("x", ShapeExpr(_X := n))
    val p = Program("p")(x)(x => x.windows(Shape(_X := 3), into = Map(_X -> _W)).reduce(_W)(Reduction.Sum))
    executor.use(_.compile(p, Sizing(n := 4)).flatMap { c =>
      HostTensor.fromArray[IO, I32](Shape(_X := 4))(Array(1, 2, 3, 4)).use(in => c.run(in).use(out => IO(out.toArray.toList)))
    }).map(vs => assertEquals(vs, List(3, 6, 9, 7)))

  test("windows' errors"):
    val g = grid(4, 4)
    def message(f: => Any): String = intercept[IllegalArgumentException](f).getMessage
    assertEquals(message(g.windows(Shape(_X := 3), into = Map.empty)), "windows needs at least one windowed dimension in into")
    assertEquals(
      message(g.windows(Shape(_X := 3, _Y := 3), into = Map(_X -> _U))),
      "windows needs an into dimension for every windowed dimension, but size names _Y, which has none"
    )
    assertEquals(message(g.windows(Shape(_X := 3), into = Map(_X -> _Y))), "windows can't put _X's windows along _Y, which the tensor already uses")
    assertEquals(message(g.windows(Shape(_X := 3), into = Map(_X -> _U, _U -> _V))), "windows can't put _X's windows along _U, which is also windowed")
    assertEquals(message(g.windows(Shape(_X := 3), into = Map(_X -> _U, _Z -> _U))), "windows can't put two dimensions' windows along _U")
    assertEquals(message(g.windows(Shape(_X := 2), into = Map(_X -> _U))), "windows needs an offset for a window of even size 2 along _X")
    val n = Size("n")
    assertEquals(
      message(Input[F32]("x", ShapeExpr(_X := n)).windows(Shape(_X := 3), into = Map(_X -> _U), step = Shape(_X := 2))),
      "windows with a step needs known sizes, but the tensor has size n along _X"
    )

  cpuTest("windows are views on the CPU executor"):
    val u = Input[F32]("u", Shape(_X := 4))
    executor.use(_.compile(Program("p")(u)(u => u.windows(Shape(_X := 3), into = Map(_X -> _U))), Sizing.empty)).map { c =>
      val rows = c.explain.linesIterator.filter(l => l.contains("translate") || l.contains("join")).toList
      assert(rows.nonEmpty && rows.forall(_.contains("no memory")), c.explain)
    }

  cpuTest("windows that wrap around, and rolls, are views on the CPU executor"):
    val u = Input[F32]("u", Shape(_X := 4, _Y := 3))
    val p = Program("p")(u)(u => u.windows(Shape(_X := 3, _Y := 3), into = Map(_X -> _U, _Y -> _V), wrap = true))
    executor.use(_.compile(p, Sizing.empty)).map { c =>
      val rows = c.explain.linesIterator.filter(l => l.contains("slice") || l.contains("join")).toList
      assert(rows.nonEmpty && rows.forall(_.contains("no memory")), c.explain)
    }

  // --- roll and wrapping windows ---------------------------------------------------------------

  test("roll along one and two dimensions, by every offset, agrees with the definition"):
    val w = 5
    val h = 4
    val cases = for ox <- List(-6L, -1L, 0L, 1L, 2L, 5L, 7L); oy <- List(-1L, 0L, 3L, 4L) yield (ox, oy)
    cases.traverse_ { (ox, oy) =>
      val expected = Shape(_X := w, _Y := h).indices.toList.map { i =>
        val x = Math.floorMod(i(_X) - ox, w.toLong)
        val y = Math.floorMod(i(_Y) - oy, h.toLong)
        (x + 10 * y).toFloat
      }
      values(grid(w, h).roll(Offset(_X := ox, _Y := oy))).map(vs => assertEquals(vs, expected, s"offset ($ox, $oy)"))
    } *> values(ints(4, 1).roll(Offset(_X := 1))).map(vs => assertEquals(vs, List(3, 0, 1, 2)))

  test("roll along a dimension outside the support changes nothing"):
    values(ints(4, 1).roll(Offset(_Z := 3))).map(vs => assertEquals(vs, List(0, 1, 2, 3)))

  test("windows that wrap around, of every size, step and offset, agree with the definition"):
    val cases =
      for
        sx <- List(1L, 3L)
        sy <- List(1L, 3L)
        tx <- List(1L, 2L)
        ox <- List(-2L, -1L, 0L)
      yield (sx, sy, tx, ox)
    val w = 5
    val h = 4
    cases.traverse_ { case (sx, sy, tx, ox) =>
      val win = grid(w, h).windows(
        Shape(_X := sx, _Y := sy), into = Map(_X -> _U, _Y -> _V),
        step = Shape(_X := tx), offset = Some(Offset(_X := ox, _Y := -(sy - 1) / 2)), wrap = true
      )
      val out = Shape(_X := (w + tx - 1) / tx, _Y := h, _U := sx, _V := sy)
      val expected = out.indices.toList.map { i =>
        val x = Math.floorMod(i(_X) * tx + ox + i(_U), w.toLong)
        val y = Math.floorMod(i(_Y) - (sy - 1) / 2 + i(_V), h.toLong)
        (x + 10 * y).toFloat
      }
      values(win).map(vs => assertEquals(vs, expected, s"size ($sx, $sy) step $tx offset $ox"))
    }

  test("a wrapped neighbourhood's sum is the same total as the grid's, times the window's size"):
    val near = grid(5, 4).windows(Shape(_X := 3, _Y := 3), into = Map(_X -> _U, _Y -> _V), wrap = true)
    values(map(near.over(_X, _Y))(_.sum).reduce(_X, _Y)(Reduction.Sum)).map { vs =>
      assertEquals(vs, List(gridValues(5, 4).sum * 9))
    }

  test("wrapped, along one and two dimensions, with every margin, agrees with the definition"):
    val (w, h) = (5, 4)
    val cases = for b <- List(0L, 1L, 5L); a <- List(0L, 2L); by <- List(0L, 4L) yield (b, a, by)
    cases.traverse_ { (b, a, by) =>
      val before = Offset(_X := b, _Y := by)
      val after  = Offset(_X := a, _Y := 1)
      val out    = Shape(_X := b + w + a, _Y := by + h + 1)
      val expected = out.indices.toList.map { i =>
        val x = Math.floorMod(i(_X) - b, w.toLong)
        val y = Math.floorMod(i(_Y) - by, h.toLong)
        (x + 10 * y).toFloat
      }
      values(grid(w, h).wrapped(before, after)).map(vs => assertEquals(vs, expected, s"before ($b, $by), after ($a, 1)"))
    }

  test("wrapped with one margin borders both ends; integers; dimensions it doesn't name are left alone"):
    values(ints(4, 1).wrapped(Offset(_X := 1))).map(vs => assertEquals(vs, List(3, 0, 1, 2, 3, 0))) *>
      values(ints(4, 1).wrapped(Offset(_X := 1), Offset(_X := 2))).map(vs => assertEquals(vs, List(3, 0, 1, 2, 3, 0, 1))) *>
      values(grid(3, 2).wrapped(Offset(_Y := 1))).map(vs => assertEquals(vs, List(10f, 11f, 12f, 0f, 1f, 2f, 10f, 11f, 12f, 0f, 1f, 2f))) *>
      values(grid(3, 2).wrapped(Offset.zero)).map(vs => assertEquals(vs, gridValues(3, 2).toList))

  test("windows that wrap around, with an even window off centre, and a reach as wide as the grid"):
    val (w, h) = (4, 3)
    def check(size: Long, offset: Long) =
      val win = grid(w, h).windows(Shape(_X := size), into = Map(_X -> _U), offset = Some(Offset(_X := offset)), wrap = true)
      val expected = Shape(_X := w, _Y := h, _U := size).indices.toList.map { i =>
        (Math.floorMod(i(_X) + offset + i(_U), w.toLong) + 10 * i(_Y)).toFloat
      }
      values(win).map(vs => assertEquals(vs, expected, s"size $size, offset $offset"))
    check(2, 0) *> check(4, -1) *> check(5, -4) *> check(9, -4)

  test("roll's and wrapping windows' errors"):
    def message(f: => Any): String = intercept[IllegalArgumentException](f).getMessage
    val n = Size("n")
    val x = Input[F32]("x", ShapeExpr(_X := n))
    assertEquals(message(x.roll(Offset(_X := 1))), "roll needs known sizes, but the tensor has size n along _X")
    assertEquals(
      message(x.windows(Shape(_X := 3), into = Map(_X -> _U), wrap = true)),
      "windows that wrap around need known sizes, but the tensor has size n along _X"
    )
    assertEquals(
      message(grid(4, 4).windows(Shape(_X := 3), into = Map(_X -> _U), fill = 1f, wrap = true)),
      "windows can't both wrap around and fill beyond the edges"
    )
    assertEquals(message(x.wrapped(Offset(_X := 1))), "wrapped needs known sizes, but the tensor has size n along _X")
    assertEquals(
      message(grid(4, 4).wrapped(Offset(_X := -1), Offset.zero)),
      "wrapped needs margins of at least 0, but the margin before _X is -1"
    )
    assertEquals(
      message(grid(4, 4).wrapped(Offset.zero, Offset(_X := 5))),
      "wrapped's margins can be at most the size along each dimension, but the margin after _X is 5 and the size is 4"
    )
    assertEquals(
      message(grid(4, 4).windows(Shape(_X := 11), into = Map(_X -> _U), wrap = true)),
      "windows that wrap around can be at most as wide as the tensor, but along _X the window needs 5 cells beyond an edge and the size is 4"
    )

  // --- blocks ------------------------------------------------------------------------------

  test("a block's elements, by index: a five-point stencil of windows"):
    val near = grid(5, 4).windows(Shape(_X := 3, _Y := 3), into = Map(_X -> _U, _Y -> _V))
    val m = map(near.over(_X, _Y)) { n =>
      n(_U := 1, _V := 1) * 4 - n(_U := 0, _V := 1) - n(_U := 2, _V := 1) - n(_U := 1) - n(_U := 1, _V := 2)
    }
    values(m).map(vs => assertEquals(vs, stencil5(5, 4)))

  test("dot with a constant: the 9-point Laplacian"):
    val near = grid(5, 4).windows(Shape(_X := 3, _Y := 3), into = Map(_X -> _U, _Y -> _V))
    values(map(near.over(_X, _Y))(_.dot(laplacian))).map { vs =>
      // a platform may fuse a product and a sum into one rounding
      assert(vs.zip(laplacian9(5, 4)).forall((a, e) => math.abs(a.asInstanceOf[Float] - e.asInstanceOf[Float]) <= 1e-4f), s"$vs")
    }

  test("sum, max and min over the whole block, and reduce over part of it"):
    val near = ints(5, 4).windows(Shape(_X := 3, _Y := 3), into = Map(_X -> _U, _Y -> _V), fill = -100)
    val sums = map(near.over(_X, _Y))(_.sum)
    val maxs = map(near.over(_X, _Y))(_.max)
    val mins = map(near.over(_X, _Y))(_.min)
    // column sums, then the largest column
    val cols = map(near.over(_X, _Y))(_.reduce(_V)(Reduction.Sum).max)
    def win(x: Int, y: Int): Seq[Seq[Int]] =
      (-1 to 1).map(du => (-1 to 1).map(dv => if x + du < 0 || x + du >= 5 || y + dv < 0 || y + dv >= 4 then -100 else (x + du) + 10 * (y + dv)))
    val at = for y <- 0 until 4; x <- 0 until 5 yield win(x, y)
    (values(sums), values(maxs), values(mins), values(cols)).tupled.map { (s, mx, mn, c) =>
      assertEquals(s, at.map(_.flatten.sum).toList)
      assertEquals(mx, at.map(_.flatten.max).toList)
      assertEquals(mn, at.map(_.flatten.min).toList)
      assertEquals(c, at.map(_.map(_.sum).max).toList)
    }

  test("map, zip, slice and a block built from scalars"):
    val near = ints(5, 4).windows(Shape(_X := 3), into = Map(_X -> _U))
    val m = map(near.over(_X, _Y)) { n =>
      val doubled = n.map(_ * 2)
      val diffs   = doubled.zip(n)(_ - _)                  // n again
      val right   = diffs.slice(Index(_U := 1), Shape(_U := 2))
      Block(_U)(right(_U := 0), right(_U := 1), n(_U := 0)).dot(Const.fromArray[I32](Shape(_U := 3))(Array(1, 100, 10000)))
    }
    val expected = for y <- 0 until 4; x <- 0 until 5 yield
      def at(d: Int) = if x + d < 0 || x + d >= 5 then 0 else (x + d) + 10 * y
      at(0) + 100 * at(1) + 10000 * at(-1)
    values(m).map(vs => assertEquals(vs, expected.toList))

  test("blocks of every element type"):
    val shape = Shape(_X := 2, _Y := 3)
    def check[E](c: Const[E], expected: List[Any])(f: Block[E] => Scalar[E]): IO[Unit] =
      values(map(c.over(_X))(b => f(b))).map(vs => assertEquals(vs, expected))
    check(Const.tabulate[U8](shape)(i => (i(_X) + 2 * i(_Y)).toInt), List(6, 9))(_.sum) *>
      check(Const.tabulate[I32](shape)(i => (i(_X) - 2 * i(_Y)).toInt), List(0, 1))(_.max) *>
      check(Const.tabulate[I64](shape)(i => i(_X) * 1000000000000L + i(_Y)), List(0L, 1000000000000L))(_.min) *>
      check(Const.tabulate[F32](shape)(i => (i(_X) + 0.5 * i(_Y)).toFloat), List(1.5f, 4.5f))(_.sum) *>
      check(Const.tabulate[F64](shape)(i => i(_X) + 0.25 * i(_Y)), List(0.5, 1.5))(_.max) *>
      check(Const.tabulate[Bool](shape)(i => i(_Y) == 1L || i(_X) == 1L), List(false, true))(b => b(_Y := 0) && b(_Y := 1))

  test("a block of a tensor that isn't windows: each _Y's column of _X values"):
    val c = Const.tabulate[I32](Shape(_X := 3, _Y := 4))(i => (i(_X) + 10 * i(_Y)).toInt)
    values(map(c.over(_Y))(b => b(_X := 2) * 100 + b(_X := 0))).map(vs => assertEquals(vs, List(200, 1210, 2220, 3230)))

  test("two blocked operands and a scalar operand together"):
    val a = ints(4, 1).windows(Shape(_X := 3), into = Map(_X -> _U))
    val b = ints(4, 1).windows(Shape(_X := 2), into = Map(_X -> _U), offset = Some(Offset.zero))
    values(map(a.over(_X), b.over(_X), Const.scalar[I32](1000))((p, q, k) => p.sum * k + q.sum)).map { vs =>
      def at(x: Int) = if x < 0 || x >= 4 then 0 else x
      assertEquals(vs, (0 until 4).toList.map(x => (at(x - 1) + at(x) + at(x + 1)) * 1000 + at(x) + at(x + 1)))
    }

  test("each block element the formula uses is one operand, and unused ones cost nothing"):
    val near = grid(5, 4).windows(Shape(_X := 3, _Y := 3), into = Map(_X -> _U, _Y -> _V))
    val m = map(near.over(_X, _Y)) { n =>
      val unused = n(_U := 0, _V := 0) * 3
      val _      = unused
      n(_U := 1, _V := 1) + n(_U := 1, _V := 1) + n(_U := 2, _V := 1)
    }.asInstanceOf[Mapped[?]]
    assertEquals(m.operands.size, 2)
    // each a translation of the grid, or the grid itself: no slice of the joined windows
    assert(m.operands.forall(o => !o.isInstanceOf[Slice[?]]), m.operands.toString)

  test("blocks' errors"):
    def message(f: => Any): String = intercept[IllegalArgumentException](f).getMessage
    val near = grid(5, 4).windows(Shape(_X := 3, _Y := 3), into = Map(_X -> _U, _Y -> _V))
    assertEquals(message(grid(2, 2).over()), "over needs at least one dimension")
    assertEquals(message(map(near.over(_X, _Y))(n => n(_U := 3))), "a block index {_U: 3} lies outside the block {_U: 3, _V: 3}")
    assertEquals(message(map(near.over(_X, _Y))(n => n(_W := 1))), "a block index {_W: 1} lies outside the block {_U: 3, _V: 3}")
    assertEquals(
      message(map(near.over(_X, _Y))(_.dot(Const.fromArray[F32](Shape(_U := 2))(Array(1f, 2f))))),
      "zip needs blocks of the same shape, but they are {_U: 3, _V: 3} and {_U: 2}"
    )
    assertEquals(
      message(map(near.over(_X, _Y))(_.slice(Index(_U := 2), Shape(_U := 2)).sum)),
      "a block slice from {_U: 2} size {_U: 2} does not fit inside the block {_U: 3, _V: 3}"
    )
    assertEquals(
      message(map(Const.tabulate[U8](Shape(_X := 2, _Y := 2048))(_ => 0).over(_X))(_.sum)),
      "a block of 2048 elements is too large for a formula (at most 1024): iterate over more of its dimensions"
    )
    val n = Size("n")
    assertEquals(
      message(map(Input[F32]("x", ShapeExpr(_X := 2, _Y := n)).over(_X))(_.sum)),
      "a block's sizes must be known, but operand 1 has size n along _Y"
    )
    assertEquals(
      message(map(near.over(_X, _Y), grid(4, 4))((a, b) => a.sum + b)),
      "map needs its operands to have the same shape, but operand 1 has size 5 along _X and operand 2 has 4"
    )

  test("show prints a map with blocks as written"):
    val u    = Input[F32]("u", Shape(_X := 4, _Y := 4))
    val p    = Program("p")(u)(u => map(u.windows(Shape(_X := 3), into = Map(_X -> _U)).over(_X, _Y), u)((n, b) => n(_U := 2) - n.sum + b))
    val line = p.show.linesIterator.find(_.contains("map")).get
    assert(line.contains("over(_X, _Y), %0 { a(_U := 2) - (a(_U := 0) + a(_U := 1) + a(_U := 2)) + b }"), line)

  test("operations outside a block's types don't compile"):
    assert(compileErrors("map(BlocksSuite.flagGrid.over(_X))(b => b.sum)").nonEmpty)
    assert(compileErrors("map(BlocksSuite.intGrid.over(_X), BlocksSuite.intGrid)((b, s) => s(_X := 0))").nonEmpty)
    assert(compileErrors("map(BlocksSuite.intGrid.over(_X))(b => b + 1)").nonEmpty)
    assert(compileErrors("map(BlocksSuite.intGrid.over(_X), BlocksSuite.intGrid)((b, s) => b(_Y := 1) + s)").isEmpty)

  // --- block-valued results ---------------------------------------------------------------

  test("a formula returning a block: the result gains the block's dimension"):
    val m = map(grid(3, 2))(a => Block(_F)(a, a * 2, a + 1))
    assertEquals(m.shape, ShapeExpr(_X := 3, _Y := 2, _F := 3))
    val g = gridValues(3, 2).toList
    values(m).map(vs => assertEquals(vs, g ++ g.map(_ * 2) ++ g.map(_ + 1)))

  test("a result block along several dimensions, below and above the one iterated over, by tabulate"):
    val c = Const.tabulate[I32](Shape(_Y := 3))(i => i(_Y).toInt)
    val m = map(c)(a => Block.tabulate(Shape(_X := 2, _Z := 2))(i => a * 10 + (i(_X) + 2 * i(_Z)).toInt))
    val expected = for z <- 0 until 2; y <- 0 until 3; x <- 0 until 2 yield y * 10 + x + 2 * z
    values(m).map(vs => assertEquals(vs, expected.toList))

  test("a vector at each position: a blocked operand, a result block along its own dimension, shared nodes and positions"):
    val state = Const.tabulate[F32](Shape(_X := 5, _W := 3))(i => (i(_X) + 0.25 * i(_W)).toFloat)
    val m = map(state.over(_X)) { v =>
      val (x, y, z) = (v(_W := 0), v(_W := 1), v(_W := 2))
      val xy        = x * y
      Block(_W)(x + xy, y - xy, z * xy + position(_X).cast[F32])
    }
    val expected = for w <- 0 until 3; i <- 0 until 5 yield
      val (x, y, z) = (i.toFloat, i + 0.25f, i + 0.5f)
      val xy        = x * y
      List(x + xy, y - xy, z * xy + i)(w)
    values(m).map(vs => assertEquals(vs, expected.toList))

  test("a result block from scalar operands only"):
    values(map(Const.scalar[I32](5))(a => Block(_F)(a, a * 2))).map(vs => assertEquals(vs, List(5, 10)))

  test("map2, map3 and map4 give exactly what separate maps give"):
    val near = grid(6, 5).windows(Shape(_X := 3, _Y := 3), into = Map(_X -> _U, _Y -> _V))
    val other = grid(6, 5)
    def f(n: Block[F32], o: Scalar[F32], k: Int): Scalar[F32] = n.dot(laplacian) * k + o * n(_U := 1, _V := 1) - position(_X).cast[F32]
    val (a2, b2)         = map2(near.over(_X, _Y), other)((n, o) => (f(n, o, 1), f(n, o, 2)))
    val (a3, b3, c3)     = map3(near.over(_X, _Y), other)((n, o) => (f(n, o, 1), f(n, o, 2), f(n, o, 3)))
    val (a4, b4, c4, d4) = map4(near.over(_X, _Y), other)((n, o) => (f(n, o, 1), f(n, o, 2), f(n, o, 3), f(n, o, 4)))
    def separate(k: Int) = values(map(near.over(_X, _Y), other)((n, o) => f(n, o, k)))
    for
      expected <- (1 to 4).toList.traverse(separate)
      two      <- List(a2, b2).traverse(values)
      three    <- List(a3, b3, c3).traverse(values)
      four     <- List(a4, b4, c4, d4).traverse(values)
    yield
      assertEquals(two, expected.take(2))
      assertEquals(three, expected.take(3))
      assertEquals(four, expected)
      assertEquals(a2.shape, ShapeExpr(_X := 6, _Y := 5))

  test("map2's results are slices of one block-valued map"):
    val (a, b) = map2(grid(3, 2))(x => (x * 2, x + 1))
    (a, b) match
      case (sa: Slice[?], sb: Slice[?]) =>
        assert(sa.input eq sb.input)
        assert(sa.input.asInstanceOf[Mapped[?]].blockValued)
      case other => fail(s"expected two slices, got $other")

  test("block-valued results' errors"):
    def message(f: => Any): String = intercept[IllegalArgumentException](f).getMessage
    assertEquals(
      message(map(grid(3, 2))(a => Block(_X)(a, a))),
      "a map's result block needs dimensions of its own, but _X is one the map iterates over"
    )
    assertEquals(
      message(map(grid(3, 2))(a => Block.tabulate(Shape(_F := 65))(_ => a))),
      "a map's result block has at most 64 elements, but this one has 65"
    )
    assertEquals(
      message(Block.tabulate[F32](Shape(_F := 2048))(_ => ???)),
      "a block of 2048 elements is too large for a formula (at most 1024)"
    )
    val n = Size("n")
    assertEquals(
      message(map2(Input[F32]("x", ShapeExpr(_X := n)))(a => (a, a))),
      "map2 needs its sizes known, but the map has size n along _X"
    )

  test("show prints a block-valued map with each result labelled, and shared nodes once"):
    val u    = Input[F32]("u", Shape(_X := 4))
    val p    = Program("p")(u)(u => map(u)(a => { val s = a * 2; Block(_F)(s + 1, s - 1) }))
    val line = p.show.linesIterator.find(_.contains("map")).get
    assert(line.contains("map %0 block {_F: 2} { let s1 = a * 2.0; _F := 0: s1 + 1.0; _F := 1: s1 - 1.0 } : f32{_X: 4, _F: 2}"), line)

  // --- random windows and formulas ---------------------------------------------------------

  test("random windows and formulas of blocks agree with the definition"):
    val cases = (0 until 150).toList.flatMap(k => genBlockCase.apply(Gen.Parameters.default, Seed(k.toLong)))
    cases.traverse_ { case (s, step) =>
      val vals = s.indices.toList.map(i => (Chains.smallDims.foldLeft(5L)((acc, d) => acc * 31 + i(d)) % 97).toInt)
      val in   = Const.fromArray[I32](s)(vals.toArray)
      val f    = (i: Index) => vals(s.indices.indexOf(i))
      val out  = Chains.nextShape(s, step)
      val ref  = Chains.applyReference[I32](s, f, step, 0)
      values(Chains.applyExpr[I32](in, s, step)).map(vs => assertEquals(vs, out.indices.toList.map(ref), s"$s, $step"))
    }

  // --- the wave equation ---------------------------------------------------------------------

  test("the wave equation's step, written with windows, blocks and positions, matches a plain loop"):
    val (w, h, steps) = (48, 40, 20)
    val g     = Shape(_X := w, _Y := h)
    val start = Array.tabulate(w * h) { k =>
      val (x, y) = (k % w, k / w)
      math.exp(-((x - 20.0) * (x - 20.0) + (y - 15.0) * (y - 15.0)) / 8.0).toFloat
    }
    val loop = Loop("wave")((Input[F32]("u", g), Input[F32]("prev", g), Input[I32]("step", Shape.scalar))) { (u, prev, step) =>
      val near = u.windows(Shape(_X := 3, _Y := 3), into = Map(_X -> _U, _Y -> _V))
      val next = map(near.over(_X, _Y), prev, step) { (near, prev, step) =>
        val x    = position(_X)
        val y    = position(_Y)
        val here = near(_U := 1, _V := 1)
        val v    = here * 2 - prev * (-damping(x).cast[F32] + 1) + near.dot(laplacian) * Courant2 + source(x, y, step)
        inWall(x, y).select[F32](0f, v)
      }
      (next, u, map(step)(_ + 1))
    }
    executor.use { ex =>
      ex.compileLoop(loop, Sizing.empty).flatMap { c =>
        (HostTensor.fromArray[IO, F32](g)(start), HostTensor.fromArray[IO, F32](g)(start), HostTensor.fromArray[IO, I32](Shape.scalar)(Array(0)))
          .tupled.use(s0 => c.stream(s0, steps, Some(steps.toLong)).map(_.state._1.toArray.toList).compile.lastOrError)
      }
    }.map { actual =>
      val expected = plainWave(w, h, start, steps)
      val scale    = expected.map(math.abs).max
      val worst    = actual.zip(expected).map((a, e) => math.abs(a.asInstanceOf[Float] - e)).max
      assert(worst <= 1e-4 * scale, s"largest difference $worst, scale $scale")
    }

end BlocksSuite

object BlocksSuite:

  val intGrid: Expr[I32]   = Const.tabulate[I32](Shape(_X := 2, _Y := 2))(i => i(_X).toInt)
  val flagGrid: Expr[Bool] = Const.tabulate[Bool](Shape(_X := 2, _Y := 2))(i => i(_X) == 0L)

  /** A grid whose value at (x, y) is x + 10y. */
  def gridValues(w: Int, h: Int): Array[Float] = Array.tabulate(w * h)(k => (k % w + 10 * (k / w)).toFloat)
  def grid(w: Int, h: Int): Expr[F32]          = Const.fromArray[F32](Shape(_X := w, _Y := h))(gridValues(w, h))
  def ints(w: Int, h: Int): Expr[I32] =
    Const.fromArray[I32](Shape(_X := w, _Y := h))(Array.tabulate(w * h)(k => k % w + 10 * (k / w)))

  val laplacian: Const[F32] = Const.tabulate[F32](Shape(_U := 3, _V := 3)) { i =>
    (i(_U) == 1, i(_V) == 1) match
      case (true, true)                  => -20f / 6
      case (true, false) | (false, true) => 4f / 6
      case _                             => 1f / 6
  }

  private def gridAt(w: Int, h: Int)(x: Int, y: Int): Float =
    if x < 0 || y < 0 || x >= w || y >= h then 0f else (x + 10 * y).toFloat

  def stencil5(w: Int, h: Int): List[Any] =
    val at = gridAt(w, h)
    (for y <- 0 until h; x <- 0 until w yield at(x, y) * 4 - at(x - 1, y) - at(x + 1, y) - at(x, y - 1) - at(x, y + 1)).toList

  def laplacian9(w: Int, h: Int): List[Any] =
    val at = gridAt(w, h)
    val l  = Array.tabulate(3, 3)((u, v) => laplacian.value(Index(_U := u, _V := v)))
    (for y <- 0 until h; x <- 0 until w yield
      var acc = 0f
      for v <- 0 until 3; u <- 0 until 3 do acc = if u == 0 && v == 0 then at(x - 1, y - 1) * l(0)(0) else acc + at(x + u - 1, y + v - 1) * l(u)(v)
      acc
    ).toList

  /** Single windows-block steps on small random shapes. */
  val genBlockCase: Gen[(Shape, Chains.Step)] =
    for
      s    <- Generators.genShape.suchThat(_.elementCount <= 200)
      step <- Chains.genStep(s).suchThat(_.isInstanceOf[Chains.Step.BlockS])
    yield (s, step)

  // The wave's pond: a wall, an absorbing border on the left, and a point source.
  val Courant2 = 0.25

  def damping(x: Scalar[I32]): Scalar[I32] = (x < 4).select[I32](0, 0) // no damping: the formula still reads it

  def inWall(x: Scalar[I32], y: Scalar[I32]): Scalar[Bool] = x >= 30 && x < 32 && (y < 12 || y >= 16)

  def source(x: Scalar[I32], y: Scalar[I32], step: Scalar[I32]): Scalar[F32] =
    val dx    = (x - 10).cast[F32]
    val dy    = (y - 30).cast[F32]
    val phase = (step % 16).cast[F32] * (2 * math.Pi / 16)
    phase.sin * 0.1 * (-(dx * dx + dy * dy) / 4.0).exp

  /** The same step as the test's loop, plainly, in Double, after `steps` steps. */
  def plainWave(w: Int, h: Int, start: Array[Float], steps: Int): List[Double] =
    var u    = start.map(_.toDouble)
    var prev = u.clone()
    val l    = Array.tabulate(3, 3)((a, b) => laplacian.value(Index(_U := a, _V := b)).toDouble)
    def wall(x: Int, y: Int) = x >= 30 && x < 32 && (y < 12 || y >= 16)
    for k <- 0 until steps do
      val next = Array.tabulate(w * h) { i =>
        val (x, y) = (i % w, i / w)
        if wall(x, y) then 0.0
        else
          def at(a: Int, b: Int) = if a < 0 || b < 0 || a >= w || b >= h then 0.0 else u(a + w * b)
          var lap = 0.0
          for b <- 0 until 3; a <- 0 until 3 do lap += at(x + a - 1, y + b - 1) * l(a)(b)
          val src = math.sin((k % 16) * (2 * math.Pi / 16)) * 0.1 * math.exp(-((x - 10.0) * (x - 10.0) + (y - 30.0) * (y - 30.0)) / 4.0)
          u(i) * 2 - prev(i) + lap * Courant2 + src
      }
      prev = u
      u = next
    u.toList

end BlocksSuite

class BlocksSpec extends BlocksSuite(CpuExecutor.resource[IO], bothWays = true)
