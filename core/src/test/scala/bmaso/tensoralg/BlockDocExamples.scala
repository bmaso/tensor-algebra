package bmaso.tensoralg

/** The examples of strided slices, windows, blocks and positions in docs/operations.md and
  * docs/guide.md, each with its stated result, for the documentation tests of every
  * executor. Each is named after where it is, so a failure points at the text to fix. */
object BlockDocExamples:

  private def i32(shape: Shape)(vs: Int*): Const[I32]  = Const.fromArray[I32](shape)(vs.toArray)
  private def f32(shape: Shape)(vs: Float*): Const[F32] = Const.fromArray[F32](shape)(vs.toArray)

  private val v4  = i32(Shape(_X := 4))(1, 2, 3, 4)
  private val m16 = i32(Shape(_X := 4, _Y := 4))((0 until 16)*)
  private val rows = Const.tabulate[I32](Shape(_X := 3, _Y := 4))(i => (i(_X) + 10 * i(_Y)).toInt)
  private val u4  = f32(Shape(_X := 4))(5f, 6f, 7f, 8f)

  private val laplacian = Const.tabulate[F32](Shape(_U := 3, _V := 3)) { i =>
    (i(_U) == 1, i(_V) == 1) match
      case (true, true)                  => -20f
      case (true, false) | (false, true) => 4f
      case _                             => 1f
  }

  // a 6 × 5 Life grid with a blinker, and a field of ones for the wave's step
  private val grid = Const.tabulate[U8](Shape(_X := 6, _Y := 5))(i => if i(_Y) == 2L && i(_X) >= 1 && i(_X) <= 3 then 1 else 0)
  private def lifeBySum: Expr[U8] =
    val s = grid.reduceWindow(Shape(_X := 3, _Y := 3))(Reduction.Sum)
    (s === 3).select(1, (s === 4).select(grid, 0))
  private def lifeByBlock: Expr[U8] =
    val near = grid.windows(Shape(_X := 3, _Y := 3), into = Map(_X -> _U, _Y -> _V))
    map(near.over(_X, _Y)) { near =>
      val s = near.sum
      (s === 3).select[U8](1, (s === 4).select(near(_U := 1, _V := 1), 0))
    }
  private val blinker = (for y <- 0 until 5; x <- 0 until 6 yield if x == 2 && y >= 1 && y <= 3 then 1 else 0).toList

  private val ones = Const.tabulate[F32](Shape(_X := 3, _Y := 3))(_ => 1f)
  private def waveStep: Expr[F32] =
    val near = ones.windows(Shape(_X := 3, _Y := 3), into = Map(_X -> _U, _Y -> _V))
    map(near.over(_X, _Y), ones) { (near, prev) =>
      near(_U := 1, _V := 1) * 2 - prev + near.dot(laplacian) * (0.25 / 6)
    }

  /** Each example, its expression and its stated result in layout order. */
  val all: List[(String, Expr[?], List[Any])] = List(
    ("operations.md › slice: a step", m16.slice(Index(_X := 1), Shape(_X := 2, _Y := 2), step = Shape(_X := 2, _Y := 2)), List(1, 3, 9, 11)),
    ("operations.md › windows", v4.windows(Shape(_X := 3), into = Map(_X -> _U)), List(0, 1, 2, 3, 1, 2, 3, 4, 2, 3, 4, 0)),
    ("operations.md › windows: tiles",
      v4.windows(Shape(_X := 2), into = Map(_X -> _U), step = Shape(_X := 2), offset = Some(Offset.zero)), List(1, 3, 2, 4)),
    ("operations.md › windows: wrapping", v4.windows(Shape(_X := 3), into = Map(_X -> _U), wrap = true), List(4, 1, 2, 3, 1, 2, 3, 4, 2, 3, 4, 1)),
    ("guide.md › Windows: wrapping", v4.windows(Shape(_X := 3), into = Map(_X -> _U), wrap = true), List(4, 1, 2, 3, 1, 2, 3, 4, 2, 3, 4, 1)),
    ("operations.md › wrapped", v4.wrapped(Offset(_X := 1), Offset(_X := 2)), List(4, 1, 2, 3, 4, 1, 2)),
    ("operations.md › wrapped: one margin", v4.wrapped(Offset(_X := 1)), List(4, 1, 2, 3, 4, 1)),
    ("operations.md › roll", v4.roll(Offset(_X := 1)), List(4, 1, 2, 3)),
    ("operations.md › roll: backwards", v4.roll(Offset(_X := -1)), List(2, 3, 4, 1)),
    ("operations.md › roll: past the size", v4.roll(Offset(_X := 6)), List(3, 4, 1, 2)),
    ("operations.md › blocks", map(rows.over(_Y))(row => row(_X := 2) * 100 + row(_X := 0)), List(200, 1210, 2220, 3230)),
    ("operations.md › positions", map(u4)(x => (position(_X) < 2).select[F32](0f, x)), List(0f, 0f, 7f, 8f)),
    ("operations.md › several results: a block", map(u4)(x => Block(_Y)(x * 2, x + 1)), List(10f, 12f, 14f, 16f, 6f, 7f, 8f, 9f)),
    ("operations.md › several results: map2, below", map2(u4)(x => (x - 1, x + 1))._1, List(4f, 5f, 6f, 7f)),
    ("operations.md › several results: map2, above", map2(u4)(x => (x - 1, x + 1))._2, List(6f, 7f, 8f, 9f)),
    ("guide.md › Several results: a block", map(u4)(x => Block(_Y)(x * 2, x + 1)), List(10f, 12f, 14f, 16f, 6f, 7f, 8f, 9f)),
    ("guide.md › Several results: map2, below", map2(u4)(x => (x - 1, x + 1))._1, List(4f, 5f, 6f, 7f)),
    ("guide.md › Several results: map2, above", map2(u4)(x => (x - 1, x + 1))._2, List(6f, 7f, 8f, 9f)),
    ("guide.md › Composites: crossCorrelate, wrapping",
      f32(Shape(_X := 4))(1f, 2f, 3f, 4f).crossCorrelate(f32(Shape(_X := 3))(1f, 10f, 100f), wrap = true),
      List(214f, 321f, 432f, 143f)),
    ("guide.md › Life with a window sum", lifeBySum, blinker),
    ("guide.md › Life with a block", lifeByBlock, blinker),
    // ones everywhere: 2 - 1 + 0.25 × (the Laplacian of a field of ones, zero outside): the
    // centre's neighbours are all inside, so its Laplacian is 0; a corner has 4 inside
    ("guide.md › Blocks in formulas: the wave's step", waveStep, {
      def lap(x: Int, y: Int): Double =
        (for v <- 0 until 3; u <- 0 until 3 yield
          val (a, b) = (x + u - 1, y + v - 1)
          if a < 0 || b < 0 || a > 2 || b > 2 then 0.0 else laplacian.value(Index(_U := u, _V := v)).toDouble
        ).sum
      (for y <- 0 until 3; x <- 0 until 3 yield (1.0 + 0.25 / 6 * lap(x, y)).toFloat).toList
    })
  )

  /** Whether `actual` is `expected`: floats within a rounding of the formula. */
  def agrees(actual: List[Any], expected: List[Any]): Boolean =
    actual.size == expected.size && actual.zip(expected).forall {
      case (a: Float, e: Float) => math.abs(a - e) <= 1e-5f
      case (a, e)               => a == e
    }

end BlockDocExamples
