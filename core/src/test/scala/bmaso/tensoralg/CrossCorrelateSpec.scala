package bmaso.tensoralg

import cats.effect.{IO, Resource}


/** The crossCorrelate tests every executor must pass; the CPU executor's also run its own tests. */
abstract class CrossCorrelateSuite(executor: Resource[IO, Executor[IO]], bothWays: Boolean = false)
    extends OperationSuite(executor, bothWays):

  private val sq3           = Shape(_X := 3, _Y := 3)

  /** `m` cross-correlated with the 3×3 kernel `k`, for element type `E`, viewed and materialized. */
  private def vector[E](using et: ElemType[E])(conv: Int => et.Host)(m: List[Int], k: List[Int], expected: List[Int]): IO[Unit] =
    val kernel = Const.fromArray[E](sq3)(k.map(conv).toArray(using et.hostClassTag))
    val values = m.map(conv).toArray(using et.hostClassTag)
    result[E](sq3)(values)(_.crossCorrelate(kernel)).map(assertEquals(_, expected.map(conv), et.name)) *>
      result[E](sq3, materializing)(values)(_.crossCorrelate(kernel)).map(assertEquals(_, expected.map(conv), et.name))

  private def everyType(m: List[Int], k: List[Int], expected: List[Int]): IO[Unit] =
    vector[U8](identity)(m, k, expected) *> vector[I32](identity)(m, k, expected) *>
      vector[I64](_.toLong)(m, k, expected) *> vector[F32](_.toFloat)(m, k, expected) *>
      vector[F64](_.toDouble)(m, k, expected)

  private val ones9 = List.fill(9)(1)
  private val cross = List(0, 1, 0, 1, 0, 1, 0, 1, 0)
  private val skew  = List(0, 1, 2, 2, 1, 0, 0, 0, 1)

  // --- the 2020 test vectors (docs/2020-test-vectors.md) -----------------------------------

  test("case 3: uniform input, symmetric kernel"):
    everyType(ones9, cross, List(2, 3, 2, 3, 4, 3, 2, 3, 2))

  test("case 4: uniform input, asymmetric kernel"):
    everyType(ones9, skew, List(2, 4, 3, 5, 7, 4, 4, 6, 4))

  test("case 5: non-uniform input, asymmetric kernel"):
    everyType((0 until 9).toList, skew, List(4, 6, 4, 12, 23, 15, 17, 33, 27))

  // --- dimensions, anchors and fill ----------------------------------------------------------

  private val v4 = Shape(_X := 4)

  test("a 1-D kernel"):
    val k = Const.fromArray[I32](Shape(_X := 3))(Array(1, 10, 100))
    result[I32](v4)(Array(1, 2, 3, 4))(_.crossCorrelate(k)).map(assertEquals(_, List(210, 321, 432, 43)))

  test("an off-centre anchor"):
    val k = Const.fromArray[I32](Shape(_X := 3))(Array(1, 10, 100))
    result[I32](v4)(Array(1, 2, 3, 4))(_.crossCorrelate(k, anchor = Some(Index.origin)))
      .map(assertEquals(_, List(321, 432, 43, 4)))

  test("an even-sized kernel with an anchor"):
    val k = Const.fromArray[I32](Shape(_X := 2))(Array(1, 10))
    result[I32](v4)(Array(1, 2, 3, 4))(_.crossCorrelate(k, anchor = Some(Index.origin)))
      .map(assertEquals(_, List(21, 32, 43, 4)))

  test("a fill value"):
    val k = Const.fromArray[I32](Shape(_X := 3))(Array(1, 1, 1))
    result[I32](Shape(_X := 3))(Array(1, 2, 3))(_.crossCorrelate(k, fill = 5)).map(assertEquals(_, List(8, 6, 10)))

  test("a kernel along a sparse dimension: each slice correlated separately"):
    val k = Const.fromArray[I32](Shape(_P := 3))(Array(0, 1, 0)) // the identity
    result[I32](Shape(_X := 2, _P := 3))((1 to 6).toArray)(_.crossCorrelate(k)).map(assertEquals(_, (1 to 6).toList)) *>
      result[I32](Shape(_X := 2, _Y := 2))(Array(1, 2, 3, 4))(_.crossCorrelate(k)).map(assertEquals(_, List(1, 2, 3, 4)))

  test("a 3-D kernel"):
    val s = Shape(_X := 2, _Y := 2, _Z := 2)
    val k = Const.fromArray[I32](Shape(_X := 3, _Y := 3, _Z := 3))(Array.fill(27)(1))
    // every element's 3×3×3 neighbourhood is the whole tensor: each result is the total
    result[I32](s)((1 to 8).toArray)(_.crossCorrelate(k)).map(assertEquals(_, List.fill(8)(36)))

  test("a single-element kernel scales"):
    val k = Const.fromArray[I32](Shape.scalar)(Array(3))
    result[I32](v4)(Array(1, 2, 3, 4))(_.crossCorrelate(k)).map(assertEquals(_, List(3, 6, 9, 12)))

  // --- errors --------------------------------------------------------------------------------

  private val grid = Input[I32]("grid", sq3)

  test("an even-sized kernel needs an anchor"):
    val e = intercept[IllegalArgumentException](grid.crossCorrelate(Const.fromArray[I32](Shape(_X := 2))(Array(1, 1))))
    assertEquals(e.getMessage, "crossCorrelate needs an anchor for a kernel of even size 2 along _X")

  test("the anchor must lie inside the kernel"):
    val k = Const.fromArray[I32](Shape(_X := 2))(Array(1, 1))
    val e = intercept[IllegalArgumentException](grid.crossCorrelate(k, anchor = Some(Index(_X := 2))))
    assertEquals(e.getMessage, "crossCorrelate's anchor {_X: 2} lies outside the kernel {_X: 2}")

  test("the kernel's size must be known"):
    val k = Input[I32]("k", ShapeExpr(_X := Size("n")))
    val e = intercept[IllegalArgumentException](grid.crossCorrelate(k))
    assertEquals(e.getMessage, "crossCorrelate needs a kernel of known size, but its shape is {_X: n}")

  // --- inputs and size variables -------------------------------------------------------------

  test("a kernel given as an input, and a grid with size variables"):
    val H = Size("h")
    val W = Size("w")
    val p = Program("cc")((Input[I32]("m", ShapeExpr(_X := H, _Y := W)), Input[I32]("k", sq3)))((m, k) => m.crossCorrelate(k))
    executor.use(ex => ex.compile(p, Sizing(H := 3, W := 3)).flatMap { c =>
      HostTensor.fromArray[IO, I32](sq3)((0 until 9).toArray).use { m =>
        HostTensor.fromArray[IO, I32](sq3)(skew.toArray).use { k =>
          c.run((m, k)).use(out => IO(assertEquals(out.toArray.toList, List(4, 6, 4, 12, 23, 15, 17, 33, 27))))
        }
      }
    })

  // --- Life ---------------------------------------------------------------------------------

  test("Life's neighbour counts"):
    val s     = Shape(_X := 5, _Y := 4)
    val cells = Array(0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 0, 1, 0)
    val f     = (i: Index) => cells((i(_X) + 5 * i(_Y)).toInt)
    def around(i: Index, self: Boolean): Int =
      (for dy <- -1 to 1; dx <- -1 to 1 if self || dx != 0 || dy != 0 yield
        val x = i(_X) + dx
        val y = i(_Y) + dy
        if x >= 0 && x < 5 && y >= 0 && y < 4 then f(Index(_X := x, _Y := y)) else 0
      ).sum
    val all       = Const.fromArray[U8](sq3)(Array.fill(9)(1))
    val neighbors = Const.fromArray[U8](sq3)(Array(1, 1, 1, 1, 0, 1, 1, 1, 1))
    result[U8](s)(cells)(_.crossCorrelate(all)).map(assertEquals(_, ReferenceModel.toList(s, around(_, true)))) *>
      result[U8](s)(cells)(_.crossCorrelate(neighbors)).map(assertEquals(_, ReferenceModel.toList(s, around(_, false))))

  // --- printouts -----------------------------------------------------------------------------

  private val cc = Program("cc")(Input[I32]("m", v4))(_.crossCorrelate(Const.fromArray[I32](Shape(_X := 3))(Array(1, 10, 100))))

  test("show: the expansion, with scratch dimensions _Y and _Z"):
    assertEquals(
      cc.show,
      """program cc
        |  %0 = input "m" : i32{_X: 4}
        |  %1 = translate %0 by {_X: 1} fill 0 : i32{_X: 4}
        |  %2 = translate %0 by {_X: -1} fill 0 : i32{_X: 4}
        |  %3 = join %1, %0, %2 along _Y : i32{_X: 4, _Y: 3}
        |  %4 = const : i32{_X: 3} = [1, 10, 100]
        |  %5 = reshape %4 to {_Y: 3} : i32{_Y: 3}
        |  %6 = broadcast %5 to {_X: 4} : i32{_X: 4, _Y: 3}
        |  %7 = join %3, %6 along _Z : i32{_X: 4, _Y: 3, _Z: 2}
        |  %8 = reduce %7 over _Z with product : i32{_X: 4, _Y: 3}
        |  %9 = reduce %8 over _Y with sum : i32{_X: 4}
        |  out "out0" = %9""".stripMargin
    )

  cpuTest("explain: the translations and stacks are views"):
    executor.use(_.compile(cc, Sizing.empty)).map { c =>
      assertEquals(
        c.explain,
          """compiled cc on cpu
            |  %0 = input "m" : i32{_X: 4}                               caller's tensor, 16 B
            |  %1 = translate %0 by {_X: 1} fill 0 : i32{_X: 4}          view of %0, no memory
            |  %2 = translate %0 by {_X: -1} fill 0 : i32{_X: 4}         view of %0, no memory
            |  %3 = join %1, %0, %2 along _Y : i32{_X: 4, _Y: 3}         view of %0, no memory
            |  %4 = const : i32{_X: 3}                                   new tensor per run, 12 B
            |  %5 = reshape %4 to {_Y: 3} : i32{_Y: 3}                   view of %4, no memory
            |  %6 = broadcast %5 to {_X: 4} : i32{_X: 4, _Y: 3}          view of %4, no memory
            |  %7 = join %3, %6 along _Z : i32{_X: 4, _Y: 3, _Z: 2}      view of %0, %4, no memory
            |  %8 = reduce %7 over _Z with product : i32{_X: 4, _Y: 3}   new tensor per run, 48 B
            |  %9 = reduce %8 over _Y with sum : i32{_X: 4}              new tensor per run, 16 B
            |  out "out0" = %9                                           copied into the output tensor, 16 B
            |  memory per run: 12 B for constants, 64 B for intermediates, 16 B for outputs (run only)""".stripMargin
      )
    }

end CrossCorrelateSuite

/** The crossCorrelate tests on the CPU executor. */
class CrossCorrelateSpec extends CrossCorrelateSuite(CpuExecutor.resource[IO], bothWays = true)

