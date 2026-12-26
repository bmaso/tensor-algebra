package bmaso.tensoralg

import cats.effect.{IO, Resource}
import cats.syntax.all.*


/** The crossCorrelate tests every executor must pass; the CPU executor's also run its own tests.
  * With `sampled`, the 1-D test runs every third of its cases, for executors whose compiles are
  * slow, such as a TPU's. */
abstract class CrossCorrelateSuite(
    executor: Resource[IO, Executor[IO]],
    bothWays: Boolean = false,
    exactFloats: Boolean = true,
    sampled: Boolean = false
)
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

  test("an off-centre offset"):
    val k = Const.fromArray[I32](Shape(_X := 3))(Array(1, 10, 100))
    result[I32](v4)(Array(1, 2, 3, 4))(_.crossCorrelate(k, offset = Some(Offset.zero)))
      .map(assertEquals(_, List(321, 432, 43, 4)))

  test("an even-sized kernel with an offset"):
    val k = Const.fromArray[I32](Shape(_X := 2))(Array(1, 10))
    result[I32](v4)(Array(1, 2, 3, 4))(_.crossCorrelate(k, offset = Some(Offset.zero)))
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

  test("an even-sized kernel needs an offset"):
    val e = intercept[IllegalArgumentException](grid.crossCorrelate(Const.fromArray[I32](Shape(_X := 2))(Array(1, 1))))
    assertEquals(e.getMessage, "crossCorrelate needs an offset for a kernel of even size 2 along _X")

  test("an offset outside the kernel: the kernel two to the right"):
    val k = Const.fromArray[I32](Shape(_X := 2))(Array(1, 10))
    result[I32](v4)(Array(1, 2, 3, 4))(_.crossCorrelate(k, offset = Some(Offset(_X := 2)))).map(assertEquals(_, List(43, 4, 0, 0)))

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

  test("show: one composite node, and its expansion, with scratch dimensions _Y and _Z"):
    assert(
      cc.show.contains("%2 = crossCorrelate %0, %1 kernel {_X: 3} offset {_X: -1} fill 0 : i32{_X: 4}"),
      cc.show
    )
    assertEquals(
      cc.prepared(_ => false).show,
      """program cc
        |  %0 = input "m" : i32{_X: 4}
        |  %1 = const : i32{_X: 3} = [1, 10, 100]
        |  %2 = translate %0 by {_X: 1} fill 0 : i32{_X: 4}
        |  %3 = translate %0 by {_X: -1} fill 0 : i32{_X: 4}
        |  %4 = join %2, %0, %3 along _Y : i32{_X: 4, _Y: 3}
        |  %5 = reshape %1 to {_Y: 3} : i32{_Y: 3}
        |  %6 = broadcast %5 to {_X: 4} : i32{_X: 4, _Y: 3}
        |  %7 = join %4, %6 along _Z : i32{_X: 4, _Y: 3, _Z: 2}
        |  %8 = reduce %7 over _Z with product : i32{_X: 4, _Y: 3}
        |  %9 = reduce %8 over _Y with sum : i32{_X: 4}
        |  %10 = crossCorrelate %0, %1 kernel {_X: 3} offset {_X: -1} fill 0 : i32{_X: 4}
        |  out "out0" = %10""".stripMargin
    )

  test("show: wrapping"):
    val p = Program("cc")(Input[F32]("m", Shape(_X := 5)))(_.crossCorrelate(Const.fromArray[F32](Shape(_X := 3))(Array(1f, 2f, 3f)), wrap = true))
    assert(p.show.contains("crossCorrelate %0, %1 kernel {_X: 3} offset {_X: -1} wrap : f32{_X: 5}"), p.show)

  cpuTest("explain: implemented directly, a sum of weighted translations, with no stack of products"):
    executor.use(_.compile(cc, Sizing.empty)).map { c =>
      assertEquals(
        c.explain,
          """compiled cc on cpu
            |  %0 = input "m" : i32{_X: 4}                                                     caller's tensor, 16 B
            |  %1 = const : i32{_X: 3}                                                         new tensor per run, 12 B
            |  %2 = crossCorrelate %0, %1 kernel {_X: 3} offset {_X: -1} fill 0 : i32{_X: 4}   new tensor per run, 16 B (implemented directly: a sum of 3 weighted translations of %0)
            |  out "out0" = %2                                                                 copied into the output tensor, 16 B
            |  memory per run: 12 B for constants, 16 B for intermediates, 16 B for outputs (run only)""".stripMargin
      )
    }

  cpuTest("explain: the expansion's translations and stacks are views"):
    executor.use(_.compile(cc.expandingComposites, Sizing.empty)).map { c =>
      assertEquals(
        c.explain,
          """compiled cc on cpu
            |  %0 = input "m" : i32{_X: 4}                                                      caller's tensor, 16 B
            |  %1 = const : i32{_X: 3}                                                          new tensor per run, 12 B
            |  %2 = translate %0 by {_X: 1} fill 0 : i32{_X: 4}                                 view of %0, no memory
            |  %3 = translate %0 by {_X: -1} fill 0 : i32{_X: 4}                                view of %0, no memory
            |  %4 = join %2, %0, %3 along _Y : i32{_X: 4, _Y: 3}                                view of %0, no memory
            |  %5 = reshape %1 to {_Y: 3} : i32{_Y: 3}                                          view of %1, no memory
            |  %6 = broadcast %5 to {_X: 4} : i32{_X: 4, _Y: 3}                                 view of %1, no memory
            |  %7 = join %4, %6 along _Z : i32{_X: 4, _Y: 3, _Z: 2}                             view of %0, %1, no memory
            |  %8 = reduce %7 over _Z with product : i32{_X: 4, _Y: 3}                          new tensor per run, 48 B
            |  %9 = reduce %8 over _Y with sum : i32{_X: 4}                                     new tensor per run, 16 B
            |  %10 = crossCorrelate %0, %1 kernel {_X: 3} offset {_X: -1} fill 0 : i32{_X: 4}   expanded: the value of %9, no memory
            |  out "out0" = %10                                                                 copied into the output tensor, 16 B
            |  memory per run: 12 B for constants, 64 B for intermediates, 16 B for outputs (run only)""".stripMargin
      )
    }

  // --- the composite against its expansion ----------------------------------------------------

  /** One case: an input of `shape`, a kernel of `kernel`, and the composite's settings. */
  private final case class Case(shape: Shape, kernel: Shape, offset: Option[Offset] = None, fill: Int = 0, wrap: Boolean = false, asInput: Boolean = false):
    override def toString: String =
      s"${shape.toExpr.render} with ${kernel.toExpr.render}${offset.fold("")(o => s" offset ${o.render}")}" +
        s"${if fill != 0 then s" fill $fill" else ""}${if wrap then " wrap" else ""}${if asInput then " (kernel an input)" else ""}"

  /** The case's output, implemented as the executor chooses, and expanded, for element type `E`. */
  private def bothWaysOf[E](c: Case)(using et: ElemType[E])(conv: Int => et.Host): IO[(List[Any], List[Any])] =
    given scala.reflect.ClassTag[et.Host] = et.hostClassTag
    val values  = Array.tabulate(c.shape.elementCount.toInt)(k => conv((k * 37 + 11) % 23 - 9))
    val weights = Array.tabulate(c.kernel.elementCount.toInt)(k => conv((k * 29 + 5) % 13 - 6))
    val fill    = conv(c.fill)
    val p: Program[?, Expr[E]] =
      if c.asInput then
        Program("cc")((Input[E]("m", c.shape), Input[E]("k", c.kernel)))((m, k) => m.crossCorrelate(k, c.offset, fill, c.wrap))
      else
        val k = Const.fromArray[E](c.kernel)(weights)
        Program("cc")(Input[E]("m", c.shape))(m => m.crossCorrelate(k, c.offset, fill, c.wrap))
    def run(q: Program[?, Expr[E]]): IO[List[Any]] =
      executor.use(_.compile(q, Sizing.empty).flatMap { compiled =>
        HostTensor.fromArray[IO, E](c.shape)(values).use { m =>
          if c.asInput then
            HostTensor.fromArray[IO, E](c.kernel)(weights).use { k =>
              compiled.asInstanceOf[Compiled[IO, (Input[E], Input[E]), Expr[E]]].run((m, k)).use(o => IO(o.toArray.toList))
            }
          else compiled.asInstanceOf[Compiled[IO, Input[E], Expr[E]]].run(m).use(o => IO(o.toArray.toList))
        }
      })
    (run(p), run(p.expandingComposites)).tupled

  /** Whether `direct` is `expanded`: exactly, or for floating point within `tolerance` of the
    * largest magnitude, unless the suite asks for exact floats. */
  private def agree(direct: List[Any], expanded: List[Any], tolerance: Double): Boolean =
    direct.size == expanded.size && {
      val scale = expanded.collect { case f: Float => math.abs(f.toDouble); case d: Double => math.abs(d) }.maxOption.getOrElse(0.0).max(1.0)
      direct.zip(expanded).forall {
        case (a: Float, b: Float) if !exactFloats   => math.abs(a.toDouble - b) <= tolerance * scale
        case (a: Double, b: Double) if !exactFloats => math.abs(a - b) <= tolerance * scale
        case (a, b)                                 => a == b
      }
    }

  private def check(c: Case): IO[Unit] =
    for
      f32 <- bothWaysOf[F32](c)(_.toFloat)
      f64 <- bothWaysOf[F64](c)(_.toDouble)
      i32 <- bothWaysOf[I32](c)(identity)
    yield
      assert(agree(f32._1, f32._2, 1e-5), s"F32 $c: directly ${f32._1}, expanded ${f32._2}")
      assert(agree(f64._1, f64._2, 1e-12), s"F64 $c: directly ${f64._1}, expanded ${f64._2}")
      assert(agree(i32._1, i32._2, 0), s"I32 $c: directly ${i32._1}, expanded ${i32._2}")

  private val x7  = Shape(_X := 7)
  private val g65 = Shape(_X := 6, _Y := 5)

  test("1-D kernels of every size from 1 to 5, at every offset that reaches the tensor, filled and wrapped"):
    val cases = for
      n   <- (1 to 5).toList
      off <- None :: (-(n + 1) to 2).toList.map(o => Some(Offset(_X := o.toLong)))
      if off.isDefined || n % 2 == 1
      fill <- List(0, 7)
      wrap <- List(false, true)
      if !(wrap && fill != 0)
      if !wrap || off.forall(o => math.max(-o(_X), o(_X) + n - 1) <= 7)
    yield Case(x7, Shape(_X := n.toLong), off, fill, wrap)
    // Sampled, every third case, where each compile is slow: 38 of the 114, every size among them.
    (if sampled then cases.zipWithIndex.collect { case (c, i) if i % 3 == 0 => c } else cases).traverse_(check)

  test("2-D and 3-D kernels, odd and even, centred and not, filled and wrapped"):
    val cases = List(
      Case(g65, Shape(_X := 3, _Y := 3)),
      Case(g65, Shape(_X := 3, _Y := 3), wrap = true),
      Case(g65, Shape(_X := 3, _Y := 3), fill = -2),
      Case(g65, Shape(_X := 2, _Y := 4), Some(Offset(_X := -1, _Y := -2))),
      Case(g65, Shape(_X := 2, _Y := 4), Some(Offset(_X := -1, _Y := -2)), wrap = true),
      Case(g65, Shape(_X := 5, _Y := 1)),
      Case(g65, Shape(_Y := 5), wrap = true),
      Case(g65, Shape(_X := 3, _Y := 3), Some(Offset(_X := 1, _Y := -4))),
      Case(Shape(_X := 4, _Y := 3, _Z := 3), Shape(_X := 3, _Y := 3, _Z := 3)),
      Case(Shape(_X := 4, _Y := 3, _Z := 3), Shape(_X := 3, _Y := 3, _Z := 3), wrap = true),
      Case(Shape(_X := 4, _Y := 3, _Z := 3), Shape(_X := 2, _Y := 1, _Z := 3), Some(Offset(_X := 0, _Z := -1)), fill = 3)
    )
    cases.traverse_(check)

  test("dimensions the kernel lacks are correlated separately; a kernel along a dimension the input lacks"):
    List(
      Case(Shape(_X := 6, _P := 3), Shape(_X := 3)),
      Case(Shape(_X := 6, _P := 3), Shape(_X := 3), wrap = true),
      Case(Shape(_X := 2, _Y := 6, _Q := 2), Shape(_Y := 3), fill = 1),
      Case(Shape(_X := 6), Shape(_X := 3, _Y := 3)),
      Case(Shape(_X := 6), Shape(_X := 3, _Y := 3), wrap = true)
    ).traverse_(check)

  test("kernels given as inputs"):
    List(
      Case(g65, Shape(_X := 3, _Y := 3), asInput = true),
      Case(g65, Shape(_X := 3, _Y := 3), wrap = true, asInput = true),
      Case(x7, Shape(_X := 4), Some(Offset(_X := -2)), fill = 5, asInput = true)
    ).traverse_(check)

  test("a kernel of radius 13, on a 128 × 128 grid, filled and wrapped"):
    val ring = Shape(_X := 27, _Y := 27)
    List(Case(Shape(_X := 128, _Y := 128), ring), Case(Shape(_X := 128, _Y := 128), ring, wrap = true)).traverse_ { c =>
      bothWaysOf[F32](c)(_.toFloat).map((d, e) => assert(agree(d, e, 1e-5), s"$c"))
    }

  test("U8 and I64 wrap around as the expansion does"):
    val c = Case(g65, Shape(_X := 3, _Y := 3), wrap = true)
    (bothWaysOf[U8](c)(k => (k * 41) & 0xff), bothWaysOf[I64](c)(k => k.toLong * 3000000000L)).tupled.map { (u, l) =>
      assertEquals(u._1, u._2)
      assertEquals(l._1, l._2)
    }

  test("wrapping's errors"):
    def message(f: => Any): String = intercept[IllegalArgumentException](f).getMessage
    val k = Const.fromArray[F32](Shape(_X := 3))(Array(1f, 2f, 3f))
    val g = Input[F32]("g", Shape(_X := 2))
    assertEquals(message(g.crossCorrelate(k, fill = 1f, wrap = true)), "crossCorrelate wraps around or fills beyond the edges, not both")
    assertEquals(
      message(Input[F32]("g", ShapeExpr(_X := Size("n"))).crossCorrelate(k, wrap = true)),
      "crossCorrelate with wrap needs known sizes, but the tensor has size n along _X"
    )
    assertEquals(
      message(g.crossCorrelate(k, offset = Some(Offset(_X := 1)), wrap = true)),
      "a kernel that wraps around can reach at most the tensor's size beyond an edge, but along _X it reaches 3 cells and the size is 2"
    )

end CrossCorrelateSuite

/** The crossCorrelate tests on the CPU executor. */
class CrossCorrelateSpec extends CrossCorrelateSuite(CpuExecutor.resource[IO], bothWays = true)

