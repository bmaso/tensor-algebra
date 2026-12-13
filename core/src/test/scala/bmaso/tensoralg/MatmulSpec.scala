package bmaso.tensoralg

import cats.effect.{IO, Resource}

/** Matrix multiplication built from pivot, broadcast, join and reduce, against the 2020 test
  * vectors (docs/2020-test-vectors.md). */
/** The matmul tests every executor must pass; the CPU executor's also run its own tests. */
abstract class MatmulSuite(executor: Resource[IO, Executor[IO]], bothWays: Boolean = false)
    extends OperationSuite(executor, bothWays):

  /** Runs `matmul` on `a` (sizes `ka` along _X, `n` along _Y) and `b` (`m` along _X, `ka` along _Y). */
  private def product[E](using et: ElemType[E])(
      aShape: Shape, aValues: Array[et.Host],
      bShape: Shape, bValues: Array[et.Host]
  ): IO[List[et.Host]] =
    val p = Program("matmul")((Input[E]("a", aShape), Input[E]("b", bShape)))((a, b) => a.matmul(b))
    executor.use(ex => ex.compile(p, Sizing.empty).flatMap { c =>
      HostTensor.fromArray[IO, E](aShape)(aValues).use { ta =>
        HostTensor.fromArray[IO, E](bShape)(bValues).use { tb =>
          c.run((ta, tb)).use(out => IO(out.toArray.toList))
        }
      }
    })

  private def case1[E](using et: ElemType[E])(conv: Int => et.Host): IO[Unit] =
    product[E](
      Shape(_X := 3, _Y := 2), Array.tabulate(6)(conv)(using et.hostClassTag),
      Shape(_X := 2, _Y := 3), Array.tabulate(6)(conv)(using et.hostClassTag)
    ).map(assertEquals(_, List(10, 13, 28, 40).map(conv), et.name))

  private def case2[E](using et: ElemType[E])(conv: Int => et.Host): IO[Unit] =
    product[E](
      Shape(_X := 4, _Y := 3), Array.tabulate(12)(conv)(using et.hostClassTag),
      Shape(_X := 2, _Y := 4), Array.tabulate(8)(conv)(using et.hostClassTag)
    ).map(assertEquals(_, List(28, 34, 76, 98, 124, 162).map(conv), et.name))

  test("case 1: (3, 2) · (2, 3), every element type"):
    case1[U8](identity) *> case1[I32](identity) *> case1[I64](_.toLong) *> case1[F32](_.toFloat) *>
      case1[F64](_.toDouble)

  test("case 2: (4, 3) · (2, 4), every element type"):
    case2[U8](identity) *> case2[I32](identity) *> case2[I64](_.toLong) *> case2[F32](_.toFloat) *>
      case2[F64](_.toDouble)

  // --- with size variables -------------------------------------------------------------------

  private val K       = Size("k")
  private val M       = Size("m")
  private val N       = Size("n")
  private val general = Program("matmul")(
    (Input[I32]("a", ShapeExpr(_X := K, _Y := N)), Input[I32]("b", ShapeExpr(_X := M, _Y := K)))
  )((a, b) => a.matmul(b))

  test("one program with size variables, compiled for both cases"):
    def run(sizing: Sizing, aShape: Shape, bShape: Shape): IO[List[Int]] =
      executor.use(ex => ex.compile(general, sizing).flatMap { c =>
        HostTensor.fromArray[IO, I32](aShape)((0 until aShape.elementCount.toInt).toArray).use { ta =>
          HostTensor.fromArray[IO, I32](bShape)((0 until bShape.elementCount.toInt).toArray).use { tb =>
            c.run((ta, tb)).use(out => IO(out.toArray.toList))
          }
        }
      })
    run(Sizing(K := 3, M := 2, N := 2), Shape(_X := 3, _Y := 2), Shape(_X := 2, _Y := 3))
      .map(assertEquals(_, List(10, 13, 28, 40))) *>
      run(Sizing(K := 4, M := 2, N := 3), Shape(_X := 4, _Y := 3), Shape(_X := 2, _Y := 4))
        .map(assertEquals(_, List(28, 34, 76, 98, 124, 162)))

  test("operands with other dimensions, or different shared sizes, are rejected"):
    val m = Input[I32]("m", Shape(_X := 2, _Y := 2))
    val e1 = intercept[IllegalArgumentException](m.matmul(Input[I32]("c", Shape(_X := 2, _Z := 2))))
    assertEquals(e1.getMessage, "matmul needs matrices along _X and _Y, but the right one has dimension _Z")
    val e2 = intercept[IllegalArgumentException](m.matmul(Input[I32]("c", Shape(_X := 2, _Y := 3))))
    assertEquals(
      e2.getMessage,
      "matmul needs the left matrix's size along _X to equal the right one's along _Y, but they are 2 and 3"
    )

  test("show: the expansion"):
    assertEquals(
      general.show,
      """program matmul
        |  %0 = input "a" : i32{_X: k, _Y: n}
        |  %1 = input "b" : i32{_X: m, _Y: k}
        |  %2 = pivot %0 _X <-> _Z : i32{_Y: n, _Z: k}
        |  %3 = broadcast %2 to {_X: m} : i32{_X: m, _Y: n, _Z: k}
        |  %4 = pivot %1 _Y <-> _Z : i32{_X: m, _Z: k}
        |  %5 = broadcast %4 to {_Y: n} : i32{_X: m, _Y: n, _Z: k}
        |  %6 = join %3, %5 along _W : i32{_X: m, _Y: n, _Z: k, _W: 2}
        |  %7 = reduce %6 over _W with product : i32{_X: m, _Y: n, _Z: k}
        |  %8 = reduce %7 over _Z with sum : i32{_X: m, _Y: n}
        |  out "out0" = %8""".stripMargin
    )

  cpuTest("explain: only the product and the sum are new tensors"):
    executor.use(_.compile(general, Sizing(K := 4, M := 2, N := 3))).map { c =>
      val nodes = c.explain.linesIterator.filter(_.contains(" = ")).filterNot(_.contains(" = input ")).toList
      def note(op: String) = nodes.filter(_.contains(s" = $op "))
      assertEquals(note("pivot").size, 2)
      assertEquals(note("broadcast").size, 2)
      assertEquals(note("join").size, 1)
      assertEquals(note("reduce").size, 2)
      (note("pivot") ++ note("broadcast") ++ note("join")).foreach(l => assert(l.endsWith("no memory"), l))
      note("reduce").foreach(l => assert(l.contains("new tensor per run"), l))
    }

end MatmulSuite

/** The matmul tests on the CPU executor. */
class MatmulSpec extends MatmulSuite(CpuExecutor.resource[IO], bothWays = true)

