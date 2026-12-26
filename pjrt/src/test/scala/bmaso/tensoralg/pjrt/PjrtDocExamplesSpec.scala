package bmaso.tensoralg.pjrt

import cats.effect.{IO, Resource}
import munit.CatsEffectSuite

import bmaso.tensoralg.*

/** The examples in README.md and docs/guide.md that run on the PJRT executor, computed on the
  * plugin `TENSORALG_PJRT_PLUGIN` names and checked against their stated results. Each test is
  * named after where its example is, so a failure points at the text to fix. Skipped without a
  * plugin, like the other PJRT suites. */
class PjrtDocExamplesSpec extends CatsEffectSuite with NeedsPlugin:

  private val N     = Size("n")
  private val cells = Input[U8]("cells", ShapeExpr(_X := N))
  private val pairs = Program("pairs")(cells)(c => c.join(_Z, c.translate(Offset(_X := 1))).reduce(_Z)(Sum))

  private def pairsOn(executor: Resource[IO, Executor[IO]]): IO[List[Int]] =
    executor.use { ex =>
      ex.compile(pairs, Sizing(N := 4)).flatMap { compiled =>
        HostTensor.fromArray[IO, U8](Shape(_X := 4))(Array(1, 2, 3, 4)).use { in =>
          compiled.run(in).use(out => IO(out.toArray.toList))
        }
      }
    }

  test("README.md › Quick start, on the PJRT executor"):
    pairsOn(PjrtExecutor.fromEnvironment[IO]).map(assertEquals(_, List(1, 3, 5, 7)))

  test("guide.md › The same program on either executor"):
    for
      cpu  <- pairsOn(CpuExecutor.resource[IO])
      pjrt <- pairsOn(PjrtExecutor.fromEnvironment[IO])
    yield
      assertEquals(cpu, List(1, 3, 5, 7))
      assertEquals(pjrt, List(1, 3, 5, 7))

  test("guide.md › How it differs from the CPU executor: explain"):
    PjrtExecutor.fromEnvironment[IO].use(_.compile(pairs, Sizing(N := 4))).map { compiled =>
      val lines = compiled.explain.linesIterator.toList
      assert(lines.head.startsWith("compiled pairs for n = 4, on PJRT ("), lines.head)
      if PjrtTesting.platform == "cpu" then assertEquals(lines.head, "compiled pairs for n = 4, on PJRT (cpu, lowering cpu)")
      assertEquals(
        lines.last.trim,
        "device memory per run: 4 B for inputs, 0 B for constants, 4 B for outputs; XLA decides how intermediates are stored"
      )
    }

  test("guide.md › Creating one: a missing variable"):
    val e = intercept[IllegalStateException](Plugin.pathFrom(None))
    assert(e.getMessage.startsWith("TENSORALG_PJRT_PLUGIN is not set"), e.getMessage)

  private def valuesOf[E](e: Expr[E]): IO[List[Any]] =
    PjrtExecutor.fromEnvironment[IO].use(_.compile(Program("p")(EmptyTuple)(_ => e), Sizing.empty).flatMap { c =>
      c.run(EmptyTuple).use(out => IO(out.toArray(using e.elemType).toList))
    })

  test("operations.md › map, on the PJRT executor"):
    val v4   = Shape(_X := 4)
    val u    = Const.fromArray[F32](v4)(Array(1f, 2f, 3f, 4f))
    val prev = Const.fromArray[F32](v4)(Array(0f, 2f, 4f, 8f))
    val lap  = Const.fromArray[F32](v4)(Array(4f, 0f, -4f, 8f))
    val x    = Const.fromArray[I32](Shape(_X := 6))(Array(-3, -1, 0, 1, 5, 9))
    val vs   = Const.fromArray[F32](Shape(_X := 3))(Array(1f, 2f, 3f))
    val t    = Const.scalar[F32](0.5f)
    for
      a <- valuesOf(map(u, prev, lap)((u, p, l) => u * 2.0 - p + l * 0.25))
      b <- valuesOf(map(x)(a => (a > 0 && a < 6).select(a, -100)))
      c <- valuesOf(map(x)(a => a / 2 + a % 2))
      d <- valuesOf(map(vs, t)((x, t) => x + t))
    yield
      assertEquals(a, List(3f, 2f, 1f, 2f))
      assertEquals(b, List(-100, -100, -100, 1, 5, -100))
      assertEquals(c, List(-2, -1, 0, 1, 3, 5))
      assertEquals(d, List(1.5f, 2.5f, 3.5f))

  test("guide.md › Element-wise formulas with map, on the PJRT executor"):
    val counts = Const.fromArray[U8](Shape(_X := 3))(Array(0, 2, 8))
    val field  = Const.fromArray[F32](Shape(_X := 4))(Array(1f, 2f, 3f, 4f))
    val mask   = Const.fromArray[Bool](Shape(_X := 4))(Array(true, false, true, false))
    for
      a <- valuesOf(map(counts)(n => n.cast[F32] / 8))
      b <- valuesOf(map(field, mask)((x, m) => m.select(x * 10, 0)))
    yield
      assertEquals(a, List(0f, 0.25f, 1f))
      assertEquals(b, List(10f, 0f, 30f, 0f))

  BlockDocExamples.all.foreach { (name, e, expected) =>
    test(s"$name, on the PJRT executor"):
      valuesOf(e.asInstanceOf[Expr[Any]]).map(vs => assert(BlockDocExamples.agrees(vs, expected), s"got $vs, expected $expected"))
  }

end PjrtDocExamplesSpec
