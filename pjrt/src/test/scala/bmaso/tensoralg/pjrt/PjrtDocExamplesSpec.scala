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
      if PjrtTesting.platform == "cpu" then assertEquals(lines.head, "compiled pairs for n = 4, on PJRT (cpu)")
      assertEquals(
        lines.last.trim,
        "device memory per run: 4 B for inputs, 0 B for constants, 4 B for outputs; XLA decides how intermediates are stored"
      )
    }

  test("guide.md › Creating one: a missing variable"):
    val e = intercept[IllegalStateException](Plugin.pathFrom(None))
    assert(e.getMessage.startsWith("TENSORALG_PJRT_PLUGIN is not set"), e.getMessage)

end PjrtDocExamplesSpec
