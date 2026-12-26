package bmaso.tensoralg.pjrt

import cats.effect.IO
import munit.CatsEffectSuite

import bmaso.tensoralg.*

class PjrtExecutorSpec extends CatsEffectSuite with NeedsPlugin:

  private val v5   = Shape(_X := 5)
  private val roll = Program("roll")(Input[U8]("x", v5))(JoinSuite.roll)

  test("the executor names its platform"):
    PjrtTesting.executor.use(ex => IO(assert(ex.toString.startsWith("PJRT executor ("), ex.toString)))

  test("the plugin's devices are listed, each with its kind and platform"):
    PjrtExecutor.devicesFromEnvironment[IO].map { devices =>
      assert(devices.nonEmpty, "no devices")
      assertEquals(devices.map(_.id).distinct.size, devices.size, devices)
      if PjrtTesting.platform == "cpu" then assertEquals(devices.map(d => (d.kind, d.platform)).distinct, List(("cpu", "cpu")))
    }

  test("an executor runs on the device chosen, by id or by kind"):
    PjrtExecutor.devicesFromEnvironment[IO].flatMap { devices =>
      val last = devices.last
      PjrtExecutor.fromEnvironmentWith[IO](device = PjrtDevice.withId(last.id)).use(ex =>
        IO(assert(ex.toString.contains(last.platform), ex.toString))
      ) *>
        PjrtExecutor.fromEnvironmentWith[IO](device = PjrtDevice.ofKind(last.kind)).use(_ => IO.unit)
    }

  test("choosing no device is an error that lists the devices there are"):
    PjrtExecutor.fromEnvironmentWith[IO](device = _ => false).use(_ => IO.unit).attempt.map {
      case Left(e: IllegalArgumentException) =>
        assert(e.getMessage.contains("no device"), e.getMessage)
        assert(e.getMessage.contains("device 0"), e.getMessage)
      case other => fail(s"expected an IllegalArgumentException, got $other")
    }

  test("the platform's lowering unless another is given, named in explain's header"):
    val p   = Program("w")(Input[F32]("g", Shape(_X := 4, _Y := 3)))(_.wrapped(Offset(_X := 1), Offset(_X := 1)))
    val own = Lowering.describe(Lowering.forPlatform(PjrtTesting.platform), PjrtTesting.platform)
    for
      chosen <- PjrtTesting.executor.use(_.compile(p, Sizing.empty).map(_.explain))
      gpu    <- PjrtTesting.executor(Lowering.gpu).use(_.compile(p, Sizing.empty).map(_.explain))
      cpu    <- PjrtTesting.executor(Lowering.cpu).use(_.compile(p, Sizing.empty).map(_.explain))
    yield
      assert(chosen.linesIterator.next().endsWith(s", lowering $own)"), chosen)
      assert(gpu.linesIterator.next().endsWith(", lowering gpu)"), gpu)
      assert(!gpu.contains("optimization_barrier"), gpu)
      assert(cpu.contains("optimization_barrier"), cpu)

  test("explain shows the sizes, the platform, the module and the device memory"):
    val H = Size("h")
    val p = Program("grow")(Input[U8]("v", ShapeExpr(_X := H)))(_.broadcast(_Y := 2))
    PjrtTesting.executor.use(_.compile(p, Sizing(H := 3))).map { c =>
      val lines = c.explain.linesIterator.toList
      assert(lines.head.startsWith("compiled grow for h = 3, on PJRT ("), lines.head)
      assert(lines.exists(_.contains("\"stablehlo.broadcast_in_dim\"")), c.explain)
      assertEquals(
        lines.last,
        "  device memory per run: 3 B for inputs, 0 B for constants, 6 B for outputs; XLA decides how intermediates are stored"
      )
    }

  test("explain shows a map's formula as StableHLO operations in the module"):
    val p = Program("m")(Input[F32]("x", Shape(_X := 3)))(x => map(x, Const.scalar[F32](1f))((a, b) => (a * 2.0 + b).sqrt))
    PjrtTesting.executor.use(_.compile(p, Sizing.empty)).map { c =>
      val text = c.explain
      assert(text.contains("\"stablehlo.broadcast_in_dim\""), text)
      assert(text.contains("\"stablehlo.multiply\""), text)
      assert(text.contains("\"stablehlo.add\""), text)
      assert(text.contains("\"stablehlo.sqrt\""), text)
    }

  test("run, runInto and runOnDevice agree"):
    PjrtTesting.executor.use { ex =>
      ex.compile(roll, Sizing.empty).flatMap { c =>
        HostTensor.fromArray[IO, U8](v5)(Array(1, 2, 3, 4, 5)).use { in =>
          for
            viaRun    <- c.run(in).use(out => IO(out.toArray.toList))
            viaInto   <- HostTensor.allocate[IO, U8](v5).use(out => c.runInto(in)(out) *> IO(out.toArray.toList))
            viaDevice <- ex.toDevice(in).use(d => c.runOnDevice(d).use(out => ex.toHost(out).use(h => IO(h.toArray.toList))))
          yield
            assertEquals(viaRun, List(4, 5, 1, 2, 3))
            assertEquals(viaInto, viaRun)
            assertEquals(viaDevice, viaRun)
        }
      }
    }

  test("a program whose output is its input returns the input unchanged"):
    val p = Program("same")(Input[I64]("v", Shape(_X := 3)))(x => x)
    PjrtTesting.executor.use { ex =>
      ex.compile(p, Sizing.empty).flatMap { c =>
        HostTensor.fromArray[IO, I64](Shape(_X := 3))(Array(-1L, 0L, Long.MaxValue)).use { in =>
          c.run(in).use(out => IO(assertEquals(out.toArray.toList, List(-1L, 0L, Long.MaxValue))))
        }
      }
    }

  test("runInto rejects an output that is also an input"):
    val p = Program("same")(Input[U8]("v", v5))(x => x.pivot(_X, _X))
    PjrtTesting.executor.use { ex =>
      ex.compile(p, Sizing.empty).flatMap { c =>
        HostTensor.fromArray[IO, U8](v5)(Array(1, 2, 3, 4, 5)).use { t =>
          interceptMessageIO[RunException]("output \"out0\" is also an input; outputs must be distinct from inputs")(
            c.runInto(t)(t)
          )
        }
      }
    }

  test("a device tensor can't be used after its executor is released"):
    PjrtTesting.executor.allocated.flatMap { (ex, releaseExecutor) =>
      HostTensor.fromArray[IO, U8](v5)(Array(1, 2, 3, 4, 5)).use { t =>
        ex.toDevice(t).allocated.flatMap { (d, releaseTensor) =>
          releaseExecutor *>
            interceptMessageIO[RunException]("the executor has already been released")(ex.toHost(d).use_) *>
            releaseTensor // skipped safely: the client is gone
        }
      }
    }

  test("1,000 runs, eight at a time"):
    PjrtTesting.executor.use { ex =>
      ex.compile(roll, Sizing.empty).flatMap { c =>
        IO.parTraverseN(8)((1 to 1000).toList) { k =>
          val values = Array.tabulate(5)(i => (k + i) % 256)
          HostTensor.fromArray[IO, U8](v5)(values).use(in => c.run(in).use(out => IO(out.toArray.toList)))
            .map(out => assertEquals(out, (values.drop(3) ++ values.take(3)).toList))
        }.void
      }
    }

  test("a compiled loop's explain shows its module: one while per chunk"):
    PjrtTesting.executor.use(_.compileLoop(LoopSuite.toTen, Sizing.empty)).map { c =>
      val lines = c.explain.linesIterator.toList
      assert(lines.head.startsWith("compiled loop counter, on PJRT ("), lines.head)
      assert(lines.head.endsWith("each chunk of iterations between snapshots runs as one execution of @main"), lines.head)
      assert(lines.exists(_.contains("\"stablehlo.while\"")), c.explain)
      assert(lines.exists(_.contains("func.func private @condition")), c.explain)
    }

end PjrtExecutorSpec
