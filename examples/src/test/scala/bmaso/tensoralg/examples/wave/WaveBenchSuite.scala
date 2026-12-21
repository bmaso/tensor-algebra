package bmaso.tensoralg.examples.wave

import bmaso.tensoralg.*
import bmaso.tensoralg.examples.harness.{FlatJson, WaveEntry}
import bmaso.tensoralg.pjrt.{NeedsPlugin, PjrtTesting}
import cats.effect.{IO, Resource}
import cats.syntax.all.*
import munit.CatsEffectSuite

import scala.concurrent.duration.*

/** [[WaveBench]] on an executor: a warm-up and a timed run end where one run of all the steps
  * would, and the three stencils agree. On the CPU executor, also its options and JSON. */
abstract class WaveBenchSuite(executor: Resource[IO, Executor[IO]], cpu: Boolean = false) extends CatsEffectSuite:

  override val munitIOTimeout = 10.minutes

  private def entry(s: WaveBench.Statistics) = WaveEntry.Statistics(s.energy, s.total, s.peak)

  test("the warm-up and the timed run end where one run of all their steps does"):
    val o = WaveBench.Options(scenario = Some("double-slit"), size = 64, warmup = 3, steps = 37)
    val model = WaveModel(Scenarios.named("double-slit", 64))
    val zeros = Array.fill(64 * 64)(0f)
    executor.use { ex =>
      for
        bench <- WaveBench.bench(ex, o)
        loop  <- ex.compileLoop(model.loop, Sizing.empty)
        stats <- ex.compile(model.statistics, Sizing.empty)
        whole <- (HostTensor.fromArray[IO, F32](model.grid)(zeros), HostTensor.fromArray[IO, F32](model.grid)(zeros), HostTensor.fromArray[IO, I32](Shape.scalar)(Array(0)))
                   .tupled
                   .use { s0 =>
                     loop.stream(s0, 40, Some(40)).evalMap { s =>
                       if !s.last then IO.pure(None)
                       else stats.run((s.state._1, s.state._2)).use((e, t, p) => IO(Some(WaveBench.Statistics(e.toArray.head, t.toArray.head, p.toArray.head))))
                     }.unNone.compile.lastOrError
                   }
      yield
        assert(whole.peak > 0)
        assertEquals(WaveEntry.disagreements(entry(bench.statistics), entry(whole)), Nil)
        assert(math.abs(bench.statistics.energy - whole.energy) <= 1e-9 * whole.energy, s"${bench.statistics} against $whole")
        assert(bench.compile > Duration.Zero && bench.steady > Duration.Zero)
    }

  test("the three stencils agree, and their ring keeps its energy"):
    executor.use { ex =>
      Stencils.names.traverse(s => WaveBench.bench(ex, WaveBench.Options(stencil = Some(s), size = 128, warmup = 1, steps = 60))).map { results =>
        val block = results.head.statistics
        assert(block.peak > 0.05 && block.peak < 1, s"$block")
        results.tail.foreach(r => assertEquals(WaveEntry.disagreements(entry(r.statistics), entry(block)), Nil))
      }
    }

  if cpu then
    test("WaveBench's options"):
      assertEquals(
        WaveBench.parse(List("--stencil", "reduced", "--size", "512", "--executor", "pjrt", "--warmup", "2", "--steps", "9")).map(o =>
          (o.program, o.size, o.executor, o.warmup, o.steps)
        ),
        Right(("stencil-reduced", 512, "pjrt", 2, 9))
      )
      assertEquals(WaveBench.parse(List("--scenario", "raindrops")).map(_.program), Right("raindrops"))
      assertEquals(WaveBench.parse(Nil), Left("give one of --scenario and --stencil"))
      assertEquals(WaveBench.parse(List("--scenario", "raindrops", "--stencil", "block")), Left("give one of --scenario and --stencil"))
      assertEquals(WaveBench.parse(List("--stencil", "fast")), Left("--stencil must be one of block, ten-operands, reduced, got fast"))
      assertEquals(WaveBench.parse(List("--scenario", "raindrops", "--steps", "0")), Left("--steps needs a whole number of at least 1, got \"0\""))

    test("WaveBench's JSON: the times per step, the rates and the statistics"):
      val o = WaveBench.Options(scenario = Some("raindrops"), size = 1000, warmup = 2, steps = 10)
      val r = WaveBench.Result(5.millis, 40.millis, 100.millis, WaveBench.Statistics(1.5, -2.0, 0.25), "CPU executor")
      val f = FlatJson.read(WaveBench.json(o, r)).collect { case (k, Some(v)) => k -> v }
      assertEquals(f("program"), "raindrops")
      assertEqualsDouble(f("steady_ms_per_step").toDouble, 10.0, 1e-9)
      assertEqualsDouble(f("warmup_ms_per_step").toDouble, 20.0, 1e-9)
      assertEqualsDouble(f("cells_per_second").toDouble, 1e8, 1e-3)
      assertEqualsDouble(f("nominal_gb_per_second").toDouble, 1.2, 1e-9)
      assertEquals((f("energy").toDouble, f("total").toDouble, f("peak").toDouble), (1.5, -2.0, 0.25))

end WaveBenchSuite

class WaveBenchSpec extends WaveBenchSuite(CpuExecutor.resource[IO], cpu = true)

class PjrtWaveBenchSpec extends WaveBenchSuite(PjrtTesting.executor) with NeedsPlugin
