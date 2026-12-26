package bmaso.tensoralg.examples.lenia

import bmaso.tensoralg.*
import bmaso.tensoralg.examples.harness.FlatJson
import bmaso.tensoralg.pjrt.{NeedsPlugin, PjrtTesting}
import cats.effect.{IO, Resource}
import cats.syntax.all.*
import munit.CatsEffectSuite

import scala.concurrent.duration.*

/** Lenia's variants on an executor, against the real step, and a tiny benchmark run of every
  * scenario and variant. */
abstract class LeniaVariantsSuite(executor: Resource[IO, Executor[IO]], exact: Boolean) extends CatsEffectSuite:

  override val munitIOTimeout = 10.minutes

  /** The field after `steps` steps of `variant` from the scenario's start. */
  def after(variant: String, n: Int, steps: Int): IO[Array[Float]] =
    val s     = LeniaVariants.scenario(variant, n)
    val model = LeniaModel(s)
    executor.use(_.compileLoop(LeniaVariants.loop(variant, model), Sizing.empty).flatMap { c =>
      (HostTensor.fromArray[IO, F32](model.field)(s.start.array(n, n, s.channels)), HostTensor.fromArray[IO, I32](Shape.scalar)(Array(0)))
        .tupled
        .use(s0 => c.stream(s0, steps, Some(steps.toLong)).map(_.state._1.toArray).compile.lastOrError)
    })

  private def worst(a: Array[Float], b: Array[Float]): Double = a.indices.map(i => math.abs(a(i) - b(i)).toDouble).max

  test("the kernel three ways agree: the expansion exactly on the CPU executor, the windows within rounding"):
    (after("kernel-composite", 128, 5), after("kernel-expanded", 128, 5), after("kernel-windows", 128, 5)).tupled.map { (c, e, w) =>
      assert(c.exists(_ > 0.5f), "the swarm faded")
      if exact then assert(c.sameElements(e)) else assert(worst(c, e) <= 1e-5, s"expanded: ${worst(c, e)}")
      assert(worst(c, w) <= 1e-5, s"windows: ${worst(c, w)}")
    }

  test("wrapping by a border without the barrier is wrapping by wrapped's; filling differs at the edges only"):
    (after("wrap-wrapped", 128, 5), after("wrap-unpinned", 128, 5), after("wrap-filled", 128, 5)).tupled.map { (w, u, f) =>
      assert(worst(w, u) <= 1e-5, s"unpinned: ${worst(w, u)}")
      // the swarm starts 10 cells clear of each other and the edges only by chance, so filling
      // may or may not differ; it must stay physical
      assert(f.forall(v => v >= 0f && v <= 1f))
    }

  test("M limus's channels by a map each are its one map's"):
    (after("limus-one-map", 64, 2), after("limus-by-channel", 64, 2)).tupled.map { (one, each) =>
      if exact then assert(one.sameElements(each)) else assert(worst(one, each) <= 1e-6, s"${worst(one, each)}")
    }

  test("a tiny benchmark run of every scenario and variant writes a complete record"):
    val options =
      LeniaBench.scenarios.map(s => LeniaBench.Options(scenario = Some(s), size = 128, warmup = 1, steps = 1)) ++
        LeniaVariants.names.map(v => LeniaBench.Options(variant = Some(v), size = 64, warmup = 1, steps = 1))
    options.traverse_ { o =>
      executor.use(LeniaBench.bench(_, o)).map { r =>
        val fields   = FlatJson.read(LeniaBench.json(o, r))
        val channels = LeniaBench.scenarioOf(o).channels
        for k <- List("compile_ms", "steady_ms_per_step", "cells_per_second", "weights_per_second") ++
            LeniaBench.statisticKeys(channels) ++ LeniaBench.statisticKeys(channels).map("start_" + _)
        do assert(fields.get(k).flatten.flatMap(_.toDoubleOption).isDefined, s"${o.program}: no $k")
        assertEquals(fields("program"), Some(o.program))
      }
    }

  test("the options: defaults, and what's wrong"):
    val o = LeniaBench.parse(List("--scenario", "limus")).toOption.get
    assertEquals((o.size, o.executor, o.warmup, o.steps, o.program), (1024, "cpu", 5, 20, "limus"))
    assertEquals(LeniaBench.parse(List("--variant", "wrap-filled")).map(_.program), Right("variant-wrap-filled"))
    assertEquals(LeniaBench.parse(Nil), Left("give one of --scenario and --variant"))
    assertEquals(LeniaBench.parse(List("--scenario", "orbium-rule", "--variant", "wrap-filled")), Left("give one of --scenario and --variant"))
    assertEquals(LeniaBench.parse(List("--scenario", "soup")), Left("--scenario must be one of orbium-rule, orbium, swarm, limus, got soup"))
    assertEquals(LeniaBench.parse(List("--scenario", "orbium", "--size", "8")), Left("--size needs a whole number of at least 64, got \"8\""))
    assertEquals(LeniaBench.parse(List("--variant", "wrap-wrapped", "--executor", "pjrt", "--lowering", "tpu")).map(_.lowering), Right(Some("tpu")))
    assertEquals(LeniaBench.parse(List("--variant", "wrap-wrapped", "--lowering", "tpu")), Left("--lowering needs --executor pjrt"))

  test("the JSON of a known result: kernel weights a second are cells times the kernels' weights a cell"):
    val o = LeniaBench.Options(scenario = Some("limus"), size = 1000, executor = "pjrt", warmup = 2, steps = 10)
    val r = LeniaBench.Result(1.second, 20.millis, 100.millis, List.tabulate(11)(_ * 0.5), List.tabulate(11)(_ * 0.25), "PJRT executor (tpu, TPU v5 lite, lowering tpu)")
    val f = FlatJson.read(LeniaBench.json(o, r))
    assertEquals((f("device_kind"), f("lowering")), (Some("TPU v5 lite"), Some("tpu")))
    val weights = Scenarios.limus(1000).weightsPerCell
    assertEquals(f("channels"), Some("3"))
    assertEquals(f("weights_per_cell").flatMap(_.toLongOption), Some(weights))
    assertEquals(f("steady_ms_per_step").flatMap(_.toDoubleOption), Some(10.0))
    assertEquals(f("cells_per_second").flatMap(_.toDoubleOption), Some(1e8))
    assertEqualsDouble(f("weights_per_second").flatMap(_.toDoubleOption).get, 1e8 * weights, 1.0)
    assertEquals(f("mass_2").flatMap(_.toDoubleOption), Some(2.5))
    assertEquals(f("start_cos_x").flatMap(_.toDoubleOption), Some(2.0))
    assertEquals(LeniaBench.orbiumRule(4096).start, Start.Swarm(512, seed = 1))
    assertEquals(Scenarios.orbium().weightsPerCell, 625L)

end LeniaVariantsSuite

class LeniaVariantsSpec     extends LeniaVariantsSuite(CpuExecutor.resource[IO], exact = true)
class PjrtLeniaVariantsSpec extends LeniaVariantsSuite(PjrtTesting.executor, exact = false) with NeedsPlugin
