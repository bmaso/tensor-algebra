package bmaso.tensoralg.examples.reaction

import bmaso.tensoralg.*
import bmaso.tensoralg.examples.harness.FlatJson
import bmaso.tensoralg.pjrt.{NeedsPlugin, PjrtTesting}
import cats.effect.{IO, Resource}
import cats.syntax.all.*
import munit.CatsEffectSuite

import scala.concurrent.duration.*

/** The variants of the step on an executor: what each changes, against the full step and the
  * plain model, and a tiny benchmark run of every scenario and variant. */
abstract class ReactionVariantsSuite(executor: Resource[IO, Executor[IO]]) extends CatsEffectSuite:

  override val munitIOTimeout = 10.minutes

  def after(model: ReactionModel, variant: String, u0: Array[Float], v0: Array[Float], steps: Int): IO[(Array[Float], Array[Float])] =
    executor.use(_.compileLoop(ReactionVariants.loop(variant, model), Sizing.empty).flatMap { c =>
      (HostTensor.fromArray[IO, F32](model.grid)(u0), HostTensor.fromArray[IO, F32](model.grid)(v0), HostTensor.fromArray[IO, I32](Shape.scalar)(Array(0)))
        .tupled
        .use(s0 => c.stream(s0, steps, Some(steps.toLong)).map(s => (s.state._1.toArray, s.state._2.toArray)).compile.lastOrError)
    })

  val model    = ReactionModel(Scenarios.coral(64))
  val (u0, v0) = model.scenario.start.arrays(64, 64)

  test("u's map alone and v's map alone each change only their own field, as the full step does"):
    (after(model, "full", u0, v0, 1), after(model, "only-u", u0, v0, 1), after(model, "only-v", u0, v0, 1)).tupled.map {
      case ((fu, fv), (ou, ov), (pu, pv)) =>
      assert(ou.sameElements(fu) && ov.sameElements(v0), "only-u")
      assert(pv.sameElements(fv) && pu.sameElements(u0), "only-v")
      assert(!fu.sameElements(u0) && !fv.sameElements(v0), "the full step changed nothing")
    }

  test("the step as one map with two results is exactly the full step, for every scenario"):
    Scenarios.names.traverse_ { name =>
      val m      = ReactionModel(Scenarios.named(name, 64))
      val (u, v) = m.scenario.start.arrays(64, 64)
      (after(m, "full", u, v, 20), after(m, "one-map", u, v, 20)).tupled.map {
        case ((fu, fv), (ou, ov)) => assert(ou.sameElements(fu) && ov.sameElements(fv), name)
      }
    }

  test("diffusion alone, wrapping around, is the full step with no reaction"):
    val inert = ReactionModel(model.scenario.copy(reaction = Reaction.Inert))
    (after(model, "diffusion-wrapped", u0, v0, 20), after(inert, "full", u0, v0, 20)).tupled.map {
      case ((wu, wv), (iu, iv)) => assert(wu.sameElements(iu) && wv.sameElements(iv))
    }

  test("diffusion alone, with 0 beyond the edges, matches the plain model with zero edges"):
    // a patch at the edge, so that the edges matter
    val (u, v) = Start.Patches(seed = 3, perArea = 1024, side = 8, noise = 0).arrays(64, 64)
    after(model, "diffusion-filled", u, v, 20).map { (gu, gv) =>
      val (eu, ev) = ReferenceReaction.diffuseFilled(model.medium, u.map(_.toDouble), v.map(_.toDouble), 20)
      val worst = gu.indices.map(i => math.max(math.abs(gu(i) - eu(i)), math.abs(gv(i) - ev(i)))).max
      assert(worst <= 1e-5, s"largest difference $worst")
      // the edges lose amounts to the 0 beyond them, where wrapping keeps them
      assert(gu.map(_.toDouble).sum < u.map(_.toDouble).sum - 1)
    }

  test("a tiny benchmark run of every scenario and variant writes a complete record"):
    val runs = Scenarios.names.map(s => ReactionBench.Options(scenario = Some(s), size = 64, warmup = 1, steps = 2)) ++
      ReactionVariants.names.map(v => ReactionBench.Options(variant = Some(v), size = 64, warmup = 1, steps = 2))
    runs.traverse_ { o =>
      executor.use(ReactionBench.bench(_, o)).map { r =>
        val fields = FlatJson.read(ReactionBench.json(o, r))
        for k <- List("compile_ms", "steady_ms_per_step", "cells_per_second", "nominal_gb_per_second") ++
            ReactionBench.StatisticKeys ++ ReactionBench.StatisticKeys.map("start_" + _)
        do assert(fields.get(k).flatten.flatMap(_.toDoubleOption).isDefined, s"${o.program}: no $k")
        assertEquals(fields("program"), Some(o.program))
      }
    }

  test("the variants run from the uniform state, which stays physical, where v's map alone from coral's patches doesn't"):
    val o = ReactionBench.Options(variant = Some("only-v"), size = 64, warmup = 1, steps = 300)
    executor.use(ReactionBench.bench(_, o)).map { r =>
      assertEquals(r.start, List(1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0))
      assert(r.statistics.forall(x => !x.isNaN && !x.isInfinite) && r.statistics(7) <= 1.0, r.statistics.toString)
    } *> after(model, "only-v", u0, v0, 300).map { (_, v) =>
      assert(v.exists(x => x.isNaN || x.isInfinite || x > 1f), s"v's largest ${v.max}")
    }

end ReactionVariantsSuite

class ReactionVariantsSpec     extends ReactionVariantsSuite(CpuExecutor.resource[IO])
class PjrtReactionVariantsSpec extends ReactionVariantsSuite(PjrtTesting.executor) with NeedsPlugin

/** `ReactionBench`'s options and its JSON, without an executor. */
class ReactionBenchSpec extends munit.FunSuite:

  test("the options: defaults, and what's wrong"):
    val o = ReactionBench.parse(List("--scenario", "spirals")).toOption.get
    assertEquals((o.size, o.executor, o.warmup, o.steps, o.program), (2048, "cpu", 10, 100, "spirals"))
    assertEquals(ReactionBench.parse(List("--variant", "only-u")).map(_.program), Right("variant-only-u"))
    assertEquals(ReactionBench.parse(Nil), Left("give one of --scenario and --variant"))
    assertEquals(ReactionBench.parse(List("--scenario", "coral", "--variant", "full")), Left("give one of --scenario and --variant"))
    assertEquals(ReactionBench.parse(List("--variant", "half")),
      Left("--variant must be one of full, only-u, only-v, diffusion-wrapped, diffusion-filled, one-map, got half"))
    assertEquals(ReactionBench.parse(List("--scenario", "coral", "--size", "8")), Left("--size needs a whole number of at least 64, got \"8\""))
    assertEquals(ReactionBench.parse(List("--scenario", "coral", "--steps")), Left("--steps needs a value"))
    assertEquals(ReactionBench.parse(List("--variant", "full", "--executor", "pjrt", "--lowering", "gpu")).map(_.lowering), Right(Some("gpu")))
    assertEquals(ReactionBench.parse(List("--variant", "full", "--lowering", "gpu")), Left("--lowering needs --executor pjrt"))
    assertEquals(ReactionBench.parse(List("--variant", "full", "--executor", "pjrt", "--lowering", "npu")),
      Left("--lowering must be one of cpu, gpu, tpu, got npu"))

  test("the JSON of a known result"):
    val o = ReactionBench.Options(variant = Some("only-v"), size = 1000, executor = "pjrt", warmup = 2, steps = 10)
    val r = ReactionBench.Result(1.second, 20.millis, 100.millis, List.tabulate(8)(_ * 0.5), List.tabulate(8)(_ * 0.25), "PJRT executor (cuda, NVIDIA L4, lowering gpu)")
    val f = FlatJson.read(ReactionBench.json(o, r))
    assertEquals((f("device_kind"), f("lowering")), (Some("NVIDIA L4"), Some("gpu")))
    assertEquals(f("program"), Some("variant-only-v"))
    assertEquals(f("steady_ms_per_step").flatMap(_.toDoubleOption), Some(10.0))
    assertEquals(f("cells_per_second").flatMap(_.toDoubleOption), Some(1e8))
    assertEquals(f("nominal_gb_per_second").flatMap(_.toDoubleOption), Some(1.2))
    assertEquals(f("v_max").flatMap(_.toDoubleOption), Some(1.75))
    assertEquals(f("start_u_variance").flatMap(_.toDoubleOption), Some(0.5))

end ReactionBenchSpec
