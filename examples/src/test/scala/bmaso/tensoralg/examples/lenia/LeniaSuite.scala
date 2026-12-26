package bmaso.tensoralg.examples.lenia

import bmaso.tensoralg.*
import bmaso.tensoralg.examples.video.{Png, VideoTesting}
import bmaso.tensoralg.pjrt.{Lowering, NeedsPlugin, PjrtTesting}
import cats.effect.{IO, Resource}
import cats.syntax.all.*
import munit.CatsEffectSuite

import java.nio.file.Files

/** The Lenia example's programs on an executor: against the plain model, and what Orbium must
  * do: keep its mass, and glide steadily. `tolerance` is how far its field may be from the CPU
  * executor's after 50 steps, which Lenia's growth amplifies from rounding. */
abstract class LeniaSuite(executor: Resource[IO, Executor[IO]], tolerance: Double = 1e-4) extends CatsEffectSuite:

  override val munitIOTimeout = scala.concurrent.duration.Duration(10, "min")

  /** The field at the start and after each `every` steps, `times` times, from `a0`, with its
    * statistics. */
  def run(model: LeniaModel, a0: Array[Float], every: Int, times: Int): IO[List[(Array[Float], Array[Double])]] =
    executor.use { ex =>
      (ex.compileLoop(model.loop, Sizing.empty), ex.compile(model.statistics, Sizing.empty)).tupled.flatMap { (loop, stats) =>
        (HostTensor.fromArray[IO, F32](model.field)(a0), HostTensor.fromArray[IO, I32](Shape.scalar)(Array(0))).tupled.use { s0 =>
          loop.stream(s0, every, Some(every.toLong * times))
            .evalMap(s => stats.run(s.state._1).use(t => IO((s.state._1.toArray, t.toArray))))
            .compile
            .toList
        }
      }
    }

  test("Orbium on a 64 × 64 torus, 20 steps, matches the plain model"):
    val s  = Scenarios.orbium(64)
    val a0 = s.start.array(64, 64)
    run(LeniaModel(s), a0, 20, 1).map { results =>
      val got      = results.last._1
      val expected = ReferenceLenia.run(s, a0.map(_.toDouble), 64, 20)
      val worst    = got.indices.map(i => math.abs(got(i) - expected(i))).max
      assert(worst <= 1e-4, s"largest difference $worst")
      assert(got.exists(_ > 0.5f), "Orbium faded")
    }

  test("an empty grid stays empty"):
    val s = Scenarios.orbium(64).copy(start = Start.Empty)
    run(LeniaModel(s), s.start.array(64, 64), 10, 1).map(r => assert(r.last._1.forall(_ == 0f)))

  test("Orbium over 1,000 steps on a 128 × 128 torus keeps its mass and glides steadily"):
    val n = 128
    val s = Scenarios.orbium(n)
    run(LeniaModel(s), s.start.array(n, n), 100, 10).map { results =>
      // the stream's first snapshot is the start; from step 100 on, it has settled from its encoded start
      val stats   = results.map(_._2).drop(2)
      val masses  = stats.map(_(0))
      val centres = stats.map(LeniaModel.centre(_, n))
      val moves   = centres.zip(centres.tail).map((a, b) => LeniaModel.travel(a, b, n))
      val speeds  = moves.map((dx, dy) => math.hypot(dx, dy))
      assert(masses.forall(m => math.abs(m - masses.head) <= 0.05 * masses.head), s"masses $masses")
      assert(speeds.forall(v => math.abs(v - speeds.head) <= 0.1 * speeds.head), s"distances per 100 steps $speeds")
      assert(speeds.sum >= 10, s"it moved ${speeds.sum} cells")
      val headings = moves.map((dx, dy) => math.atan2(dy, dx))
      assert(headings.forall(h => math.abs(h - headings.head) <= 0.1), s"headings $headings")
    }

  test("the executor agrees with the CPU executor over 50 steps"):
    val s  = Scenarios.orbium(64)
    val a0 = s.start.array(64, 64)
    val cpu = CpuExecutor.resource[IO].use(_.compileLoop(LeniaModel(s).loop, Sizing.empty).flatMap { c =>
      (HostTensor.fromArray[IO, F32](LeniaModel(s).field)(a0), HostTensor.fromArray[IO, I32](Shape.scalar)(Array(0))).tupled
        .use(s0 => c.stream(s0, 50, Some(50L)).map(_.state._1.toArray).compile.lastOrError)
    })
    (run(LeniaModel(s), a0, 50, 1), cpu).tupled.map { (here, there) =>
      val worst = here.last._1.indices.map(i => math.abs(here.last._1(i) - there(i))).max
      assert(worst <= tolerance, s"largest difference $worst")
    }

  /** The field after one step of `step`, a function of the field, from `a0`, on the executor. */
  def once(model: LeniaModel, a0: Array[Float])(step: Expr[F32] => Expr[F32]): IO[Array[Float]] =
    executor.use(_.compile(Program("step")(Input[F32]("a", model.field))(step), Sizing.empty).flatMap { c =>
      HostTensor.fromArray[IO, F32](model.field)(a0).use(a => c.run(a).use(t => IO(t.toArray)))
    })

  test("Orbium's step is exactly 3c.4's: one wrapping crossCorrelate and clip(a + G(u) · dt, 0, 1)"):
    val s     = Scenarios.orbium(64)
    val model = LeniaModel(s)
    val a0    = s.start.array(64, 64)
    val k     = s.rules.head.kernel.asConst
    (once(model, a0)(model.next), once(model, a0) { a =>
      map(a, a.crossCorrelate(k, wrap = true))((a, u) => (a + s.rules.head.growth(u) * s.dt).max(0.0).min(1.0))
    }).tupled.map((a, b) => assert(a.sameElements(b)))

  test("M limus on a 64 × 64 torus, 3 steps, matches the plain model"):
    val s  = Scenarios.limus(64)
    val a0 = s.start.array(64, 64, 3)
    run(LeniaModel(s), a0, 3, 1).map { results =>
      val got      = results.last._1
      val expected = ReferenceLenia.run(s, a0.map(_.toDouble), 64, 3)
      val worst    = got.indices.map(i => math.abs(got(i) - expected(i))).max
      assert(worst <= 1e-4, s"largest difference $worst")
    }

  test("M limus's step as one map writing three channels is a map per channel's"):
    val s     = Scenarios.limus(64)
    val model = LeniaModel(s)
    val a0    = s.start.array(64, 64, 3)
    (once(model, a0)(model.next), once(model, a0)(model.nextByChannel)).tupled.map { (one, each) =>
      val worst = one.indices.map(i => math.abs(one(i) - each(i))).max
      assert(worst <= 1e-6, s"largest difference $worst")
      if executor eq LeniaSuite.cpu then assert(one.sameElements(each))
    }

  test("M limus over 80 steps on a 128 × 128 torus keeps each channel's mass and travels"):
    val n = 128
    val s = Scenarios.limus(n)
    run(LeniaModel(s), s.start.array(n, n, 3), 20, 4).map { results =>
      // the first snapshot is the start; from step 20 on, it has settled
      val stats   = results.map(_._2).drop(1)
      for c <- 0 until 3 do
        val masses = stats.map(_(8 + c))
        assert(masses.forall(m => math.abs(m - masses.head) <= 0.05 * masses.head), s"channel $c's masses $masses")
      val centres = stats.map(LeniaModel.centre(_, n))
      val moved   = centres.zip(centres.tail).map((a, b) => LeniaModel.travel(a, b, n)).map((dx, dy) => math.hypot(dx, dy)).sum
      assert(moved >= 20, s"it moved $moved cells")
    }

  test("the swarm's start on the executor: every Orbium there, none overlapping"):
    val s = Scenarios.swarm(256)
    run(LeniaModel(s), s.start.array(256, 256), 1, 0).map { results =>
      assertEqualsDouble(results.head._2(0), Start.swarmCount(256) * 19600 / 255.0, 1e-3)
    }

  test("a 64 × 64 video of 10 frames at 2 pixels a cell, its still, and the kernel's"):
    assume(VideoTesting.run, "ffmpeg isn't installed")
    val dir = Files.createTempDirectory("lenia-video")
    val o = LeniaMain.Options(scenario = "orbium", size = Some(64), zoom = Some(2), seconds = 1, fps = 10,
      out = Some(dir.resolve("orbium.mp4")), stills = Some(dir))
    executor.use(LeniaMain.make(_, o, Scenarios.orbium(64))) *>
      IO.blocking(assertEquals(VideoTesting.probe(o.output), ("h264", 128, 128, "yuv420p", 10))) *>
      Png.read[IO](dir.resolve("lenia-orbium.png")).map((w, h, _) => assertEquals((w, h), (128, 128))) *>
      Png.read[IO](dir.resolve("lenia-orbium-kernel.png")).map((w, h, _) => assertEquals((w, h), (400, 400)))

  test("a 64 × 64 video of M limus, 5 frames, its channels mixed, and its sheet of 15 kernels"):
    assume(VideoTesting.run, "ffmpeg isn't installed")
    val dir = Files.createTempDirectory("lenia-video")
    val o = LeniaMain.Options(scenario = "limus", size = Some(64), zoom = Some(2), seconds = 1, fps = 5,
      out = Some(dir.resolve("limus.mp4")), stills = Some(dir))
    executor.use(LeniaMain.make(_, o, Scenarios.limus(64))) *>
      IO.blocking(assertEquals(VideoTesting.probe(o.output), ("h264", 128, 128, "yuv420p", 5))) *>
      Png.read[IO](dir.resolve("lenia-limus-kernel.png")).map((w, h, _) => assertEquals((w, h), (988, 596)))

end LeniaSuite

object LeniaSuite:
  val cpu: Resource[IO, Executor[IO]] = CpuExecutor.resource[IO]

  /** On PJRT: 1e-4 on the CPU plugin and GPUs, which agree within 1.6e-6, and 1e-3 on TPUs,
    * whose sums round differently and measured 1.36e-4 (3c.6). */
  val pjrtTolerance: Double = if PjrtTesting.platform == "tpu" then 1e-3 else 1e-4

class LeniaSpec     extends LeniaSuite(LeniaSuite.cpu)
class PjrtLeniaSpec extends LeniaSuite(PjrtTesting.executor, LeniaSuite.pjrtTolerance) with NeedsPlugin
class PjrtGpuLoweringLeniaSpec extends LeniaSuite(PjrtTesting.executor(Lowering.gpu), LeniaSuite.pjrtTolerance) with NeedsPlugin
