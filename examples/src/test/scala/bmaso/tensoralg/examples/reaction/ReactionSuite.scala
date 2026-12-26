package bmaso.tensoralg.examples.reaction

import bmaso.tensoralg.*
import bmaso.tensoralg.pjrt.{Lowering, NeedsPlugin, PjrtTesting}
import cats.effect.{IO, Resource}
import cats.syntax.all.*
import munit.CatsEffectSuite

/** The reaction–diffusion example's programs on an executor: against the plain model, and
  * against what diffusion and the reactions must do. */
abstract class ReactionSuite(executor: Resource[IO, Executor[IO]]) extends CatsEffectSuite:

  override val munitIOTimeout = scala.concurrent.duration.Duration(10, "min")

  /** The two fields `steps` steps after `(u0, v0)`, on the executor. */
  def simulate(model: ReactionModel, u0: Array[Float], v0: Array[Float], steps: Int): IO[(Array[Float], Array[Float])] =
    executor.use(_.compileLoop(model.loop, Sizing.empty).flatMap { c =>
      (HostTensor.fromArray[IO, F32](model.grid)(u0), HostTensor.fromArray[IO, F32](model.grid)(v0), HostTensor.fromArray[IO, I32](Shape.scalar)(Array(0)))
        .tupled
        .use(s0 => c.stream(s0, steps, Some(steps.toLong)).map(s => (s.state._1.toArray, s.state._2.toArray)).compile.lastOrError)
    })

  /** The statistics of `(u, v)`, on the executor. */
  def statistics(model: ReactionModel, u: Array[Float], v: Array[Float]): IO[Array[Double]] =
    executor.use(_.compile(model.statistics, Sizing.empty).flatMap { c =>
      (HostTensor.fromArray[IO, F32](model.grid)(u), HostTensor.fromArray[IO, F32](model.grid)(v)).tupled.use { ins =>
        c.run(ins).use(s => IO(s.toArray))
      }
    })

  def coral(n: Int): Scenario = Scenarios.coral(n)

  def withReaction(s: Scenario, r: Reaction, start: Start): Scenario = s.copy(reaction = r, start = start)

  test("the coral scenario at 64 × 64, 40 steps, matches the plain model"):
    val s        = coral(64)
    val (u0, v0) = s.start.arrays(64, 64)
    simulate(ReactionModel(s), u0, v0, 40).map { (u, v) =>
      val (eu, ev) = ReferenceReaction.run(s, u0.map(_.toDouble), v0.map(_.toDouble), 40)
      val worst = u.indices.map(i => math.max(math.abs(u(i) - eu(i)), math.abs(v(i) - ev(i)))).max
      val moved = u0.indices.map(i => math.abs(eu(i) - u0(i))).max
      assert(moved > 0.01, s"nothing moved: $moved")
      assert(worst <= 1e-5, s"largest difference $worst")
    }

  test("the plain model's statistics, and the programs', agree"):
    val s        = coral(64)
    val (u0, v0) = s.start.arrays(64, 64)
    simulate(ReactionModel(s), u0, v0, 40).flatMap { (u, v) =>
      statistics(ReactionModel(s), u, v).map { got =>
        val expected = ReferenceReaction.statistics(u.map(_.toDouble), v.map(_.toDouble))
        assertEquals(got.length, 8)
        got.indices.foreach { k =>
          assert(math.abs(got(k) - expected(k)) <= 1e-12 * math.max(1.0, math.abs(expected(k))),
            s"${ReactionModel.StatisticNames(k)}: ${got(k)}, expected ${expected(k)}")
        }
      }
    }

  test("diffusion alone, on the torus, keeps each field's total"):
    val s        = withReaction(coral(64), Reaction.Inert, Start.Patches(seed = 7, perArea = 512, side = 6))
    val (u0, v0) = s.start.arrays(64, 64)
    simulate(ReactionModel(s), u0, v0, 200).map { (u, v) =>
      for (before, after, name) <- List((u0, u, "u"), (v0, v, "v")) do
        val (a, b) = (before.map(_.toDouble).sum, after.map(_.toDouble).sum)
        assert(math.abs(a - b) <= 1e-5 * a, s"$name's total was $a and is $b")
      // and it has spread: the patches' edges are gone
      assert(v.max < v0.max * 0.9f, s"v's largest amount is still ${v.max}")
    }

  test("the uniform state u = 1, v = 0 stays exactly uniform"):
    val s        = withReaction(coral(32), Reaction.GrayScott(0.0545, 0.062), Start.Uniform())
    val (u0, v0) = s.start.arrays(32, 32)
    simulate(ReactionModel(s), u0, v0, 100).map { (u, v) =>
      assertEquals(u.distinct.toList, List(1f))
      assertEquals(v.distinct.toList, List(0f))
    }

  test("a single centred patch stays mirror-symmetric across both axes"):
    val n        = 65
    val s        = coral(n).copy(medium = Medium(n, n, Scenarios.Du, Scenarios.Dv), start = Start.Centre(side = 9))
    val (u0, v0) = s.start.arrays(n, n)
    simulate(ReactionModel(s), u0, v0, 300).map { (u, v) =>
      def worst(f: Array[Float]): Double =
        (for y <- 0 until n; x <- 0 until n yield
          val here = f(x + n * y)
          math.max(math.abs(here - f(n - 1 - x + n * y)), math.abs(here - f(x + n * (n - 1 - y))))
        ).max
      assert(v.max > 0.1f, s"the patch died out: v's largest amount is ${v.max}")
      assert(worst(u) <= 1e-5 && worst(v) <= 1e-5, s"asymmetry ${worst(u)} in u and ${worst(v)} in v")
    }

  test("Pearson's map and the spirals at 64 × 64, 40 steps, match the plain model"):
    List(Scenarios.pearsonMap(64), Scenarios.spirals(64)).traverse_ { s =>
      val (u0, v0) = s.start.arrays(64, 64)
      simulate(ReactionModel(s), u0, v0, 40).map { (u, v) =>
        val (eu, ev) = ReferenceReaction.run(s, u0.map(_.toDouble), v0.map(_.toDouble), 40)
        val worst = u.indices.map(i => math.max(math.abs(u(i) - eu(i)), math.abs(v(i) - ev(i)))).max
        val moved = u0.indices.map(i => math.max(math.abs(eu(i) - u0(i)), math.abs(ev(i) - v0(i)))).max
        assert(moved > 0.01, s"${s.name}: nothing moved: $moved")
        assert(worst <= 1e-5, s"${s.name}: largest difference $worst")
      }
    }

  test("Pearson's feed and kill rates vary across the grid as specified"):
    val n = 65
    val reaction = Scenarios.pearsonMap(n).reaction.asInstanceOf[Reaction.GrayScott]
    val grid = Shape(_X := n, _Y := n)
    val p = Program("rates")(EmptyTuple) { _ =>
      val zero = Const.tabulate[F32](grid)(_ => 0f)
      map(zero)(z => reaction.feed.scalar(position(_X), position(_Y)) + z)
        .join(_Z, map(zero)(z => reaction.kill.scalar(position(_X), position(_Y)) + z))
    }
    executor.use(_.compile(p, Sizing.empty).flatMap(c => c.run(EmptyTuple).use(t => IO(t.toArray)))).map { vs =>
      def feed(x: Int, y: Int) = vs(x + n * y).toDouble
      def kill(x: Int, y: Int) = vs(n * n + x + n * y).toDouble
      val (f0, f1) = Scenarios.MapFeed
      val (k0, k1) = Scenarios.MapKill
      for (x, y) <- List((0, 0), (n - 1, 0), (0, n - 1), (n - 1, n - 1), (n / 2, n / 2)) do
        val (fx, kx) = (f1 - (f1 - f0) * y / (n - 1), k0 + (k1 - k0) * x / (n - 1))
        assert(math.abs(feed(x, y) - fx) <= 1e-7 && math.abs(kill(x, y) - kx) <= 1e-7,
          s"at ($x, $y): feed ${feed(x, y)}, expected $fx; kill ${kill(x, y)}, expected $kx")
    }

  test("predator–prey's equilibrium stays put"):
    val s        = Scenarios.spirals(32)
    val (us, vs) = Scenarios.Pursuit.equilibrium
    val (u0, v0) = Start.Uniform(us.toFloat, vs.toFloat).arrays(32, 32)
    simulate(ReactionModel(s), u0, v0, 50).map { (u, v) =>
      assert(u.forall(a => math.abs(a - us) <= 1e-5) && v.forall(a => math.abs(a - vs) <= 1e-5),
        s"u from ${u.min} to ${u.max}, v from ${v.min} to ${v.max}; equilibrium ($us, $vs)")
    }

  test("predator–prey stays physical: from the spiral start, both species stay non-negative and finite"):
    val s        = Scenarios.spirals(128)
    val (u0, v0) = s.start.arrays(128, 128)
    simulate(ReactionModel(s), u0, v0, 2000).map { (u, v) =>
      assert((u ++ v).forall(a => !a.isNaN && !a.isInfinite), "a NaN or an infinity")
      assert(u.min >= 0f && v.min >= 0f, s"u's least ${u.min}, v's least ${v.min}")
      assert(v.max - v.min > 0.05f, s"nothing is moving: v from ${v.min} to ${v.max}")
    }

end ReactionSuite

class ReactionSpec     extends ReactionSuite(CpuExecutor.resource[IO])
class PjrtReactionSpec extends ReactionSuite(PjrtTesting.executor) with NeedsPlugin
class PjrtGpuLoweringReactionSpec extends ReactionSuite(PjrtTesting.executor(Lowering.gpu)) with NeedsPlugin
