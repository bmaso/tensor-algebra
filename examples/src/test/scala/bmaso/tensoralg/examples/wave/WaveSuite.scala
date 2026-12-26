package bmaso.tensoralg.examples.wave

import bmaso.tensoralg.*
import bmaso.tensoralg.examples.Laplacian
import bmaso.tensoralg.pjrt.{NeedsPlugin, PjrtTesting}
import cats.effect.{IO, Resource}
import cats.syntax.all.*
import munit.CatsEffectSuite

/** The wave example's programs on an executor: against the plain model, against physics, and
  * (on PJRT) against the CPU executor. */
abstract class WaveSuite(executor: Resource[IO, Executor[IO]], compareWithCpu: Boolean = false) extends CatsEffectSuite:

  import WaveSuite.*

  override val munitIOTimeout = scala.concurrent.duration.Duration(10, "min")

  /** The state `steps` steps after `(u0, prev0)`, from step 0, on `ex`. */
  def simulate(ex: Resource[IO, Executor[IO]], model: WaveModel, u0: Array[Float], prev0: Array[Float], steps: Int): IO[(Array[Float], Array[Float])] =
    ex.use(_.compileLoop(model.loop, Sizing.empty).flatMap { c =>
      (HostTensor.fromArray[IO, F32](model.grid)(u0), HostTensor.fromArray[IO, F32](model.grid)(prev0), HostTensor.fromArray[IO, I32](Shape.scalar)(Array(0)))
        .tupled
        .use(s0 => c.stream(s0, steps, Some(steps.toLong)).map(s => (s.state._1.toArray, s.state._2.toArray)).compile.lastOrError)
    })

  /** Energy, sum and peak of a state, on `ex`. */
  def stats(ex: Resource[IO, Executor[IO]], model: WaveModel, u: Array[Float], prev: Array[Float]): IO[(Double, Double, Double)] =
    ex.use(_.compile(model.statistics, Sizing.empty).flatMap { c =>
      (HostTensor.fromArray[IO, F32](model.grid)(u), HostTensor.fromArray[IO, F32](model.grid)(prev)).tupled.use { ins =>
        c.run(ins).use((e, t, p) => IO((e.toArray.head, t.toArray.head, p.toArray.head)))
      }
    })

  test("the Laplacian's weights cancel: on a flat surface, away from the edges, it is exactly 0"):
    val flat = Const.tabulate[F32](Shape(_X := 8, _Y := 8))(_ => 0.37f)
    val lap  = map(Laplacian.neighbourhood(flat).over(_X, _Y))(_.dot(Laplacian.weights))
    executor.use(_.compile(Program("flat")(EmptyTuple)(_ => lap), Sizing.empty).flatMap(c => c.run(EmptyTuple).use(t => IO(t.toArray)))).map { vs =>
      val inside = for y <- 1 until 7; x <- 1 until 7 yield vs(x + 8 * y)
      assertEquals(inside.distinct.toList, List(0f))
    }

  /** The water's average height and largest height after `steps` steps from rest. */
  def heights(scenario: Scenario, steps: Int): IO[(Double, Double)] =
    val n = scenario.pond.width * scenario.pond.height
    simulate(executor, WaveModel(scenario), Array.fill(n)(0f), Array.fill(n)(0f), steps).map { (u, _) =>
      (u.map(_.toDouble).sum / n, u.map(f => math.abs(f.toDouble)).max)
    }

  test("a steady source moves the water by about its amplitude, whatever its period"):
    // the radius a quarter of the wavelength, as in the scenarios, so only the scale changes
    val pond = Pond(193, 193, absorbing = Edge.values.toSet, border = 24, borderDamping = 0.15)
    List(16, 32).traverse(p => heights(Scenario("point", pond, List(Source.Point(96, 96, p / 8.0, 0.1, p)), Picture(1, 1)), 6 * p)).map { hs =>
      val List((_, short), (_, long)) = hs
      assert(short > 0.03 && short < 0.3 && long > 0.03 && long < 0.3, s"peaks $short and $long, for an amplitude of 0.1")
      assert(math.max(short, long) / math.min(short, long) < 1.5, s"peaks $short and $long")
    }

  test("a steady source adds no water: in a closed pond, the average height stays near 0"):
    val pond = Pond(128, 128)
    List(50, 100).traverse(k => heights(Scenario("point", pond, List(Source.Point(64, 64, 4.0, 0.1, 16)), Picture(1, 1)), 16 * k)).map { hs =>
      hs.foreach((mean, peak) => assert(math.abs(mean) < 0.03 * peak, s"average height $mean, peak $peak"))
    }

  test("every scenario at 64 × 64, 50 steps from rest, matches the plain model"):
    Scenarios.names.traverse_ { name =>
      val scenario = Scenarios.named(name, 64)
      val zeros    = Array.fill(64 * 64)(0f)
      simulate(executor, WaveModel(scenario), zeros, zeros, 50).map { (u, _) =>
        val (expected, _) = ReferenceWave.run(scenario, Array.fill(64 * 64)(0.0), Array.fill(64 * 64)(0.0), 50)
        val peak  = expected.map(math.abs).max
        val worst = u.indices.map(i => math.abs(u(i) - expected(i))).max
        assert(peak > 0, s"$name: nothing moved")
        assert(worst <= 1e-4 * peak, s"$name: largest difference $worst, peak $peak")
      }
    }

  test("with no damping and no sources, the energy stays constant; with damping, it falls"):
    val still  = WaveModel(Scenario("still", Pond(128, 128), Nil, Picture(1, 1)))
    val damped = WaveModel(Scenario("damped", Pond(128, 128, damping = 0.01), Nil, Picture(1, 1)))
    val b      = bump(128, 128, 64, 64, 4)
    for
      start   <- stats(executor, still, b, b)
      after   <- simulate(executor, still, b, b, 500).flatMap((u, p) => stats(executor, still, u, p))
      energies <- (0 to 100 by 10).toList.traverse { k =>
                    (if k == 0 then IO((b, b)) else simulate(executor, damped, b, b, k)).flatMap((u, p) => stats(executor, damped, u, p).map(_._1))
                  }
    yield
      assert(start._1 > 0)
      assert(math.abs(after._1 - start._1) <= 1e-4 * start._1, s"energy ${start._1} then ${after._1}")
      assert(energies.zip(energies.tail).forall(_ > _), s"energies $energies")

  test("two sources placed symmetrically give a symmetric field"):
    val n = 129
    val pond = Pond(n, n, absorbing = Edge.values.toSet, border = 8, borderDamping = 0.15)
    val model = WaveModel(Scenario("pair", pond, List(56, 72).map(cx => Source.Point(cx, 64, 2.0, 0.08, 16)), Picture(1, 1)))
    val zeros = Array.fill(n * n)(0f)
    simulate(executor, model, zeros, zeros, 120).map { (u, _) =>
      val peak  = u.map(math.abs).max
      val worst = (for y <- 0 until n; x <- 0 until n yield math.abs(u(x + n * y) - u(n - 1 - x + n * y))).max
      assert(worst <= 1e-5 * peak, s"largest asymmetry $worst, peak $peak")
    }

  test("a ring spreads at the speed the Courant number says, and as fast along a diagonal"):
    // a bump of radius 4 is mostly long waves, which the grid carries at the full speed;
    // shorter ones travel slower and trail behind
    val n     = 257
    val model = WaveModel(Scenario("ring", Pond(n, n), Nil, Picture(1, 1)))
    val b     = bump(n, n, 128, 128, 4)
    simulate(executor, model, b, b, 100).map { (u, _) =>
      // the ring's crest: the largest height out from the centre, along the centre row and
      // along the diagonal
      val row      = (0 until 128).map(i => math.abs(u(128 + i + n * 128)))
      val diagonal = (0 until 128).map(i => math.abs(u(128 + i + n * (128 + i))))
      val alongRow = row.indices.drop(10).maxBy(row(_)).toDouble
      val alongDiagonal = diagonal.indices.drop(10).maxBy(diagonal(_)) * math.sqrt(2)
      assert(math.abs(alongRow - 50) <= 2, s"the ring's crest is $alongRow cells out along the row, not 50")
      assert(math.abs(alongDiagonal - 50) <= 2, s"the ring's crest is $alongDiagonal cells out along the diagonal, not 50")
    }

  test("fixed walls keep a pulse's energy; absorbing borders take it away"):
    val n     = 128
    val fixed = WaveModel(Scenario("fixed", Pond(n, n), Nil, Picture(1, 1)))
    val open  = WaveModel(Scenario("open", Pond(n, n, absorbing = Edge.values.toSet, border = 16, borderDamping = 0.15), Nil, Picture(1, 1)))
    val b     = bump(n, n, 64, 64, 3)
    for
      e0     <- stats(executor, fixed, b, b).map(_._1)
      eFixed <- simulate(executor, fixed, b, b, 400).flatMap((u, p) => stats(executor, fixed, u, p)).map(_._1)
      eOpen  <- simulate(executor, open, b, b, 400).flatMap((u, p) => stats(executor, open, u, p)).map(_._1)
    yield
      assert(eFixed > 0.9 * e0, s"fixed walls: $eFixed of $e0")
      assert(eOpen < 0.05 * e0, s"absorbing borders: $eOpen of $e0")

  test("cells in walls stay exactly 0"):
    val scenario = Scenarios.named("double-slit", 128)
    val zeros    = Array.fill(128 * 128)(0f)
    simulate(executor, WaveModel(scenario), zeros, zeros, 200).map { (u, _) =>
      val inWalls = for y <- 0 until 128; x <- 0 until 128 if scenario.pond.inWall(x, y) yield u(x + 128 * y)
      assert(inWalls.nonEmpty && inWalls.forall(_ == 0f))
      assert(u.exists(_ != 0f), "the plane wave moved the water")
    }

  if compareWithCpu then
    test("every scenario's statistics after 300 steps agree with the CPU executor's"):
      Scenarios.names.traverse_ { name =>
        val model = WaveModel(Scenarios.named(name, 256))
        val zeros = Array.fill(256 * 256)(0f)
        (
          simulate(executor, model, zeros, zeros, 300).flatMap((u, p) => stats(executor, model, u, p)),
          simulate(CpuExecutor.resource[IO], model, zeros, zeros, 300).flatMap((u, p) => stats(CpuExecutor.resource[IO], model, u, p))
        ).tupled.map { (here, cpu) =>
          def close(a: Double, b: Double, scale: Double) = math.abs(a - b) <= 1e-3 * scale
          assert(close(here._1, cpu._1, math.abs(cpu._1)), s"$name energy: $here vs $cpu")
          assert(close(here._2, cpu._2, math.sqrt(256 * 256.0) * cpu._3), s"$name sum: $here vs $cpu")
          assert(close(here._3, cpu._3, cpu._3), s"$name peak: $here vs $cpu")
        }
      }

end WaveSuite

object WaveSuite:

  /** A smooth bump of `radius` cells at `(cx, cy)`, height 1. */
  def bump(w: Int, h: Int, cx: Int, cy: Int, radius: Double): Array[Float] =
    Array.tabulate(w * h) { i =>
      val (x, y) = (i % w, i / w)
      math.exp(-((x - cx).toDouble * (x - cx) + (y - cy).toDouble * (y - cy)) / (radius * radius)).toFloat
    }

class WaveSpec     extends WaveSuite(CpuExecutor.resource[IO])
class PjrtWaveSpec extends WaveSuite(PjrtTesting.executor, compareWithCpu = true) with NeedsPlugin
