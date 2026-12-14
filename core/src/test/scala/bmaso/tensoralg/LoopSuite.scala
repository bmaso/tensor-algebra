package bmaso.tensoralg

import cats.effect.{IO, Ref, Resource}
import cats.syntax.all.*
import munit.CatsEffectSuite

import LoopSuite.*

/** The loop tests every executor must pass: each executor has a subclass giving the executor
  * to test.
  *
  * @param executor the executor the tests run on
  */
abstract class LoopSuite(executor: Resource[IO, Executor[IO]]) extends CatsEffectSuite:

  // (iteration, value, why it stopped) for each snapshot of a run of a counting loop.
  private def counts(loop: Loop[Input[I32]], start: Int, every: Int, max: Option[Long] = None): IO[List[(Long, Int, Option[LoopStop])]] =
    executor.use { ex =>
      ex.compileLoop(loop, Sizing.empty).flatMap { c =>
        HostTensor.fromArray[IO, I32](Shape.scalar)(Array(start)).use { t =>
          c.stream(t, every, max).map(s => (s.iteration, s.state.toArray.head, s.stopped)).compile.toList
        }
      }
    }

  // --- snapshots and stopping -----------------------------------------------------------

  test("snapshots come every `every` iterations, then at the iteration where the condition holds"):
    counts(toTen, 0, 3).map { snaps =>
      assertEquals(snaps, List((0L, 0, None), (3L, 3, None), (6L, 6, None), (9L, 9, None), (10L, 10, Some(LoopStop.ConditionHeld))))
    }

  test("the last snapshot isn't repeated when it falls on a multiple of `every`"):
    counts(toTen, 0, 5).map { snaps =>
      assertEquals(snaps, List((0L, 0, None), (5L, 5, None), (10L, 10, Some(LoopStop.ConditionHeld))))
    }

  test("an iteration limit stops a loop with no condition"):
    counts(counter, 0, 1, Some(4L)).map { snaps =>
      assertEquals(snaps, List((0L, 0, None), (1L, 1, None), (2L, 2, None), (3L, 3, None), (4L, 4, Some(LoopStop.LimitReached))))
    }

  test("a limit of 0 gives the initial state alone"):
    counts(counter, 7, 1, Some(0L)).map(snaps => assertEquals(snaps, List((0L, 7, Some(LoopStop.LimitReached)))))

  test("a condition that holds at the start runs no iterations"):
    counts(toTen, 10, 1).map(snaps => assertEquals(snaps, List((0L, 10, Some(LoopStop.ConditionHeld)))))

  test("the condition is checked before the limit"):
    counts(toTen, 0, 4, Some(10L)).map(snaps => assertEquals(snaps.last, (10L, 10, Some(LoopStop.ConditionHeld))))

  test("a state of two tensors: 20 iterations of the Fibonacci pair"):
    executor.use { ex =>
      ex.compileLoop(fibonacci, Sizing.empty).flatMap { c =>
        (HostTensor.fromArray[IO, I64](Shape.scalar)(Array(0L)), HostTensor.fromArray[IO, I64](Shape.scalar)(Array(1L))).tupled.use { start =>
          c.stream(start, 5, Some(20L)).map(s => (s.iteration, s.state._1.toArray.head, s.state._2.toArray.head)).compile.toList
        }
      }
    }.map { snaps =>
      assertEquals(snaps, List((0L, 0L, 1L), (5L, 5L, 8L), (10L, 55L, 89L), (15L, 610L, 987L), (20L, 6765L, 10946L)))
    }

  // --- borrowed initial state -------------------------------------------------------------

  test("runs from one device tensor, at the same time, leave it alive and unchanged"):
    val doubled = Program("double")(x)(e => e.join(_X, e).reduce(_X)(Sum))
    executor.use { ex =>
      (ex.compileLoop(counter, Sizing.empty), ex.compile(doubled, Sizing.empty)).tupled.flatMap { (c, p) =>
        HostTensor.fromArray[IO, I32](Shape.scalar)(Array(5)).use { h =>
          ex.toDevice(h).use { d =>
            def last(n: Long): IO[Int] = c.streamOnDevice(d, 1, Some(n)).map(_.state.toArray.head).compile.lastOrError
            for
              results <- (last(3L), last(7L)).parTupled
              again   <- last(2L)
              twice   <- p.runOnDevice(d).use(o => ex.toHost(o).use(t => IO(t.toArray.head)))
              still   <- ex.toHost(d).use(t => IO(t.toArray.head))
            yield
              assertEquals(results, (8, 12))
              assertEquals(again, 7)
              assertEquals(twice, 10)
              assertEquals(still, 5)
          }
        }
      }
    }

  // --- interruption -----------------------------------------------------------------------

  test("taking a few snapshots of an endless loop stops it, releasing its state"):
    executor.use { ex =>
      ex.compileLoop(counter, Sizing.empty).flatMap { c =>
        HostTensor.fromArray[IO, I32](Shape.scalar)(Array(0)).use { h =>
          Ref.of[IO, Int](0).flatMap { finalized =>
            c.stream(h, 2).onFinalize(finalized.update(_ + 1)).take(3).map(_.state.toArray.head).compile.toList.flatMap { values =>
              finalized.get.map(n => assertEquals((values, n), (List(0, 2, 4), 1)))
            }
          }
        }
      }
    }

  // --- errors -----------------------------------------------------------------------------

  test("a body that changes a concrete shape is rejected when the loop is built"):
    val v = Input[I32]("v", Shape(_X := 5))
    val e = intercept[IllegalArgumentException](Loop("shrink")(v)(s => s.slice(Index.origin, Shape(_X := 4))))
    assertEquals(e.getMessage, "loop shrink's body gives state \"v\" the shape {_X: 4}, but the state has {_X: 5}")

  test("a body that changes a symbolic shape is rejected when the loop is compiled"):
    val v    = Input[I32]("v", ShapeExpr(_X := N))
    val grow = Loop("grow")(v)(s => s.reduce(_X)(Sum).broadcast(_X := 3))
    executor.use { ex =>
      ex.compileLoop(grow, Sizing(N := 3)) *>
        ex.compileLoop(grow, Sizing(N := 5)).intercept[CompileException].map { e =>
          assertEquals(e.getMessage, "loop grow's body gives state \"v\" the shape {_X: 3}, but the state has {_X: 5}")
        }
    }

  test("a condition must be a scalar"):
    val v = Input[I32]("v", ShapeExpr(_X := N))
    val e = intercept[IllegalArgumentException](Loop("same")(v)(s => s).until(_ === 0))
    assertEquals(e.getMessage, "until needs a scalar condition, but it has shape {_X: n}")

  test("every must be at least 1"):
    counts(toTen, 0, 0).intercept[IllegalArgumentException].map(e => assertEquals(e.getMessage, "every must be at least 1, got 0"))

  test("an initial state of the wrong shape is rejected"):
    executor.use { ex =>
      ex.compileLoop(counter, Sizing.empty).flatMap { c =>
        HostTensor.fromArray[IO, I32](Shape(_X := 2))(Array(1, 2)).use { h =>
          c.stream(h, 1).compile.drain.intercept[RunException].map { e =>
            assertEquals(e.getMessage, "loop counter's state \"x\" should be Shape{}, got Shape{_X: 2}")
          }
        }
      }
    }

  test("a body must give each state tensor its element type"):
    assert(compileErrors("Loop(\"bad\")(LoopSuite.x)(_ => Const.scalar[F32](1.0f))").nonEmpty)
    assert(compileErrors("Loop(\"good\")(LoopSuite.x)(_ => Const.scalar[I32](1))").isEmpty)

  test("show lists the body and the condition"):
    val lines = toTen.show.linesIterator.toList
    assertEquals(lines.head, "loop counter")
    assert(lines.contains("  program counter"), toTen.show)
    assert(lines.contains("  program counter until"), toTen.show)

end LoopSuite

object LoopSuite:

  val N: Size = Size("n")

  /** A scalar counter's state. */
  val x: Input[I32] = Input[I32]("x", Shape.scalar)

  /** `e + 1`, for a scalar. */
  def increment(e: Expr[I32]): Expr[I32] = e.join(_X, Const.scalar[I32](1)).reduce(_X)(Sum)

  /** Counts up from its initial state, forever. */
  val counter: Loop[Input[I32]] = Loop("counter")(x)(increment)

  /** Counts up until it reaches 10. */
  val toTen: Loop[Input[I32]] = counter.until(_ >= 10)

  /** (a, b) to (b, a + b). */
  val fibonacci: Loop[(Input[I64], Input[I64])] =
    Loop("fibonacci")((Input[I64]("a", Shape.scalar), Input[I64]("b", Shape.scalar))) { (a, b) =>
      (b, a.join(_X, b).reduce(_X)(Sum))
    }

end LoopSuite

/** On the CPU executor. */
class LoopSpec extends LoopSuite(CpuExecutor.resource[IO])
