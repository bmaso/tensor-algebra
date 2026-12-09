package bmaso.tensoralg

import cats.effect.{IO, Ref}
import cats.syntax.all.*
import munit.CatsEffectSuite

import scala.concurrent.duration.*

class CpuExecutorSpec extends CatsEffectSuite:
  import CpuExecutorSpec.*

  private def withCpu[A](f: Executor[IO] => IO[A]): IO[A] = CpuExecutor.resource[IO].use(f)

  private val sizing3x4 = Sizing(H := 3, W := 4)
  private val shape3x4  = Shape(_X := 3, _Y := 4)

  /** A 3×4 u8 tensor holding 0, 1, 2, …, 11. */
  private def grid3x4 = HostTensor.tabulate[IO, U8](shape3x4)(i => (i(_X) + 3 * i(_Y)).toInt)

  // --- compiling ----------------------------------------------------------------------------

  test("compile fails when a size variable has no value"):
    withCpu(_.compile(identity, Sizing(H := 3)))
      .intercept[CompileException]
      .map(e => assertEquals(e.getMessage, "no value for size w"))

  test("compile fails when a value is given for a size the program doesn't use"):
    withCpu(_.compile(identity, Sizing(H := 3, W := 4, Size("q") := 2)))
      .intercept[CompileException]
      .map(e => assertEquals(e.getMessage, "Sizing gives a value for size q, which program identity doesn't use"))

  test("a program without size variables compiles with Sizing.empty"):
    withCpu(_.compile(constant, Sizing.empty)).map { c =>
      assertEquals(c.shapeOf(weights), Shape(_X := 3, _Y := 3))
    }

  test("shapeOf gives each node's concrete shape"):
    withCpu(_.compile(identity, sizing3x4)).map { c =>
      assertEquals(c.shapeOf(grid), shape3x4)
      intercept[IllegalArgumentException](c.shapeOf(weights))
    }

  // --- running ------------------------------------------------------------------------------

  test("identity: the output holds the input's values, in a new tensor"):
    withCpu(_.compile(identity, sizing3x4)).flatMap { c =>
      grid3x4.use { in =>
        c.run(in).use { out =>
          IO {
            val typed: HostTensor[U8] = out
            assertEquals(typed.toArray.toList, (0 until 12).toList)
            assert(!(out eq in))
            assertEquals(in.toArray.toList, (0 until 12).toList, "the input is unchanged")
          }
        }
      }
    }

  test("identity on f64"):
    val x = Input[F64]("x", ShapeExpr(_X := H))
    withCpu(_.compile(Program("id64")(x)(v => v), Sizing(H := 3))).flatMap { c =>
      HostTensor.fromArray[IO, F64](Shape(_X := 3))(Array(0.5, -1.5, Double.MaxValue)).use { in =>
        c.run(in).use(out => IO(assertEquals(out.toArray.toList, List(0.5, -1.5, Double.MaxValue))))
      }
    }

  test("swap: tuple inputs and outputs of different element types"):
    withCpu(_.compile(swap, Sizing(H := 3))).flatMap { c =>
      (
        HostTensor.fromArray[IO, U8](Shape(_X := 3))(Array(1, 2, 3)),
        HostTensor.fromArray[IO, F64](Shape(_X := 2))(Array(0.25, 0.5))
      ).tupled.use { ins =>
        c.run(ins).use { outs =>
          IO {
            val typed: (HostTensor[F64], HostTensor[U8]) = outs
            val (first, second) = typed
            assertEquals(first.toArray.toList, List(0.25, 0.5))
            assertEquals(second.toArray.toList, List(1, 2, 3))
          }
        }
      }
    }

  test("a constant-only program"):
    withCpu(_.compile(constant, Sizing.empty)).flatMap { c =>
      c.run(EmptyTuple).use(out => IO(assertEquals(out.toArray.toList, List(2, 2, 2, 2, 1, 2, 2, 2, 2))))
    }

  test("a named output"):
    withCpu(_.compile(Program("named")(grid)(g => g.named("copy")), sizing3x4)).flatMap { c =>
      grid3x4.use(in => c.run(in).use(out => IO(assertEquals(out.toArray.toList, (0 until 12).toList))))
    }

  test("an input used for two outputs gives two separate tensors"):
    withCpu(_.compile(twice, sizing3x4)).flatMap { c =>
      grid3x4.use { in =>
        c.run(in).use { (a, b) =>
          IO {
            assert(!(a eq b))
            assertEquals(a.toArray.toList, b.toArray.toList)
          }
        }
      }
    }

  test("a size variable bound to 1 drops out of the output's shape"):
    withCpu(_.compile(identity, Sizing(H := 1, W := 4))).flatMap { c =>
      assertEquals(c.shapeOf(grid), Shape(_Y := 4))
      HostTensor.fill[IO, U8](Shape(_Y := 4))(9).use { in =>
        c.run(in).use(out => IO(assertEquals(out.shape, Shape(_Y := 4))))
      }
    }

  test("output tensors are released with their Resource"):
    withCpu(_.compile(identity, sizing3x4)).flatMap { c =>
      grid3x4.use { in =>
        c.run(in).use(out => IO.pure(out)).flatMap { out =>
          IO(out.toArray).intercept[IllegalStateException] *>
            IO(assertEquals(in.toArray.toList, (0 until 12).toList, "the input is still usable"))
        }
      }
    }

  // --- run errors ---------------------------------------------------------------------------

  test("an input of the wrong shape is rejected"):
    withCpu(_.compile(identity, sizing3x4)).flatMap { c =>
      HostTensor.allocate[IO, U8](Shape(_X := 3, _Y := 5)).use { in =>
        c.run(in).use_.intercept[RunException].map { e =>
          assertEquals(e.getMessage, "input \"grid\" should be Shape{_X: 3, _Y: 4}, got Shape{_X: 3, _Y: 5}")
        }
      }
    }

  test("an input that has been released is rejected"):
    withCpu(_.compile(identity, sizing3x4)).flatMap { c =>
      grid3x4.use(in => IO.pure(in)).flatMap { released =>
        c.run(released).use_.intercept[RunException].map { e =>
          assertEquals(e.getMessage, "input \"grid\" has already been released")
        }
      }
    }

  test("runInto rejects an output of the wrong shape"):
    withCpu(_.compile(identity, sizing3x4)).flatMap { c =>
      (grid3x4, HostTensor.allocate[IO, U8](Shape(_X := 4, _Y := 3))).tupled.use { (in, out) =>
        c.runInto(in)(out).intercept[RunException].map { e =>
          assertEquals(e.getMessage, "output \"out0\" should be Shape{_X: 3, _Y: 4}, got Shape{_X: 4, _Y: 3}")
        }
      }
    }

  test("runInto rejects an output tensor that is also an input"):
    withCpu(_.compile(identity, sizing3x4)).flatMap { c =>
      grid3x4.use { in =>
        c.runInto(in)(in).intercept[RunException].map { e =>
          assertEquals(e.getMessage, "output \"out0\" is also an input; outputs must be distinct from inputs")
        }
      }
    }

  test("runInto rejects the same tensor for two outputs"):
    withCpu(_.compile(twice, sizing3x4)).flatMap { c =>
      (grid3x4, HostTensor.allocate[IO, U8](shape3x4)).tupled.use { (in, out) =>
        c.runInto(in)((out, out)).intercept[RunException].map { e =>
          assertEquals(e.getMessage, "the same tensor is given for outputs \"out0\" and \"out1\"")
        }
      }
    }

  // --- runInto ------------------------------------------------------------------------------

  test("runInto can alternate between two buffers"):
    withCpu(_.compile(identity, sizing3x4)).flatMap { c =>
      (grid3x4, HostTensor.allocate[IO, U8](shape3x4)).tupled.use { (a, b) =>
        val pingPong = (1 to 5).toList.foldLeft(IO.pure((a, b))) { (acc, _) =>
          acc.flatMap((current, next) => c.runInto(current)(next).as((next, current)))
        }
        pingPong.map { (latest, _) => assertEquals(latest.toArray.toList, (0 until 12).toList) }
      }
    }

  // --- typing -------------------------------------------------------------------------------

  test("run checks element types and arity at compile time"):
    assert(compileErrors("CpuExecutorSpec.compiledIdentity.run(CpuExecutorSpec.f32Tensor)").nonEmpty)
    assert(compileErrors("CpuExecutorSpec.compiledSwap.run(CpuExecutorSpec.u8Tensor)").nonEmpty)
    assert(compileErrors("CpuExecutorSpec.compiledIdentity.run(CpuExecutorSpec.u8Tensor)").isEmpty)

  // --- chunks and cancellation -------------------------------------------------------------

  test("a long run can be cancelled while a node is being computed"):
    // 2000 × 2000 cells, each summed over 1000 copies: billions of additions, in chunks
    val s = Shape(_X := 2000, _Y := 2000)
    val p = Program("long")(Input[U8]("g", s))(g => g.broadcast(_Z := 1000).reduce(_Z)(Sum))
    withCpu(_.compile(p, Sizing.empty)).flatMap { c =>
      HostTensor.allocate[IO, U8](s).use { g =>
        for
          finished <- Ref[IO].of(false)
          fiber    <- (c.run(g).use_ *> finished.set(true)).start
          _        <- IO.sleep(50.millis)
          t0       <- IO.monotonic
          _        <- fiber.cancel
          t1       <- IO.monotonic
          done     <- finished.get
        yield
          assert(!done, "the run finished before it was cancelled")
          assert(t1 - t0 < 1.second, s"cancelling took ${(t1 - t0).toMillis} ms")
      }
    }

  // --- explain ------------------------------------------------------------------------------

  test("explain an identity program"):
    withCpu(_.compile(identity, Sizing(H := 100, W := 100))).map { c =>
      assertEquals(
        c.explain,
        """compiled identity for h = 100, w = 100, on cpu
          |  %0 = input "grid" : u8{_X: 100, _Y: 100}   caller's tensor, 9.8 KiB
          |  out "out0" = %0                            copied into the output tensor, 9.8 KiB
          |  memory per run: 0 B for constants, 0 B for intermediates, 9.8 KiB for outputs (run only)""".stripMargin
      )
    }

  test("explain a constant-only program"):
    withCpu(_.compile(constant, Sizing.empty)).map { c =>
      assertEquals(
        c.explain,
        """compiled constant on cpu
          |  %0 = const : u8{_X: 3, _Y: 3}   new tensor per run, 9 B
          |  out "out0" = %0                 copied into the output tensor, 9 B
          |  memory per run: 9 B for constants, 0 B for intermediates, 9 B for outputs (run only)""".stripMargin
      )
    }

end CpuExecutorSpec

object CpuExecutorSpec:
  val H = Size("h")
  val W = Size("w")

  val grid: Input[U8] = Input[U8]("grid", ShapeExpr(_X := H, _Y := W))
  val a: Input[U8]    = Input[U8]("a", ShapeExpr(_X := H))
  val b: Input[F64]   = Input[F64]("b", Shape(_X := 2))

  val weights: Const[U8] =
    Const.tabulate[U8](Shape(_X := 3, _Y := 3))(i => if i(_X) == 1 && i(_Y) == 1 then 1 else 2)

  val identity: Program[Input[U8], Input[U8]] = Program("identity")(grid)(g => g)
  val swap     = Program("swap")((a, b)) { (x, y) => (y, x) }
  val constant = Program("constant")(EmptyTuple)(_ => weights)
  val twice    = Program("twice")(grid)(g => (g, g))

  // Only for compile-time checks; never evaluated.
  def compiledIdentity: Compiled[IO, Input[U8], Input[U8]]                                   = ???
  def compiledSwap: Compiled[IO, (Input[U8], Input[F64]), (Input[F64], Input[U8])]           = ???
  def u8Tensor: HostTensor[U8]                                                               = ???
  def f32Tensor: HostTensor[F32]                                                             = ???
