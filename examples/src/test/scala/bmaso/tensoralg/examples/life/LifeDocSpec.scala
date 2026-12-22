package bmaso.tensoralg.examples.life

import bmaso.tensoralg.*
import cats.effect.{IO, Resource}

/** Every example in docs/examples/life.md with a stated result, computed and checked. */

/** Life tests every executor must pass. */
abstract class LifeDocSuite(executor: Resource[IO, Executor[IO]], cpu: Boolean = false)
    extends LifeTesting(executor, cpu):

  /** A grid drawn with `#` for live cells and `.` for dead ones, spaces ignored. */
  private def drawn(rows: String*): Array[Byte] =
    rows.flatMap(_.filterNot(_ == ' ').map(c => if c == '#' then 1.toByte else 0.toByte)).toArray

  private val glider = drawn(
    ". # . . .",
    ". . # . .",
    "# # # . .",
    ". . . . .",
    ". . . . ."
  )
  private val s5 = Shape(_X := 5, _Y := 5)

  /** `f` applied to the glider grid, as bytes. */
  private def onGlider(f: Expr[U8] => Expr[U8]): IO[List[Byte]] =
    lifeExecutor.use(ex => ex.compile(Program("p")(Input[U8]("grid", s5))(f), Sizing.empty).flatMap { c =>
      HostTensor.fromBytes[IO](s5)(glider).use(t => c.run(t).use(out => IO(out.toBytes.toList)))
    })

  private def at(cells: List[Byte], x: Int, y: Int): Int = cells(x + 5 * y).toInt

  test("life.md › Neighbours as translations"):
    onGlider(_.translate(Offset(_X := 1))).map { cells =>
      assertEquals(
        cells,
        drawn(
          ". . # . .",
          ". . . # .",
          ". # # # .",
          ". . . . .",
          ". . . . ."
        ).toList
      )
    }

  test("life.md › Encoding each cell, and the rule as a lookup"):
    onGlider(Life.codes).map { codes =>
      assertEquals(at(codes, 2, 2), 11)
      assertEquals(at(codes, 1, 3), 3)
      assertEquals(at(codes, 0, 2), 10)
    } *>
      onGlider(Life.codesByCorrelation).flatMap(byCorrelation => onGlider(Life.codes).map(assertEquals(byCorrelation, _))) *>
      onGlider(Life.generation).map { next =>
        assertEquals(at(next, 2, 2), 1)
        assertEquals(at(next, 1, 3), 1)
        assertEquals(at(next, 0, 2), 0)
      }

  cpuTest("life.md › The program"):
    lifeExecutor.use(_.compile(Life.program, Sizing(Life.Width := 64, Life.Height := 64))).map { c =>
      assertEquals(
        c.explain,
        """compiled life for h = 64, w = 64, on cpu
            |  %0 = input "grid" : u8{_X: 64, _Y: 64}                                                                                caller's tensor, 4.0 KiB
            |  %1 = const : u8{_X: 18}                                                                                               new tensor per run, 18 B
            |  %2 = translate %0 by {_X: -1, _Y: -1} fill 0 : u8{_X: 64, _Y: 64}                                                     view of %0, no memory
            |  %3 = translate %0 by {_Y: -1} fill 0 : u8{_X: 64, _Y: 64}                                                             view of %0, no memory
            |  %4 = translate %0 by {_X: 1, _Y: -1} fill 0 : u8{_X: 64, _Y: 64}                                                      view of %0, no memory
            |  %5 = translate %0 by {_X: -1} fill 0 : u8{_X: 64, _Y: 64}                                                             view of %0, no memory
            |  %6 = translate %0 by {_X: 1} fill 0 : u8{_X: 64, _Y: 64}                                                              view of %0, no memory
            |  %7 = translate %0 by {_X: -1, _Y: 1} fill 0 : u8{_X: 64, _Y: 64}                                                      view of %0, no memory
            |  %8 = translate %0 by {_Y: 1} fill 0 : u8{_X: 64, _Y: 64}                                                              view of %0, no memory
            |  %9 = translate %0 by {_X: 1, _Y: 1} fill 0 : u8{_X: 64, _Y: 64}                                                       view of %0, no memory
            |  %10 = join %2, %3, %4, %5, %6, %7, %8, %9, %0, %0, %0, %0, %0, %0, %0, %0, %0 along _Z : u8{_X: 64, _Y: 64, _Z: 17}   view of %0, no memory
            |  %11 = reduce %10 over _Z with sum : u8{_X: 64, _Y: 64}                                                                new tensor per run, 4.0 KiB
            |  %12 = gather %11 from %1, out of bounds fill 0 : u8{_X: 64, _Y: 64}                                                   new tensor per run, 4.0 KiB
            |  out "out0" = %12                                                                                                      copied into the output tensor, 4.0 KiB
            |  memory per run: 18 B for constants, 8.0 KiB for intermediates, 4.0 KiB for outputs (run only)""".stripMargin
      )
    }

  test("life.md › Running it"):
    val start = Grid.place(6, 6, (Pattern.Glider, 0, 0))
    snapshots(6, 6, start, every = 4).take(2).compile.toList.map { snaps =>
      assertEquals(snaps.map(_.generation), List(0L, 4L))
      assertEquals(
        snaps.head.cells.toList,
        drawn(
          ". # . . . .",
          ". . # . . .",
          "# # # . . .",
          ". . . . . .",
          ". . . . . .",
          ". . . . . ."
        ).toList
      )
      assertEquals(
        snaps(1).cells.toList,
        drawn(
          ". . . . . .",
          ". . # . . .",
          ". . . # . .",
          ". # # # . .",
          ". . . . . .",
          ". . . . . ."
        ).toList
      )
    }

  test("life.md › Neighbours as a window"):
    onGlider(_.reduceWindow(Shape(_X := 3, _Y := 3))(Sum)).map { sums =>
      assertEquals(at(sums, 2, 2), 3)
      assertEquals(at(sums, 1, 3), 3)
      assertEquals(at(sums, 0, 2), 2)
      assertEquals(at(sums, 1, 2), 4)
    }

  test("life.md › The rule as comparisons"):
    onGlider(LifeLoop.rule).flatMap { next =>
      assertEquals(at(next, 2, 2), 1)
      assertEquals(at(next, 1, 2), 1)
      assertEquals(at(next, 1, 3), 1)
      assertEquals(at(next, 0, 2), 0)
      onGlider(Life.generation).map(assertEquals(next, _))
    }

  test("life.md › Generations as a loop"):
    val start = Grid.place(6, 6, (Pattern.Glider, 0, 0))
    val looped = lifeExecutor.use { executor =>
      executor.compileLoop(LifeLoop.loop, Sizing(Life.Width := 6, Life.Height := 6)).flatMap { compiled =>
        HostTensor.fromBytes[IO](Shape(_X := 6, _Y := 6))(start).use { grid =>
          compiled
            .stream(grid, every = 4, maxIterations = Some(4))
            .map(snapshot => (snapshot.iteration, snapshot.state.toBytes.toList))
            .compile
            .toList
        }
      }
    }
    for
      loop    <- looped
      classic <- snapshots(6, 6, start, every = 4).take(2).compile.toList
    yield
      assertEquals(loop.map(_._1), List(0L, 4L))
      assertEquals(loop.map(_._2), classic.map(_.cells.toList))

end LifeDocSuite

/** On the CPU executor. */
class LifeDocSpec extends LifeDocSuite(CpuExecutor.resource[IO], cpu = true)

