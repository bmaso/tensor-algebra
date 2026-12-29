package bmaso.tensoralg

import cats.effect.IO
import munit.CatsEffectSuite

/** Every example in README.md, docs/guide.md and docs/operations.md with a stated result,
  * computed and checked against that result. Each test is named after where its example is,
  * so a failure points at the text to fix. */
class DocExamplesSpec extends CatsEffectSuite:
  import DocExamplesSpec.*

  /** The values of `e`, which must need no inputs, in layout order. */
  private def values[E](e: Expr[E])(using et: ElemType[E]): IO[List[et.Host]] =
    CpuExecutor.resource[IO].use(ex => ex.compile(Program("p")(EmptyTuple)(_ => e), Sizing.empty).flatMap { c =>
      c.run(EmptyTuple).use(out => IO(out.toArray.toList))
    })

  private def check[E](e: Expr[E], expected: List[Any])(using et: ElemType[E]): IO[Unit] =
    values(e).map(v => assertEquals(OperationTesting.bits(v), OperationTesting.bits(expected)))

  private def message(f: => Any): String = intercept[IllegalArgumentException](f).getMessage

  private def u8(shape: Shape)(vs: Int*): Const[U8]     = Const.fromArray[U8](shape)(vs.toArray)
  private def i32(shape: Shape)(vs: Int*): Const[I32]   = Const.fromArray[I32](shape)(vs.toArray)
  private def f64(shape: Shape)(vs: Double*): Const[F64] = Const.fromArray[F64](shape)(vs.toArray)
  private def f32(shape: Shape)(vs: Float*): Const[F32]  = Const.fromArray[F32](shape)(vs.toArray)
  private def v(n: Int): Shape                           = Shape(_X := n)
  private def m(x: Int, y: Int): Shape                   = Shape(_X := x, _Y := y)

  // --- README.md -------------------------------------------------------------------------------

  test("README.md › Quick start"):
    CpuExecutor.resource[IO].use { executor =>
      executor.compile(pairs, Sizing(N := 4)).flatMap { compiled =>
        assertEquals(
          compiled.explain,
          """compiled pairs for n = 4, on cpu
          |  %0 = input "cells" : u8{_X: 4}                    caller's tensor, 4 B
          |  %1 = translate %0 by {_X: 1} fill 0 : u8{_X: 4}   view of %0, no memory
          |  %2 = join %0, %1 along _Z : u8{_X: 4, _Z: 2}      view of %0, no memory
          |  %3 = reduce %2 over _Z with sum : u8{_X: 4}       new tensor per run, 4 B
          |  out "out0" = %3                                   copied into the output tensor, 4 B
          |  memory per run: 0 B for constants, 4 B for intermediates, 4 B for outputs (run only)""".stripMargin
        )
        HostTensor.fromArray[IO, U8](Shape(_X := 4))(Array(1, 2, 3, 4)).use { in =>
          compiled.run(in).use(out => IO(assertEquals(out.toArray.toList, List(1, 3, 5, 7))))
        }
      }
    }

  // --- docs/guide.md -------------------------------------------------------------------------

  test("guide.md › Shapes"):
    val square = Shape(_X := 3, _Y := 3)
    val sparse = Shape(_X := 10, _P := 4)
    assertEquals(square(_X), 3L)
    assertEquals(square(_Z), 1L)
    assertEquals(Shape(_X := 3), Shape(_X := 3, _Y := 1))
    assertEquals((Shape.scalar.support.toList, Shape.scalar.order, Shape.scalar.dimensionality, Shape.scalar.isCompact), (Nil, 0, 0L, true))
    assertEquals((square.support.toList, square.order, square.dimensionality, square.isCompact), (List(_X, _Y), 2, 2L, true))
    assertEquals((sparse.support.toList, sparse.order, sparse.dimensionality, sparse.isCompact), (List(_X, _P), 2, 20L, false))
    assertEquals(sparse.compacted, Shape(_X := 10, _Y := 4))
    assertEquals(Shape(_X := 2, _Y := 2).indices.toList.toString, "List(Index{}, Index{_X: 1}, Index{_Y: 1}, Index{_X: 1, _Y: 1})")
    assertEquals(message(Shape(_X := 0)), "size along _X must be >= 1, got 0")

  test("guide.md › Indices"):
    val i = Index(_X := 2, _W := 1)
    assertEquals(i(_X), 2L)
    assertEquals(i(_Y), 0L)
    assert(!Shape(_X := 3, _Y := 3).contains(i))
    assertEquals(Index(_X := 1, _Y := 0), Index(_X := 1))
    assertEquals(Index(_X := 0, _Y := 0), Index.origin)

  test("guide.md › Size variables and symbolic shapes"):
    val gridShape = ShapeExpr(_X := H, _Y := W)
    assertEquals(gridShape.bind(Map(H -> 100L, W -> 200L)).toString, "Right(Shape{_X: 100, _Y: 200})")
    assertEquals(gridShape.bind(Map(H -> 100L)), Left("no value for size w"))

  test("guide.md › Element types"):
    val u8t = ElemType[U8]
    assertEquals(u8t.check(200), 200)
    assertEquals(message(u8t.check(256)), "256 is not a valid u8")
    assertEquals(u8t.add(200, 100), 44)
    assertEquals(u8t.mul(16, 16), 0)
    assertEquals(ElemType[I32].add(Int.MaxValue, 1), Int.MinValue)

  test("guide.md › Creating and using a host tensor"):
    HostTensor.tabulate[IO, U8](Shape(_X := 3, _Y := 3))(i => if i(_X) == i(_Y) then 1 else 0).use { t =>
      IO {
        val corner: Int = t(Index.origin)
        t(Index(_X := 1)) = 7
        assertEquals(corner, 1)
        assertEquals(t.toArray.toList, List(1, 7, 0, 0, 1, 0, 0, 0, 1))
      }
    }

  test("guide.md › Defining a program"):
    val a = Input[U8]("a", Shape.scalar)
    assertEquals(message(Program("p")(a)(_ => grid)), "program p uses input \"grid\", which is not one of its inputs")

  test("guide.md › Printing a program"):
    assertEquals(
      Program("demo")(grid)(g => (g.named("next"), weights)).show,
      """program demo
        |  %0 = input "grid" : u8{_X: h, _Y: w}
        |  %1 = const : u8{_X: 3, _Y: 3} = [2, 2, 2, 2, 1, 2, 2, 2, 2]
        |  out "next" = %0
        |  out "out1" = %1""".stripMargin
    )

  test("guide.md › Compiling"):
    val identity = Program("identity")(grid)(g => g)
    CpuExecutor.resource[IO].use { ex =>
      ex.compile(identity, Sizing(H := 3)).intercept[CompileException].map(e => assertEquals(e.getMessage, "no value for size w")) *>
        ex.compile(identity, Sizing(H := 3, W := 4, Size("q") := 2)).intercept[CompileException].map { e =>
          assertEquals(e.getMessage, "Sizing gives a value for size q, which program identity doesn't use")
        } *>
        ex.compile(identity, Sizing(H := 100, W := 100)).map { c =>
          assertEquals(
            c.explain,
            """compiled identity for h = 100, w = 100, on cpu
              |  %0 = input "grid" : u8{_X: 100, _Y: 100}   caller's tensor, 9.8 KiB
              |  out "out0" = %0                            copied into the output tensor, 9.8 KiB
              |  memory per run: 0 B for constants, 0 B for intermediates, 9.8 KiB for outputs (run only)""".stripMargin
          )
        }
    }

  test("guide.md › Views"):
    val prep = Program("prep")(EmptyTuple)(_ => weights.reshape(Shape(_Z := 9)).broadcast(_X := H, _Y := W).pivot(_Z, _W))
    val neighbours = Program("neighbours")(Input[U8]("grid", ShapeExpr(_X := H, _Y := W))) { g =>
      g.translate(Offset(_X := 1)).join(_Z, g, g.translate(Offset(_X := -1))).reduce(_Z)(Sum)
    }
    CpuExecutor.resource[IO].use { ex =>
      ex.compile(prep, Sizing(H := 2, W := 2)).map { c =>
        assertEquals(
          c.explain,
          """compiled prep for h = 2, w = 2, on cpu
            |  %0 = const : u8{_X: 3, _Y: 3}                                   new tensor per run, 9 B
            |  %1 = reshape %0 to {_Z: 9} : u8{_Z: 9}                          view of %0, no memory
            |  %2 = broadcast %1 to {_X: h, _Y: w} : u8{_X: 2, _Y: 2, _Z: 9}   view of %0, no memory
            |  %3 = pivot %2 _Z <-> _W : u8{_X: 2, _Y: 2, _W: 9}               view of %0, no memory
            |  out "out0" = %3                                                 copied into the output tensor, 36 B
            |  memory per run: 9 B for constants, 0 B for intermediates, 36 B for outputs (run only)""".stripMargin
        )
      } *>
        ex.compile(neighbours, Sizing(H := 3, W := 3)).map { c =>
          assertEquals(
            c.explain,
            """compiled neighbours for h = 3, w = 3, on cpu
              |  %0 = input "grid" : u8{_X: 3, _Y: 3}                      caller's tensor, 9 B
              |  %1 = translate %0 by {_X: 1} fill 0 : u8{_X: 3, _Y: 3}    view of %0, no memory
              |  %2 = translate %0 by {_X: -1} fill 0 : u8{_X: 3, _Y: 3}   view of %0, no memory
              |  %3 = join %1, %0, %2 along _Z : u8{_X: 3, _Y: 3, _Z: 3}   view of %0, no memory
              |  %4 = reduce %3 over _Z with sum : u8{_X: 3, _Y: 3}        new tensor per run, 9 B
              |  out "out0" = %4                                           copied into the output tensor, 9 B
              |  memory per run: 0 B for constants, 9 B for intermediates, 9 B for outputs (run only)""".stripMargin
          )
        }
    }

  // --- docs/operations.md --------------------------------------------------------------------

  private val v123 = u8(v(3))(1, 2, 3)

  test("operations.md › translate"):
    val sq = u8(m(3, 3))(1, 2, 3, 4, 5, 6, 7, 8, 9)
    assertEquals(message(Input[U8]("in", v(3)).translate(Offset(_X := 1), fill = 256)), "256 is not a valid u8")
    check(v123.translate(Offset(_X := 1)), List(0, 1, 2)) *>
      check(v123.translate(Offset(_X := -1)), List(2, 3, 0)) *>
      check(v123.translate(Offset(_X := 1), fill = 9), List(9, 1, 2)) *>
      check(v123.translate(Offset(_X := 3), fill = 5), List(5, 5, 5)) *>
      check(sq.translate(Offset(_X := 1, _Y := -1)), List(0, 4, 5, 0, 7, 8, 0, 0, 0))

  test("operations.md › slice"):
    val m16 = i32(m(4, 4))((0 until 16)*)
    assertEquals(
      message(i32(v(4))(0, 1, 2, 3).slice(Index(_X := 3), Shape(_X := 2))),
      "slice from {_X: 3} size {_X: 2} does not fit inside its input, which has size 4 along _X"
    )
    check(m16.slice(Index(_X := 1, _Y := 1), Shape(_X := 2, _Y := 2)), List(5, 6, 9, 10)) *>
      check(m16.slice(Index(_Y := 2), Shape(_X := 4)), List(8, 9, 10, 11))

  test("operations.md › broadcast"):
    val in = Input[U8]("in", v(3))
    assertEquals(message(in.broadcast(_Y := 0)), "broadcast size along _Y must be >= 1, got 0")
    assertEquals(message(in.broadcast(_Y := 2, _Y := 4)), "dimension _Y is given more than once")
    assertEquals(message(in.broadcast(_X := 4)), "broadcast to {_X: 4} needs a multiple of the input's size 3 along _X")
    check(v123.broadcast(_Y := 2), List(1, 2, 3, 1, 2, 3)) *>
      check(v123.broadcast(_X := 6), List(1, 2, 3, 1, 2, 3)) *>
      check(u8(v(2))(1, 2).broadcast(_X := 4, _Z := 2), List(1, 2, 1, 2, 1, 2, 1, 2))

  test("operations.md › reshape"):
    val m32 = u8(m(3, 2))(0, 1, 2, 3, 4, 5)
    assertEquals(
      message(Input[U8]("in", ShapeExpr(_X := Size("h"))).reshape(Shape(_X := 2))),
      "reshape needs an input of concrete shape, got {_X: h}"
    )
    assertEquals(message(m32.reshape(Shape(_X := 5))), "reshape to {_X: 5} has 5 elements, but its input has 6")
    check(m32.reshape(Shape(_X := 6)), List(0, 1, 2, 3, 4, 5)) *>
      check(m32.reshape(Shape(_X := 2, _Y := 3)), List(0, 1, 2, 3, 4, 5))

  test("operations.md › pivot"):
    check(u8(m(3, 2))(0, 1, 2, 3, 4, 5).pivot(_X, _Y), List(0, 3, 1, 4, 2, 5))

  test("operations.md › join"):
    val a = u8(v(3))(1, 2, 3)
    val b = u8(v(3))(4, 5, 6)
    assertEquals(
      message(Input[U8]("a", ShapeExpr(_X := Size("h"))).join(_X, Input[U8]("b", v(2)))),
      "join along _X needs a known size along _X, but part 1 has size h"
    )
    assertEquals(
      message(Input[U8]("a", m(3, 3)).join(_Z, Input[U8]("b", m(3, 4)))),
      "join along _Z needs every part to have the same size along _Y, but part 1 has 3 and part 2 has 4"
    )
    val p = Program("p")((Input[U8]("a", ShapeExpr(_X := H)), Input[U8]("b", ShapeExpr(_X := W))))((x, y) => x.join(_Y, y))
    val x5 = u8(v(5))(1, 2, 3, 4, 5)
    CpuExecutor.resource[IO].use(_.compile(p, Sizing(H := 3, W := 4))).intercept[CompileException].map { e =>
      assertEquals(e.getMessage, "join along _Y needs every part to have the same size along _X, but part 1 has h = 3 and part 2 has w = 4")
    } *>
      check(a.join(_Y, b), List(1, 2, 3, 4, 5, 6)) *>
      check(a.join(_X, b), List(1, 2, 3, 4, 5, 6)) *>
      check(u8(m(2, 2))(1, 2, 3, 4).join(_X, u8(Shape(_Y := 2))(5, 6)), List(1, 2, 5, 3, 4, 6)) *>
      check(x5.slice(Index(_X := 3), Shape(_X := 2)).join(_X, x5.slice(Index.origin, Shape(_X := 3))), List(4, 5, 1, 2, 3))

  test("operations.md › reduce"):
    val m6 = i32(m(3, 2))(1, 2, 3, 4, 5, 6)
    assertEquals(message(Input[U8]("in", m(3, 3)).reduce(_X, _Y, _X)(Sum)), "reduce names _X twice")
    check(m6.reduce(_X)(Sum), List(6, 15)) *>
      check(m6.reduce(_Y)(Sum), List(5, 7, 9)) *>
      check(m6.reduce(_X, _Y)(Sum), List(21)) *>
      check(m6.reduce(_X)(Max), List(3, 6)) *>
      check(m6.reduce(_Y)(Product), List(4, 10, 18)) *>
      check(u8(v(2))(200, 100).reduce(_X)(Sum), List(44))

  test("operations.md › cast"):
    val f = f64(v(3))(300.7, -3.2, Double.NaN)
    check(i32(v(3))(300, -1, 255).cast[U8], List(44, 255, 255)) *>
      check(f.cast[U8], List(255, 0, 0)) *>
      check(f.cast[I32], List(300, -3, 0))

  test("operations.md › gather"):
    val squares   = i32(v(5))(0, 1, 4, 9, 16)
    val picks     = u8(v(4))(3, 0, 4, 1)
    val positions = u8(m(3, 2))(0, 1, 2, 4, 4, 3)
    val strays    = i32(v(4))(-1, 2, 5, 9)
    assert(compileErrors("DocExamplesSpec.squares.gather(DocExamplesSpec.floats)").nonEmpty)
    assertEquals(
      message(Input[I32]("t", m(3, 2)).gather(picks)),
      "gather needs a table along at most one dimension, but its shape is {_X: 3, _Y: 2}"
    )
    assertEquals(message(Input[U8]("t", v(3)).gather(picks, OutOfBounds.Fill(300))), "300 is not a valid u8")
    check(squares.gather(picks), List(9, 0, 16, 1)) *>
      check(squares.gather(positions), List(0, 1, 4, 16, 16, 9)) *>
      check(squares.gather(strays), List(0, 4, 0, 0)) *>
      check(squares.gather(strays, OutOfBounds.Fill(-1)), List(-1, 4, -1, -1)) *>
      check(squares.gather(strays, OutOfBounds.Clamp), List(0, 4, 16, 16))

  test("operations.md › matmul"):
    val sq = Input[I32]("m", m(2, 2))
    assertEquals(message(sq.matmul(Input[I32]("c", Shape(_X := 2, _Z := 2)))), "matmul needs matrices along _X and _Y, but the right one has dimension _Z")
    assertEquals(
      message(sq.matmul(Input[I32]("c", m(2, 3)))),
      "matmul needs the left matrix's size along _X to equal the right one's along _Y, but they are 2 and 3"
    )
    check(i32(m(3, 2))(0, 1, 2, 3, 4, 5).matmul(i32(m(2, 3))(0, 1, 2, 3, 4, 5)), List(10, 13, 28, 40))

  test("operations.md › crossCorrelate"):
    val k    = i32(v(3))(1, 10, 100)
    val v4   = i32(v(4))(1, 2, 3, 4)
    val grid = Input[I32]("grid", m(3, 3))
    assertEquals(
      message(grid.crossCorrelate(Input[I32]("k", ShapeExpr(_X := Size("n"))))),
      "crossCorrelate needs a kernel of known size, but its shape is {_X: n}"
    )
    assertEquals(message(grid.crossCorrelate(i32(v(2))(1, 1))), "crossCorrelate needs an offset for a kernel of even size 2 along _X")
    val g2 = Input[I32]("g", v(2))
    assertEquals(message(g2.crossCorrelate(k, fill = 1, wrap = true)), "crossCorrelate wraps around or fills beyond the edges, not both")
    assertEquals(
      message(Input[I32]("g", ShapeExpr(_X := Size("n"))).crossCorrelate(k, wrap = true)),
      "crossCorrelate with wrap needs known sizes, but the tensor has size n along _X"
    )
    assertEquals(
      message(g2.crossCorrelate(k, offset = Some(Offset(_X := 1)), wrap = true)),
      "a kernel that wraps around can reach at most the tensor's size beyond an edge, but along _X it reaches 3 cells and the size is 2"
    )
    check(v4.crossCorrelate(k), List(210, 321, 432, 43)) *>
      check(v4.crossCorrelate(k, offset = Some(Offset.zero)), List(321, 432, 43, 4)) *>
      check(v4.crossCorrelate(k, wrap = true), List(214, 321, 432, 143)) *>
      check(i32(m(3, 3))((0 until 9)*).crossCorrelate(i32(m(3, 3))(0, 1, 2, 2, 1, 0, 0, 0, 1)), List(4, 6, 4, 12, 23, 15, 17, 33, 27))

  test("operations.md › Element-wise arithmetic from join and reduce"):
    val a = i32(v(3))(1, 2, 3)
    val b = i32(v(3))(4, 5, 6)
    check(a.join(_W, b).reduce(_W)(Product), List(4, 10, 18)) *>
      check(a.join(_W, b).reduce(_W)(Sum), List(5, 7, 9)) *>
      check(a.join(_W, b).reduce(_W)(Max), List(4, 5, 6))

  test("operations.md › Encode, then look up"):
    val rule30 = u8(v(8))(0, 1, 1, 1, 1, 0, 0, 0)
    val k421   = u8(v(3))(4, 2, 1)
    val cells  = u8(v(5))(0, 0, 1, 0, 0)
    check(cells.crossCorrelate(k421), List(0, 1, 2, 4, 0)) *>
      check(rule30.gather(cells.crossCorrelate(k421)), List(0, 1, 1, 1, 0))

  test("guide.md › Plain values in operations"):
    val w = Size("w")
    val h = Size("h")
    val p = Program("p")(Input[U8]("n", ShapeExpr(_X := w, _Y := h)))(_ === 3)
    assertEquals(
      p.show,
      """program p
        |  %0 = input "n" : u8{_X: w, _Y: h}
        |  %1 = const : u8{} = [3]
        |  %2 = broadcast %1 to {_X: w, _Y: h} : u8{_X: w, _Y: h}
        |  %3 = compare %0 eq %2 : bool{_X: w, _Y: h}
        |  out "out0" = %3""".stripMargin
    )
    assertEquals(message(Input[U8]("n", Shape(_X := 2)) === 300), "300 is not a valid u8")

  test("operations.md › compare"):
    val v  = u8(Shape(_X := 3))(1, 5, 3)
    val w  = u8(Shape(_X := 3))(1, 2, 3)
    val fs = f64(Shape(_X := 2))(Double.NaN, -0.0)
    check(v === 3, List(false, false, true)) *>
      check(v > 2, List(false, true, true)) *>
      check(v.compare(Le, w), List(true, false, true)) *>
      check(fs === fs, List(false, true))

  test("operations.md › select"):
    val v = u8(Shape(_X := 3))(1, 5, 3)
    check((v > 2).select(v, 0), List(0, 5, 3)) *>
      check((v === 3).select[I32](-1, 7), List(7, 7, -1))

  test("operations.md › reduceWindow"):
    val v = i32(Shape(_X := 4))(1, 2, 3, 4)
    check(v.reduceWindow(Shape(_X := 3))(Sum), List(3, 6, 9, 7)) *>
      check(v.reduceWindow(Shape(_X := 3))(Max), List(2, 3, 4, 4)) *>
      check(v.reduceWindow(Shape(_X := 3), fill = Some(100))(Sum), List(103, 6, 9, 107)) *>
      check(v.reduceWindow(Shape(_X := 2), offset = Some(Offset.zero))(Sum), List(3, 5, 7, 4)) *>
      check(v.reduceWindow(Shape(_X := 2), step = Shape(_X := 2), offset = Some(Offset.zero))(Sum), List(3, 7))

  test("operations.md › map"):
    val u    = f32(Shape(_X := 4))(1f, 2f, 3f, 4f)
    val prev = f32(Shape(_X := 4))(0f, 2f, 4f, 8f)
    val lap  = f32(Shape(_X := 4))(4f, 0f, -4f, 8f)
    val x    = i32(Shape(_X := 6))(-3, -1, 0, 1, 5, 9)
    val vs   = f32(Shape(_X := 3))(1f, 2f, 3f)
    val t    = Const.scalar[F32](0.5f)
    check(map(u, prev, lap)((u, p, l) => u * 2.0 - p + l * 0.25), List(3f, 2f, 1f, 2f)) *>
      check(map(x)(a => (a > 0 && a < 6).select(a, -100)), List(-100, -100, -100, 1, 5, -100)) *>
      check(map(x)(a => a / 2 + a % 2), List(-2, -1, 0, 1, 3, 5)) *>
      check(map(vs, t)((x, t) => x + t), List(1.5f, 2.5f, 3.5f)) *>
      check(map(f64(Shape(_X := 3))(1.0, 2.0, 3.0), f64(Shape(_X := 3))(0.5, 0.5, 0.5)) { (a, b) =>
        val d = a - b
        d * d + d
      }, List(0.75, 3.75, 8.75))

  test("operations.md › map: printing"):
    val (a, b, c) = (Input[F32]("a", Shape(_X := 4)), Input[F32]("b", Shape(_X := 4)), Input[F32]("c", Shape(_X := 4)))
    val wave = Program("p")((a, b, c))((u, p, l) => map(u, p, l)((u, p, l) => u * 2.0 - p + l * 0.25))
    assert(wave.show.linesIterator.contains("  %3 = map %0, %1, %2 { a * 2.0 - b + c * 0.25 } : f32{_X: 4}"), wave.show)
    val (x, y) = (Input[F64]("x", Shape(_X := 3)), Input[F64]("y", Shape(_X := 3)))
    val shared = Program("p")((x, y)) { (x, y) =>
      map(x, y) { (a, b) =>
        val d = a - b
        d * d + d
      }
    }
    assert(shared.show.linesIterator.contains("  %2 = map %0, %1 { let s1 = a - b; s1 * s1 + s1 } : f64{_X: 3}"), shared.show)

  test("operations.md › map: errors"):
    val e = intercept[IllegalArgumentException](
      map(Const.scalar[I32](1), i32(Shape(_X := 3))(1, 2, 3), i32(Shape(_X := 2))(1, 2))((s, a, b) => a + b + s)
    )
    assertEquals(e.getMessage, "map needs its operands to have the same shape, but operand 2 has size 3 along _X and operand 3 has 2")
    assertEquals(message(map(u8(Shape(_X := 2))(1, 2))(n => n + 300)), "300 is not a valid u8")

  BlockDocExamples.all.foreach { (name, e, expected) =>
    test(name):
      values(e.asInstanceOf[Expr[Any]])(using e.elemType.asInstanceOf[ElemType[Any]]).map { vs =>
        assert(BlockDocExamples.agrees(vs, expected), s"got $vs, expected $expected")
      }
  }

  test("guide.md › Element-wise formulas with map"):
    val u    = Input[F32]("u", ShapeExpr(_X := W, _Y := H))
    val prev = Input[F32]("prev", ShapeExpr(_X := W, _Y := H))
    val lap  = Input[F32]("lap", ShapeExpr(_X := W, _Y := H))
    val next = map(u, prev, lap)((u, p, l) => u * 2.0 - p + l * 0.25)
    assertEquals(next.shape, ShapeExpr(_X := W, _Y := H))
    val counts = u8(Shape(_X := 3))(0, 2, 8)
    val field  = f32(Shape(_X := 4))(1f, 2f, 3f, 4f)
    val mask   = Const.fromArray[Bool](Shape(_X := 4))(Array(true, false, true, false))
    val c      = 3.0
    // ripples: a loop with a scalar time in its state
    val f     = Input[F32]("field", ShapeExpr(_X := W))
    val time  = Input[F32]("t", Shape.scalar)
    val ripples = Loop("ripples")((f, time)) { (f, t) =>
      (map(f, t)((x, t) => x + (t * 3.0).sin), map(t)(t => t + 0.1))
    }
    assert(ripples.show.nonEmpty)
    assertEquals(map(time)(t => t + 0.1).shape, ShapeExpr.scalar)
    check(map(counts)(n => n.cast[F32] / 8), List(0f, 0.25f, 1f)) *>
      check(map(field, mask)((x, m) => m.select(x * 10, 0)), List(10f, 0f, 30f, 0f)) *>
      check(map(field)(x => x * c * c), List(9f, 18f, 27f, 36f)) *>
      check(map(field, mask)((x, m) => m.select[F32](0.0, x)), List(0f, 2f, 0f, 4f)) *>
      IO(assertEquals(message(map(counts)(n => n + 300)), "300 is not a valid u8"))

end DocExamplesSpec

object DocExamplesSpec:
  val H: Size = Size("h")
  val W: Size = Size("w")
  val N: Size = Size("n")

  val grid: Input[U8] = Input[U8]("grid", ShapeExpr(_X := H, _Y := W))
  val weights: Const[U8] =
    Const.tabulate[U8](Shape(_X := 3, _Y := 3))(i => if i(_X) == 1 && i(_Y) == 1 then 1 else 2)

  val pairs = Program("pairs")(Input[U8]("cells", ShapeExpr(_X := N))) { c =>
    c.join(_Z, c.translate(Offset(_X := 1))).reduce(_Z)(Sum)
  }

  // Only for compile-time checks.
  val squares: Const[I32] = Const.fromArray[I32](Shape(_X := 5))(Array(0, 1, 4, 9, 16))
  val floats: Input[F32]  = Input[F32]("floats", Shape(_X := 2))

end DocExamplesSpec
