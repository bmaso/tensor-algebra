package bmaso.tensoralg.examples.video

import bmaso.tensoralg.*
import bmaso.tensoralg.pjrt.{NeedsPlugin, PjrtTesting}
import cats.effect.{IO, Resource}
import cats.syntax.all.*
import munit.CatsEffectSuite

/** Frame programs on an executor: coloring, scaling, and their errors. */
abstract class FramesSuite(executor: Resource[IO, Executor[IO]]) extends CatsEffectSuite:

  /** The bytes of `e`, which needs no inputs. */
  private def bytes(e: Expr[U8]): IO[List[Int]] =
    executor.use(_.compile(Program("p")(EmptyTuple)(_ => e), Sizing.empty).flatMap { c =>
      c.run(EmptyTuple).use(out => IO(out.toArray.toList))
    })

  private def floats(e: Expr[F32]): IO[List[Float]] =
    executor.use(_.compile(Program("p")(EmptyTuple)(_ => e), Sizing.empty).flatMap { c =>
      c.run(EmptyTuple).use(out => IO(out.toArray.toList))
    })

  private def field(w: Int, h: Int)(values: Float*): Const[F32] = Const.fromArray[F32](Shape(_X := w, _Y := h))(values.toArray)

  private def rgb(c: Rgb): List[Int] = List(c.r, c.g, c.b)

  test("colored: each value's color, in rgb24 order, clamped outside the range, NaN magenta"):
    val m = Colormap.sequential
    // the middle of buckets 10, 200 and 255 of the range 0 to 1, and values outside it
    val vs = List(10.5f / 256, 200.5f / 256, 255.5f / 256, -0.5f, 3f, Float.NaN, Float.NegativeInfinity, Float.PositiveInfinity)
    bytes(Frames.colored(field(4, 2)(vs*), m, 0.0, 1.0)).map { b =>
      val expected = List(m.colors(10), m.colors(200), m.colors(255), m.colors(0), m.colors(255), m.nan, m.colors(0), m.colors(255))
      assertEquals(b, expected.flatMap(rgb))
    }

  test("colored: a frame's shape is {_X: 3, _Y: width, _Z: height}, pixels row by row"):
    val f = Frames.colored(field(2, 3)(0f, 1f, 2f, 3f, 4f, 5f), Colormap.grayscale, -0.4, 5.6)
    assertEquals(f.shape, ShapeExpr(_X := 3, _Y := 2, _Z := 3))
    bytes(f).map { b =>
      // value v is in bucket floor((v + 0.4) × 256 / 6), none of them near a bucket's edge
      val grays = List(0.0, 1.0, 2.0, 3.0, 4.0, 5.0).map(v => ((v + 0.4) * 256 / 6).toInt)
      assertEquals(b, grays.flatMap(g => List(g, g, g)))
    }

  test("colored with an overlay: masked cells take its color, NaN stays green, the rest unchanged"):
    val m    = Colormap.dolphin
    val vs   = List(-1f, 0f, 1f, Float.NaN, 0.5f, -0.5f)
    val mask = Const.fromArray[Bool](Shape(_X := 3, _Y := 2))(Array(false, true, false, false, true, false))
    (bytes(Frames.colored(field(3, 2)(vs*), m, -1.0, 1.0, Some((mask, Colormap.Wall)))), bytes(Frames.colored(field(3, 2)(vs*), m, -1.0, 1.0)))
      .flatMapN { (masked, plain) =>
        IO {
          val pixels = masked.grouped(3).toList
          val before = plain.grouped(3).toList
          assertEquals(pixels(1), rgb(Colormap.Wall))
          assertEquals(pixels(4), rgb(Colormap.Wall))
          assertEquals(pixels(3), rgb(m.nan))
          List(0, 2, 3, 5).foreach(k => assertEquals(pixels(k), before(k)))
        }
      }

  test("discrete: cells as indices into a few colors, past the end the last"):
    val cells = Const.fromArray[U8](Shape(_X := 3, _Y := 2))(Array(0, 1, 1, 0, 2, 0))
    val two   = Colormap.twoColor()
    bytes(Frames.discrete(cells, two)).map { b =>
      assertEquals(b, List(two(0), two(1), two(1), two(0), two(1), two(0)).flatMap(rgb))
    }

  test("downscale: each block becomes its average"):
    val f = field(4, 2)(1f, 3f, 5f, 7f, 9f, 11f, 13f, 15f)
    floats(Frames.downscale(f, 2)).map(assertEquals(_, List(6f, 10f))) *>
      floats(Frames.downscale(f, 1)).map(assertEquals(_, List(1f, 3f, 5f, 7f, 9f, 11f, 13f, 15f)))

  test("upscale: each cell becomes a block"):
    val cells = Const.fromArray[U8](Shape(_X := 2, _Y := 2))(Array(1, 2, 3, 4))
    val up    = Frames.upscale(cells, 2)
    assertEquals(up.shape, ShapeExpr(_X := 4, _Y := 4))
    bytes(up).map(assertEquals(_, List(1, 1, 2, 2, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4)))

  test("scaling down then up keeps a field of constant blocks"):
    val f = field(4, 4)((0 until 16).map(i => ((i % 4) / 2 + 2 * ((i / 4) / 2)).toFloat)*)
    floats(Frames.upscale(Frames.downscale(f, 2), 2)).map(assertEquals(_, (0 until 16).map(i => ((i % 4) / 2 + 2 * ((i / 4) / 2)).toFloat).toList))

  test("errors"):
    val f = field(6, 4)(Seq.fill(24)(0f)*)
    assertEquals(intercept[IllegalArgumentException](Frames.downscale(f, 4)).getMessage,
      "requirement failed: downscale by 4 needs sizes divisible by 4, but the field is 6 along _X")
    assertEquals(intercept[IllegalArgumentException](Frames.upscale(f, 0)).getMessage,
      "requirement failed: a scale factor must be at least 1, not 0")
    assertEquals(intercept[IllegalArgumentException](Frames.colored(f, Colormap.grayscale, 1.0, 1.0)).getMessage,
      "requirement failed: a colormap's range must run upwards, but it is 1.0 to 1.0")
    val N = Size("n")
    assert(intercept[IllegalArgumentException](Frames.upscale(Input[F32]("x", ShapeExpr(_X := N, _Y := 2)), 2)).getMessage
      .contains("numeric sizes"))
    IO.unit

end FramesSuite

class FramesSpec     extends FramesSuite(CpuExecutor.resource[IO])
class PjrtFramesSpec extends FramesSuite(PjrtTesting.executor) with NeedsPlugin
