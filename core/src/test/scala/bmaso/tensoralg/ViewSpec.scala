package bmaso.tensoralg

import cats.effect.IO
import munit.CatsEffectSuite

import OperationTesting.{result, resultAs}

class ViewSpec extends CatsEffectSuite:

  // --- ViewShape, with no memory -------------------------------------------------------------

  private val sq4 = ViewShape.dense(Shape(_X := 4, _Y := 4))

  test("a dense layout has the usual strides and is contiguous"):
    val v = ViewShape.dense(Shape(_X := 2, _Y := 3, _Z := 4))
    assertEquals(v.strides.toList, List(1L, 2L, 6L))
    assertEquals(v.base, 0L)
    assert(v.isContiguous)

  test("slicing moves the base and keeps the strides"):
    val interior = sq4.sliced(Index(_X := 1, _Y := 1), Shape(_X := 2, _Y := 2))
    assertEquals(interior.base, 5L)
    assertEquals(interior.strides.toList, List(1L, 4L))
    assert(!interior.isContiguous)
    val row = sq4.sliced(Index(_Y := 2), Shape(_X := 4))
    assertEquals(row.base, 8L)
    assertEquals(row.strides.toList, List(1L))
    assert(row.isContiguous, "a full row is contiguous, even with a base offset")

  test("broadcasting from size 1 gives stride 0"):
    val v = ViewShape.dense(Shape(_X := 3)).broadcastFromOne(Shape(_X := 3, _Y := 2))
    assertEquals(v.strides.toList, List(1L, 0L))
    assert(!v.isContiguous)

  test("pivoting exchanges strides"):
    val v = ViewShape.dense(Shape(_X := 3, _Y := 2)).pivoted(_X, _Y, Shape(_X := 2, _Y := 3))
    assertEquals(v.strides.toList, List(3L, 1L))
    assert(!v.isContiguous)

  test("reshaping is possible only from a contiguous layout"):
    val row = sq4.sliced(Index(_Y := 2), Shape(_X := 4))
    val r   = row.reshaped(Shape(_X := 2, _Y := 2))
    assertEquals(r.map(_.base), Some(8L))
    assertEquals(r.map(_.strides.toList), Some(List(1L, 2L)))
    assertEquals(ViewShape.dense(Shape(_X := 3, _Y := 2)).pivoted(_X, _Y, Shape(_X := 2, _Y := 3)).reshaped(Shape(_X := 6)), None)

  test("a chain of views is still one view"):
    val v = sq4.sliced(Index(_X := 1, _Y := 1), Shape(_X := 2, _Y := 3)).pivoted(_X, _Y, Shape(_X := 3, _Y := 2))
    assertEquals(v.base, 5L)
    assertEquals(v.strides.toList, List(4L, 1L))

  // --- through the executor ------------------------------------------------------------------

  private val H = Size("h")
  private val W = Size("w")
  private val weights =
    Const.tabulate[U8](Shape(_X := 3, _Y := 3))(i => if i(_X) == 1 && i(_Y) == 1 then 1 else 2)
  private val prep =
    Program("prep")(EmptyTuple)(_ => weights.reshape(Shape(_Z := 9)).broadcast(_X := H, _Y := W).pivot(_Z, _W))

  test("reshape, broadcast and pivot of a constant: values"):
    CpuExecutor.resource[IO].use(ex => ex.compile(prep, Sizing(H := 2, W := 2)).flatMap { c =>
      c.run(EmptyTuple).use { out =>
        IO(assertEquals(out.toArray.toList, List(2, 2, 2, 2, 1, 2, 2, 2, 2).flatMap(v => List.fill(4)(v))))
      }
    })

  test("reshape, broadcast and pivot of a constant: show"):
    assertEquals(
      prep.show,
      """program prep
        |  %0 = const : u8{_X: 3, _Y: 3} = [2, 2, 2, 2, 1, 2, 2, 2, 2]
        |  %1 = reshape %0 to {_Z: 9} : u8{_Z: 9}
        |  %2 = broadcast %1 to {_X: h, _Y: w} : u8{_X: h, _Y: w, _Z: 9}
        |  %3 = pivot %2 _Z <-> _W : u8{_X: h, _Y: w, _W: 9}
        |  out "out0" = %3""".stripMargin
    )

  test("reshape, broadcast and pivot of a constant: every node is a view"):
    CpuExecutor.resource[IO].use(_.compile(prep, Sizing(H := 2, W := 2))).map { c =>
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
    }

  private val m        = Input[U8]("m", Shape(_X := 3, _Y := 2))
  private val reshapes = Program("reshapes")(m) { x =>
    (
      x.pivot(_X, _Y).reshape(Shape(_X := 6)),                    // not contiguous: copied
      x.slice(Index(_Y := 1), Shape(_X := 3)).reshape(Shape(_Y := 3)) // contiguous: a view
    )
  }

  test("reshaping a contiguous view is a view; a non-contiguous one is a copy"):
    CpuExecutor.resource[IO].use(ex => ex.compile(reshapes, Sizing.empty).flatMap { c =>
      assertEquals(
        c.explain,
        """compiled reshapes on cpu
          |  %0 = input "m" : u8{_X: 3, _Y: 2}                     caller's tensor, 6 B
          |  %1 = pivot %0 _X <-> _Y : u8{_X: 2, _Y: 3}            view of %0, no memory
          |  %2 = reshape %1 to {_X: 6} : u8{_X: 6}                copy of %1 (not contiguous), 6 B
          |  %3 = slice %0 from {_Y: 1} size {_X: 3} : u8{_X: 3}   view of %0, no memory
          |  %4 = reshape %3 to {_Y: 3} : u8{_Y: 3}                view of %0, no memory
          |  out "out0" = %2                                       copied into the output tensor, 6 B
          |  out "out1" = %4                                       copied into the output tensor, 3 B
          |  memory per run: 0 B for constants, 6 B for intermediates, 9 B for outputs (run only)""".stripMargin
      )
      HostTensor.fromArray[IO, U8](Shape(_X := 3, _Y := 2))((0 until 6).toArray).use { t =>
        c.run(t).use { (copied, viewed) =>
          IO {
            assertEquals(copied.toArray.toList, List(0, 3, 1, 4, 2, 5))
            assertEquals(viewed.toArray.toList, List(3, 4, 5))
          }
        }
      }
    })

  test("translate reads its input through a view"):
    val m3x2 = Shape(_X := 3, _Y := 2)
    result[U8](m3x2)((0 until 6).toArray)(_.pivot(_X, _Y).translate(Offset(_X := 1)))
      .map(assertEquals(_, List(0, 0, 0, 1, 0, 2))) *>
      result[U8](Shape(_X := 4, _Y := 4))((0 until 16).toArray)(
        _.slice(Index(_X := 1, _Y := 1), Shape(_X := 2, _Y := 2)).translate(Offset(_Y := -1), fill = 9)
      ).map(assertEquals(_, List(9, 10, 9, 9))) // slice is [5, 6, 9, 10]; shifted down one row

  // --- joins combined with other views ------------------------------------------------------

  private val m3x2 = Shape(_X := 3, _Y := 2) // rows [0, 1, 2] and [3, 4, 5]
  private val materializing = CpuExecutor.resourceWith[IO](StoragePolicy.materializeAll)

  /** `op` on the 3×2 matrix 0 until 6, with views and with every view materialized. */
  private def onM(op: Expr[U8] => Expr[U8], expected: List[Int]): IO[Unit] =
    result[U8](m3x2)((0 until 6).toArray)(op).map(assertEquals(_, expected)) *>
      result[U8](m3x2, materializing)((0 until 6).toArray)(op).map(assertEquals(_, expected))

  private def row(y: Int)(m: Expr[U8]): Expr[U8] = m.slice(Index(_Y := y), Shape(_X := 3))
  private def rejoined(m: Expr[U8]): Expr[U8]    = row(0)(m).join(_Y, row(1)(m))

  test("rows sliced out and joined again are the matrix"):
    onM(rejoined, (0 until 6).toList)

  test("a reshape of a join is a copy"):
    onM(m => rejoined(m).reshape(Shape(_X := 6)), (0 until 6).toList) *>
      CpuExecutor.resource[IO].use(_.compile(Program("p")(Input[U8]("m", m3x2))(m => rejoined(m).reshape(Shape(_X := 6))), Sizing.empty)).map { c =>
        val line = c.explain.linesIterator.find(_.contains(" = reshape ")).getOrElse("")
        assert(line.endsWith("copy of %3 (not contiguous), 6 B"), line)
      }

  test("a pivot of a join"):
    onM(m => rejoined(m).pivot(_X, _Y), List(0, 3, 1, 4, 2, 5))

  test("a slice of a join, across its parts"):
    onM(m => m.join(_Y, m).slice(Index(_Y := 1), Shape(_X := 3, _Y := 2)), List(3, 4, 5, 0, 1, 2)) *>
      onM(m => m.join(_Y, m).slice(Index(_X := 1, _Y := 1), Shape(_X := 2, _Y := 2)), List(4, 5, 1, 2))

  test("a repeat of a join"):
    onM(m => rejoined(m).broadcast(_Y := 4), (0 until 6).toList ++ (0 until 6).toList)

  test("a broadcast of a join from size 1"):
    onM(m => rejoined(m).broadcast(_Z := 2), (0 until 6).toList ++ (0 until 6).toList)

  test("a translate of a join along the row dimension reads across parts"):
    onM(m => row(0)(m).join(_X, row(1)(m)).translate(Offset(_X := 1)), List(0, 0, 1, 2, 3, 4))

  test("a join of pivots"):
    onM(m => m.pivot(_X, _Y).join(_X, m.pivot(_X, _Y)), List(0, 3, 0, 3, 1, 4, 1, 4, 2, 5, 2, 5))

  // --- translates and repeats as views -------------------------------------------------------

  test("translates of a slice, a pivot and a join"):
    onM(m => m.slice(Index(_X := 1), Shape(_X := 2, _Y := 2)).translate(Offset(_X := 1), fill = 9), List(9, 1, 9, 4)) *>
      onM(_.pivot(_X, _Y).translate(Offset(_Y := 1)), List(0, 0, 0, 3, 1, 4)) *>
      onM(m => m.join(_Y, m).translate(Offset(_Y := -1), fill = 7), List(3, 4, 5, 0, 1, 2, 3, 4, 5, 7, 7, 7))

  test("slices of a translate: losing the mask, and keeping part of it"):
    onM(_.translate(Offset(_X := 1)).slice(Index(_X := 1), Shape(_X := 2, _Y := 2)), List(0, 1, 3, 4)) *>
      onM(_.translate(Offset(_X := 1, _Y := 1), fill = 9).slice(Index.origin, Shape(_X := 2, _Y := 2)), List(9, 9, 9, 0))

  test("a pivot, a join and a repeat of a translate"):
    onM(_.translate(Offset(_X := 1), fill = 9).pivot(_X, _Y), List(9, 9, 0, 3, 1, 4)) *>
      onM(m => m.translate(Offset(_X := 1), fill = 9).join(_X, m), List(9, 0, 1, 0, 1, 2, 9, 3, 4, 3, 4, 5)) *>
      onM(_.translate(Offset(_X := 1), fill = 9).broadcast(_X := 6), List(9, 0, 1, 9, 0, 1, 9, 3, 4, 9, 3, 4))

  test("nested translates with different fills"):
    onM(_.translate(Offset(_X := 1), fill = 9).translate(Offset(_X := 1), fill = 8), List(8, 9, 0, 8, 9, 3))

  test("a translate past the edge is all fill"):
    onM(_.translate(Offset(_X := 5), fill = 4), List.fill(6)(4))

  test("a slice across a tile boundary, and a pivot of a repeat"):
    onM(_.broadcast(_X := 6).slice(Index(_X := 2), Shape(_X := 3, _Y := 2)), List(2, 0, 1, 5, 3, 4)) *>
      onM(_.broadcast(_Y := 4).pivot(_X, _Y), List(0, 3, 0, 3, 1, 4, 1, 4, 2, 5, 2, 5))

  test("reductions over translates and repeats, along and across rows"):
    onM(_.translate(Offset(_X := 1), fill = 9).reduce(_X)(Sum), List(10, 16)) *>
      onM(_.translate(Offset(_X := 1), fill = 9).reduce(_X)(Max), List(9, 9)) *>
      onM(_.translate(Offset(_Y := 1), fill = 9).reduce(_X)(Sum), List(27, 3)) *>
      onM(_.translate(Offset(_Y := 1), fill = 9).reduce(_Y)(Sum), List(9, 10, 11)) *>
      onM(_.broadcast(_X := 6).reduce(_X)(Sum), List(6, 24))

  test("a reshape of a translate is a copy"):
    onM(_.translate(Offset(_X := 1), fill = 9).reshape(Shape(_X := 6)), List(9, 0, 1, 9, 3, 4)) *>
      CpuExecutor.resource[IO].use { ex =>
        ex.compile(Program("p")(Input[U8]("m", m3x2))(_.translate(Offset(_X := 1)).reshape(Shape(_X := 6))), Sizing.empty)
      }.map { c =>
        val line = c.explain.linesIterator.find(_.contains(" = reshape ")).getOrElse("")
        assert(line.endsWith("copy of %1 (not contiguous), 6 B"), line)
      }

  test("a cast of a translate, and a gather from a translated table with repeated indices"):
    val table = Const.fromArray[I32](Shape(_X := 3))(Array(10, 20, 30)).translate(Offset(_X := 1), fill = 99)
    def gathered(ix: Expr[U8]): Expr[I32] = table.gather(ix.broadcast(_X := 6))
    resultAs[U8, I32](m3x2)((0 until 6).toArray)(_.translate(Offset(_X := 1), fill = 200).cast[I32])
      .map(assertEquals(_, List(200, 0, 1, 200, 3, 4))) *>
      resultAs[U8, I32](m3x2, materializing)((0 until 6).toArray)(_.translate(Offset(_X := 1), fill = 200).cast[I32])
        .map(assertEquals(_, List(200, 0, 1, 200, 3, 4))) *>
      resultAs[U8, I32](Shape(_X := 3))(Array(0, 1, 2))(gathered).map(assertEquals(_, List(99, 10, 20, 99, 10, 20))) *>
      resultAs[U8, I32](Shape(_X := 3), materializing)(Array(0, 1, 2))(gathered)
        .map(assertEquals(_, List(99, 10, 20, 99, 10, 20)))

  test("explain: translates and repeats are views; a translate past the edge is fill only"):
    val p = Program("p")(Input[U8]("m", m3x2)) { m =>
      (m.translate(Offset(_X := 1)), m.broadcast(_X := 6), m.translate(Offset(_X := 3)))
    }
    CpuExecutor.resource[IO].use(_.compile(p, Sizing.empty)).map { c =>
      val lines = c.explain.linesIterator.toList
      def line(op: String, k: Int) = lines.filter(_.contains(s" = $op "))(k)
      assert(line("translate", 0).endsWith("view of %0, no memory"), c.explain)
      assert(line("broadcast", 0).endsWith("view of %0, no memory"), c.explain)
      assert(line("translate", 1).endsWith("fill only, no memory"), c.explain)
      assert(lines.last.contains("0 B for intermediates"), c.explain)
    }

end ViewSpec
