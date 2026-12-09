package bmaso.tensoralg

import cats.effect.{IO, Resource}
import munit.CatsEffectSuite

import OperationTesting.{result, resultAs}

class GatherSpec extends CatsEffectSuite:

  private val materializing = CpuExecutor.resourceWith[IO](StoragePolicy.materializeAll)

  /** `table` looked up at `indices`, both supplied as inputs. */
  private def lookup[T, I](using et: ElemType[T], ei: ElemType[I], it: IndexType[I])(
      tableShape: Shape,
      table: Array[et.Host],
      indexShape: Shape,
      indices: Array[ei.Host],
      outOfBounds: OutOfBounds[et.Host] = OutOfBounds.Fill(et.zero),
      executor: Resource[IO, Executor[IO]] = CpuExecutor.resource[IO]
  ): IO[List[et.Host]] =
    val p = Program("lookup")((Input[T]("table", tableShape), Input[I]("indices", indexShape))) { (t, ix) =>
      t.gather(ix, outOfBounds)
    }
    executor.use(_.compile(p, Sizing.empty)).flatMap { c =>
      HostTensor.fromArray[IO, T](tableShape)(table).use { tt =>
        HostTensor.fromArray[IO, I](indexShape)(indices).use { ti =>
          c.run((tt, ti)).use(out => IO(out.toArray.toList))
        }
      }
    }

  private def v(n: Int) = Shape(_X := n)

  // --- lookups -------------------------------------------------------------------------------

  test("u8 indices into an i32 table"):
    lookup[I32, U8](v(4), Array(10, 20, 30, 40), v(5), Array(3, 0, 2, 1, 3)).map(assertEquals(_, List(40, 10, 30, 20, 40)))

  test("the result has the indices' shape"):
    lookup[I32, U8](v(4), Array(10, 20, 30, 40), Shape(_X := 2, _Y := 2), Array(3, 2, 1, 0))
      .map(assertEquals(_, List(40, 30, 20, 10)))

  test("a table along _Y, and one along _P"):
    lookup[U8, U8](Shape(_Y := 3), Array(5, 6, 7), Shape(_X := 2, _Y := 2), Array(2, 1, 0, 2))
      .map(assertEquals(_, List(7, 6, 5, 7))) *>
      lookup[U8, U8](Shape(_P := 3), Array(5, 6, 7), v(3), Array(1, 2, 0)).map(assertEquals(_, List(6, 7, 5)))

  test("a scalar table is a table of one entry"):
    lookup[U8, U8](Shape.scalar, Array(42), v(3), Array(0, 1, 0)).map(assertEquals(_, List(42, 0, 42))) *>
      lookup[U8, U8](Shape.scalar, Array(42), v(3), Array(0, 1, 0), OutOfBounds.Clamp)
        .map(assertEquals(_, List(42, 42, 42)))

  // --- out of bounds -------------------------------------------------------------------------

  test("i32 indices into an f64 table: fill with zero, fill with a value, clamp"):
    val t  = Array(0.5, 1.5, 2.5)
    val ix = Array(2, -1, 3, 0)
    lookup[F64, I32](v(3), t, v(4), ix).map(assertEquals(_, List(2.5, 0.0, 0.0, 0.5))) *>
      lookup[F64, I32](v(3), t, v(4), ix, OutOfBounds.Fill(9.0)).map(assertEquals(_, List(2.5, 9.0, 9.0, 0.5))) *>
      lookup[F64, I32](v(3), t, v(4), ix, OutOfBounds.Clamp).map(assertEquals(_, List(2.5, 0.5, 2.5, 0.5)))

  test("extreme i64 indices"):
    val ix = Array(Long.MinValue, Long.MaxValue, 1L, 2L)
    lookup[U8, I64](v(2), Array(7, 8), v(4), ix).map(assertEquals(_, List(0, 0, 8, 0))) *>
      lookup[U8, I64](v(2), Array(7, 8), v(4), ix, OutOfBounds.Clamp).map(assertEquals(_, List(7, 8, 8, 8)))

  test("a u8 index of 255 into a short table"):
    lookup[I64, U8](v(3), Array(1L, 2L, 3L), v(2), Array(255, 2), OutOfBounds.Fill(-1L)).map(assertEquals(_, List(-1L, 3L)))

  test("every table element type, with both policies"):
    val ix = Array(2, -1, 0, 5)
    lookup[U8, I32](v(3), Array(7, 8, 255), v(4), ix).map(assertEquals(_, List(255, 0, 7, 0))) *>
      lookup[U8, I32](v(3), Array(7, 8, 255), v(4), ix, OutOfBounds.Clamp).map(assertEquals(_, List(255, 7, 7, 255))) *>
      lookup[I32, I32](v(3), Array(-7, 8, Int.MaxValue), v(4), ix, OutOfBounds.Fill(-1))
        .map(assertEquals(_, List(Int.MaxValue, -1, -7, -1))) *>
      lookup[I32, I32](v(3), Array(-7, 8, Int.MaxValue), v(4), ix, OutOfBounds.Clamp)
        .map(assertEquals(_, List(Int.MaxValue, -7, -7, Int.MaxValue))) *>
      lookup[I64, I32](v(3), Array(Long.MinValue, 8L, 9L), v(4), ix, OutOfBounds.Fill(42L))
        .map(assertEquals(_, List(9L, 42L, Long.MinValue, 42L))) *>
      lookup[I64, I32](v(3), Array(Long.MinValue, 8L, 9L), v(4), ix, OutOfBounds.Clamp)
        .map(assertEquals(_, List(9L, Long.MinValue, Long.MinValue, 9L))) *>
      lookup[F32, I32](v(3), Array(0.5f, -1.5f, 2.5f), v(4), ix, OutOfBounds.Fill(-0.25f))
        .map(assertEquals(_, List(2.5f, -0.25f, 0.5f, -0.25f))) *>
      lookup[F32, I32](v(3), Array(0.5f, -1.5f, 2.5f), v(4), ix, OutOfBounds.Clamp)
        .map(assertEquals(_, List(2.5f, 0.5f, 0.5f, 2.5f))) *>
      lookup[F64, I32](v(3), Array(0.5, -1.5, 2.5), v(4), ix)
        .map(assertEquals(_, List(2.5, 0.0, 0.5, 0.0))) *>
      lookup[F64, I32](v(3), Array(0.5, -1.5, 2.5), v(4), ix, OutOfBounds.Clamp)
        .map(assertEquals(_, List(2.5, 0.5, 0.5, 2.5)))

  // --- size variables ------------------------------------------------------------------------

  test("a table whose size is a size variable, compiled at two sizes"):
    val N = Size("n")
    val p = Program("lookup")((Input[I32]("table", ShapeExpr(_X := N)), Input[U8]("indices", v(2))))((t, ix) => t.gather(ix))
    def run(n: Int): IO[List[Int]] =
      CpuExecutor.resource[IO].use(_.compile(p, Sizing(N := n))).flatMap { c =>
        HostTensor.fromArray[IO, I32](v(n))(Array.tabulate(n)(k => 10 * k + 1)).use { t =>
          HostTensor.fromArray[IO, U8](v(2))(Array(0, 4)).use(ix => c.run((t, ix)).use(out => IO(out.toArray.toList)))
        }
      }
    run(3).map(assertEquals(_, List(1, 0))) *> run(5).map(assertEquals(_, List(1, 41)))

  // --- views ---------------------------------------------------------------------------------

  /** `op` on `indices`, with views and with every view materialized. */
  private def onIndices(indexShape: Shape, indices: Array[Int])(op: Expr[U8] => Expr[I32], expected: List[Int]): IO[Unit] =
    resultAs[U8, I32](indexShape)(indices)(op).map(assertEquals(_, expected)) *>
      resultAs[U8, I32](indexShape, materializing)(indices)(op).map(assertEquals(_, expected))

  private val tens = Const.fromArray[I32](v(4))(Array(10, 20, 30, 40))

  test("a table that is a slice"):
    val t = Const.fromArray[I32](v(5))(Array(0, 10, 20, 30, 40)).slice(Index(_X := 1), v(3))
    onIndices(v(3), Array(0, 2, 3))(t.gather(_), List(10, 30, 0))

  test("a table that is a join of two constants"):
    val t = Const.fromArray[I32](v(2))(Array(1, 2)).join(_X, Const.fromArray[I32](v(3))(Array(3, 4, 5)))
    onIndices(v(6), Array(4, 0, 2, 3, 1, 5))(t.gather(_), List(5, 1, 3, 4, 2, 0)) *>
      onIndices(v(6), Array(4, 0, 2, 3, 1, 5))(t.gather(_, OutOfBounds.Clamp), List(5, 1, 3, 4, 2, 5))

  test("translated and pivoted indices"):
    onIndices(v(3), Array(0, 1, 2))(ix => tens.gather(ix.translate(Offset(_X := 1), fill = 2)), List(30, 10, 20)) *>
      onIndices(Shape(_X := 2, _Y := 2), Array(0, 1, 2, 3))(ix => tens.gather(ix.pivot(_X, _Y)), List(10, 30, 20, 40))

  // --- the README's examples ----------------------------------------------------------------

  private def computed[E](e: Expr[E])(using et: ElemType[E]): IO[List[et.Host]] =
    CpuExecutor.resource[IO].use(_.compile(Program("p")(EmptyTuple)(_ => e), Sizing.empty)).flatMap { c =>
      c.run(EmptyTuple).use(out => IO(out.toArray.toList))
    }

  test("the README's examples"):
    val squares   = Const.fromArray[I32](v(5))(Array(0, 1, 4, 9, 16))
    val picks     = Const.fromArray[U8](v(4))(Array(3, 0, 4, 1))
    val positions = Const.fromArray[U8](Shape(_X := 3, _Y := 2))(Array(0, 1, 2, 4, 4, 3))
    val strays    = Const.fromArray[I32](v(4))(Array(-1, 2, 5, 9))
    val rule30    = Const.fromArray[U8](v(8))(Array(0, 1, 1, 1, 1, 0, 0, 0))
    val k421      = Const.fromArray[U8](v(3))(Array(4, 2, 1))
    val cells     = Const.fromArray[U8](v(5))(Array(0, 0, 1, 0, 0))
    computed(squares.gather(picks)).map(assertEquals(_, List(9, 0, 16, 1))) *>
      computed(squares.gather(positions)).map(assertEquals(_, List(0, 1, 4, 16, 16, 9))) *>
      computed(squares.gather(strays)).map(assertEquals(_, List(0, 4, 0, 0))) *>
      computed(squares.gather(strays, OutOfBounds.Fill(-1))).map(assertEquals(_, List(-1, 4, -1, -1))) *>
      computed(squares.gather(strays, OutOfBounds.Clamp)).map(assertEquals(_, List(0, 4, 16, 16))) *>
      computed(cells.crossCorrelate(k421)).map(assertEquals(_, List(0, 1, 2, 4, 0))) *>
      computed(rule30.gather(cells.crossCorrelate(k421))).map(assertEquals(_, List(0, 1, 1, 1, 0)))

  // --- errors --------------------------------------------------------------------------------

  test("floating-point indices don't compile"):
    assert(compileErrors("GatherSpec.table.gather(GatherSpec.floats)").nonEmpty)
    assert(compileErrors("GatherSpec.table.gather(GatherSpec.bytes)").isEmpty)

  test("a table along two dimensions is rejected"):
    val t = Input[I32]("t", Shape(_X := 3, _Y := 2))
    val e = intercept[IllegalArgumentException](t.gather(GatherSpec.bytes))
    assertEquals(e.getMessage, "gather needs a table along at most one dimension, but its shape is {_X: 3, _Y: 2}")

  test("an invalid fill value is rejected"):
    val t = Input[U8]("t", v(3))
    val e = intercept[IllegalArgumentException](t.gather(GatherSpec.bytes, OutOfBounds.Fill(300)))
    assertEquals(e.getMessage, "300 is not a valid u8")

  // --- printouts -----------------------------------------------------------------------------

  private val N    = Size("n")
  private val rule = Const.fromArray[U8](v(4))(Array(0, 1, 1, 0))
  private val xor  = Program("xor")(Input[U8]("codes", ShapeExpr(_X := N)))(c => rule.gather(c))

  test("show"):
    assertEquals(
      xor.show,
      """program xor
        |  %0 = input "codes" : u8{_X: n}
        |  %1 = const : u8{_X: 4} = [0, 1, 1, 0]
        |  %2 = gather %0 from %1, out of bounds fill 0 : u8{_X: n}
        |  out "out0" = %2""".stripMargin
    )
    assert(Program("c")(Input[U8]("codes", v(2)))(c => rule.gather(c, OutOfBounds.Clamp)).show.contains("out of bounds clamp"))

  test("explain"):
    CpuExecutor.resource[IO].use(_.compile(xor, Sizing(N := 6))).map { c =>
      assertEquals(
        c.explain,
        """compiled xor for n = 6, on cpu
          |  %0 = input "codes" : u8{_X: 6}                             caller's tensor, 6 B
          |  %1 = const : u8{_X: 4}                                     new tensor per run, 4 B
          |  %2 = gather %0 from %1, out of bounds fill 0 : u8{_X: 6}   new tensor per run, 6 B
          |  out "out0" = %2                                            copied into the output tensor, 6 B
          |  memory per run: 4 B for constants, 6 B for intermediates, 6 B for outputs (run only)""".stripMargin
      )
    }

  // --- Life, a preview -----------------------------------------------------------------------

  /** One Life generation: each cell's code is 9·alive + live neighbours, looked up in a rule
    * table of 18 entries, alive for codes 3 (birth), 11 and 12 (survival). */
  private def life(g: Expr[U8]): Expr[U8] =
    val k9    = Const.fromArray[U8](Shape(_X := 3, _Y := 3))(Array(1, 1, 1, 1, 9, 1, 1, 1, 1))
    val table = Const.tabulate[U8](v(18))(i => if Set(3L, 11L, 12L)(i(_X)) then 1 else 0)
    table.gather(g.crossCorrelate(k9))

  private def grid(rows: String*): Array[Int] = rows.flatMap(_.map(c => if c == '#' then 1 else 0)).toArray

  test("Life: a blinker turns, and a block stays"):
    val s = Shape(_X := 5, _Y := 5)
    result[U8](s)(grid(".....", ".....", ".###.", ".....", "....."))(life)
      .map(assertEquals(_, grid(".....", "..#..", "..#..", "..#..", ".....").toList)) *>
      result[U8](Shape(_X := 4, _Y := 4))(grid("....", ".##.", ".##.", "...."))(life)
        .map(assertEquals(_, grid("....", ".##.", ".##.", "....").toList))

end GatherSpec

object GatherSpec:
  // Only for compile-time checks.
  val table: Input[I32]  = Input[I32]("table", Shape(_X := 4))
  val floats: Input[F32] = Input[F32]("floats", Shape(_X := 2))
  val bytes: Input[U8]   = Input[U8]("bytes", Shape(_X := 2))
