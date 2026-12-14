package bmaso.tensoralg

import cats.effect.{IO, Resource}

/** The select tests every executor must pass. */
abstract class SelectSuite(executor: Resource[IO, Executor[IO]], bothWays: Boolean = false)
    extends OperationSuite(executor, bothWays):

  private val v5     = Shape(_X := 5)
  private val values = Array(1, 2, 3, 4, 5)
  private val tens   = Const.fromArray[U8](v5)(Array(10, 20, 30, 40, 50))

  test("three tensors"):
    result[U8](v5)(values)(x => (x > 2).select(x, tens)).map(assertEquals(_, List(10, 20, 3, 4, 5)))

  test("a plain value for either branch, taking the condition's shape and the other branch's type"):
    result[U8](v5)(values)(x => (x > 2).select(x, 0)).map(assertEquals(_, List(0, 0, 3, 4, 5))) *>
      result[U8](v5)(values)(x => (x > 2).select(9, x)).map(assertEquals(_, List(1, 2, 9, 9, 9)))

  test("two plain values, with the element type written"):
    resultAs[U8, I32](v5)(values)(x => (x === 3).select[I32](-1, 7)).map(assertEquals(_, List(7, 7, -1, 7, 7))) *>
      resultAs[U8, F64](v5)(values)(x => (x < 3).select[F64](0.5, Double.NaN))
        .map(r => assertEquals(OperationTesting.bits(r), OperationTesting.bits(List(0.5, 0.5, Double.NaN, Double.NaN, Double.NaN))))

  test("nested selects: Life's rule from a neighbour count"):
    // n neighbours, and the cell alive (1) or dead (0): alive next if n == 3, or n == 2 and alive
    val counts = Const.fromArray[U8](Shape(_X := 6))(Array(3, 3, 2, 2, 1, 4))
    result[U8](Shape(_X := 6))(Array(1, 0, 1, 0, 1, 1)) { alive =>
      (counts === 3).select(1, (counts === 2).select(alive, 0))
    }.map(assertEquals(_, List(1, 1, 1, 0, 0, 0)))

  test("bool branches"):
    resultAs[U8, Bool](v5)(values)(x => (x > 2).select[Bool](false, true)).map(assertEquals(_, List(true, true, false, false, false))) *>
      resultAs[U8, Bool](v5)(values)(x => (x > 3).select(x === 4, x === 1)).map(assertEquals(_, List(true, false, false, true, false)))

  test("a plain value that isn't valid for the element type is rejected"):
    val x = Input[U8]("x", v5)
    assertEquals(intercept[IllegalArgumentException]((x > 2).select(x, 256)).getMessage, "256 is not a valid u8")

  test("operands of different shapes are rejected when the node is built"):
    val x = Input[U8]("x", v5)
    val e = intercept[IllegalArgumentException]((x > 2).select(x, Const.fromArray[U8](Shape(_X := 2))(Array(1, 2))))
    assertEquals(e.getMessage, "select needs its operands to have the same shape, but the condition has size 5 along _X and the false operand has 2")

  test("two plain values need the element type written"):
    assert(compileErrors("SelectSuite.condition.select(1, 0)").nonEmpty)
    assert(compileErrors("SelectSuite.condition.select[U8](1, 0)").isEmpty)

end SelectSuite

object SelectSuite:
  // Only for compile-time checks.
  val condition: Expr[Bool] = Input[U8]("x", Shape(_X := 2)) === 1

/** The select tests on the CPU executor. */
class SelectSpec extends SelectSuite(CpuExecutor.resource[IO], bothWays = true)
