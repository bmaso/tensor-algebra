package bmaso.tensoralg

import cats.effect.IO
import cats.effect.unsafe.implicits.global
import munit.ScalaCheckSuite
import org.scalacheck.Gen
import org.scalacheck.Prop.forAll

/** Elementary cellular automata: one compiled generation, run repeatedly with `runInto`
  * into two alternating buffers, as Life will be. */
class ElementaryCASpec extends ScalaCheckSuite:
  import ElementaryCASpec.*

  test("rule 90 from a single cell matches its closed form (Pascal's triangle mod 2)"):
    val width = 129
    val c     = 64
    val rows  = evolve(90, List.tabulate(width)(x => if x == c then 1 else 0), 64)
    for (row, t) <- rows.zipWithIndex; x <- 0 until width do
      val d     = x - c
      val k     = (t + d) / 2
      val alive = math.abs(d) <= t && (t + d) % 2 == 0 && (k & t) == k
      assertEquals(row(x), if alive then 1 else 0, s"generation $t, cell $x")

  test("rule 30 from a single cell: its first rows, then 64 generations against a simulator"):
    val width = 129
    val c     = 64
    val start = List.tabulate(width)(x => if x == c then 1 else 0)
    val rows  = evolve(30, start, 64)
    val first = List("1", "111", "11001", "1101111", "110010001")
    first.zipWithIndex.foreach { (expected, t) =>
      assertEquals(rows(t).slice(c - t, c + t + 1).mkString, expected, s"generation $t")
    }
    assertEquals(rows, simulate(30, start, 64))

  property("every rule agrees with a simulator, from random rows"):
    val gen =
      for
        rule        <- Gen.choose(0, 255)
        width       <- Gen.choose(1, 40)
        start       <- Gen.listOfN(width, Gen.oneOf(0, 1))
        generations <- Gen.choose(1, 10)
      yield (rule, start, generations)
    forAll(gen) { (rule, start, generations) =>
      assertEquals(evolve(rule, start, generations), simulate(rule, start, generations), s"rule $rule")
    }

end ElementaryCASpec

object ElementaryCASpec:

  private val W = Size("w")

  /** One generation: each cell's code `4·left + 2·centre + right`, looked up in the rule's
    * table, whose entry `k` is bit `k` of the rule number. Cells beyond the ends are dead. */
  val generation: Program[(Input[U8], Input[U8]), Expr[U8]] =
    val k421 = Const.fromArray[U8](Shape(_X := 3))(Array(4, 2, 1))
    Program("eca")((Input[U8]("rule", Shape(_X := 8)), Input[U8]("cells", ShapeExpr(_X := W)))) { (rule, cells) =>
      rule.gather(cells.crossCorrelate(k421))
    }

  /** The rows of `generations` generations of `rule` from `start`, `start` included. */
  def evolve(rule: Int, start: List[Int], generations: Int): List[List[Int]] =
    val shape = Shape(_X := start.size)
    CpuExecutor
      .resource[IO]
      .use { executor =>
        executor.compile(generation, Sizing(W := start.size)).flatMap { c =>
          HostTensor.fromArray[IO, U8](Shape(_X := 8))(Array.tabulate(8)(k => (rule >> k) & 1)).use { table =>
            HostTensor.fromArray[IO, U8](shape)(start.toArray).use { a =>
              HostTensor.allocate[IO, U8](shape).use { b =>
                def loop(cur: HostTensor[U8], next: HostTensor[U8], n: Int, acc: List[List[Int]]): IO[List[List[Int]]] =
                  if n == 0 then IO.pure(acc.reverse)
                  else
                    c.runInto((table, cur))(next) *>
                      IO(next.toArray.toList).flatMap(row => loop(next, cur, n - 1, row :: acc))
                loop(a, b, generations, List(start))
              }
            }
          }
        }
      }
      .unsafeRunSync()

  /** The same, computed directly. */
  def simulate(rule: Int, start: List[Int], generations: Int): List[List[Int]] =
    Iterator
      .iterate(start) { row =>
        def at(i: Int): Int = if i >= 0 && i < row.size then row(i) else 0
        row.indices.toList.map(x => (rule >> (4 * at(x - 1) + 2 * at(x) + at(x + 1))) & 1)
      }
      .take(generations + 1)
      .toList

end ElementaryCASpec
