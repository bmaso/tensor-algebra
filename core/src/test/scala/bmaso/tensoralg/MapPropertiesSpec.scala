package bmaso.tensoralg

import cats.effect.IO
import cats.effect.unsafe.implicits.global
import munit.ScalaCheckSuite
import org.scalacheck.Gen
import org.scalacheck.Prop.forAll

import OperationTesting.bits

/** Random formulas, over random operands of random element types, agree with
  * [[ScalarReference]] on the CPU executor, bit for bit; and `map` agrees with the primitives it
  * can stand in for. */
class MapPropertiesSpec extends ScalaCheckSuite:

  // many formulas, since each exercises only a few of the operations
  override def scalaCheckTestParameters = super.scalaCheckTestParameters.withMinSuccessfulTests(1000)

  private val kinds = ElemKind.values.toList
  property("random formulas agree with the reference model"):
    val gen =
      for
        n       <- Gen.choose(1, 4)
        ks      <- Gen.listOfN(n, Gen.oneOf(kinds))
        length  <- Gen.choose(1, 40)
        columns <- Gen.sequence[List[List[Any]], List[Any]](ks.map(k => Gen.listOfN(length, Formulas.genValue(k))))
        params   = ks.zipWithIndex.map((k, i) => new ScalarParam[Any](i, ElemType.of(k).asInstanceOf[ElemType[Any]]): Scalar[?])
        result  <- Gen.oneOf(kinds)
        formula <- Formulas.genFormula(result, params, 4)
      yield (ks, columns, formula)
    forAll(gen) { (ks, columns, formula) =>
      val operands = ks.zip(columns).map((k, vs) => MapSuite.constOf(k, vs))
      val m        = Mapped.plain[Any](operands, formula)
      val actual = CpuExecutor.resource[IO].use(_.compile(Program("p")(EmptyTuple)(_ => m), Sizing.empty).flatMap { c =>
        c.run(EmptyTuple).use { out =>
          val t = out.asInstanceOf[HostTensor[Any]]
          IO(t.toArray(using t.elemType).toList)
        }
      }).unsafeRunSync()
      val expected = columns.head.indices.toList.map(i => ScalarReference.eval(formula, k => columns(k)(i)))
      assertEquals(bits(actual), bits(expected), ScalarPrinter.render(formula))
    }

  property("map agrees with the primitives it can stand in for"):
    forAll(Gen.listOfN(12, Gen.choose(0, 255)), Gen.listOfN(12, Gen.choose(0, 255)), Gen.listOfN(12, Gen.oneOf(false, true))) {
      (as, bs, ps) =>
        val s = Shape(_X := 12)
        val a = Const.fromArray[U8](s)(as.toArray)
        val b = Const.fromArray[U8](s)(bs.toArray)
        val p = Const.fromArray[Bool](s)(ps.toArray)
        def run[E](e: Expr[E]): List[Any] =
          CpuExecutor.resource[IO].use(_.compile(Program("p")(EmptyTuple)(_ => e), Sizing.empty).flatMap { c =>
            c.run(EmptyTuple).use(out => IO(out.toArray(using e.elemType).toList))
          }).unsafeRunSync()
        assertEquals(run(map(p, a, b)((p, a, b) => p.select(a, b))), run(p.select(a, b)))
        assertEquals(run(map(a, b)((a, b) => a < b)), run(a < b))
        assertEquals(run(map(a)(_.cast[F32])), run(a.cast[F32]))
        assertEquals(run(map(a, b)(_ + _)), run(a.join(_Y, b).reduce(_Y)(Sum)))
        assertEquals(run(map(a, b)(_.max(_))), run(a.join(_Y, b).reduce(_Y)(Max)))
    }

end MapPropertiesSpec
