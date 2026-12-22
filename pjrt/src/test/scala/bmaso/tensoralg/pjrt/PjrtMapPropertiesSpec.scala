package bmaso.tensoralg.pjrt

import cats.effect.IO
import cats.effect.unsafe.implicits.global
import munit.ScalaCheckSuite
import org.scalacheck.{Gen, Prop}
import org.scalacheck.Prop.forAll

import bmaso.tensoralg.*

/** Random formulas, over random operands of random element types, give on the PJRT executor
  * what the reference model gives, by the platform's floating-point rules: integers and `Bool`
  * exactly, floating point within the formula tolerance relative to the largest value computed
  * on the way. The formulas keep computed floating-point values away from the operations where
  * a one-ulp difference can become a large one (see [[Formulas.genFormula]]). */
class PjrtMapPropertiesSpec extends ScalaCheckSuite with NeedsPlugin:

  override def scalaCheckTestParameters = super.scalaCheckTestParameters.withMinSuccessfulTests(1000)

  private val kinds = ElemKind.values.toList
  private val rules = PjrtTesting.rules

  property("random formulas agree with the reference model, by the platform's rules"):
    val gen =
      for
        n       <- Gen.choose(1, 4)
        ks      <- Gen.listOfN(n, Gen.oneOf(kinds))
        length  <- Gen.choose(1, 40)
        columns <- Gen.sequence[List[List[Any]], List[Any]](ks.map(k => Gen.listOfN(length, Formulas.genValue(k, moderate = true))))
        params   = ks.zipWithIndex.map((k, i) => new ScalarParam[Any](i, ElemType.of(k).asInstanceOf[ElemType[Any]]): Scalar[?])
        result  <- Gen.oneOf(kinds)
        formula <- Formulas.genFormula(result, params, 4, guarded = true)
      yield (ks, columns, formula)
    forAll(gen) { (ks, columns, formula) =>
      val operands = ks.zip(columns).map((k, vs) => MapSuite.constOf(k, vs))
      val m        = Mapped.plain[Any](operands, formula)
      val actual = PjrtTesting.executor.use(_.compile(Program("p")(EmptyTuple)(_ => m), Sizing.empty).flatMap { c =>
        c.run(EmptyTuple).use { out =>
          val t = out.asInstanceOf[HostTensor[Any]]
          IO(t.toArray(using t.elemType).toList)
        }
      }).unsafeRunSync()
      val wrong = actual.indices.flatMap { i =>
        val (expected, scale) = ScalarReference.evalWithScale(formula, k => columns(k)(i))
        if rules.formulaAgrees(expected, actual(i), scale) then None
        else Some(s"(${columns.map(_(i)).mkString(", ")}): expected $expected, got ${actual(i)} (scale $scale)")
      }
      Prop(wrong.isEmpty) :| s"${ScalarPrinter.render(formula)}\n  ${wrong.take(5).mkString("\n  ")}"
    }

end PjrtMapPropertiesSpec
