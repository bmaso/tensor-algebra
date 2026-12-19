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

  /** A random value of `kind`: an edge value, or one from a modest range. */
  private def genValue(kind: ElemKind): Gen[Any] =
    val ordinary: Gen[Any] = kind match
      case ElemKind.U8   => Gen.choose(0, 255)
      case ElemKind.I32  => Gen.choose(-1000, 1000)
      case ElemKind.I64  => Gen.choose(-100000L, 100000L)
      case ElemKind.F32  => Gen.choose(-50f, 50f)
      case ElemKind.F64  => Gen.choose(-50.0, 50.0)
      case ElemKind.Bool => Gen.oneOf(false, true)
    Gen.frequency(1 -> Gen.oneOf(ScalarReference.edgeValues(kind)), 3 -> ordinary)

  /** A random formula of element type `kind`, of the parameters `params`, at most `depth` deep. */
  private def genFormula(kind: ElemKind, params: List[Scalar[?]], depth: Int): Gen[Scalar[Any]] =
    val et      = ElemType.of(kind).asInstanceOf[ElemType[Any]]
    val own     = params.filter(_.elemType.kind == kind)
    val literal = genValue(kind).map(v => new ScalarLiteral[Any](v, et): Scalar[Any])
    val leaves  = if own.isEmpty then literal else Gen.frequency(3 -> Gen.oneOf(own).map(_.asInstanceOf[Scalar[Any]]), 1 -> literal)
    if depth == 0 then leaves
    else
      def sub(k: ElemKind) = genFormula(k, params, depth - 1)
      val unary = Gen.oneOf(ScalarReference.unaryOps(kind)).flatMap(op => sub(kind).map(a => new ScalarUnary[Any](op, a)))
      val binary = Gen.oneOf(ScalarReference.binaryOps(kind)).flatMap { op =>
        Gen.oneOf(
          for a <- sub(kind); b <- sub(kind) yield new ScalarBinary[Any](op, a, b),
          sub(kind).map(a => new ScalarBinary[Any](op, a, a)) // a shared subexpression
        )
      }
      val select = for p <- sub(ElemKind.Bool); t <- sub(kind); f <- sub(kind) yield
        new ScalarSelect[Any](p.asInstanceOf[Scalar[Bool]], t, f)
      val cast = Gen.oneOf(kinds).flatMap(from => sub(from).map(a => new ScalarCast[Any](a, et): Scalar[Any]))
      val compare =
        for k <- Gen.oneOf(kinds); op <- Gen.oneOf(Comparison.values.toList); a <- sub(k); b <- sub(k)
        yield new ScalarCompare[Any](op, a, b).asInstanceOf[Scalar[Any]]
      val compound = if kind == ElemKind.Bool then Gen.oneOf(unary, binary, select, cast, compare) else Gen.oneOf(unary, binary, select, cast)
      Gen.frequency(1 -> leaves, 3 -> Gen.lzy(compound))

  property("random formulas agree with the reference model"):
    val gen =
      for
        n       <- Gen.choose(1, 4)
        ks      <- Gen.listOfN(n, Gen.oneOf(kinds))
        length  <- Gen.choose(1, 40)
        columns <- Gen.sequence[List[List[Any]], List[Any]](ks.map(k => Gen.listOfN(length, genValue(k))))
        params   = ks.zipWithIndex.map((k, i) => new ScalarParam[Any](i, ElemType.of(k).asInstanceOf[ElemType[Any]]): Scalar[?])
        result  <- Gen.oneOf(kinds)
        formula <- genFormula(result, params, 4)
      yield (ks, columns, formula)
    forAll(gen) { (ks, columns, formula) =>
      val operands = ks.zip(columns).map((k, vs) => MapSuite.constOf(k, vs))
      val m        = new Mapped[Any](operands, formula)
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
