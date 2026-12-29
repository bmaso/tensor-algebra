package bmaso.tensoralg

import cats.effect.{IO, Resource}
import cats.syntax.all.*
import org.scalacheck.Gen
import org.scalacheck.rng.Seed

/** The tests of composites every executor must pass: each composite the executor implements
  * directly agrees with its decomposition, compiled with `expandingComposites`, on the same
  * executor and on the CPU executor; and expanding changes the plan, not the results.
  */
abstract class CompositesSuite(executor: Resource[IO, Executor[IO]]) extends munit.CatsEffectSuite:

  import CompositesSuite.*

  /** The program's output, in layout order, on `ex`. */
  def run(ex: Resource[IO, Executor[IO]], p: Program[Input[Any], Expr[Any]], in: HostTensor[Any]): IO[List[Any]] =
    ex.use(_.compile(p, Sizing.empty).flatMap(c => c.run(in).use(out => IO(out.toArray(using out.elemType).toList))))

  test("reduceWindow, implemented directly, agrees with its decomposition"):
    val cases = (0 until 120).toList.flatMap(k => genCase.apply(Gen.Parameters.default, Seed(k.toLong)))
    cases.traverse_ { c =>
      val p = c.program
      val et = c.elemType
      HostTensor.tabulate[IO, Any](c.shape)(using et, summon[cats.effect.Sync[IO]])(i => c.value(i).asInstanceOf[et.Host]).use { in =>
        (run(executor, p, in), run(executor, p.expandingComposites, in), run(CpuExecutor.resource[IO], p.expandingComposites, in)).tupled
          .map { (direct, expanded, cpu) =>
            assert(agree(direct, expanded, c.op), s"$c: directly $direct, expanded $expanded")
            assert(agree(direct, cpu, c.op), s"$c: directly $direct, expanded on the CPU executor $cpu")
          }
      }
    }

  test("expandingComposites changes the plan, not the results"):
    val g = Input[I32]("g", Shape(_X := 5, _Y := 4))
    val p = Program("p")(g)(_.reduceWindow(Shape(_X := 3, _Y := 3), step = Shape(_X := 2))(Reduction.Max))
    executor.use { ex =>
      (ex.compile(p, Sizing.empty), ex.compile(p.expandingComposites, Sizing.empty)).tupled.flatMap { (direct, expanded) =>
        HostTensor.tabulate[IO, I32](Shape(_X := 5, _Y := 4))(i => (i(_X) * 7 - i(_Y) * 3).toInt).use { in =>
          (direct.run(in).use(o => IO(o.toArray.toList)), expanded.run(in).use(o => IO(o.toArray.toList))).tupled.map { (a, b) =>
            assertEquals(a, b)
            assertNotEquals(direct.explain, expanded.explain)
          }
        }
      }
    }

  test("a loop's composites can be expanded too"):
    val s    = Input[I32]("s", Shape(_X := 6))
    val loop = Loop("l")(s)(s => s.reduceWindow(Shape(_X := 3))(Reduction.Sum))
    def last(l: Loop[Input[I32]]): IO[List[Int]] =
      executor.use(_.compileLoop(l, Sizing.empty).flatMap { c =>
        HostTensor.fromArray[IO, I32](Shape(_X := 6))(Array(1, 0, 0, 0, 0, 2))
          .use(t => c.stream(t, 3, Some(3L)).map(_.state.toArray.toList).compile.lastOrError)
      })
    (last(loop), last(loop.expandingComposites)).tupled.map { (a, b) =>
      assertEquals(a, b)
      assertEquals(a, List(4, 5, 5, 7, 10, 8))
    }

  test("show prints a composite as one node, by name, with its parameters"):
    val g = Input[F32]("g", Shape(_X := 8))
    val p = Program("p")(g)(_.reduceWindow(Shape(_X := 2), step = Shape(_X := 2), offset = Some(Offset.zero))(Reduction.Sum))
    assert(
      p.show.contains("%1 = reduceWindow %0 size {_X: 2} step {_X: 2} offset {} fill 0.0 with sum : f32{_X: 4}"),
      p.show
    )

  test("wrapped is a composite, printed with its margins, and the same as its expansion"):
    val g = Input[F32]("g", Shape(_X := 4, _Y := 3))
    val p = Program("p")(g)(_.wrapped(Offset(_X := 1, _Y := 1), Offset(_X := 2)))
    assert(p.show.contains("%1 = wrapped %0 before {_X: 1, _Y: 1} after {_X: 2} : f32{_X: 7, _Y: 4}"), p.show)
    val data = HostTensor.fromArray[IO, F32](Shape(_X := 4, _Y := 3))(Array.tabulate(12)(_.toFloat))
    def run(q: Program[Input[F32], Expr[F32]]) =
      executor.use(_.compile(q, Sizing.empty).flatMap(c => data.use(d => c.run(d).use(t => IO(t.toArray.toList)))))
    (run(p), run(p.expandingComposites)).tupled.map((a, b) => assertEquals(a, b))

  test("crossCorrelate is a composite, printed with its kernel and offset, and the same as its expansion"):
    val g = Input[F32]("g", Shape(_X := 5, _Y := 4))
    val k = Const.fromArray[F32](Shape(_X := 3, _Y := 2))(Array(1f, -2f, 3f, 0f, 4f, -1f))
    val p = Program("p")(g)(_.crossCorrelate(k, offset = Some(Offset(_X := -1)), wrap = true))
    assert(p.show.contains("%2 = crossCorrelate %0, %1 kernel {_X: 3, _Y: 2} offset {_X: -1} wrap : f32{_X: 5, _Y: 4}"), p.show)
    // small whole numbers, so every order of summing gives the same result
    val data = HostTensor.fromArray[IO, F32](Shape(_X := 5, _Y := 4))(Array.tabulate(20)(k => (k % 7 - 3).toFloat))
    def run(q: Program[Input[F32], Expr[F32]]) =
      executor.use(_.compile(q, Sizing.empty).flatMap(c => data.use(d => c.run(d).use(t => IO(t.toArray.toList)))))
    (run(p), run(p.expandingComposites)).tupled.map((a, b) => assertEquals(a, b))

end CompositesSuite

object CompositesSuite:

  /** One windowed reduction: an input of `shape` and `elemType`, and the window. */
  final case class Case(shape: Shape, kind: ElemKind, size: Shape, step: Shape, offset: Offset, op: Reduction, fill: Option[Long]):
    def elemType: ElemType[Any] = ElemType.of(kind).asInstanceOf[ElemType[Any]]

    def value(i: Index): Any =
      val code = shape.support.toList.foldLeft(7L)((acc, d) => acc * 31 + i(d)) % 11 - 4
      kind match
        case ElemKind.Bool => code > 0
        case k             => ReferenceModel.cast(ElemKind.I64, k, code)

    def program: Program[Input[Any], Expr[Any]] =
      given et: ElemType[Any] = elemType
      val in = Input[Any]("x", shape)
      Program("w")(in)(x => x.reduceWindow(size, step, Some(offset), fill.map(f => ReferenceModel.cast(ElemKind.I64, kind, f).asInstanceOf[et.Host]))(op))

  val genCase: Gen[Case] =
    for
      shape   <- Generators.genShape.suchThat(s => s.elementCount <= 150 && s.support.nonEmpty)
      kind    <- Gen.oneOf(ElemKind.U8, ElemKind.I32, ElemKind.I64, ElemKind.F64, ElemKind.Bool)
      dims    <- Gen.choose(1, 2).flatMap(n => Gen.pick(n, (shape.support.toList ++ List(_X, _Y, _Z)).distinct))
      ds       = dims.toList.sortBy(_.ordinal)
      // both sides of PJRT's 32-element threshold
      sizes   <- Gen.listOfN(ds.size, Gen.frequency(4 -> Gen.choose(1L, 3L), 1 -> Gen.choose(5L, 7L)))
      steps   <- Gen.listOfN(ds.size, Gen.frequency(2 -> Gen.const(1L), 1 -> Gen.choose(2L, 3L)))
      offsets <- Gen.listOfN(ds.size, Gen.choose(-4L, 2L))
      op      <- if kind == ElemKind.Bool then Gen.oneOf(Reduction.Max, Reduction.Min) else Gen.oneOf(Reduction.values.toList)
      fill    <- if kind == ElemKind.Bool then Gen.const(None) else Gen.option(Gen.choose(0L, 5L))
    yield Case(
      shape, kind,
      Shape(ds.zip(sizes).map((d, n) => d := n)*),
      Shape(ds.zip(steps).map((d, n) => d := n)*),
      Offset(ds.zip(offsets).map((d, o) => d := o)*),
      op, fill
    )

  /** Equal, bit for bit, except floating-point sums and products: within a rounding. */
  def agree(a: List[Any], b: List[Any], op: Reduction): Boolean =
    a.size == b.size && a.zip(b).forall {
      case (x: Double, y: Double) if op == Reduction.Sum || op == Reduction.Product =>
        java.lang.Double.doubleToLongBits(x) == java.lang.Double.doubleToLongBits(y) ||
        math.abs(x - y) <= 1e-12 * math.max(1.0, math.max(math.abs(x), math.abs(y)))
      case (x: Double, y: Double) => java.lang.Double.doubleToLongBits(x) == java.lang.Double.doubleToLongBits(y)
      case (x, y)                 => x == y
    }

end CompositesSuite

class CompositesSpec extends CompositesSuite(CpuExecutor.resource[IO])
