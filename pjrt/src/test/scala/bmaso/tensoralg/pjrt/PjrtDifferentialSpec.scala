package bmaso.tensoralg.pjrt

import munit.ScalaCheckSuite
import org.scalacheck.{Gen, Prop}

import scala.util.Random

import bmaso.tensoralg.*

/** Random programs of slices, broadcasts, reshapes, pivots and joins, run on the CPU and the
  * PJRT executors: their results must be exactly the same, since these operations move
  * elements without computing anything. */
class PjrtDifferentialSpec extends ScalaCheckSuite with NeedsPlugin:

  override def scalaCheckTestParameters = super.scalaCheckTestParameters.withMinSuccessfulTests(50)

  private val dims = List(_X, _Y, _Z, _P)

  private def shapeOf(e: Expr[?]): Shape = e.shape.bind(Map.empty).fold(m => throw new IllegalStateException(m), identity)

  private def with1(s: Shape, d: Dim, n: Long): Shape =
    Shape(((s.support.toList.filterNot(_ == d).map(x => x := s(x))) :+ (d := n))*)

  private def start(r: Random): Shape =
    Shape(r.shuffle(dims).take(1 + r.nextInt(3)).map(d => d := (1 + r.nextInt(4)).toLong)*)

  // One random step from `x`, keeping tensors to at most 256 elements.
  private def step[E](r: Random, x: Expr[E]): Expr[E] =
    val s   = shapeOf(x)
    val sup = s.support.toList
    r.nextInt(5) match
      case 0 if sup.nonEmpty =>
        val from = sup.map(d => d := r.nextInt(s(d).toInt).toLong)
        val size = sup.map(d => d := (1 + r.nextInt((s(d) - Index(from*)(d)).toInt)).toLong)
        x.slice(Index(from*), Shape(size*))
      case 1 if s.elementCount <= 64 =>
        val d = dims(r.nextInt(dims.size))
        x.broadcast(d := s(d) * (2 + r.nextInt(2)))
      case 2 =>
        x.pivot(dims(r.nextInt(dims.size)), dims(r.nextInt(dims.size)))
      case 3 =>
        val n       = s.elementCount
        val divisor = (1L to n).filter(n % _ == 0)(r.nextInt((1L to n).count(n % _ == 0)))
        x.reshape(Shape(List(_X -> divisor, _Z -> n / divisor).filter(_._2 > 1).map((d, k) => d := k)*))
      case 4 if sup.exists(s(_) >= 2) =>
        val d   = sup.filter(s(_) >= 2)(r.nextInt(sup.count(s(_) >= 2)))
        val cut = 1 + r.nextInt((s(d) - 1).toInt)
        x.slice(Index(d := cut.toLong), with1(s, d, s(d) - cut)).join(d, x.slice(Index.origin, with1(s, d, cut.toLong)))
      case _ => x

  private def check[E](seed: Long)(using et: ElemType[E])(value: (Shape, Index) => et.Host): Prop =
    val r     = new Random(seed)
    val shape = start(r)
    val steps = 1 + r.nextInt(5)
    // the same random steps on both executors: a fresh Random, with the same seed, each time
    def chosen(x: Expr[E]): Expr[E] =
      val rr = new Random(seed + 1)
      (1 to steps).foldLeft(x)((e, _) => step(rr, e))
    val cpu  = OperationTesting.resultSync[E](shape)(i => value(shape, i))(chosen)
    val pjrt = OperationTesting.resultSync[E](shape, PjrtTesting.executor)(i => value(shape, i))(chosen)
    Prop(OperationTesting.bits(cpu) == OperationTesting.bits(pjrt)) :| s"shape $shape, seed $seed: cpu $cpu, pjrt $pjrt"

  private def code(s: Shape, i: Index): Long = s.support.foldLeft(0L)((acc, d) => acc * 7 + i(d) + 1)

  property("random programs (u8) give the same results on both executors"):
    Prop.forAll(Gen.long)(seed => check[U8](seed)((s, i) => (code(s, i) % 256).toInt))

  property("random programs (i32) give the same results on both executors"):
    Prop.forAll(Gen.long)(seed => check[I32](seed)((s, i) => (code(s, i) * 31 - 1000).toInt))

  property("random programs (f64) give the same results on both executors"):
    Prop.forAll(Gen.long)(seed => check[F64](seed)((s, i) => code(s, i) / 7.0))

end PjrtDifferentialSpec
