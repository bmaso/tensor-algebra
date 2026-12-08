package bmaso.tensoralg

import cats.effect.SyncIO
import munit.ScalaCheckSuite
import org.scalacheck.Prop.forAll

import Generators.genShape

class HostTensorPropertiesSpec extends ScalaCheckSuite:

  /** A deterministic, index-dependent number, so every element gets a distinctive value. */
  private def code(s: Shape, i: Index): Long =
    s.support.foldLeft(7L)((acc, d) => acc * 31 + i(d))

  private def tabulateRoundTrip[E](using et: ElemType[E])(value: (Shape, Index) => et.Host): Unit =
    property(s"${et.name}: every element written by tabulate reads back unchanged"):
      forAll(genShape) { s =>
        HostTensor
          .tabulate[SyncIO, E](s)(i => value(s, i))
          .use { t =>
            SyncIO {
              s.indices.foreach(i => assertEquals(t(i), value(s, i)))
              assertEquals(t.toArray.toList, s.indices.map(i => value(s, i)).toList)
            }
          }
          .unsafeRunSync()
      }

  tabulateRoundTrip[U8]((s, i) => (code(s, i) & 0xff).toInt)
  tabulateRoundTrip[I32]((s, i) => code(s, i).toInt)
  tabulateRoundTrip[I64]((s, i) => code(s, i))
  tabulateRoundTrip[F32]((s, i) => code(s, i).toFloat / 8f)
  tabulateRoundTrip[F64]((s, i) => code(s, i).toDouble / 7.0)

  property("fromArray then toArray gives back the same array"):
    forAll(genShape) { s =>
      val values = Array.tabulate(s.elementCount.toInt)(k => k * 3L - 5L)
      HostTensor
        .fromArray[SyncIO, I64](s)(values)
        .use(t => SyncIO(assertEquals(t.toArray.toList, values.toList)))
        .unsafeRunSync()
    }

end HostTensorPropertiesSpec
