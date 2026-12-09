package bmaso.tensoralg.examples.life

import bmaso.tensoralg.*
import cats.effect.IO
import cats.effect.unsafe.implicits.global
import munit.ScalaCheckSuite
import org.scalacheck.Gen
import org.scalacheck.Prop.forAll

/** The two encodings agree, and one generation agrees with the reference, on random grids. */
class LifeEncodingSpec extends ScalaCheckSuite:

  private val genGrid: Gen[(Int, Int, Array[Byte])] =
    for
      w     <- Gen.choose(1, 20)
      h     <- Gen.choose(1, 20)
      cells <- Gen.containerOfN[Array, Byte](w * h, Gen.oneOf(0.toByte, 1.toByte))
    yield (w, h, cells)

  property("codes and codesByCorrelation agree, and a generation matches the reference"):
    forAll(genGrid) { (w, h, cells) =>
      val shape = Shape(_X := w, _Y := h)
      val p = Program("both")(Input[U8]("grid", shape)) { g =>
        (Life.codes(g), Life.codesByCorrelation(g), Life.generation(g))
      }
      val (codes, correlated, next) = CpuExecutor
        .resource[IO]
        .use(_.compile(p, Sizing.empty))
        .flatMap { c =>
          HostTensor.fromBytes[IO](shape)(cells).use { t =>
            c.run(t).use((a, b, n) => IO((a.toBytes.toList, b.toBytes.toList, n.toBytes.toList)))
          }
        }
        .unsafeRunSync()
      assertEquals(codes, correlated)
      assertEquals(next, LifeReference.step(w, h, cells).toList)
    }

end LifeEncodingSpec
