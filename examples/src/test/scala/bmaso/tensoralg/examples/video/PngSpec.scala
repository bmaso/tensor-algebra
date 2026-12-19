package bmaso.tensoralg.examples.video

import bmaso.tensoralg.*
import cats.effect.IO
import munit.CatsEffectSuite

import java.nio.file.Files

class PngSpec extends CatsEffectSuite:

  test("a frame written as a PNG and read back has the same pixels"):
    val (w, h) = (5, 3)
    val bytes  = Array.tabulate(3 * w * h)(k => (k * 37 % 256).toByte)
    HostTensor.fromBytes[IO](Frames.shape(w, h))(bytes).use { frame =>
      val path = Files.createTempFile("png-spec", ".png")
      Png.write[IO](frame, path) *> Png.read[IO](path).map { (rw, rh, back) =>
        assertEquals((rw, rh), (w, h))
        assertEquals(back.toList, bytes.toList)
      }
    }

  test("a tensor that isn't a frame is rejected"):
    HostTensor.fromBytes[IO](Shape(_X := 4, _Y := 2))(new Array[Byte](8)).use { t =>
      Png.write[IO](t, Files.createTempFile("png-spec", ".png")).intercept[IllegalArgumentException].void
    }

end PngSpec
