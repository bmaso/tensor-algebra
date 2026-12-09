package bmaso.tensoralg.examples.life

import cats.effect.IO
import fs2.Stream
import fs2.io.file.Files
import munit.CatsEffectSuite

import java.nio.charset.StandardCharsets.US_ASCII

class PbmSpec extends CatsEffectSuite:

  private def bytes(header: String, data: Int*): List[Byte] = header.getBytes(US_ASCII).toList ++ data.map(_.toByte)

  test("a 10×2 grid: each row padded to two bytes"):
    // row 0: cells 0 and 9 alive; row 1: cells 1 to 8 alive
    val cells = Array[Byte](1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0)
    assertEquals(Pbm.encode(10, 2, cells).toList, bytes("P4\n10 2\n", 0x80, 0x40, 0x7f, 0x80))

  test("an 8×1 grid needs no padding"):
    assertEquals(Pbm.encode(8, 1, Array[Byte](1, 0, 1, 1, 0, 0, 0, 1)).toList, bytes("P4\n8 1\n", 0xb1))

  test("snapshots are written as files named by generation"):
    val files = Files.forAsync[IO]
    files.tempDirectory.use { dir =>
      val snap = Snapshot(25L, 8, 1, Array[Byte](1, 0, 1, 1, 0, 0, 0, 1))
      Stream.emit(snap).through(Pbm.write[IO](dir / "out")).compile.toList.flatMap { paths =>
        assertEquals(paths, List(dir / "out" / "gen-000025.pbm"))
        files.readAll(paths.head).compile.toList.map(assertEquals(_, Pbm.encode(8, 1, snap.cells).toList))
      }
    }

end PbmSpec
