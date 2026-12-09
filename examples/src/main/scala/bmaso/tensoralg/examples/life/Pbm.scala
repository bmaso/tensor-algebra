package bmaso.tensoralg.examples.life

import cats.effect.Async
import cats.syntax.all.*
import fs2.{Chunk, Pipe, Stream}
import fs2.io.file.{Files, Path}

import java.nio.charset.StandardCharsets.US_ASCII

/** Snapshots as binary PBM images ("P4"): one bit per cell, 1 (black) for alive. */
object Pbm:

  /** The PBM file for a grid: the header `P4\n<width> <height>\n`, then each row of cells
    * packed eight to a byte, most significant bit first, with the last byte of each row
    * padded with zeros. */
  def encode(width: Int, height: Int, cells: Array[Byte]): Array[Byte] =
    val header   = s"P4\n$width $height\n".getBytes(US_ASCII)
    val rowBytes = (width + 7) / 8
    val out      = new Array[Byte](header.length + rowBytes * height)
    System.arraycopy(header, 0, out, 0, header.length)
    var y = 0
    while y < height do
      val row = header.length + y * rowBytes
      var x   = 0
      while x < width do
        if cells(x + width * y) != 0 then out(row + x / 8) = (out(row + x / 8) | (0x80 >>> (x % 8))).toByte
        x += 1
      y += 1
    out

  /** Writes each snapshot to `dir` as `gen-000025.pbm` (by generation), creating `dir` if
    * needed, and emits each file's path. */
  def write[F[_]: Async](dir: Path): Pipe[F, Snapshot, Path] =
    val files = Files.forAsync[F]
    _.evalMap { s =>
      val path = dir / f"gen-${s.generation}%06d.pbm"
      files.createDirectories(dir) >>
        Stream.chunk(Chunk.array(encode(s.width, s.height, s.cells))).through(files.writeAll(path)).compile.drain.as(path)
    }

end Pbm
