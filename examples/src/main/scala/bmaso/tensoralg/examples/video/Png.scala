package bmaso.tensoralg.examples.video

import bmaso.tensoralg.*
import cats.effect.Sync

import java.awt.image.BufferedImage
import java.nio.file.Path
import javax.imageio.ImageIO

/** Frames as PNG stills, with the JDK's own image library: no `ffmpeg` needed. */
object Png:

  /** Writes `frame`, a `U8` tensor of shape `{_X: 3, _Y: width, _Z: height}`, as a PNG.
    * @throws IllegalArgumentException if the frame has another shape
    */
  def write[F[_]](frame: HostTensor[U8], path: Path)(using F: Sync[F]): F[Unit] =
    F.blocking {
      val s = frame.shape
      require(s.support.forall(d => d == _X || d == _Y || d == _Z) && s(_X) == 3,
        s"a frame has shape {_X: 3, _Y: width, _Z: height}, not $s")
      val (w, h)  = (s(_Y).toInt, s(_Z).toInt)
      val bytes   = frame.toBytes
      val image   = new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB)
      var y = 0
      while y < h do
        var x = 0
        while x < w do
          val k = 3 * (x + w * y)
          image.setRGB(x, y, ((bytes(k) & 0xff) << 16) | ((bytes(k + 1) & 0xff) << 8) | (bytes(k + 2) & 0xff))
          x += 1
        y += 1
      if !ImageIO.write(image, "png", path.toFile) then throw new IllegalStateException("no PNG writer")
    }

  /** A PNG's width, height and `rgb24` bytes: a frame's, for one written by [[write]]. */
  def read[F[_]](path: Path)(using F: Sync[F]): F[(Int, Int, Array[Byte])] =
    F.blocking {
      val image = ImageIO.read(path.toFile)
      val (w, h) = (image.getWidth, image.getHeight)
      val bytes  = new Array[Byte](3 * w * h)
      var y = 0
      while y < h do
        var x = 0
        while x < w do
          val rgb = image.getRGB(x, y)
          val k   = 3 * (x + w * y)
          bytes(k) = (rgb >> 16).toByte
          bytes(k + 1) = (rgb >> 8).toByte
          bytes(k + 2) = rgb.toByte
          x += 1
        y += 1
      (w, h, bytes)
    }

end Png
