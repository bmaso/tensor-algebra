package bmaso.tensoralg.examples.video

import java.nio.file.Path

/** `ffmpeg` for the video tests: they're skipped without it, unless `TENSORALG_REQUIRE_FFMPEG`
  * is set (as in CI), which makes a missing `ffmpeg` fail them. */
object VideoTesting:

  val RequireVariable = "TENSORALG_REQUIRE_FFMPEG"

  lazy val available: Boolean = Video.available

  /** Whether the video tests are to run: throws, failing them, if `ffmpeg` is required and
    * missing. */
  def run: Boolean =
    if !available && sys.env.get(RequireVariable).exists(_.trim.nonEmpty) then
      throw new IllegalStateException(s"$RequireVariable is set, but ffmpeg can't be run")
    available

  /** `ffprobe`'s view of a video: codec, width, height, pixel format and frame count. */
  def probe(path: Path): (String, Int, Int, String, Int) =
    val ffprobe = Video.ffmpeg match
      case "ffmpeg" => "ffprobe"
      case other    => Path.of(other).resolveSibling("ffprobe").toString
    val p = new ProcessBuilder(
      ffprobe, "-v", "error", "-select_streams", "v:0", "-count_frames",
      "-show_entries", "stream=codec_name,width,height,pix_fmt,nb_read_frames", "-of", "csv=p=0", path.toString
    ).redirectErrorStream(true).start()
    val out = new String(p.getInputStream.readAllBytes()).trim
    p.waitFor()
    out.split(",").toList match
      case codec :: w :: h :: fmt :: frames :: Nil => (codec, w.toInt, h.toInt, fmt, frames.toInt)
      case _                                       => throw new IllegalStateException(s"ffprobe said: $out")

end VideoTesting
