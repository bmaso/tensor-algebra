package bmaso.tensoralg.examples.video

import bmaso.tensoralg.*
import cats.effect.{Async, Resource}
import fs2.{Pipe, Stream}

import java.io.{IOException, InputStream, OutputStream}
import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Path}
import scala.collection.mutable

/** An MP4 video being written by `ffmpeg`: frames go in with [[write]], and the file is
  * complete when the resource is released.
  *
  * Frames are [[Frames]]' `U8` tensors, `{_X: 3, _Y: width, _Z: height}`, whose bytes are the
  * `rgb24` pixels `ffmpeg` reads from its input. It encodes them as H.264, in the pixel format
  * every browser plays.
  *
  * {{{
  * Video.resource[IO](Path.of("life.mp4"), 1024, 1024).use { video =>
  *   frames.traverse_(video.write)
  * }
  * }}}
  */
final class Video[F[_]] private (
    val path: Path,
    val width: Int,
    val height: Int,
    process: Process,
    input: OutputStream,
    errors: Video.ErrorLines
)(using F: Async[F]):

  private val frameShape = Frames.shape(width, height)

  /** Writes one frame, a `U8` tensor of shape `{_X: 3, _Y: width, _Z: height}`.
    * @throws IllegalArgumentException if the frame has another shape
    * @throws VideoException if `ffmpeg` has stopped
    */
  def write(frame: HostTensor[U8]): F[Unit] =
    F.blocking {
      require(frame.shape == frameShape,
        s"a frame of this video has shape $frameShape, not ${frame.shape}")
      try input.write(frame.toBytes)
      catch case e: IOException => throw failure("ffmpeg stopped while frames were being written", Some(e))
    }

  /** Finishes the file: closes `ffmpeg`'s input and waits for it to exit. */
  private def finish(): Unit =
    try input.close()
    catch case _: IOException => ()
    val code = process.waitFor()
    errors.join()
    if code != 0 then
      Files.deleteIfExists(path)
      throw failure(s"ffmpeg failed, with exit code $code", None)

  /** Stops `ffmpeg` and deletes the partial file, after an error or a cancellation. */
  private def abort(): Unit =
    process.destroyForcibly()
    process.waitFor()
    errors.join()
    Files.deleteIfExists(path)

  private def failure(message: String, cause: Option[Throwable]): VideoException =
    process.waitFor(2, java.util.concurrent.TimeUnit.SECONDS)
    errors.join()
    val lines = errors.last
    new VideoException(
      if lines.isEmpty then s"$message writing $path" else s"$message writing $path:\n  ${lines.mkString("\n  ")}",
      cause.orNull
    )

  override def toString: String = s"Video($path, $width × $height)"

end Video

/** `ffmpeg` couldn't be found, failed, or stopped while a video was being written; the message
  * includes the last lines of its error output. */
final class VideoException(message: String, cause: Throwable = null) extends RuntimeException(message, cause)

object Video:

  /** How a video is encoded.
    *
    * @param fps    frames per second
    * @param crf    quality, as `ffmpeg`'s constant rate factor: 0 is lossless, 18 visually
    *   lossless, and each 6 more halves the size; at most 51
    * @param preset `ffmpeg`'s trade-off between encoding speed and file size: `ultrafast` to
    *   `veryslow`, `medium` its default
    * @param ffmpeg the `ffmpeg` to run: `TENSORALG_FFMPEG`, or `ffmpeg` on the `PATH`
    */
  final case class Settings(fps: Int = 30, crf: Int = 18, preset: String = "medium", ffmpeg: String = Video.ffmpeg):
    require(fps >= 1, s"a video needs at least 1 frame per second, not $fps")
    require(crf >= 0 && crf <= 51, s"the CRF is 0 to 51, not $crf")

  /** The environment variable naming the `ffmpeg` to use; otherwise it is found on the `PATH`. */
  val EnvironmentVariable = "TENSORALG_FFMPEG"

  /** The `ffmpeg` to run: `TENSORALG_FFMPEG`, or `ffmpeg` on the `PATH`. */
  def ffmpeg: String = sys.env.get(EnvironmentVariable).filter(_.trim.nonEmpty).getOrElse("ffmpeg")

  /** Whether `ffmpeg` can be run. */
  def available: Boolean =
    try
      val p = new ProcessBuilder(ffmpeg, "-version").redirectErrorStream(true).start()
      p.getInputStream.readAllBytes()
      p.waitFor() == 0
    catch case _: IOException => false

  /** A video at `path`, `width` by `height` pixels, written by `ffmpeg`. Acquiring it starts
    * `ffmpeg`; releasing it normally finishes the file. Released after an error or a
    * cancellation, it stops `ffmpeg` and deletes the partial file.
    *
    * @throws IllegalArgumentException if the width or height is odd or less than 2: H.264's
    *   pixel format needs even sizes
    * @throws VideoException if `ffmpeg` can't be started
    */
  def resource[F[_]](path: Path, width: Int, height: Int, settings: Settings = Settings())(using F: Async[F])
      : Resource[F, Video[F]] =
    Resource.makeCase(F.blocking(start[F](path, width, height, settings))) { (video, exit) =>
      exit match
        case Resource.ExitCase.Succeeded => F.blocking(video.finish())
        case _                           => F.blocking(video.abort())
    }

  /** Writes a stream of frames as a video at `path`, finished when the stream ends: each frame
    * is written before the next is pulled, so a loop's snapshots, valid only until then, can be
    * colored and passed straight in. */
  def sink[F[_]](path: Path, width: Int, height: Int, settings: Settings = Settings())(using F: Async[F])
      : Pipe[F, HostTensor[U8], Nothing] =
    frames => Stream.resource(resource[F](path, width, height, settings)).flatMap(video => frames.foreach(video.write))

  private def start[F[_]](path: Path, width: Int, height: Int, settings: Settings)(using F: Async[F]): Video[F] =
    require(width >= 2 && height >= 2 && width % 2 == 0 && height % 2 == 0,
      s"H.264 needs an even width and height, but the video is $width × $height")
    val command = List(
      settings.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
      "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", s"${width}x$height", "-r", settings.fps.toString, "-i", "-",
      "-c:v", "libx264", "-preset", settings.preset, "-crf", settings.crf.toString, "-pix_fmt", "yuv420p",
      "-movflags", "+faststart", path.toString
    )
    val process =
      try new ProcessBuilder(command*).redirectOutput(ProcessBuilder.Redirect.DISCARD).start()
      catch
        case e: IOException =>
          throw new VideoException(
            s"ffmpeg wasn't found at ${settings.ffmpeg}: install it (brew install ffmpeg, or apt install ffmpeg), or set $EnvironmentVariable to its path",
            e
          )
    val errors = new ErrorLines(process.getErrorStream)
    new Video[F](path, width, height, process, process.getOutputStream, errors)

  /** `ffmpeg`'s error output, read by a thread of its own so that `ffmpeg` never blocks on a
    * full pipe, keeping the last lines. */
  private[video] final class ErrorLines(stream: InputStream):
    private val kept   = mutable.Queue.empty[String]
    private val thread = new Thread(() => read(), "ffmpeg errors")
    thread.setDaemon(true)
    thread.start()

    private def read(): Unit =
      try
        val reader = new java.io.BufferedReader(new java.io.InputStreamReader(stream, StandardCharsets.UTF_8))
        var line   = reader.readLine()
        while line != null do
          kept.synchronized {
            kept.enqueue(line)
            if kept.size > 20 then kept.dequeue()
          }
          line = reader.readLine()
      catch case _: IOException => ()

    /** Waits for the output to end, which it does when `ffmpeg` exits. */
    def join(): Unit = thread.join(2000)

    def last: List[String] = kept.synchronized(kept.toList)

end Video
