package bmaso.tensoralg.examples.video

import bmaso.tensoralg.*
import cats.effect.IO
import cats.syntax.all.*
import fs2.Stream
import munit.{CatsEffectSuite, Location}

import java.nio.file.{Files, Path}

class VideoSpec extends CatsEffectSuite:

  /** A test that needs `ffmpeg`: skipped without it (see [[VideoTesting]]). */
  private def videoTest(name: String)(body: => Any)(using Location): Unit =
    test(name):
      assume(VideoTesting.run, "ffmpeg isn't installed")
      body

  private def tempDir: IO[Path] = IO.blocking(Files.createTempDirectory("video-spec"))

  /** A frame of one color. */
  private def frame(w: Int, h: Int, c: Rgb): cats.effect.Resource[IO, HostTensor[U8]] =
    HostTensor.fromBytes[IO](Frames.shape(w, h))(Array.tabulate(3 * w * h)(k => (k % 3 match { case 0 => c.r; case 1 => c.g; case _ => c.b }).toByte))

  videoTest("a short video: H.264, the frames' size, every frame"):
    tempDir.flatMap { dir =>
      val path = dir.resolve("colors.mp4")
      val colors = List(Rgb(255, 0, 0), Rgb(0, 255, 0), Rgb(0, 0, 255), Rgb(255, 255, 255), Rgb(0, 0, 0))
      Video.resource[IO](path, 64, 48).use(v => colors.traverse_(c => frame(64, 48, c).use(v.write))) *>
        IO.blocking(VideoTesting.probe(path)).map(p => assertEquals(p, ("h264", 64, 48, "yuv420p", 5)))
    }

  videoTest("the sink writes a stream's frames, and finishes the file when it ends"):
    tempDir.flatMap { dir =>
      val path = dir.resolve("sink.mp4")
      Stream.range(0, 12).flatMap(k => Stream.resource(frame(32, 32, Rgb(k * 20, 0, 255 - k * 20))))
        .through(Video.sink[IO](path, 32, 32, Video.Settings(fps = 12, crf = 23, preset = "veryfast")))
        .compile.drain *>
        IO.blocking(VideoTesting.probe(path)).map(p => assertEquals(p._5, 12))
    }

  videoTest("a failing stream stops ffmpeg and leaves no file"):
    tempDir.flatMap { dir =>
      val path = dir.resolve("failed.mp4")
      Video.resource[IO](path, 32, 32).use(v => frame(32, 32, Rgb(1, 2, 3)).use(v.write) *> IO.raiseError(new RuntimeException("boom")))
        .attempt.flatMap(r => IO.blocking(assert(r.isLeft && !Files.exists(path), r.toString)))
    }

  videoTest("a frame of the wrong shape is rejected"):
    tempDir.flatMap { dir =>
      Video.resource[IO](dir.resolve("shape.mp4"), 32, 32).use(v => frame(32, 30, Rgb(0, 0, 0)).use(v.write))
        .intercept[IllegalArgumentException]
        .map(e => assert(e.getMessage.contains("a frame of this video has shape"), e.getMessage))
    }

  videoTest("ffmpeg's errors are reported, with its own words, and leave no file"):
    tempDir.flatMap { dir =>
      val path = dir.resolve("bad.mp4")
      Video.resource[IO](path, 32, 32, Video.Settings(preset = "no-such-preset")).use(v => frame(32, 32, Rgb(0, 0, 0)).use(v.write).replicateA_(3))
        .intercept[VideoException]
        .flatMap(e => IO.blocking(assert(e.getMessage.contains("ffmpeg") && !Files.exists(path), e.getMessage)))
    }

  test("odd sizes are rejected, ffmpeg or not"):
    Video.resource[IO](Path.of("odd.mp4"), 33, 32).use(_ => IO.unit).intercept[IllegalArgumentException].map { e =>
      assertEquals(e.getMessage, "requirement failed: H.264 needs an even width and height, but the video is 33 × 32")
    }

  test("a missing ffmpeg is reported, with how to install it"):
    Video.resource[IO](Path.of("missing.mp4"), 32, 32, Video.Settings(ffmpeg = "/no/such/ffmpeg")).use(_ => IO.unit)
      .intercept[VideoException].map { e =>
        assertEquals(e.getMessage,
          "ffmpeg wasn't found at /no/such/ffmpeg: install it (brew install ffmpeg, or apt install ffmpeg), or set TENSORALG_FFMPEG to its path")
      }

  test("settings are checked"):
    intercept[IllegalArgumentException](Video.Settings(fps = 0))
    intercept[IllegalArgumentException](Video.Settings(crf = 52))
    IO.unit

end VideoSpec
