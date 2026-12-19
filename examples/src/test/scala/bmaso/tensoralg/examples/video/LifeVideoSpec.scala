package bmaso.tensoralg.examples.video

import bmaso.tensoralg.*
import bmaso.tensoralg.examples.life.{Grid, LifeVideo}
import bmaso.tensoralg.pjrt.{NeedsPlugin, PjrtTesting}
import cats.effect.{IO, Resource}
import munit.{CatsEffectSuite, Location}

import java.nio.file.Files

/** The Life video, small, on an executor: its file, and its first frame's pixels. */
abstract class LifeVideoSuite(executor: Resource[IO, Executor[IO]]) extends CatsEffectSuite:

  private def videoTest(name: String)(body: => Any)(using Location): Unit =
    test(name):
      assume(VideoTesting.run, "ffmpeg isn't installed")
      body

  videoTest("a 64 × 64 Life video of 10 frames, its first frame the starting grid's colors"):
    val dir = Files.createTempDirectory("life-video")
    val o   = LifeVideo.Options(size = 64, scale = 2, seconds = 1, fps = 10, out = dir.resolve("life.mp4"), stills = Some(dir))
    executor.use(LifeVideo.make(_, o)) *> IO.blocking {
      assertEquals(VideoTesting.probe(o.out), ("h264", 128, 128, "yuv420p", 10))
      val start  = Grid.random(64, 64, o.seed, o.density)
      val colors = Colormap.twoColor()
      val expected = Array.tabulate(128 * 128 * 3) { k =>
        val (pixel, channel) = (k / 3, k % 3)
        val c = colors(start((pixel % 128) / 2 + 64 * ((pixel / 128) / 2)))
        (channel match { case 0 => c.r; case 1 => c.g; case _ => c.b }).toByte
      }
      (dir, expected)
    }.flatMap { (dir, expected) =>
      Png.read[IO](dir.resolve("first.png")).map((w, h, bytes) => assert(w == 128 && h == 128 && bytes.sameElements(expected)))
    }

end LifeVideoSuite

class LifeVideoSpec     extends LifeVideoSuite(CpuExecutor.resource[IO])
class PjrtLifeVideoSpec extends LifeVideoSuite(PjrtTesting.executor) with NeedsPlugin
