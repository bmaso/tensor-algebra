package bmaso.tensoralg.examples.reaction

import bmaso.tensoralg.*
import bmaso.tensoralg.examples.video.{Png, VideoTesting}
import bmaso.tensoralg.pjrt.{NeedsPlugin, PjrtTesting}
import cats.effect.{IO, Resource}
import munit.CatsEffectSuite

import java.nio.file.Files

/** Each scenario's video, small, on an executor: its file and its still. */
abstract class ReactionVideoSuite(executor: Resource[IO, Executor[IO]]) extends CatsEffectSuite:

  test("a 64 × 64 video of 10 frames of coral, and its still"):
    assume(VideoTesting.run, "ffmpeg isn't installed")
    val dir = Files.createTempDirectory("reaction-video")
    val o = ReactionMain.Options(scenario = "coral", size = 64, seconds = 1, fps = 10, stepsPerFrame = Some(5),
      out = Some(dir.resolve("coral.mp4")), stills = Some(dir))
    executor.use(ReactionMain.make(_, o, Scenarios.coral(64))) *>
      IO.blocking(assertEquals(VideoTesting.probe(o.output), ("h264", 64, 64, "yuv420p", 10))) *>
      Png.read[IO](dir.resolve("reaction-coral.png")).map((w, h, _) => assertEquals((w, h), (64, 64)))

end ReactionVideoSuite

class ReactionVideoSpec     extends ReactionVideoSuite(CpuExecutor.resource[IO])
class PjrtReactionVideoSpec extends ReactionVideoSuite(PjrtTesting.executor) with NeedsPlugin
