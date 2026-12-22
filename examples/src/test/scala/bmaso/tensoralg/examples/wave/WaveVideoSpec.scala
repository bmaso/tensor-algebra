package bmaso.tensoralg.examples.wave

import bmaso.tensoralg.*
import bmaso.tensoralg.examples.video.{Png, VideoTesting}
import bmaso.tensoralg.pjrt.{NeedsPlugin, PjrtTesting}
import cats.effect.{IO, Resource}
import cats.syntax.all.*
import munit.CatsEffectSuite

import java.nio.file.Files

/** Each scenario's video, small, on an executor: its file and its still. */
abstract class WaveVideoSuite(executor: Resource[IO, Executor[IO]]) extends CatsEffectSuite:

  test("a 64 × 64 video of 10 frames of each scenario, and its still"):
    assume(VideoTesting.run, "ffmpeg isn't installed")
    Scenarios.names.traverse_ { name =>
      val dir = Files.createTempDirectory("wave-video")
      val o = WaveMain.Options(scenario = name, size = 64, scale = 1, seconds = 1, fps = 10,
        out = Some(dir.resolve(s"$name.mp4")), stills = Some(dir))
      executor.use(WaveMain.make(_, o, Scenarios.named(name, 64))) *>
        IO.blocking(assertEquals(VideoTesting.probe(o.output), ("h264", 64, 64, "yuv420p", 10))) *>
        Png.read[IO](dir.resolve(s"wave-$name.png")).map((w, h, _) => assertEquals((w, h), (64, 64)))
    }

  test("the options: defaults, and what's wrong"):
    val o = WaveMain.parse(List("--scenario", "two-sources")).toOption.get
    assertEquals((o.size, o.scale, o.frames, o.pixels, o.output.toString), (2048, 2, 600, 1024, "wave-two-sources.mp4"))
    assertEquals(WaveMain.parse(Nil), Left("--scenario is required"))
    assertEquals(WaveMain.parse(List("--scenario", "pond")), Left("--scenario must be one of raindrops, two-sources, double-slit, got pond"))
    assertEquals(WaveMain.parse(List("--scenario", "raindrops", "--size", "100", "--scale", "3")), Left("--scale 3 must divide --size 100"))
    IO.unit

end WaveVideoSuite

class WaveVideoSpec     extends WaveVideoSuite(CpuExecutor.resource[IO])
class PjrtWaveVideoSpec extends WaveVideoSuite(PjrtTesting.executor) with NeedsPlugin
