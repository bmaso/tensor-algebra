package bmaso.tensoralg.pjrt

import java.nio.file.{Files, Path}

import cats.effect.IO
import munit.CatsEffectSuite

/** Loading failures that need no plugin. */
class PluginLoadingSpec extends CatsEffectSuite:

  test("an unset or blank environment variable is reported by name"):
    List(None, Some(""), Some("   ")).foreach: value =>
      val e = intercept[IllegalStateException](Plugin.pathFrom(value))
      assert(e.getMessage.contains("TENSORALG_PJRT_PLUGIN is not set"), e.getMessage)

  test("the variable's value is the plugin's path"):
    assertEquals(Plugin.pathFrom(Some(" /opt/pjrt/plugin.so ")), Path.of("/opt/pjrt/plugin.so"))

  test("a path with no file is reported"):
    interceptMessageIO[IllegalArgumentException]("there is no PJRT plugin at /no/such/plugin.so"):
      Plugin.load[IO](Path.of("/no/such/plugin.so")).use_

  test("a file that isn't a native library is reported"):
    val file = Files.createTempFile("not-a-plugin", ".so")
    Files.writeString(file, "not a library")
    interceptIO[IllegalArgumentException](Plugin.load[IO](file).use_)
      .map(e => assert(e.getMessage.contains("can't be loaded as a native library"), e.getMessage))
      .guarantee(IO.blocking(Files.deleteIfExists(file)).void)

end PluginLoadingSpec
