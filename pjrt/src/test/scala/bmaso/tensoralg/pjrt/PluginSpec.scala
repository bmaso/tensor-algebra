package bmaso.tensoralg.pjrt

import cats.effect.IO

class PluginSpec extends PjrtSuite:

  pjrtTest("the plugin implements major version 0 of the PJRT C API"): (plugin, _) =>
    IO(assertEquals(plugin.version.major, Layout.apiMajor))

  pjrtTest("the plugin has every function the bindings call"): (plugin, _) =>
    IO(assertEquals(plugin.api.missingFunctions, Nil))

  pjrtTest("loading the same plugin again reuses the loaded library"): (plugin, _) =>
    Plugin.load[IO](plugin.path).use(again => IO(assert(again.api eq plugin.api)))

end PluginSpec
