package bmaso.tensoralg.pjrt

import munit.FunSuite

/** When a plugin is required. Needs no plugin. */
class RequirePluginSpec extends FunSuite:

  test("a missing plugin is a problem only when one is required"):
    assertEquals(PjrtTesting.missing(None, None), None)
    assertEquals(PjrtTesting.missing(Some(" "), Some("")), None)
    assertEquals(PjrtTesting.missing(Some("/opt/plugin.so"), Some("1")), None)
    assertEquals(
      PjrtTesting.missing(None, Some("1")),
      Some("TENSORALG_REQUIRE_PLUGIN is set, but TENSORALG_PJRT_PLUGIN isn't: the PJRT suites can't run")
    )
    assert(PjrtTesting.missing(Some(""), Some("1")).isDefined)

end RequirePluginSpec

/** The tests' platform, from the plugin's file name. */
class PlatformOfSpec extends munit.FunSuite:

  test("libtpu is a TPU, a CUDA plugin a GPU, anything else a CPU"):
    assertEquals(PjrtTesting.platformOf(Some("/home/u/.cache/tensor-algebra/tpu/abc/libtpu.so")), "tpu")
    assertEquals(PjrtTesting.platformOf(Some("/venv/lib/jax_plugins/xla_cuda13/xla_cuda_plugin.so")), "cuda")
    assertEquals(PjrtTesting.platformOf(Some("/cache/pjrt_c_api_cpu_plugin-darwin-arm64.so")), "cpu")
    assertEquals(PjrtTesting.platformOf(None), "")

end PlatformOfSpec
