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
