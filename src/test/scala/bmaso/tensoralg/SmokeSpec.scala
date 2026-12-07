package bmaso.tensoralg

import cats.effect.IO
import munit.CatsEffectSuite

/** Proves the test toolchain works: plain munit assertions and cats-effect tests. */
class SmokeSpec extends CatsEffectSuite:

  test("munit runs"):
    assertEquals(1 + 1, 2)

  test("cats-effect tests run"):
    IO(21 * 2).assertEquals(42)
