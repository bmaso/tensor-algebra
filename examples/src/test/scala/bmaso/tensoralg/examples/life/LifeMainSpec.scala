package bmaso.tensoralg.examples.life

import munit.FunSuite

/** `LifeMain`'s options and its grid hash. */
class LifeMainSpec extends FunSuite:

  test("the defaults: the classic program, no warm-up, no hash"):
    val o = LifeMain.parse(Nil).toOption.get
    assertEquals((o.program, o.warmup, o.hash), ("classic", 0, false))

  test("--program, --warmup and --hash"):
    val o = LifeMain.parse(List("--program", "loop", "--warmup", "10", "--hash", "--size", "50")).toOption.get
    assertEquals((o.program, o.warmup, o.hash, o.width, o.height), ("loop", 10, true, 50, 50))

  test("bad values are rejected"):
    assertEquals(LifeMain.parse(List("--program", "fast")), Left("--program must be classic or loop, got fast"))
    assertEquals(LifeMain.parse(List("--warmup", "-1")), Left("--warmup needs a valid value, got \"-1\""))
    assertEquals(LifeMain.parse(List("--executor", "gpu")), Left("--executor must be cpu or pjrt, got gpu"))

  test("the hash is 16 hex digits, the same for the same grid, different for grids a cell apart"):
    val a = Grid.random(30, 30, seed = 1L, density = 0.5)
    val b = a.clone()
    b(17) = (1 - b(17)).toByte
    assert(LifeMain.hash(a).matches("[0-9a-f]{16}"), LifeMain.hash(a))
    assertEquals(LifeMain.hash(a), LifeMain.hash(a.clone()))
    assertNotEquals(LifeMain.hash(a), LifeMain.hash(b))

end LifeMainSpec
