package bmaso.tensoralg.examples.life

import bmaso.tensoralg.examples.harness.FlatJson
import munit.FunSuite

import java.nio.file.Files
import scala.concurrent.duration.*

/** `LifeMain`'s options, its grid hash, and its JSON. */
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

  test("--json names the file to write"):
    assertEquals(LifeMain.parse(List("--json", "/tmp/r.json")).map(_.json.map(_.toString)), Right(Some("/tmp/r.json")))

  test("the JSON has every field: per-generation times, and the final grid's hash"):
    val o     = LifeMain.parse(List("--program", "loop", "--executor", "pjrt", "--size", "10", "--generations", "4", "--warmup", "2")).toOption.get
    val cells = Grid.random(10, 10, seed = 1L, density = 0.5)
    val fields = FlatJson.read(LifeMain.json(o, LifeMain.Stats(3.millis, 10.millis, 8.millis, Some(Snapshot(4L, 10, 10, cells)))))
    assertEquals(fields("program"), Some("loop"))
    assertEquals(fields("executor"), Some("pjrt"))
    assertEquals(fields("compile_ms"), Some("3"))
    assertEquals(fields("warmup_ms_per_generation"), Some("5"))
    assertEquals(fields("steady_ms_per_generation"), Some("2"))
    assertEquals(fields("hash"), Some(LifeMain.hash(cells)))
    assertEquals(fields.keySet, Set("executor", "executor_description", "program", "width", "height", "generations", "every", "warmup", "seed", "density",
      "compile_ms", "warmup_ms_per_generation", "steady_ms_per_generation", "hash"))

  test("with no warm-up and no generations, the per-generation times are null"):
    val o = LifeMain.parse(List("--generations", "0")).toOption.get
    val fields = FlatJson.read(LifeMain.json(o, LifeMain.Stats(1.millis, Duration.Zero, Duration.Zero, None)))
    assertEquals((fields("warmup_ms_per_generation"), fields("steady_ms_per_generation"), fields("hash")), (None, None, None))

  test("a whole run on a tiny grid writes its JSON file"):
    val file = Files.createTempDirectory("lifemain").resolve("run.json")
    val out  = Files.createTempDirectory("lifemain-snapshots")
    val args = List("--size", "12", "--generations", "3", "--every", "3", "--warmup", "1", "--program", "loop", "--out", out.toString, "--json", file.toString)
    import cats.effect.unsafe.implicits.global
    LifeMain.run(args).unsafeRunSync()
    val fields = FlatJson.read(Files.readString(file))
    assertEquals(fields("generations"), Some("3"))
    assert(fields("hash").isDefined, fields)

end LifeMainSpec
