package bmaso.tensoralg.examples.harness

import munit.FunSuite

import FlatJson.Obj

/** The harness's JSON, its parsing of the machine's files and its options, and Life's entry:
  * its runs, hash checks and table rows. */
class HarnessSpec extends FunSuite:

  test("FlatJson writes objects, arrays, strings with escapes, numbers, booleans and nulls"):
    val text = FlatJson.render(Obj("s" -> "a \"b\" \\ c\n", "i" -> 3, "l" -> 4L, "d" -> 13.60, "b" -> true, "n" -> None, "xs" -> List(1, Obj())))
    assertEquals(text, """{"s": "a \"b\" \\ c\n", "i": 3, "l": 4, "d": 13.6, "b": true, "n": null, "xs": [1, {}]}""")

  test("FlatJson reads back a flat object"):
    val fields = FlatJson.read(FlatJson.render(Obj("s" -> "a \"b\" \\ c\n\t", "d" -> 13.6, "l" -> -4L, "b" -> false, "n" -> None)))
    assertEquals(fields, Map("s" -> Some("a \"b\" \\ c\n\t"), "d" -> Some("13.6"), "l" -> Some("-4"), "b" -> Some("false"), "n" -> None))
    assertEquals(FlatJson.read(" { } "), Map.empty[String, Option[String]])

  test("FlatJson rejects what isn't a flat object"):
    intercept[IllegalArgumentException](FlatJson.read("""{"a": [1]}"""))
    intercept[IllegalArgumentException](FlatJson.read("""{"a": 1"""))

  test("pretty output reads back the same"):
    assertEquals(FlatJson.read(FlatJson.pretty(Obj("a" -> 1, "b" -> "x"))), Map("a" -> Some("1"), "b" -> Some("x")))

  private val cpuinfo =
    """processor	: 0
      |vendor_id	: GenuineIntel
      |model name	: Intel(R) Xeon(R) Platinum 8488C
      |flags		: fpu vme sse4_2 avx avx2 fma avx512f avx512bw avx512vl avx512_vnni avx512_bf16 amx_tile
      |
      |processor	: 1
      |model name	: Intel(R) Xeon(R) Platinum 8488C
      |""".stripMargin

  test("the CPU's model and vector features, from /proc/cpuinfo"):
    assertEquals(Environment.cpuModel(cpuinfo), Some("Intel(R) Xeon(R) Platinum 8488C"))
    assertEquals(Environment.cpuFeatures(cpuinfo), Environment.Features)
    assertEquals(Environment.cpuFeatures("flags : fpu sse4_2 avx2"), List("sse4_2", "avx2"))

  test("memory, glibc and the distribution, from /proc/meminfo, ldd and /etc/os-release"):
    assertEquals(Environment.memTotal("MemTotal:       32491234 kB\nMemFree: 1 kB\n"), Some(32491234L * 1024))
    assertEquals(Environment.glibcVersion("ldd (Ubuntu GLIBC 2.39-0ubuntu8.3) 2.39\nCopyright (C) 2024\n"), Some("2.39"))
    assertEquals(Environment.distributionName("NAME=\"Ubuntu\"\nPRETTY_NAME=\"Ubuntu 24.04.1 LTS\"\n"), Some("Ubuntu 24.04.1 LTS"))

  test("hash checks: matching pairs pass, a mismatched pair or an unexpected hash fails"):
    val good = List(("pjrt", "classic", Some("aa")), ("pjrt", "loop", Some("aa")), ("cpu", "classic", Some("bb")), ("cpu", "loop", Some("bb")))
    assertEquals(LifeEntry.hashProblems(good, Map.empty), Nil)
    assertEquals(LifeEntry.hashProblems(good, Map("pjrt" -> "aa", "cpu" -> "bb")), Nil)
    assertEquals(LifeEntry.hashProblems(good, Map("pjrt" -> "cc")), List("pjrt: the final grid is aa, but macOS's is cc"))
    val bad = good.updated(1, ("pjrt", "loop", Some("ab")))
    assertEquals(LifeEntry.hashProblems(bad, Map.empty), List("pjrt: the programs' final grids differ: classic aa, loop ab"))
    assertEquals(LifeEntry.hashProblems(good.updated(3, ("cpu", "loop", None)), Map.empty), List("cpu: a run has no final grid"))

  test("Life's runs: both programs on each executor, PJRT first, as in phase 2"):
    assertEquals(LifeEntry.runs(quick = false).map(_.label), List("pjrt-classic", "pjrt-loop", "cpu-classic", "cpu-loop"))
    assertEquals(LifeEntry.runs(quick = false).head, Run("pjrt", "classic", 10000, 10, 100))
    assertEquals(LifeEntry.runs(quick = true).last, Run("cpu", "loop", 1000, 1, 5))

  test("a table row in docs/measurements.md's format"):
    val fields = Map(
      "compile_ms" -> Some("47.0"), "warmup_ms_per_generation" -> Some("16.4"),
      "steady_ms_per_generation" -> Some("13.6"), "hash" -> Some("b20e1765cadb8f4c")
    )
    assertEquals(
      LifeEntry.tableRow(Run("pjrt", "loop", 10000, 10, 100), fields),
      "| PJRT (CPU plugin) | loop | 47.0 ms | 16.4 ms (10 generations) | 13.6 ms (100 generations) | `b20e1765cadb8f4c` |"
    )
    assertEquals(
      LifeEntry.tableRow(Run("cpu", "classic", 10000, 2, 20), Map("steady_ms_per_generation" -> Some("1108.2"))),
      "| CPU executor | classic | – | – (2 generations) | 1,108 ms (20 generations) | – |"
    )

  test("a PJRT row names the plugin's platform, from the executor's description"):
    assertEquals(Entry.executorName("pjrt", Some("PJRT executor (cuda)")), "PJRT (CUDA plugin)")
    assertEquals(Entry.executorName("pjrt", Some("PJRT executor (cpu)")), "PJRT (CPU plugin)")
    assertEquals(Entry.executorName("pjrt", Some("PJRT executor (cuda, NVIDIA L4, lowering gpu)")), "PJRT (CUDA plugin)")
    assertEquals(Entry.executorName("pjrt", Some("PJRT executor (cpu, lowering cpu)")), "PJRT (CPU plugin)")
    assertEquals(
      bmaso.tensoralg.examples.Executors.deviceAndLowering("PJRT executor (cuda, NVIDIA L4, lowering gpu)"),
      ("NVIDIA L4", "gpu")
    )
    assertEquals(bmaso.tensoralg.examples.Executors.deviceAndLowering("PJRT executor (cpu, lowering cpu)"), ("cpu", "cpu"))
    assertEquals(bmaso.tensoralg.examples.Executors.deviceAndLowering("CPU executor"), ("", ""))
    assertEquals(Entry.executorName("pjrt", None), "PJRT (CPU plugin)")
    assertEquals(Entry.executorName("cpu", Some("CPU executor")), "CPU executor")
    assert(
      LifeEntry.tableRow(Run("pjrt", "loop", 10, 1, 2), Map("executor_description" -> Some("PJRT executor (cuda)"))).startsWith("| PJRT (CUDA plugin) | loop |")
    )

  test("a TPU row and the TPU in the machine's line"):
    assertEquals(Entry.executorName("pjrt", Some("PJRT executor (tpu)")), "PJRT (TPU plugin)")
    val env = Environment(
      os = "Linux", osVersion = "6.8", arch = "amd64", kernel = Some("6.8"), distribution = Some("Ubuntu 22.04.5 LTS"),
      glibc = Some("2.35"), cpu = Some("AMD EPYC 7B13"), cores = 24, memoryBytes = Some(48L << 30), features = List("avx2"),
      jdk = "Eclipse Adoptium 25.0.5.1", plugin = None, pluginSha256 = None, commit = "abc1234", host = "t1v-n",
      tpu = Some("v5litepod-1")
    )
    assert(env.describe.contains("; TPU: **v5litepod-1**"), env.describe)
    assert(!env.describe.contains("GPU"), env.describe)

  test("the GPU, from nvidia-smi"):
    assertEquals(Environment.gpuDescription("NVIDIA L4, 23034 MiB, 580.95.05\n"), Some("NVIDIA L4, 23034 MiB, driver 580.95.05"))
    assertEquals(Environment.gpuDescription(""), None)

  test("one generation is singular"):
    assertEquals(LifeEntry.generations(1), "1 generation")
    assertEquals(LifeEntry.generations(5), "5 generations")
    assertEquals(
      LifeEntry.tableRow(Run("cpu", "loop", 1000, 1, 5), Map("warmup_ms_per_generation" -> Some("167.2"))),
      "| CPU executor | loop | – | 167.2 ms (1 generation) | – (5 generations) | – |"
    )

  test("the harness's options"):
    assertEquals(Harness.parse(List("--quick", "--name", "linux-cpu", "--out", "/tmp/r")).map(o => (o.quick, o.name, o.out.toString)), Right((true, "linux-cpu", "/tmp/r")))
    assert(Harness.parse(List("--name")).isLeft)

  test("--no-suites skips the suites; they run by default"):
    assertEquals(Harness.parse(Nil).map(_.suites), Right(true))
    assertEquals(Harness.parse(List("--quick", "--no-suites")).map(o => (o.quick, o.suites)), Right((true, false)))

  test("--entries chooses entries, in the harness's order; every entry by default"):
    assertEquals(Harness.parse(Nil).map(_.entries.map(_.name)), Right(List("life", "wave", "reaction", "lenia")))
    assertEquals(Harness.parse(List("--entries", "wave")).map(_.entries), Right(List(WaveEntry)))
    assertEquals(Harness.parse(List("--entries", "wave,life")).map(_.entries.map(_.name)), Right(List("life", "wave")))
    assertEquals(Harness.parse(List("--entries", "life,go")), Left("--entries: no entry go: choose from life, wave, reaction, lenia"))
    assertEquals(Harness.parse(List("--entries", ",")), Left("--entries needs at least one entry"))

  test("the floating-point lines are collected from the suites' output"):
    val log = List(
      "suite bmaso.tensoralg.pjrt.PjrtUlpSpec",
      "ulps on cpu: exp  F32 worst 0 at (1.0): reference 2.7182817, got 2.7182817 (bound 2, 3801 values)",
      "subnormals on cpu: pow   F32 flushes (3 of 40 differ)",
      "f64 on cpu: abs keeps 1.0E-310 → 1.0E-310",
      "noise"
    )
    assertEquals(Harness.floatingPoint(log), log.slice(1, 4))

  test("only failures, totals, timings and hashes are shown; everything is logged"):
    assert(Harness.suiteLineShown("FAILED bmaso.tensoralg.XSpec: boom"))
    assert(Harness.suiteLineShown("85 suites: 888 tests run, 0 failed, 0 ignored, in 27.8 s"))
    assert(!Harness.suiteLineShown("suite bmaso.tensoralg.BroadcastSpec"))
    assert(!Harness.suiteLineShown("WARNING: A terminally deprecated method in sun.misc.Unsafe has been called"))
    assert(LifeEntry.lineShown("compiled in 47.0 ms"))
    assert(LifeEntry.lineShown("warm-up: 10 generations, 16.4 ms per generation"))
    assert(LifeEntry.lineShown("100 generations in 1361.8 ms, 13.6 ms per generation on average, on the pjrt executor, loop program"))
    assert(LifeEntry.lineShown("final grid: b20e1765cadb8f4c"))
    assert(!LifeEntry.lineShown("generation 7: 23.9 ms"))
    assert(!LifeEntry.lineShown("    %v1 = \"stablehlo.reduce\"(%v1_stack, %v1_init) ({"))

end HarnessSpec
