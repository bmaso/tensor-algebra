package bmaso.tensoralg.examples.harness

import munit.FunSuite

import java.nio.file.Path

import WaveEntry.Statistics

/** The harness's wave entry: its runs, their arguments, its checks and its tables. */
class WaveEntrySpec extends FunSuite:

  test("the full runs: the double slit and the stencils on PJRT then the CPU executor, then the check"):
    val runs = WaveEntry.runs(quick = false)
    assertEquals(
      runs.map(_.label),
      List(
        "pjrt-double-slit", "pjrt-stencil-block", "pjrt-stencil-ten-operands", "pjrt-stencil-reduced",
        "cpu-double-slit", "cpu-stencil-block", "cpu-stencil-ten-operands", "cpu-stencil-reduced",
        "pjrt-check-raindrops", "pjrt-check-two-sources", "pjrt-check-double-slit",
        "cpu-check-raindrops", "cpu-check-two-sources", "cpu-check-double-slit"
      )
    )
    assertEquals(runs.head, Run("pjrt", "double-slit", 8192, 50, 1000))
    assertEquals(runs(4), Run("cpu", "double-slit", 8192, 5, 50))
    assertEquals(runs(5), Run("cpu", "stencil-block", 4096, 2, 20))
    assertEquals(runs.last, Run("cpu", "check-double-slit", 1024, 100, 400))

  test("quick runs are smaller, and the check is the same"):
    val quick = WaveEntry.runs(quick = true)
    assertEquals(quick.head, Run("pjrt", "double-slit", 2048, 5, 100))
    assertEquals(quick(5), Run("cpu", "stencil-block", 1024, 1, 2))
    assertEquals(quick.drop(8), WaveEntry.runs(quick = false).drop(8))

  test("each run's arguments for WaveBench"):
    val json = Path.of("r/runs/wave-x.json")
    assertEquals(
      WaveEntry.arguments(Run("pjrt", "stencil-ten-operands", 8192, 50, 1000), json, Path.of("r")),
      List("--stencil", "ten-operands", "--size", "8192", "--executor", "pjrt", "--warmup", "50", "--steps", "1000", "--json", json.toString)
    )
    assertEquals(WaveEntry.arguments(Run("cpu", "check-raindrops", 1024, 100, 400), json, Path.of("r")).take(2), List("--scenario", "raindrops"))
    assertEquals(WaveEntry.arguments(Run("cpu", "double-slit", 8192, 5, 50), json, Path.of("r")).take(2), List("--scenario", "double-slit"))

  private val s = Statistics(29.27415, 1226.36, 0.5937934)

  test("statistics agree within the tolerances: 1e-3 for the energy and the peak, 1e-2 for the sum"):
    assertEquals(WaveEntry.disagreements(s, s.copy(energy = s.energy * (1 + 9e-4), total = s.total * (1 - 9e-3))), Nil)
    assertEquals(WaveEntry.disagreements(s, s.copy(energy = s.energy * 1.002)), List("energy 29.2741500 against 29.3326983"))
    assertEquals(WaveEntry.disagreements(s, s.copy(total = -s.total)).size, 1)
    assertEquals(WaveEntry.disagreements(s, s.copy(peak = 0.6)).map(_.take(4)), List("peak"))

  private def check(executor: String, scenario: String) = Run(executor, s"check-$scenario", 1024, 100, 400)

  test("the check's executors must agree, the stencils with the block's, and every run with macOS's"):
    val good = List(
      check("pjrt", "raindrops") -> Some(s), check("cpu", "raindrops") -> Some(s.copy(peak = s.peak * (1 + 1e-6))),
      Run("pjrt", "stencil-block", 64, 1, 2) -> Some(s), Run("pjrt", "stencil-reduced", 64, 1, 2) -> Some(s)
    )
    assertEquals(WaveEntry.statisticsProblems(good, Map.empty), Nil)
    assertEquals(WaveEntry.statisticsProblems(good, Map("cpu-check-raindrops" -> s)), Nil)
    assertEquals(
      WaveEntry.statisticsProblems(good, Map("pjrt-check-raindrops" -> s.copy(peak = 0.7))),
      List("pjrt-check-raindrops: peak 0.593793400 against 0.700000000, macOS's")
    )
    val bad = good.updated(1, check("cpu", "raindrops") -> Some(s.copy(energy = 30))).updated(3, Run("pjrt", "stencil-reduced", 64, 1, 2) -> None)
    assertEquals(
      WaveEntry.statisticsProblems(bad, Map.empty),
      List(
        "pjrt-stencil-reduced: the run has no statistics",
        "the raindrops check, PJRT against the CPU executor: energy 29.2741500 against 30.0000000"
      )
    )

  test("macOS's statistics are recorded for every full run"):
    assertEquals(WaveEntry.Expected.keySet, WaveEntry.runs(quick = false).map(_.label).toSet)

  test("quick mode compares only the check with macOS's"):
    def outcome(r: Run, st: Statistics) =
      Outcome(r, 0, Some(Map("energy" -> Some(st.energy.toString), "total" -> Some(st.total.toString), "peak" -> Some(st.peak.toString))))
    val macos    = WaveEntry.Expected("pjrt-check-raindrops")
    val outcomes = List(outcome(Run("pjrt", "double-slit", 2048, 5, 100), Statistics(1, 1, 1)), outcome(check("pjrt", "raindrops"), macos))
    assertEquals(WaveEntry.problems(outcomes, quick = true), Nil)
    assertEquals(WaveEntry.problems(outcomes, quick = false).map(_.takeWhile(_ != ':')), List("pjrt-double-slit", "pjrt-double-slit", "pjrt-double-slit"))
    val off = List(outcome(check("pjrt", "raindrops"), macos.copy(energy = macos.energy * 1.01)))
    assertEquals(WaveEntry.problems(off, quick = true).size, 1)

  test("the tables: the timed runs, then the check"):
    val timed = Outcome(
      Run("pjrt", "stencil-block", 8192, 50, 1000),
      0,
      Some(Map(
        "executor_description" -> Some("PJRT executor (cpu)"), "compile_ms" -> Some("157.0"), "warmup_ms_per_step" -> Some("23.61"),
        "steady_ms_per_step" -> Some("1.436"), "cells_per_second" -> Some("7.3e8"), "nominal_gb_per_second" -> Some("8.763")
      ))
    )
    val checked = Outcome(check("cpu", "two-sources"), 0, Some(Map("energy" -> Some("1999.29"), "total" -> Some("42457.2"), "peak" -> Some("2.66896"))))
    assertEquals(
      WaveEntry.tables(List(timed, checked)),
      List(
        "| Executor | Run | Size | Compile | Warm-up, per step | Steady, per step | Cells a second | Nominal bandwidth |",
        "|---|---|---|---|---|---|---|---|",
        "| PJRT (CPU plugin) | stencil: one map with a block | 8192 × 8192 | 157.0 ms | 23.6 ms (50 steps) | 1.44 ms (1000 steps) | 730 M | 8.76 GB/s |",
        "",
        "| Check, 1024 × 1024, 500 steps | Executor | Energy | Sum | Peak |",
        "|---|---|---|---|---|",
        "| two-sources | CPU executor | 1.999290e+03 | +4.245720e+04 | 2.668960 |"
      )
    )

end WaveEntrySpec
