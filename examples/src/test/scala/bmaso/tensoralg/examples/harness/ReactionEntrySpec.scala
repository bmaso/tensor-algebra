package bmaso.tensoralg.examples.harness

import bmaso.tensoralg.examples.reaction.ReactionBench
import munit.FunSuite

import java.nio.file.Path

/** The harness's reaction entry: its runs, their arguments, its checks and its tables. */
class ReactionEntrySpec extends FunSuite:

  private val variants = List("full", "only-u", "only-v", "diffusion-wrapped", "diffusion-filled", "one-map").map("variant-" + _)

  private val lowerings = List("lowering-cpu", "lowering-gpu", "lowering-tpu")

  test("the full runs: the scenarios, the variants and the lowerings on PJRT, the variants on the CPU executor, then the check"):
    val runs = ReactionEntry.runs(quick = false)
    assertEquals(
      runs.map(_.label),
      List("pjrt-coral", "pjrt-pearson-map", "pjrt-spirals") ++ variants.map("pjrt-" + _) ++ lowerings.map("pjrt-" + _) ++
        variants.map("cpu-" + _) ++
        List("pjrt-check-coral", "pjrt-check-pearson-map", "pjrt-check-spirals", "cpu-check-coral", "cpu-check-pearson-map", "cpu-check-spirals")
    )
    assertEquals(runs.head, Run("pjrt", "coral", 8192, 50, 1000))
    assertEquals(runs(3), Run("pjrt", "variant-full", 8192, 50, 1000))
    assertEquals(runs(9), Run("pjrt", "lowering-cpu", 8192, 50, 1000))
    assertEquals(runs(12), Run("cpu", "variant-full", 2048, 2, 20))
    assertEquals(runs.last, Run("cpu", "check-spirals", 512, 100, 400))

  test("quick runs are smaller, and the check is the same"):
    val quick = ReactionEntry.runs(quick = true)
    assertEquals(quick.head, Run("pjrt", "coral", 2048, 5, 100))
    assertEquals(quick(10), Run("pjrt", "lowering-gpu", 2048, 5, 100))
    assertEquals(quick(12), Run("cpu", "variant-full", 512, 1, 5))
    assertEquals(quick.drop(18), ReactionEntry.runs(quick = false).drop(18))

  test("each run's arguments for ReactionBench"):
    val json = Path.of("r/runs/reaction-x.json")
    assertEquals(
      ReactionEntry.arguments(Run("pjrt", "variant-only-u", 8192, 50, 1000), json, Path.of("r")),
      List("--variant", "only-u", "--size", "8192", "--executor", "pjrt", "--warmup", "50", "--steps", "1000", "--json", json.toString)
    )
    assertEquals(ReactionEntry.arguments(Run("cpu", "check-spirals", 512, 100, 400), json, Path.of("r")).take(2), List("--scenario", "spirals"))
    assertEquals(
      ReactionEntry.arguments(Run("pjrt", "lowering-gpu", 8192, 50, 1000), json, Path.of("r")).take(4),
      List("--variant", "full", "--lowering", "gpu")
    )
    assertEquals(ReactionEntry.arguments(Run("pjrt", "pearson-map", 8192, 50, 1000), json, Path.of("r")).take(2), List("--scenario", "pearson-map"))

  private val s = List(0.82, 0.075, 0.146, 1.0, 0.076, 0.018, 3e-37, 0.548)

  test("statistics agree within the tolerances: 1e-6 for the means, 1e-5 for the rest, near 0 absolutely"):
    assertEquals(ReactionEntry.disagreements(s, s.updated(0, 0.82 * (1 + 9e-7)).updated(5, 0.018 + 9e-6)), Nil)
    assertEquals(ReactionEntry.disagreements(s, s.updated(0, 0.82 * (1 + 2e-6))), List("u mean 0.820000000 against 0.820001640"))
    assertEquals(ReactionEntry.disagreements(s, s.updated(6, 5e-6)), Nil)
    assertEquals(ReactionEntry.disagreements(s, s.updated(7, 0.55)).map(_.take(5)), List("v max"))

  private def run(program: String, executor: String = "pjrt") = Run(executor, program, 64, 1, 2)

  test("every run must stay physical"):
    val spirals = s.updated(7, 2.5)
    assertEquals(ReactionEntry.statisticsProblems(List((run("spirals"), Some(spirals), None)), Map.empty), Nil)
    assertEquals(
      ReactionEntry.statisticsProblems(List((run("coral"), Some(spirals), None)), Map.empty),
      List("pjrt-coral: v ranges from 3.00000e-37 to 2.50000, outside [-0.01, 1.01]")
    )
    assertEquals(
      ReactionEntry.statisticsProblems(List((run("pearson-map"), Some(s.updated(1, Double.NaN)), None)), Map.empty),
      List("pjrt-pearson-map: a statistic isn't finite")
    )

  test("one field's map alone must leave the other field exactly as it started"):
    val start = s.map(_ / 2)
    val onlyU = s.take(4) ++ start.drop(4)
    assertEquals(ReactionEntry.statisticsProblems(List((run("variant-only-u"), Some(onlyU), Some(start))), Map.empty), Nil)
    assertEquals(
      ReactionEntry.statisticsProblems(List((run("variant-only-v"), Some(onlyU), Some(start))), Map.empty),
      List("pjrt-variant-only-v: u changed, though only the other field's map ran")
    )

  test("the check's executors must agree, and each check run with macOS's"):
    def check(executor: String) = Run(executor, "check-coral", 512, 100, 400)
    val good = List((check("pjrt"), Some(s), None), (check("cpu"), Some(s.updated(4, 0.076 * (1 + 1e-8))), None))
    assertEquals(ReactionEntry.statisticsProblems(good, Map.empty), Nil)
    assertEquals(ReactionEntry.statisticsProblems(good, Map("cpu-check-coral" -> s)), Nil)
    assertEquals(
      ReactionEntry.statisticsProblems(good, Map("pjrt-check-coral" -> s.updated(3, 0.9))),
      List("pjrt-check-coral: u max 1.00000000 against 0.900000000, macOS's")
    )
    val bad = List((check("pjrt"), Some(s), None), (check("cpu"), Some(s.updated(1, 0.08)), None), (run("spirals"), None, None))
    assertEquals(
      ReactionEntry.statisticsProblems(bad, Map.empty),
      List("pjrt-spirals: the run has no statistics", "the coral check, PJRT against the CPU executor: u variance 0.0750000000 against 0.0800000000")
    )

  test("macOS's statistics are recorded for every check run"):
    assertEquals(ReactionEntry.Expected.keySet, ReactionEntry.checkRuns.map(_.label).toSet)
    assert(ReactionEntry.Expected.values.forall(_.size == 8))

  test("the tables: the timed runs, the variants with their share of the full step, the check"):
    def outcome(r: Run, ms: Double) =
      Outcome(r, 0, Some(
        Map("steady_ms_per_step" -> Some(ms.toString), "cells_per_second" -> Some("4.2e9"), "executor_description" -> Some("PJRT executor (cuda)")) ++
          ReactionBench.StatisticKeys.zip(s).map((k, v) => k -> Some(v.toString))
      ))
    val lines = ReactionEntry.tables(List(
      outcome(Run("pjrt", "coral", 8192, 50, 1000), 16.0),
      outcome(Run("pjrt", "variant-full", 8192, 50, 1000), 16.0),
      outcome(Run("pjrt", "variant-only-u", 8192, 50, 1000), 10.0),
      outcome(Run("pjrt", "check-coral", 512, 100, 400), 0.5)
    ))
    assert(lines.exists(l => l.contains("| coral |") && l.contains("16.0 ms (1000 steps)") && l.contains("4,200 M")), lines.mkString("\n"))
    assert(lines.exists(l => l.contains("u's map alone") && l.contains("| 63% |")), lines.mkString("\n"))
    assert(lines.exists(l => l.startsWith("| coral | PJRT (CUDA plugin) | 0.82000000 |")), lines.mkString("\n"))

end ReactionEntrySpec
