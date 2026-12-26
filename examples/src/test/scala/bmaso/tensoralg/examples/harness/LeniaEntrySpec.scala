package bmaso.tensoralg.examples.harness

import munit.FunSuite

import java.nio.file.Path

/** The harness's lenia entry: its runs, their arguments, its checks and its tables. */
class LeniaEntrySpec extends FunSuite:

  private val variants = List(
    "kernel-composite", "kernel-expanded", "kernel-windows", "wrap-wrapped", "wrap-filled", "wrap-unpinned", "limus-one-map", "limus-by-channel"
  ).map("variant-" + _)

  test("the full runs: the timed runs, the variants on both executors, the lowerings on PJRT, then the check"):
    val runs = LeniaEntry.runs(quick = false)
    assertEquals(
      runs.map(_.label),
      List("pjrt-orbium-rule", "pjrt-limus", "cpu-orbium-rule", "cpu-limus") ++ variants.map("pjrt-" + _) ++ variants.map("cpu-" + _) ++
        List("pjrt-lowering-cpu", "pjrt-lowering-gpu", "pjrt-lowering-tpu") ++
        List("pjrt-check-orbium", "pjrt-check-swarm", "pjrt-check-limus", "cpu-check-orbium", "cpu-check-swarm", "cpu-check-limus")
    )
    assertEquals(runs.take(4), List(Run("pjrt", "orbium-rule", 4096, 5, 50), Run("pjrt", "limus", 2048, 3, 20), Run("cpu", "orbium-rule", 512, 1, 5), Run("cpu", "limus", 256, 1, 5)))
    assertEquals(runs.filter(_.executor == "pjrt").filter(_.program.startsWith("variant")).map(_.size).distinct, List(1024, 4096, 2048))
    assertEquals(runs.filter(_.executor == "cpu").filter(_.program.startsWith("variant")).map(_.size).distinct, List(256, 512, 128))
    assertEquals(runs.filter(_.program.startsWith("lowering")).map(r => (r.size, r.warmup, r.steps)).distinct, List((4096, 3, 20)))
    assertEquals(runs.last, Run("cpu", "check-limus", 256, 10, 40))

  test("quick runs are a quarter as wide with a tenth of the steps, and the check is the same"):
    val quick = LeniaEntry.runs(quick = true)
    assertEquals(quick.take(2), List(Run("pjrt", "orbium-rule", 1024, 1, 5), Run("pjrt", "limus", 512, 1, 2)))
    assertEquals(quick.takeRight(6), LeniaEntry.runs(quick = false).takeRight(6))
    assert(quick.forall(_.size >= 64))

  test("each run's arguments for LeniaBench"):
    val json = Path.of("r/runs/lenia-x.json")
    assertEquals(
      LeniaEntry.arguments(Run("pjrt", "variant-wrap-filled", 4096, 3, 20), json, Path.of("r")),
      List("--variant", "wrap-filled", "--size", "4096", "--executor", "pjrt", "--warmup", "3", "--steps", "20", "--json", json.toString)
    )
    assertEquals(LeniaEntry.arguments(Run("cpu", "check-swarm", 512, 10, 40), json, Path.of("r")).take(2), List("--scenario", "swarm"))
    assertEquals(LeniaEntry.arguments(Run("pjrt", "limus", 2048, 3, 20), json, Path.of("r")).take(2), List("--scenario", "limus"))
    assertEquals(
      LeniaEntry.arguments(Run("pjrt", "lowering-tpu", 4096, 3, 20), json, Path.of("r")).take(4),
      List("--variant", "wrap-wrapped", "--lowering", "tpu")
    )

  test("only the expanded kernel may fail"):
    assert(LeniaEntry.mayFail(Run("pjrt", "variant-kernel-expanded", 1024, 3, 20)))
    assert(!LeniaEntry.mayFail(Run("pjrt", "variant-kernel-windows", 1024, 3, 20)))
    assert(!ReactionEntry.mayFail(Run("pjrt", "coral", 8192, 50, 1000)))

  // one channel: mass, mean, min, max, the torus sums, the channel's mass
  private val s = List(73.5, 0.0011, 0.0, 1.0, 12.5, -3.25, 7.75, 40.5, 73.5)
  private def run(program: String, executor: String = "pjrt") = Run(executor, program, 256, 10, 40)

  test("statistics agree within 1e-4, relative to the larger or to 1"):
    assertEquals(LeniaEntry.disagreements(s, s.updated(0, 73.5 * (1 + 9e-5)).updated(5, -3.25 + 3e-4), 1), Nil)
    assertEquals(LeniaEntry.disagreements(s, s.updated(0, 73.5 * (1 + 2e-4)), 1), List("mass 73.5000000 against 73.5147000"))
    assertEquals(LeniaEntry.disagreements(s, s.updated(1, 0.0011 + 9e-5), 1), Nil)
    assertEquals(LeniaEntry.disagreements(s, s.updated(8, 70.0), 1).map(_.take(6)), List("mass 0"))

  test("every run must stay physical: finite, within [0, the channels]"):
    assertEquals(LeniaEntry.statisticsProblems(List((run("orbium-rule"), Some(s))), Map.empty), Nil)
    assertEquals(
      LeniaEntry.statisticsProblems(List((run("orbium-rule"), Some(s.updated(3, 1.5)))), Map.empty),
      List("pjrt-orbium-rule: values range from 0.00000 to 1.50000, outside [0, 1]")
    )
    val limus = s ++ List(10.0, 20.0)
    assertEquals(LeniaEntry.statisticsProblems(List((run("limus"), Some(limus.updated(3, 2.5)))), Map.empty), Nil)
    assertEquals(LeniaEntry.statisticsProblems(List((run("limus"), Some(s.updated(1, Double.NaN)))), Map.empty), List("pjrt-limus: a statistic isn't finite"))

  test("the check's executors must agree, and each check run with macOS's; a run with no statistics is a problem"):
    val good = List((run("check-swarm"), Some(s)), (run("check-swarm", "cpu"), Some(s.updated(4, 12.5 * (1 + 1e-6)))))
    assertEquals(LeniaEntry.statisticsProblems(good, Map.empty), Nil)
    assertEquals(LeniaEntry.statisticsProblems(good, Map("cpu-check-swarm" -> s)), Nil)
    assertEquals(
      LeniaEntry.statisticsProblems(good, Map("pjrt-check-swarm" -> s.updated(3, 0.9))),
      List("pjrt-check-swarm: max 1.00000000 against 0.900000000, macOS's")
    )
    val bad = List((run("check-swarm"), Some(s)), (run("check-swarm", "cpu"), Some(s.updated(0, 80.0))), (run("limus"), None))
    assertEquals(
      LeniaEntry.statisticsProblems(bad, Map.empty),
      List("pjrt-limus: the run has no statistics", "the swarm check, PJRT against the CPU executor: mass 73.5000000 against 80.0000000")
    )

  test("the tables: a failed expanded kernel shows as skipped, and each variant as a share of its baseline"):
    def outcome(program: String, ms: Double, failed: Boolean = false) =
      Outcome(run(s"variant-$program"), if failed then 1 else 0,
        if failed then None else Some(Map("steady_ms_per_step" -> Some(ms.toString), "weights_per_second" -> Some("2e9"), "executor_description" -> Some("PJRT executor (cpu)"))))
    val lines = LeniaEntry.tables(List(outcome("kernel-composite", 20), outcome("kernel-expanded", 0, failed = true), outcome("kernel-windows", 40)))
    assert(lines.exists(l => l.contains("by crossCorrelate's expansion") && l.contains("skipped")), lines.mkString("\n"))
    assert(lines.exists(l => l.contains("windows and a block's dot") && l.contains("200%")), lines.mkString("\n"))
    assert(lines.exists(l => l.contains("the composite") && l.contains("100%")), lines.mkString("\n"))

  test("the lowerings' table: each lowering's time as a share of the device's own, the real step's"):
    def outcome(program: String, ms: Double) =
      Outcome(run(program), 0,
        Some(Map("steady_ms_per_step" -> Some(ms.toString), "weights_per_second" -> Some("2e9"),
          "executor_description" -> Some("PJRT executor (cuda, NVIDIA L4, lowering gpu)"))))
    val lines = LeniaEntry.tables(List(outcome("variant-wrap-wrapped", 20), outcome("lowering-cpu", 22), outcome("lowering-gpu", 20)))
    assert(lines.exists(_.startsWith("| Executor | Orbium's step, lowered as for |")), lines.mkString("\n"))
    assert(lines.contains("| PJRT (CUDA plugin) | cpu | 256 × 256 | 22.0 ms (40 steps) | 110% | 2.0 G |"), lines.mkString("\n"))
    assert(lines.contains("| PJRT (CUDA plugin) | gpu | 256 × 256 | 20.0 ms (40 steps) | 100% | 2.0 G |"), lines.mkString("\n"))
    assert(!LeniaEntry.tables(List(outcome("variant-wrap-wrapped", 20))).exists(_.contains("lowered as for")))

end LeniaEntrySpec
