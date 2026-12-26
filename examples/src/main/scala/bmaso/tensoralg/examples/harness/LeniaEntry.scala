package bmaso.tensoralg.examples.harness

import bmaso.tensoralg.examples.lenia.{LeniaBench, LeniaVariants}
import bmaso.tensoralg.pjrt.Lowering

import java.nio.file.Path
import java.util.Locale

/** The Lenia example, with [[bmaso.tensoralg.examples.lenia.LeniaBench]]:
  *
  *  - **the timed runs:** Orbium's rule from a swarm, at 4096 × 4096, and M limus at
  *    2048 × 2048, on PJRT; at 512 × 512 and 256 × 256 on the CPU executor. Lenia's kernels
  *    are large, 625 weights a cell for Orbium's rule and 22,000 for M limus's 15 kernels, so
  *    its grids are smaller than the earlier examples', and its rate is also given in kernel
  *    weights a second;
  *  - **the variants,** by [[bmaso.tensoralg.examples.lenia.LeniaVariants]]: the kernel three
  *    ways at 1024 × 1024, wrapping three ways at 4096 × 4096, and M limus's channels written
  *    by one `map` or by one each at 2048 × 2048, on PJRT; at 256 × 256, 512 × 512 and
  *    128 × 128 on the CPU executor;
  *  - **the lowerings:** Orbium's real step on PJRT, at 4096 × 4096, lowered as each platform
  *    lowers it (see [[bmaso.tensoralg.pjrt.Lowering]]), to show what each would gain or lose on
  *    this device. The expanded kernel needs about 3 GB at 1024 × 1024, so it may fail on
  *    a machine with less memory, which the tables report as skipped;
  *  - **the check:** Orbium at 256 × 256, the swarm at 512 × 512 and M limus at 256 × 256, 50
  *    steps from each start, on both executors, whose statistics must agree with each other and
  *    with macOS's: a swarm's collisions amplify rounding, so the check stays short.
  *
  * Every run must stay physical: its statistics finite, and its values within [0, 1].
  *
  * Quick mode makes every grid a quarter as wide, with a tenth of the steps; the check is the
  * same in both modes.
  */
object LeniaEntry extends Entry:

  val name  = "lenia"
  val title = "Lenia"
  val main  = "bmaso.tensoralg.examples.lenia.LeniaBench"

  private val checks = List(("orbium", 256), ("swarm", 512), ("limus", 256))

  /** The check's runs: each scenario on both executors, PJRT first. */
  val checkRuns: List[Run] =
    for executor <- List("pjrt", "cpu"); (s, n) <- checks yield Run(executor, s"check-$s", n, 10, 40)

  /** Each variant's size in full mode, on PJRT and on the CPU executor; quick mode's are a
    * quarter as wide. */
  def variantSize(v: String, cpu: Boolean): Int =
    if v.startsWith("kernel-") then (if cpu then 256 else 1024)
    else if v.startsWith("wrap-") then (if cpu then 512 else 4096)
    else if cpu then 128 else 2048

  def runs(quick: Boolean): List[Run] =
    def size(n: Int): Int = math.max(64, n / (if quick then 4 else 1))
    def steps(warmup: Int, timed: Int): (Int, Int) = if quick then (1, math.max(2, timed / 10)) else (warmup, timed)
    def run(executor: String, program: String, full: Int, warmup: Int, timed: Int): Run =
      val (w, t) = steps(warmup, timed)
      Run(executor, program, size(full), w, t)
    val timed = List(
      run("pjrt", "orbium-rule", 4096, 5, 50),
      run("pjrt", "limus", 2048, 3, 20),
      run("cpu", "orbium-rule", 512, 1, 5),
      run("cpu", "limus", 256, 1, 5)
    )
    val variants = for executor <- List("pjrt", "cpu"); v <- LeniaVariants.names yield
      val cpu = executor == "cpu"
      run(executor, s"variant-$v", variantSize(v, cpu), if cpu then 1 else 3, if cpu then 3 else 20)
    val lowerings = Lowering.names.map(l => run("pjrt", s"lowering-$l", variantSize("wrap-wrapped", cpu = false), 3, 20))
    timed ++ variants ++ lowerings ++ checkRuns

  override def mayFail(run: Run): Boolean = run.program == "variant-kernel-expanded"

  def arguments(r: Run, json: Path, out: Path): List[String] =
    val what = r.program match
      case s"variant-$v"  => List("--variant", v)
      case s"lowering-$l" => List("--variant", "wrap-wrapped", "--lowering", l)
      case s"check-$s"    => List("--scenario", s)
      case s              => List("--scenario", s)
    what ++ List(
      "--size", r.size.toString, "--executor", r.executor, "--warmup", r.warmup.toString, "--steps", r.steps.toString,
      "--json", json.toString
    )

  def lineShown(line: String): Boolean =
    line.startsWith("compiled in") || line.startsWith("warm-up:") || line.contains(" steps in ") ||
      line.startsWith("statistics:") || line.contains("Exception") || line.startsWith("\tat ")

  /** A run's statistics, as `LeniaBench.statisticKeys` names them for its channels, if it wrote
    * them all; `prefix` `start_` for the start's. */
  def statistics(o: Outcome, prefix: String = ""): Option[List[Double]] =
    o.number("channels").map(_.toInt).flatMap { channels =>
      val values = LeniaBench.statisticKeys(channels).map(k => o.number(prefix + k))
      if values.forall(_.isDefined) then Some(values.flatten) else None
    }

  /** How closely the check's statistics must agree: relative to the larger of the two, or to 1
    * when both are smaller, so that extremes near 0 are compared absolutely. Lenia's growth
    * functions are steep, and a swarm's collisions amplify rounding, so after 50 steps the
    * executors and machines agree to about 1e-5; this allows ten times that. */
  val Tolerance: Double = 1e-4

  /** Which statistics of `a` and `b`, of a scenario of `channels` channels, don't agree,
    * described. */
  def disagreements(a: List[Double], b: List[Double], channels: Int): List[String] =
    val keys = LeniaBench.statisticKeys(channels)
    keys.indices.toList.flatMap { k =>
      val (x, y) = (a(k), b(k))
      val scale  = math.max(1.0, math.max(math.abs(x), math.abs(y)))
      if math.abs(x - y) <= Tolerance * scale then None
      else Some(String.format(Locale.ROOT, "%s %.9g against %.9g", keys(k).replace('_', ' '), x, y))
    }

  /** What's unphysical about a run's final state, from its statistics: one that isn't finite,
    * a minimum below 0, or a maximum above the number of channels (the statistics are of the
    * channels' sum), each with a little slack. */
  def unphysical(r: Run, s: List[Double]): List[String] =
    val channels  = s.length - 8
    val notFinite = if s.exists(x => x.isNaN || x.isInfinite) then List(s"${r.label}: a statistic isn't finite") else Nil
    val outside =
      if s(2) < -1e-3 || s(3) > channels + 1e-3 then
        List(String.format(Locale.ROOT, "%s: values range from %.6g to %.6g, outside [0, %d]", r.label, s(2), s(3), channels))
      else Nil
    notFinite ++ outside

  /** The statistics of the check on macOS, an Apple M3 Max, by label, in the order of
    * `LeniaBench.statisticKeys`: every machine must agree with them. From the run of
    * 2026-12-25. */
  val Expected: Map[String, List[Double]] = Map(
    "pjrt-check-orbium" -> List(73.41868705349043, 0.0011202802589949101, 0.0, 1.0, -69.9269324068457, -21.327226874766033, -54.165669157735366, -48.97349845423948, 73.41868705349043),
    "pjrt-check-swarm" -> List(587.3852567727445, 0.002240696932879427, 0.0, 1.0, 182.583222639288, 328.3579183129494, -144.0168084657965, -177.4141743290017, 587.3852567727445),
    "pjrt-check-limus" -> List(1352.0346634694724, 0.020630411735068854, 0.0, 3.0, -881.071585348766, 996.4594769035298, -1268.571619769977, -370.96033462435776, 463.03796528009116, 332.24969424586743, 556.7470039435138),
    "cpu-check-orbium" -> List(73.41875730920583, 0.0011202813310120519, 0.0, 1.0, -69.9270038331351, -21.32723047172123, -54.16572190482646, -48.97354390588349, 73.41875730920583),
    "cpu-check-swarm" -> List(587.3857755120844, 0.0022406989117129683, 0.0, 1.0, 182.583488268757, 328.3581123806212, -144.01696271157815, -177.41445147748675, 587.3857755120844),
    "cpu-check-limus" -> List(1352.0337536204606, 0.020630397851874704, 0.0, 3.0, -881.0702848129505, 996.4594653589372, -1268.5722507652256, -370.95542847212454, 463.036998976022, 332.24969549663365, 556.747059147805)
  )

  def problems(outcomes: List[Outcome], quick: Boolean): List[String] =
    val results = outcomes.filterNot(o => o.failed && mayFail(o.run)).map(o => (o.run, statistics(o)))
    statisticsProblems(results, Expected)

  /** What's wrong with the runs' statistics, `(run, statistics)`: a run has none, a run's
    * state isn't physical, the check on the two executors disagrees, or a check run disagrees
    * with `expected`, by label. */
  def statisticsProblems(results: List[(Run, Option[List[Double]])], expected: Map[String, List[Double]]): List[String] =
    val found    = results.collect { case (r, Some(s)) => r -> s }
    val missing  = results.collect { case (r, None) => s"${r.label}: the run has no statistics" }
    val physical = found.flatMap((r, s) => unphysical(r, s))
    val byLabel  = found.map((r, s) => r.label -> s).toMap
    val check = checks.flatMap { (s, _) =>
      (byLabel.get(s"pjrt-check-$s"), byLabel.get(s"cpu-check-$s")) match
        case (Some(p), Some(c)) => disagreements(p, c, p.length - 8).map(d => s"the $s check, PJRT against the CPU executor: $d")
        case _                  => Nil
    }
    val macos = byLabel.toList.sortBy(_._1).flatMap { (label, s) =>
      expected.get(label).toList.flatMap(e => disagreements(s, e, s.length - 8).map(d => s"$label: $d, macOS's"))
    }
    missing ++ physical ++ check ++ macos

  /** The run's description in the tables. */
  def describe(r: Run): String = r.program match
    case s"variant-$v"  => LeniaVariants.descriptions.getOrElse(v, v)
    case s"lowering-$l" => s"Orbium's step, lowered as for $l"
    case s"check-$s"    => s"check: $s"
    case "orbium-rule"  => "Orbium's rule, a swarm"
    case "limus"        => "M limus"
    case s              => s

  /** `1 step`, `50 steps`. */
  def steps(n: Int): String = if n == 1 then "1 step" else s"$n steps"

  private def rate(o: Outcome, key: String, unit: Double, suffix: String): String =
    o.number(key).fold("–") { v =>
      val x = v / unit
      if x >= 100 then String.format(Locale.ROOT, "%,.0f %s", x, suffix) else String.format(Locale.ROOT, "%.1f %s", x, suffix)
    }

  /** A row of the timed runs' table. */
  def timedRow(o: Outcome): String =
    Entry.row(
      List(
        Entry.executorName(o.run.executor, o.field("executor_description")),
        describe(o.run),
        s"${o.run.size} × ${o.run.size}",
        Entry.millis(o.number("compile_ms")),
        s"${Entry.millis(o.number("warmup_ms_per_step"), fine = true)} (${steps(o.run.warmup)})",
        s"${Entry.millis(o.number("steady_ms_per_step"), fine = true)} (${steps(o.run.steps)})",
        rate(o, "cells_per_second", 1e6, "M"),
        rate(o, "weights_per_second", 1e9, "G")
      )
    )

  /** The variant each variant is measured against: the real step it changes one thing of. */
  def baseline(v: String): String =
    if v.startsWith("kernel-") then "kernel-composite" else if v.startsWith("wrap-") then "wrap-wrapped" else "limus-one-map"

  /** A row of the variants' table, with the variant's steady time as a share of its baseline's
    * on the same executor, or "skipped" for a run that may fail and did. */
  def variantRow(o: Outcome, base: Option[Double]): String =
    val v = o.run.program.stripPrefix("variant-")
    if o.failed then
      Entry.row(List(Entry.executorName(o.run.executor, o.field("executor_description")), LeniaVariants.descriptions.getOrElse(v, v),
        s"${o.run.size} × ${o.run.size}", "skipped: the run failed (see its log)", "–", "–"))
    else
      val share = (o.number("steady_ms_per_step"), base) match
        case (Some(t), Some(b)) if b > 0 => String.format(Locale.ROOT, "%.0f%%", 100 * t / b)
        case _                           => "–"
      Entry.row(
        List(
          Entry.executorName(o.run.executor, o.field("executor_description")),
          LeniaVariants.descriptions.getOrElse(v, v),
          s"${o.run.size} × ${o.run.size}",
          s"${Entry.millis(o.number("steady_ms_per_step"), fine = true)} (${steps(o.run.steps)})",
          share,
          rate(o, "weights_per_second", 1e9, "G")
        )
      )

  /** A row of the check's table: the mass, its range, the centre's sums along `_X`, and each
    * channel's mass. */
  def checkRow(o: Outcome): String =
    val s = statistics(o)
    def f(k: Int, fmt: String) = s.filter(_.length > k).fold("–")(x => String.format(Locale.ROOT, fmt, x(k)))
    Entry.row(
      List(
        o.run.program.stripPrefix("check-"),
        Entry.executorName(o.run.executor, o.field("executor_description")),
        f(0, "%.6f"), f(3, "%.6f"), f(4, "%.6f"), f(5, "%.6f"),
        s.fold("–")(x => x.drop(8).map(m => String.format(Locale.ROOT, "%.4f", m)).mkString(", "))
      )
    )

  def tables(outcomes: List[Outcome]): List[String] =
    val (check, rest)     = outcomes.partition(_.run.program.startsWith("check-"))
    val (lowerings, rest2) = rest.partition(_.run.program.startsWith("lowering-"))
    val (variants, timed)  = rest2.partition(_.run.program.startsWith("variant-"))
    def base(o: Outcome) =
      val b = s"variant-${baseline(o.run.program.stripPrefix("variant-"))}"
      variants.find(x => x.run.executor == o.run.executor && x.run.program == b).flatMap(_.number("steady_ms_per_step"))
    Entry.header("Executor", "Run", "Size", "Compile", "Warm-up, per step", "Steady, per step", "Cells a second", "Kernel weights a second") ++
      timed.map(timedRow) ++ List("") ++
      Entry.header("Executor", "Variant", "Size", "Steady, per step", "Of its baseline", "Kernel weights a second") ++
      variants.map(o => variantRow(o, base(o))) ++ List("") ++
      (if lowerings.isEmpty then Nil
       else
         val own = variants.find(x => x.run.executor == "pjrt" && x.run.program == "variant-wrap-wrapped").flatMap(_.number("steady_ms_per_step"))
         Entry.header("Executor", "Orbium's step, lowered as for", "Size", "Steady, per step", "Of the device's own", "Kernel weights a second") ++
           lowerings.map(o => Entry.loweringRow(o, own, rate(o, "weights_per_second", 1e9, "G"))) ++ List("")) ++
      Entry.header("Check, 50 steps", "Executor", "Mass", "Max", "Σ a·cos θx", "Σ a·sin θx", "Channels' masses") ++
      check.map(checkRow)

end LeniaEntry
