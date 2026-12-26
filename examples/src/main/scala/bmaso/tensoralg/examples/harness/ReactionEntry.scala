package bmaso.tensoralg.examples.harness

import bmaso.tensoralg.examples.reaction.{ReactionBench, ReactionVariants}
import bmaso.tensoralg.pjrt.Lowering

import java.nio.file.Path
import java.util.Locale

/** The reaction–diffusion example, with [[bmaso.tensoralg.examples.reaction.ReactionBench]]:
  *
  *  - **the timed runs:** each scenario's step at 8192 × 8192 on PJRT, 1,000 timed steps;
  *  - **the variants:** coral's step taken apart by
  *    [[bmaso.tensoralg.examples.reaction.ReactionVariants]], on PJRT at 8192 × 8192 and on
  *    the CPU executor at 2048 × 2048, to show what the two `map`s and wrapping around cost;
  *  - **the lowerings:** coral's full step on PJRT, at 8192 × 8192, lowered as each platform
  *    lowers it (see [[bmaso.tensoralg.pjrt.Lowering]]), to show what each would gain or lose
  *    on this device;
  *  - **the check:** every scenario at 512 × 512, 500 steps from its seeded start, on both
  *    executors, whose statistics must agree with each other and with macOS's.
  *
  * Every run must stay physical: its fields finite and within their models' ranges. The
  * timed runs aren't compared between machines, since after a thousand steps pattern
  * formation has amplified rounding into different details.
  *
  * Quick mode makes the timed runs at 2048 × 2048 on PJRT and 512 × 512 on the CPU executor,
  * with a tenth of the steps; the check is the same in both modes.
  */
object ReactionEntry extends Entry:

  val name  = "reaction"
  val title = "Reaction–diffusion"
  val main  = "bmaso.tensoralg.examples.reaction.ReactionBench"

  private val scenarios = List("coral", "pearson-map", "spirals")

  /** The check's runs: every scenario on both executors, PJRT first. */
  val checkRuns: List[Run] =
    for executor <- List("pjrt", "cpu"); s <- scenarios yield Run(executor, s"check-$s", 512, 100, 400)

  def runs(quick: Boolean): List[Run] =
    val (big, cpuSize)    = if quick then (2048, 512) else (8192, 2048)
    val (pjrt, cpu)       = if quick then ((5, 100), (1, 5)) else ((50, 1000), (2, 20))
    val variants          = ReactionVariants.names.map(v => s"variant-$v")
    val timed =
      scenarios.map(s => Run("pjrt", s, big, pjrt._1, pjrt._2)) ++
        variants.map(v => Run("pjrt", v, big, pjrt._1, pjrt._2)) ++
        Lowering.names.map(l => Run("pjrt", s"lowering-$l", big, pjrt._1, pjrt._2)) ++
        variants.map(v => Run("cpu", v, cpuSize, cpu._1, cpu._2))
    timed ++ checkRuns

  def arguments(r: Run, json: Path, out: Path): List[String] =
    val what = r.program match
      case s"variant-$v"  => List("--variant", v)
      case s"lowering-$l" => List("--variant", "full", "--lowering", l)
      case s"check-$s"    => List("--scenario", s)
      case s              => List("--scenario", s)
    what ++ List(
      "--size", r.size.toString, "--executor", r.executor, "--warmup", r.warmup.toString, "--steps", r.steps.toString,
      "--json", json.toString
    )

  def lineShown(line: String): Boolean =
    line.startsWith("compiled in") || line.startsWith("warm-up:") || line.contains(" steps in ") ||
      line.startsWith("statistics:") || line.contains("Exception") || line.startsWith("\tat ")

  /** A run's eight statistics, in the order of `ReactionBench.StatisticKeys`, if it wrote
    * them all; `prefix` `start_` for the start's. */
  def statistics(o: Outcome, prefix: String = ""): Option[List[Double]] =
    ReactionBench.StatisticKeys.traverseOption(k => o.number(prefix + k))

  extension [A](xs: List[A])
    private def traverseOption[B](f: A => Option[B]): Option[List[B]] =
      xs.foldRight(Option(List.empty[B]))((a, acc) => for b <- f(a); bs <- acc yield b :: bs)

  /** How closely the check's statistics must agree: relative to the larger of the two, or to
    * 1 when both are smaller, so that extremes near 0 are compared absolutely. Means average
    * over every cell, so their rounding mostly cancels; variances and extremes follow
    * individual cells, which pattern formation is starting to amplify.
    *
    * Set at about ten times the largest differences between macOS's executors and those of
    * an x86-64 Linux machine: 3e-8 for the means, and 2.4e-7 for the rest. */
  val MeanTolerance: Double  = 1e-6
  val OtherTolerance: Double = 1e-5

  /** The tolerance for each statistic, by position. */
  def tolerance(k: Int): Double = if k % 4 == 0 then MeanTolerance else OtherTolerance

  /** Which statistics of `a` and `b` don't agree, described. */
  def disagreements(a: List[Double], b: List[Double]): List[String] =
    ReactionBench.StatisticKeys.indices.toList.flatMap { k =>
      val (x, y) = (a(k), b(k))
      val scale  = math.max(1.0, math.max(math.abs(x), math.abs(y)))
      if math.abs(x - y) <= tolerance(k) * scale then None
      else Some(String.format(Locale.ROOT, "%s %.9g against %.9g", ReactionBench.StatisticKeys(k).replace('_', ' '), x, y))
    }

  /** The range each scenario's fields must stay in, with a little slack: Gray–Scott's
    * concentrations within [0, 1], predator–prey's populations non-negative and below 3. */
  def physicalRange(program: String): (Double, Double) =
    if program.contains("spirals") then (-0.01, 3.0) else (-0.01, 1.01)

  /** What's unphysical about a run's final state, from its statistics. */
  def unphysical(r: Run, s: List[Double]): List[String] =
    val (lo, hi) = physicalRange(r.program)
    val notFinite = if s.exists(x => x.isNaN || x.isInfinite) then List(s"${r.label}: a statistic isn't finite") else Nil
    val outside = List(("u", s(2), s(3)), ("v", s(6), s(7))).collect {
      case (f, mn, mx) if mn < lo || mx > hi =>
        String.format(Locale.ROOT, "%s: %s ranges from %.6g to %.6g, outside [%s, %s]", r.label, f, mn, mx, lo.toString, hi.toString)
    }
    notFinite ++ outside

  /** The statistics of the check on macOS, an Apple M3 Max, by label, in the order of
    * `ReactionBench.StatisticKeys`: every machine must agree with them. */
  val Expected: Map[String, List[Double]] = Map(
    "pjrt-check-coral" -> List(0.9752203459170232, 0.011905852782889855, 0.2992471158504486, 1.0, 0.011726351250122335, 0.0033098758412413165, 0.0, 0.4213767647743225),
    "pjrt-check-pearson-map" -> List(0.8239786278888346, 0.07527369907049798, 0.14616861939430237, 1.0, 0.07649282964510061, 0.01799337983137043, 3.067712284543192e-37, 0.5482724905014038),
    "pjrt-check-spirals" -> List(0.4571260998379074, 0.1206258831430334, 0.04491017758846283, 1.0, 0.3656610576783831, 0.06631130751197346, 9.050013217707246e-26, 1.1361079216003418),
    "cpu-check-coral" -> List(0.9752203551408911, 0.011905851236861062, 0.299247145652771, 1.0, 0.011726349489348956, 0.0033098753885663513, 0.0, 0.42137667536735535),
    "cpu-check-pearson-map" -> List(0.8239786355802607, 0.0752737091891619, 0.1461685746908188, 1.0, 0.07649283411656424, 0.017993380550122395, 3.0677266338394668e-37, 0.5482725501060486),
    "cpu-check-spirals" -> List(0.4571261036242902, 0.12062588945924273, 0.044910166412591934, 1.0, 0.3656610343327966, 0.06631131013019329, 9.050017531790321e-26, 1.1361079216003418)
  )

  def problems(outcomes: List[Outcome], quick: Boolean): List[String] =
    val results = outcomes.map(o => (o.run, statistics(o), statistics(o, "start_")))
    statisticsProblems(results, Expected)

  /** What's wrong with the runs' statistics, `(run, statistics, start's statistics)`: a run
    * has none; a run's state isn't physical; a variant that runs one field's `map` changed the
    * other field; the check on the two executors disagrees; or a check run disagrees with
    * `expected`, by label. */
  def statisticsProblems(results: List[(Run, Option[List[Double]], Option[List[Double]])], expected: Map[String, List[Double]]): List[String] =
    val found   = results.collect { case (r, Some(s), start) => r -> (s, start) }
    val missing = results.collect { case (r, None, _) => s"${r.label}: the run has no statistics" }
    val physical = found.flatMap { case (r, (s, _)) => unphysical(r, s) }
    val untouched = found.flatMap { case (r, (s, start)) =>
      val held = r.program match
        case "variant-only-u" => Some(("v", 4))
        case "variant-only-v" => Some(("u", 0))
        case _                => None
      held.toList.flatMap { (f, k) =>
        start match
          case Some(st) if s.slice(k, k + 4) == st.slice(k, k + 4) => Nil
          case Some(_)                                             => List(s"${r.label}: $f changed, though only the other field's map ran")
          case None                                                => List(s"${r.label}: the run has no statistics of its start")
      }
    }
    val byLabel = found.map((r, s) => r.label -> s._1).toMap
    val check = scenarios.flatMap { s =>
      (byLabel.get(s"pjrt-check-$s"), byLabel.get(s"cpu-check-$s")) match
        case (Some(p), Some(c)) => disagreements(p, c).map(d => s"the $s check, PJRT against the CPU executor: $d")
        case _                  => Nil
    }
    val macos = byLabel.toList.sortBy(_._1).flatMap { (label, s) =>
      expected.get(label).toList.flatMap(e => disagreements(s, e).map(d => s"$label: $d, macOS's"))
    }
    missing ++ physical ++ untouched ++ check ++ macos

  /** The run's description in the tables. */
  def describe(r: Run): String = r.program match
    case s"variant-$v"  => s"coral: ${ReactionVariants.descriptions.getOrElse(v, v)}"
    case s"lowering-$l" => s"coral, lowered as for $l"
    case s"check-$s"    => s"check: $s"
    case s             => s

  /** `1 step`, `50 steps`. */
  def steps(n: Int): String = if n == 1 then "1 step" else s"$n steps"

  private def cells(o: Outcome): String =
    o.number("cells_per_second").fold("–") { v =>
      val m = v / 1e6
      if m >= 100 then String.format(Locale.ROOT, "%,.0f M", m) else String.format(Locale.ROOT, "%.1f M", m)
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
        cells(o),
        o.number("nominal_gb_per_second").fold("–")(v => String.format(Locale.ROOT, "%.2f GB/s", v))
      )
    )

  /** A row of the variants' table, with the variant's steady time as a share of the full
    * step's on the same executor. */
  def variantRow(o: Outcome, full: Option[Double]): String =
    val share = (o.number("steady_ms_per_step"), full) match
      case (Some(t), Some(f)) if f > 0 => String.format(Locale.ROOT, "%.0f%%", 100 * t / f)
      case _                           => "–"
    Entry.row(
      List(
        Entry.executorName(o.run.executor, o.field("executor_description")),
        o.run.program.stripPrefix("variant-") match { case v => ReactionVariants.descriptions.getOrElse(v, v) },
        s"${o.run.size} × ${o.run.size}",
        s"${Entry.millis(o.number("steady_ms_per_step"), fine = true)} (${steps(o.run.steps)})",
        share,
        cells(o)
      )
    )

  /** A row of the check's table. */
  def checkRow(o: Outcome): String =
    val s = statistics(o)
    def f(k: Int, fmt: String) = s.fold("–")(x => String.format(Locale.ROOT, fmt, x(k)))
    Entry.row(
      List(
        o.run.program.stripPrefix("check-"),
        Entry.executorName(o.run.executor, o.field("executor_description")),
        f(0, "%.8f"), f(1, "%.6e"), f(4, "%.8f"), f(5, "%.6e"), f(7, "%.6f")
      )
    )

  def tables(outcomes: List[Outcome]): List[String] =
    val (check, rest)      = outcomes.partition(_.run.program.startsWith("check-"))
    val (lowerings, rest2) = rest.partition(_.run.program.startsWith("lowering-"))
    val (variants, timed)  = rest2.partition(_.run.program.startsWith("variant-"))
    def full(executor: String) =
      variants.find(o => o.run.executor == executor && o.run.program == "variant-full").flatMap(_.number("steady_ms_per_step"))
    Entry.header("Executor", "Run", "Size", "Compile", "Warm-up, per step", "Steady, per step", "Cells a second", "Nominal bandwidth") ++
      timed.map(timedRow) ++ List("") ++
      Entry.header("Executor", "Coral's step", "Size", "Steady, per step", "Of the full step", "Cells a second") ++
      variants.map(o => variantRow(o, full(o.run.executor))) ++ List("") ++
      (if lowerings.isEmpty then Nil
       else
         Entry.header("Executor", "Coral's full step, lowered as for", "Size", "Steady, per step", "Of the device's own", "Cells a second") ++
           lowerings.map(o => Entry.loweringRow(o, full("pjrt"), cells(o))) ++ List("")) ++
      Entry.header("Check, 512 × 512, 500 steps", "Executor", "u mean", "u variance", "v mean", "v variance", "v max") ++
      check.map(checkRow)

end ReactionEntry
