package bmaso.tensoralg.examples.harness

import java.nio.file.Path
import java.util.Locale

/** The wave example, with [[bmaso.tensoralg.examples.wave.WaveBench]]:
  *
  *  - **the timed run:** the double slit's whole step at 8192 × 8192, 1,000 timed steps on
  *    PJRT and 50 on the CPU executor;
  *  - **the stencil comparison:** the step without damping or sources written the three ways
  *    of [[bmaso.tensoralg.examples.wave.Stencils]], each timed as a loop, which must agree;
  *  - **the check:** every scenario at 1024 × 1024, 500 steps from rest, on both executors,
  *    whose statistics must agree with each other and with macOS's.
  *
  * Quick mode makes the timed runs at 2048 × 2048 (the CPU executor's stencils at 1024), with
  * a tenth of the steps; the check is the same in both modes.
  */
object WaveEntry extends Entry:

  val name  = "wave"
  val title = "Waves"
  val main  = "bmaso.tensoralg.examples.wave.WaveBench"

  private val scenarios = List("raindrops", "two-sources", "double-slit")
  private val stencils  = List("block", "ten-operands", "reduced")

  /** The check's runs: every scenario on both executors, PJRT first. */
  val checkRuns: List[Run] =
    for executor <- List("pjrt", "cpu"); s <- scenarios yield Run(executor, s"check-$s", 1024, 100, 400)

  def runs(quick: Boolean): List[Run] =
    val (big, cpuStencil) = if quick then (2048, 1024) else (8192, 4096)
    val (pjrt, cpu, cpuS) = if quick then ((5, 100), (1, 5), (1, 2)) else ((50, 1000), (5, 50), (2, 20))
    val timed = List(
      Run("pjrt", "double-slit", big, pjrt._1, pjrt._2) :: stencils.map(s => Run("pjrt", s"stencil-$s", big, pjrt._1, pjrt._2)),
      Run("cpu", "double-slit", big, cpu._1, cpu._2) :: stencils.map(s => Run("cpu", s"stencil-$s", cpuStencil, cpuS._1, cpuS._2))
    ).flatten
    timed ++ checkRuns

  def arguments(r: Run, json: Path, out: Path): List[String] =
    val what = r.program match
      case s"stencil-$s" => List("--stencil", s)
      case s"check-$s"   => List("--scenario", s)
      case s             => List("--scenario", s)
    what ++ List(
      "--size", r.size.toString, "--executor", r.executor, "--warmup", r.warmup.toString, "--steps", r.steps.toString,
      "--json", json.toString
    )

  def lineShown(line: String): Boolean =
    line.startsWith("compiled in") || line.startsWith("warm-up:") || line.contains(" steps in ") ||
      line.startsWith("statistics:") || line.contains("Exception") || line.startsWith("\tat ")

  /** The statistics of a run's final state: the energy, the sum of the heights, and the
    * largest height. */
  final case class Statistics(energy: Double, total: Double, peak: Double)

  /** A run's statistics, if it wrote them. */
  def statistics(o: Outcome): Option[Statistics] =
    for e <- o.number("energy"); t <- o.number("total"); p <- o.number("peak") yield Statistics(e, t, p)

  /** How closely statistics must agree, relative to the larger: the energy and the peak
    * within 1e-3, the sum within 1e-2, since it is a small remainder of large waves up and
    * down, and so loses more of its digits to rounding. */
  val Tolerances: List[(String, Statistics => Double, Double)] =
    List(("energy", _.energy, 1e-3), ("sum", _.total, 1e-2), ("peak", _.peak, 1e-3))

  /** Which statistics of `a` and `b` don't agree, described. */
  def disagreements(a: Statistics, b: Statistics): List[String] =
    Tolerances.flatMap { (what, f, tolerance) =>
      val (x, y) = (f(a), f(b))
      val scale  = math.max(math.abs(x), math.abs(y))
      if math.abs(x - y) <= tolerance * scale then None
      else Some(String.format(Locale.ROOT, "%s %.9g against %.9g", what, x, y))
    }

  /** The statistics of the full runs and the check on macOS, an Apple M3 Max, from commit
    * `b7e7422` (docs/measurements/waves.md), by label: every machine must agree with them. */
  val Expected: Map[String, Statistics] = Map(
    "pjrt-double-slit"          -> Statistics(174.23938986334164, -27100.872821226403, 0.39926961064338684),
    "pjrt-stencil-block"        -> Statistics(0.7854738757206853, 102907.90459273555, 0.17063729465007782),
    "pjrt-stencil-ten-operands" -> Statistics(0.7853903560785455, 102943.5551400154, 0.17065393924713135),
    "pjrt-stencil-reduced"      -> Statistics(0.7853918147789644, 102943.73116172885, 0.17065377533435822),
    "cpu-double-slit"           -> Statistics(16.585756546301766, 115733.8717976318, 0.1909710019826889),
    "cpu-stencil-block"         -> Statistics(0.7853638957865052, 25735.926874862693, 0.9694335460662842),
    "cpu-stencil-ten-operands"  -> Statistics(0.785367136499579, 25735.92679873296, 0.969433069229126),
    "cpu-stencil-reduced"       -> Statistics(0.7853638957865052, 25735.926874862693, 0.9694335460662842),
    "pjrt-check-raindrops"      -> Statistics(29.274314836055026, 1222.060564348772, 0.5938002467155457),
    "pjrt-check-two-sources"    -> Statistics(111.2324230882731, 861.001072903023, 0.7688432335853577),
    "pjrt-check-double-slit"    -> Statistics(571.8720004131211, -2115.336005949811, 0.6197406649589539),
    "cpu-check-raindrops"       -> Statistics(29.274303624279252, 1222.3045177046668, 0.59380042552948),
    "cpu-check-two-sources"     -> Statistics(111.23242735754808, 861.0220658423307, 0.7688432931900024),
    "cpu-check-double-slit"     -> Statistics(571.8718070239768, -2115.107599887377, 0.6197397708892822)
  )

  def problems(outcomes: List[Outcome], quick: Boolean): List[String] =
    statisticsProblems(outcomes.map(o => (o.run, statistics(o))), if quick then Expected.filter((l, _) => l.contains("-check-")) else Expected)

  /** What's wrong with the runs' statistics, `(run, statistics)`: a run has none; the check
    * on the two executors disagrees; the stencils on an executor disagree with the block's;
    * or a run disagrees with `expected`, by label. */
  def statisticsProblems(results: List[(Run, Option[Statistics])], expected: Map[String, Statistics]): List[String] =
    val found   = results.collect { case (r, Some(s)) => r -> s }.toMap
    val missing = results.collect { case (r, None) => s"${r.label}: the run has no statistics" }
    def pairs(a: Run, b: Run, what: String): List[String] =
      (found.get(a), found.get(b)) match
        case (Some(x), Some(y)) => disagreements(x, y).map(d => s"$what: $d")
        case _                  => Nil
    val byLabel = found.keys.map(r => r.label -> r).toMap
    val check = scenarios.flatMap { s =>
      (byLabel.get(s"pjrt-check-$s"), byLabel.get(s"cpu-check-$s")) match
        case (Some(p), Some(c)) => pairs(p, c, s"the $s check, PJRT against the CPU executor")
        case _                  => Nil
    }
    val stencilsAgree = List("pjrt", "cpu").flatMap { e =>
      byLabel.get(s"$e-stencil-block").toList.flatMap { block =>
        stencils.tail.flatMap(s => byLabel.get(s"$e-stencil-$s").toList.flatMap(r => pairs(r, block, s"$e: the $s stencil against the block's")))
      }
    }
    val macos = found.toList.sortBy(_._1.label).flatMap { (r, s) =>
      expected.get(r.label).toList.flatMap(e => disagreements(s, e).map(d => s"${r.label}: $d, macOS's"))
    }
    missing ++ check ++ stencilsAgree ++ macos

  /** The run's description in the tables. */
  def describe(r: Run): String = r.program match
    case s"stencil-$s" => s"stencil: ${bmaso.tensoralg.examples.wave.Stencils.descriptions.getOrElse(s, s)}"
    case s"check-$s"   => s"check: $s"
    case s             => s

  /** `1 step`, `50 steps`. */
  def steps(n: Int): String = if n == 1 then "1 step" else s"$n steps"

  /** A row of the timed runs' table. */
  def timedRow(o: Outcome): String =
    val cells = o.number("cells_per_second").fold("–") { v =>
      val m = v / 1e6
      if m >= 100 then String.format(Locale.ROOT, "%,.0f M", m) else String.format(Locale.ROOT, "%.1f M", m)
    }
    val bandwidth = o.number("nominal_gb_per_second").fold("–")(v => String.format(Locale.ROOT, "%.2f GB/s", v))
    Entry.row(
      List(
        Entry.executorName(o.run.executor, o.field("executor_description")),
        describe(o.run),
        s"${o.run.size} × ${o.run.size}",
        Entry.millis(o.number("compile_ms")),
        s"${Entry.millis(o.number("warmup_ms_per_step"), fine = true)} (${steps(o.run.warmup)})",
        s"${Entry.millis(o.number("steady_ms_per_step"), fine = true)} (${steps(o.run.steps)})",
        cells,
        bandwidth
      )
    )

  /** A row of the check's table. */
  def checkRow(o: Outcome): String =
    val s = statistics(o)
    def f(fmt: String, g: Statistics => Double) = s.fold("–")(x => String.format(Locale.ROOT, fmt, g(x)))
    Entry.row(
      List(
        o.run.program.stripPrefix("check-"),
        Entry.executorName(o.run.executor, o.field("executor_description")),
        f("%.6e", _.energy),
        f("%+.6e", _.total),
        f("%.6f", _.peak)
      )
    )

  def tables(outcomes: List[Outcome]): List[String] =
    val (check, timed) = outcomes.partition(_.run.program.startsWith("check-"))
    Entry.header("Executor", "Run", "Size", "Compile", "Warm-up, per step", "Steady, per step", "Cells a second", "Nominal bandwidth") ++
      timed.map(timedRow) ++ List("") ++
      Entry.header("Check, 1024 × 1024, 500 steps", "Executor", "Energy", "Sum", "Peak") ++ check.map(checkRow)

end WaveEntry
