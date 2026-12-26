package bmaso.tensoralg.examples.harness

import java.nio.file.Path
import java.util.Locale

/** One run of an entry: a program, or a variant of one, on an executor at a size, with
  * untimed warm-up steps and timed steps (Life's generations, the waves' steps). */
final case class Run(executor: String, program: String, size: Int, warmup: Int, steps: Int):
  /** The run's name in file names and messages: `pjrt-loop`, `cpu-double-slit`. */
  def label: String = s"$executor-$program"

/** What a run gave: its exit code, and the fields of the JSON file it wrote, if it wrote one. */
final case class Outcome(run: Run, exit: Int, fields: Option[Map[String, Option[String]]]):

  /** The field called `key`, if the run wrote it. */
  def field(key: String): Option[String] = fields.flatMap(_.get(key).flatten)

  /** The field called `key` as a number. */
  def number(key: String): Option[Double] = field(key).flatMap(_.toDoubleOption)

  /** Whether the run failed: a non-zero exit, or no JSON file. */
  def failed: Boolean = exit != 0 || fields.isEmpty

/** One of the harness's examples: the runs it makes, the program that makes each, what must
  * agree, and the tables of its results (see docs/harness.md).
  *
  * Each run is a JVM of its own running `main` with `arguments`, which must write the run's
  * numbers, as a flat JSON object, to the file it's given.
  */
trait Entry:

  /** The entry's name, as `--entries` takes it: `life`, `wave`. */
  def name: String

  /** The entry's title in the results: `Life`, `Waves`. */
  def title: String

  /** The runs, in order: shorter ones in quick mode. */
  def runs(quick: Boolean): List[Run]

  /** The main class each run executes. */
  def main: String

  /** The arguments of `run`'s program, writing its numbers to `json`, with `out` the
    * results directory for anything else it writes. */
  def arguments(run: Run, json: Path, out: Path): List[String]

  /** Which of a run's output lines are shown as well as logged. */
  def lineShown(line: String): Boolean

  /** Whether `run` may fail without that being a problem: a run that needs more memory than
    * some machines have, whose failure the tables report as skipped. None, by default. */
  def mayFail(run: Run): Boolean = false

  /** What's wrong with the runs' results, apart from runs that failed: an empty list if
    * everything agrees. In quick mode, the comparisons with macOS's full runs are left out. */
  def problems(outcomes: List[Outcome], quick: Boolean): List[String]

  /** The entry's tables in `results.md`, as Markdown lines, in the format of
    * the pages under docs/measurements/. */
  def tables(outcomes: List[Outcome]): List[String]

end Entry

object Entry:

  /** The entries, in the order they run. */
  val all: List[Entry] = List(LifeEntry, WaveEntry, ReactionEntry, LeniaEntry)

  /** A time in milliseconds: `1,108 ms`, `13.6 ms`, or `–` for none; with `fine`, two
    * decimals under 10 ms, `1.44 ms`. */
  def millis(v: Option[Double], fine: Boolean = false): String =
    v.fold("–") { d =>
      if d >= 1000 then String.format(Locale.ROOT, "%,.0f ms", d)
      else if fine && d < 10 then String.format(Locale.ROOT, "%.2f ms", d)
      else String.format(Locale.ROOT, "%.1f ms", d)
    }

  private val executorNames = Map("pjrt" -> "PJRT (CPU plugin)", "cpu" -> "CPU executor")

  /** The executor's name in tables: the plugin's platform for PJRT, from the executor's
    * description such as `PJRT executor (cuda, NVIDIA L4, lowering gpu)`. */
  def executorName(executor: String, description: Option[String]): String =
    val platform = description.collect { case s"PJRT executor ($p)" => p.takeWhile(_ != ',') }
    if executor == "pjrt" then platform.fold(executorNames("pjrt"))(p => s"PJRT (${p.toUpperCase} plugin)")
    else executorNames.getOrElse(executor, executor)

  /** A row of a table of a step lowered as each platform lowers it: the executor, the
    * lowering, the size, the steady time, its share of `own`, the time lowered as the device's
    * platform lowers it, and `rate`. */
  def loweringRow(o: Outcome, own: Option[Double], rate: String): String =
    val share = (o.number("steady_ms_per_step"), own) match
      case (Some(t), Some(b)) if b > 0 => String.format(Locale.ROOT, "%.0f%%", 100 * t / b)
      case _                           => "–"
    if o.failed then
      row(List(executorName(o.run.executor, o.field("executor_description")), o.run.program.stripPrefix("lowering-"),
        s"${o.run.size} × ${o.run.size}", "skipped: the run failed (see its log)", "–", "–"))
    else
      row(
        List(
          executorName(o.run.executor, o.field("executor_description")),
          o.run.program.stripPrefix("lowering-"),
          s"${o.run.size} × ${o.run.size}",
          s"${millis(o.number("steady_ms_per_step"), fine = true)} (${o.run.steps} steps)",
          share,
          rate
        )
      )

  /** A row of a Markdown table. */
  def row(cells: List[String]): String = cells.mkString("| ", " | ", " |")

  /** A Markdown table's header lines. */
  def header(columns: String*): List[String] = List(row(columns.toList), row(columns.toList.map(_ => "---")).replace(" ", ""))

end Entry
