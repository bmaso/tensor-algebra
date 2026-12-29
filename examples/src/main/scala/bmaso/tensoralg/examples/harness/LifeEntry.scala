package bmaso.tensoralg.examples.harness

import java.nio.file.Path

/** The Life comparison, phase 2's: both programs, classic and loop, on each executor, PJRT
  * first, on a random grid; the two programs on an executor must end with the same grid, and
  * on a full run, the grid macOS ends with. */
object LifeEntry extends Entry:

  val name  = "life"
  val title = "Life"
  val main  = "bmaso.tensoralg.examples.life.LifeMain"

  def runs(quick: Boolean): List[Run] =
    val (size, pjrt, cpu) = if quick then (1000, (5, 20), (1, 5)) else (10000, (10, 100), (2, 20))
    for
      (executor, (warmup, generations)) <- List("pjrt" -> pjrt, "cpu" -> cpu)
      program                           <- List("classic", "loop")
    yield Run(executor, program, size, warmup, generations)

  def arguments(r: Run, json: Path, out: Path): List[String] =
    List(
      "--size", r.size.toString, "--program", r.program, "--executor", r.executor,
      "--warmup", r.warmup.toString, "--generations", r.steps.toString, "--every", r.steps.toString,
      "--hash", "--out", out.resolve("snapshots").resolve(r.label).toString, "--json", json.toString
    )

  /** Life's lines shown: its timings, hash and errors, not the program's listing or each
    * generation's time. */
  def lineShown(line: String): Boolean =
    line.startsWith("compiled in") || line.startsWith("warm-up:") || line.contains(" generations in ") ||
      line.startsWith("final grid:") || line.contains("Exception") || line.startsWith("\tat ")

  /** The final-grid hashes of the full comparison on macOS (docs/measurements/life.md): every
    * machine must give the same. */
  val Expected: Map[String, String] = Map("pjrt" -> "b20e1765cadb8f4c", "cpu" -> "bf4fc3e7ec3c8f94")

  def problems(outcomes: List[Outcome], quick: Boolean): List[String] =
    hashProblems(outcomes.map(o => (o.run.executor, o.run.program, o.field("hash"))), if quick then Map.empty else Expected)

  /** What's wrong with the runs' hashes, `(executor, program, hash)`: the two programs on an
    * executor disagree, or, with `expected`, an executor's hash isn't the expected one. */
  def hashProblems(hashes: List[(String, String, Option[String])], expected: Map[String, String]): List[String] =
    hashes.groupBy(_._1).toList.sortBy(_._1).flatMap { (executor, rs) =>
      val found = rs.flatMap(_._3).distinct
      if rs.exists(_._3.isEmpty) then List(s"$executor: a run has no final grid")
      else if found.size > 1 then List(s"$executor: the programs' final grids differ: ${rs.map(r => s"${r._2} ${r._3.get}").mkString(", ")}")
      else
        expected.get(executor).filter(e => !found.contains(e)).map(e => s"$executor: the final grid is ${found.head}, but macOS's is $e").toList
    }

  /** `1 generation`, `20 generations`. */
  def generations(n: Int): String = if n == 1 then "1 generation" else s"$n generations"

  /** A row of `docs/measurements/life.md`'s table, from a run's `LifeMain --json` fields. */
  def tableRow(run: Run, fields: Map[String, Option[String]]): String =
    def f(k: String) = fields.get(k).flatten
    def ms(k: String) = Entry.millis(f(k).flatMap(_.toDoubleOption))
    Entry.row(
      List(
        Entry.executorName(run.executor, f("executor_description")),
        run.program,
        ms("compile_ms"),
        s"${ms("warmup_ms_per_generation")} (${generations(run.warmup)})",
        s"${ms("steady_ms_per_generation")} (${generations(run.steps)})",
        f("hash").fold("–")(h => s"`$h`")
      )
    )

  /** The table's header lines. */
  val TableHeader: List[String] =
    Entry.header("Executor", "Program", "Compile", "Warm-up, per generation", "Steady, per generation", "Final grid")

  def tables(outcomes: List[Outcome]): List[String] =
    TableHeader ++ outcomes.map(o => tableRow(o.run, o.fields.getOrElse(Map.empty)))

end LifeEntry
