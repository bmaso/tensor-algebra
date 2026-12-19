package bmaso.tensoralg.examples.harness

import java.io.{BufferedReader, InputStreamReader, PrintWriter}
import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Path}
import java.time.LocalDate
import java.util.Locale
import scala.jdk.CollectionConverters.*
import scala.util.Try

import FlatJson.Obj

/** Runs the test suite and the Life comparison on this machine, and writes a results file:
  * the main of the harness bundle's `bin/harness` (see docs/harness.md).
  *
  * {{{
  * bin/harness [--quick] [--name NAME] [--out DIR] [--bundle DIR]
  * }}}
  *
  * The suites and each Life run get JVMs of their own. The suites run with
  * `TENSORALG_REQUIRE_PLUGIN=1`, so a missing plugin fails them rather than skipping them.
  * The exit code is 1 if the suites fail, a run fails, or the runs' final grids don't agree.
  */
object Harness:

  /** The harness's settings: a short run on a small grid with `quick`; the environment's
    * name, for the results files; where to write them; and the bundle's directory. */
  final case class Options(quick: Boolean = false, name: String = "local", out: Path = Path.of("results"), bundle: Path = Path.of("."))

  /** The options in `args`, or a message saying what's wrong with them. */
  def parse(args: List[String]): Either[String, Options] =
    def loop(rest: List[String], o: Options): Either[String, Options] = rest match
      case Nil                        => Right(o)
      case "--quick" :: tail          => loop(tail, o.copy(quick = true))
      case "--name" :: v :: tail      => loop(tail, o.copy(name = v))
      case "--out" :: v :: tail       => loop(tail, o.copy(out = Path.of(v)))
      case "--bundle" :: v :: tail    => loop(tail, o.copy(bundle = Path.of(v)))
      case flag :: _                  => Left(s"unknown option, or one missing its value: $flag")
    loop(args, Options())

  /** One Life run of the comparison. */
  final case class Run(executor: String, program: String, size: Int, warmup: Int, generations: Int):
    def label: String = s"$executor-$program"

  /** The comparison's runs: both programs on each executor, PJRT first. */
  def runs(quick: Boolean): List[Run] =
    val (size, pjrt, cpu) = if quick then (1000, (5, 20), (1, 5)) else (10000, (10, 100), (2, 20))
    for
      (executor, (warmup, generations)) <- List("pjrt" -> pjrt, "cpu" -> cpu)
      program                           <- List("classic", "loop")
    yield Run(executor, program, size, warmup, generations)

  /** The final-grid hashes of the full comparison on macOS (docs/measurements.md): every
    * machine must give the same. */
  val Expected: Map[String, String] = Map("pjrt" -> "b20e1765cadb8f4c", "cpu" -> "bf4fc3e7ec3c8f94")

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

  private val executorNames = Map("pjrt" -> "PJRT (CPU plugin)", "cpu" -> "CPU executor")

  private def millis(v: Option[String]): String =
    v.flatMap(_.toDoubleOption).fold("–") { d =>
      if d >= 1000 then String.format(Locale.ROOT, "%,.0f ms", d) else String.format(Locale.ROOT, "%.1f ms", d)
    }

  /** `1 generation`, `20 generations`. */
  def generations(n: Int): String = if n == 1 then "1 generation" else s"$n generations"

  /** The executor's name in the table: the plugin's platform for PJRT, from the executor's
    * description such as `PJRT executor (cuda)`. */
  def executorName(executor: String, description: Option[String]): String =
    val platform = description.collect { case s"PJRT executor ($p)" => p }
    if executor == "pjrt" then platform.fold(executorNames("pjrt"))(p => s"PJRT (${p.toUpperCase} plugin)")
    else executorNames.getOrElse(executor, executor)

  /** A row of `docs/measurements.md`'s table, from a run's `LifeMain --json` fields. */
  def tableRow(run: Run, fields: Map[String, Option[String]]): String =
    def f(k: String) = fields.get(k).flatten
    val cells = List(
      executorName(run.executor, f("executor_description")),
      run.program,
      millis(f("compile_ms")),
      s"${millis(f("warmup_ms_per_generation"))} (${generations(run.warmup)})",
      s"${millis(f("steady_ms_per_generation"))} (${generations(run.generations)})",
      f("hash").fold("–")(h => s"`$h`")
    )
    cells.mkString("| ", " | ", " |")

  /** The table's header lines. */
  val TableHeader: String =
    "| Executor | Program | Compile | Warm-up, per generation | Steady, per generation | Final grid |\n" +
      "|---|---|---|---|---|---|"

  // --- running ------------------------------------------------------------------------------

  /** Which of the suites' output lines are shown as well as logged: failures, and the total. */
  def suiteLineShown(line: String): Boolean =
    line.startsWith("FAILED ") || line.startsWith("MISSING ") || line.startsWith("slowest suites:") ||
      line.matches("""\d+ suites: .*""")

  /** Which of a Life run's output lines are shown as well as logged: its timings, hash and
    * errors, not the program's listing or each generation's time. */
  def lifeLineShown(line: String): Boolean =
    line.startsWith("compiled in") || line.startsWith("warm-up:") || line.contains(" generations in ") ||
      line.startsWith("final grid:") || line.contains("Exception") || line.startsWith("\tat ")

  // Runs `main` with `args` in a JVM of its own, on this JVM's classpath, with `env` added
  // to the environment, writing its output to `log` and showing the lines `shown` accepts.
  // Gives its exit code.
  private def child(main: String, args: List[String], log: Path, shown: String => Boolean, env: Map[String, String] = Map.empty): Int =
    val java = Path.of(System.getProperty("java.home"), "bin", "java").toString
    val command = List(java, "--enable-native-access=ALL-UNNAMED", "-cp", System.getProperty("java.class.path"), main) ++ args
    val builder = new ProcessBuilder(command.asJava).redirectErrorStream(true)
    env.foreach((k, v) => builder.environment().put(k, v))
    Files.createDirectories(log.toAbsolutePath.getParent)
    val process = builder.start()
    val in      = new BufferedReader(new InputStreamReader(process.getInputStream, StandardCharsets.UTF_8))
    // flushed line by line, so that the log can be watched while the JVM runs
    val out     = new PrintWriter(Files.newBufferedWriter(log, StandardCharsets.UTF_8), true)
    try
      var line = in.readLine()
      while line != null do
        out.println(line)
        if shown(line) then println(s"  $line")
        line = in.readLine()
    finally out.close()
    process.waitFor()

  // A value read back from a flat JSON file, typed again: strings stay strings for the
  // fields that are always strings, such as a hash that happens to be all digits.
  private val stringFields = Set("executor", "executor_description", "program", "hash")
  private def typed(key: String, v: Option[String]): Any = v match
    case None                                   => null
    case Some(x) if stringFields(key)           => x
    case Some("true")                           => true
    case Some("false")                          => false
    case Some(x) if x.toLongOption.isDefined    => x.toLong
    case Some(x) if x.toDoubleOption.isDefined  => x.toDouble
    case Some(x)                                => x

  private def typedFields(fields: Map[String, Option[String]]): List[(String, Any)] =
    fields.toList.sortBy(_._1).map((k, v) => k -> typed(k, v))

  private def readJson(path: Path): Option[Map[String, Option[String]]] =
    Try(FlatJson.read(Files.readString(path, StandardCharsets.UTF_8))).toOption

  def main(args: Array[String]): Unit =
    parse(args.toList) match
      case Left(problem) =>
        System.err.println(problem)
        System.err.println("usage: harness [--quick] [--name NAME] [--out DIR] [--bundle DIR]")
        sys.exit(2)
      case Right(o) => sys.exit(run(o))

  /** Runs everything, writes the results, and gives the exit code. */
  def run(o: Options): Int =
    val out    = o.out.toAbsolutePath
    val bundle = o.bundle.toAbsolutePath
    Files.createDirectories(out)
    val commit = Try(Files.readString(bundle.resolve("commit.txt")).trim).getOrElse("unknown")
    val plugin = sys.env.get("TENSORALG_PJRT_PLUGIN").filter(_.trim.nonEmpty).map(p => Path.of(p.trim))
    val env    = Environment.current(commit, plugin)
    println(s"harness: ${o.name}${if o.quick then ", quick" else ""}, results in $out")
    println(s"harness: ${env.describe}")

    // the suites
    println(s"harness: running the test suites (output in ${out.resolve("suites.log")})")
    val suitesJson = out.resolve("suites.json")
    val suitesExit = child(
      "bmaso.tensoralg.examples.harness.RunSuites",
      List(bundle.resolve("suites.txt").toString, suitesJson.toString),
      out.resolve("suites.log"),
      suiteLineShown,
      Map("TENSORALG_REQUIRE_PLUGIN" -> "1")
    )
    val suites = readJson(suitesJson)

    // the Life comparison
    val results = runs(o.quick).map { r =>
      println(s"harness: Life, ${r.executor} executor, ${r.program} program, ${r.size} × ${r.size} (output in ${out.resolve(s"life-${r.label}.log")})")
      val json = out.resolve("runs").resolve(s"${r.label}.json")
      Files.deleteIfExists(json)
      val exit = child(
        "bmaso.tensoralg.examples.life.LifeMain",
        List(
          "--size", r.size.toString, "--program", r.program, "--executor", r.executor,
          "--warmup", r.warmup.toString, "--generations", r.generations.toString, "--every", r.generations.toString,
          "--hash", "--out", out.resolve("snapshots").resolve(r.label).toString, "--json", json.toString
        ),
        out.resolve(s"life-${r.label}.log"),
        lifeLineShown
      )
      (r, exit, readJson(json))
    }
    val problems =
      hashProblems(results.map((r, _, f) => (r.executor, r.program, f.flatMap(_.get("hash").flatten))), if o.quick then Map.empty else Expected)
    val failedRuns  = results.collect { case (r, exit, f) if exit != 0 || f.isEmpty => r.label }
    val suitesFailed = suitesExit != 0 || suites.isEmpty
    val ok           = !suitesFailed && failedRuns.isEmpty && problems.isEmpty

    // the results
    val date = LocalDate.now.toString
    val doc = Obj(
      "name"        -> o.name,
      "date"        -> date,
      "quick"       -> o.quick,
      "ok"          -> ok,
      "environment" -> env.toJson,
      "suites"      -> Obj((("exit" -> suitesExit) :: suites.fold(List.empty[(String, Any)])(typedFields))*),
      "runs" -> results.map { (r, exit, f) =>
        Obj((List[(String, Any)]("label" -> r.label, "exit" -> exit) ++ f.fold(List.empty[(String, Any)])(typedFields))*)
      },
      "problems" -> (problems ++ failedRuns.map(l => s"$l: the run failed") ++ (if suitesFailed then List("the suites failed") else Nil))
    )
    val base = out.resolve(s"results-${o.name}-${env.host}-$date")
    Files.writeString(Path.of(s"$base.json"), FlatJson.pretty(doc) + "\n", StandardCharsets.UTF_8)
    val suiteLine = suites.fold("the suites didn't report") { s =>
      def n(k: String) = s.get(k).flatten.getOrElse("?")
      s"suites: ${n("passed")} passed, ${n("failed")} failed, ${n("ignored")} ignored"
    }
    val md = List(
      s"${o.name}, $date${if o.quick then " (quick)" else ""}: ${env.describe}; $suiteLine",
      "",
      TableHeader
    ) ++ results.map((r, _, f) => tableRow(r, f.getOrElse(Map.empty))) ++
      (if problems.isEmpty then Nil else "" :: problems.map(p => s"- $p"))
    Files.writeString(out.resolve("results.md"), md.mkString("", "\n", "\n"), StandardCharsets.UTF_8)

    println(s"harness: $suiteLine")
    results.foreach((r, _, f) => println(s"harness: ${tableRow(r, f.getOrElse(Map.empty))}"))
    (problems ++ failedRuns.map(l => s"$l: the run failed")).foreach(p => println(s"harness: PROBLEM: $p"))
    println(s"harness: ${if ok then "all good" else "FAILED"}; wrote $base.json and ${out.resolve("results.md")}")
    if ok then 0 else 1

end Harness
