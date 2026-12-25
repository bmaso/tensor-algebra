package bmaso.tensoralg.examples.harness

import java.io.{BufferedReader, InputStreamReader, PrintWriter}
import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Path}
import java.time.LocalDate
import scala.jdk.CollectionConverters.*
import scala.util.Try

import FlatJson.Obj

/** Runs the test suites and the examples' entries on this machine, and writes a results
  * file: the main of the harness bundle's `bin/harness` (see docs/harness.md).
  *
  * {{{
  * bin/harness [--quick] [--no-suites] [--entries life,wave,reaction,lenia] [--name NAME] [--out DIR] [--bundle DIR]
  * }}}
  *
  * With `--no-suites` the test suites are skipped and the results say so: for a quick run of
  * the entries alone, before the full run, on machines where the suites take long, such as
  * a TPU's. The suites and each run get JVMs of their own. The suites run with
  * `TENSORALG_REQUIRE_PLUGIN=1`, so a missing plugin fails them rather than skipping them.
  * The exit code is 1 if the suites fail, a run fails, or an entry's results don't agree.
  */
object Harness:

  /** The harness's settings: shorter runs with `quick`; whether to run the test suites; the
    * entries to run, by name; the environment's name, for the results files; where to write
    * them; and the bundle's directory. */
  final case class Options(
      quick: Boolean = false,
      suites: Boolean = true,
      entries: List[Entry] = Entry.all,
      name: String = "local",
      out: Path = Path.of("results"),
      bundle: Path = Path.of(".")
  )

  /** The options in `args`, or a message saying what's wrong with them. */
  def parse(args: List[String]): Either[String, Options] =
    def entries(v: String): Either[String, List[Entry]] =
      val names = v.split(",").toList.map(_.trim).filter(_.nonEmpty)
      val known = Entry.all.map(e => e.name -> e).toMap
      names.filterNot(known.contains) match
        case Nil if names.nonEmpty => Right(Entry.all.filter(e => names.contains(e.name)))
        case Nil                   => Left("--entries needs at least one entry")
        case unknown               => Left(s"--entries: no entry ${unknown.mkString(", ")}: choose from ${Entry.all.map(_.name).mkString(", ")}")
    def loop(rest: List[String], o: Options): Either[String, Options] = rest match
      case Nil                        => Right(o)
      case "--quick" :: tail          => loop(tail, o.copy(quick = true))
      case "--no-suites" :: tail      => loop(tail, o.copy(suites = false))
      case "--entries" :: v :: tail   => entries(v).flatMap(es => loop(tail, o.copy(entries = es)))
      case "--name" :: v :: tail      => loop(tail, o.copy(name = v))
      case "--out" :: v :: tail       => loop(tail, o.copy(out = Path.of(v)))
      case "--bundle" :: v :: tail    => loop(tail, o.copy(bundle = Path.of(v)))
      case flag :: _                  => Left(s"unknown option, or one missing its value: $flag")
    loop(args, Options())

  /** The floating-point measurements in the suites' output: the ulp suite's worst cases, the
    * subnormal suite's verdicts and which sizes of `F64` values survive, one line each. */
  def floatingPoint(log: List[String]): List[String] =
    log.filter(l => l.startsWith("ulps on ") || l.startsWith("subnormals on ") || l.startsWith("f64 on "))

  // --- running ------------------------------------------------------------------------------

  /** Which of the suites' output lines are shown as well as logged: failures, and the total. */
  def suiteLineShown(line: String): Boolean =
    line.startsWith("FAILED ") || line.startsWith("MISSING ") || line.startsWith("slowest suites:") ||
      line.matches("""\d+ suites: .*""")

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
  private val stringFields = Set("executor", "executor_description", "program", "hash", "label")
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
        System.err.println("usage: harness [--quick] [--no-suites] [--entries life,wave,reaction,lenia] [--name NAME] [--out DIR] [--bundle DIR]")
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
    println(s"harness: ${o.name}${if o.quick then ", quick" else ""}${if o.suites then "" else ", no suites"}, ${o.entries.map(_.name).mkString(", ")}, results in $out")
    println(s"harness: ${env.describe}")

    // the suites, unless they're skipped
    val suitesJson = out.resolve("suites.json")
    val suitesExit =
      if !o.suites then
        println("harness: skipping the test suites (--no-suites)")
        0
      else
        println(s"harness: running the test suites (output in ${out.resolve("suites.log")})")
        child(
          "bmaso.tensoralg.examples.harness.RunSuites",
          List(bundle.resolve("suites.txt").toString, suitesJson.toString),
          out.resolve("suites.log"),
          suiteLineShown,
          Map("TENSORALG_REQUIRE_PLUGIN" -> "1")
        )
    val suites = if o.suites then readJson(suitesJson) else None
    val floats = floatingPoint(Try(Files.readAllLines(out.resolve("suites.log"), StandardCharsets.UTF_8).asScala.toList).getOrElse(Nil))

    // the entries
    val results = o.entries.map { entry =>
      val outcomes = entry.runs(o.quick).map { r =>
        val log = out.resolve(s"${entry.name}-${r.label}.log")
        println(s"harness: ${entry.title}, ${r.executor} executor, ${r.program}, ${r.size} × ${r.size} (output in $log)")
        val json = out.resolve("runs").resolve(s"${entry.name}-${r.label}.json")
        Files.deleteIfExists(json)
        val exit = child(entry.main, entry.arguments(r, json, out), log, entry.lineShown)
        Outcome(r, exit, readJson(json))
      }
      val problems = entry.problems(outcomes, o.quick) ++ outcomes.filter(x => x.failed && !entry.mayFail(x.run)).map(x => s"${x.run.label}: the run failed")
      (entry, outcomes, problems.map(p => s"${entry.title}, $p"))
    }
    val suitesFailed = o.suites && (suitesExit != 0 || suites.isEmpty)
    val problems     = results.flatMap(_._3) ++ (if suitesFailed then List("the suites failed") else Nil)
    val ok           = problems.isEmpty

    // the results
    val date = LocalDate.now.toString
    val doc = Obj(
      "name"        -> o.name,
      "date"        -> date,
      "quick"       -> o.quick,
      "ok"          -> ok,
      "environment" -> env.toJson,
      "suites"      -> (if o.suites then Obj((("exit" -> suitesExit) :: suites.fold(List.empty[(String, Any)])(typedFields))*) else Obj("skipped" -> true)),
      "floating_point" -> floats,
      "entries" -> Obj(results.map { (entry, outcomes, _) =>
        entry.name -> outcomes.map { x =>
          Obj((List[(String, Any)]("label" -> x.run.label, "exit" -> x.exit) ++ x.fields.fold(List.empty[(String, Any)])(typedFields))*)
        }
      }*),
      "problems" -> problems
    )
    val base = out.resolve(s"results-${o.name}-${env.host}-$date")
    Files.writeString(Path.of(s"$base.json"), FlatJson.pretty(doc) + "\n", StandardCharsets.UTF_8)
    val suiteLine = if !o.suites then "suites: skipped" else suites.fold("the suites didn't report") { s =>
      def n(k: String) = s.get(k).flatten.getOrElse("?")
      s"suites: ${n("passed")} passed, ${n("failed")} failed, ${n("ignored")} ignored"
    }
    val md = List(s"${o.name}, $date${if o.quick then " (quick)" else ""}: ${env.describe}; $suiteLine") ++
      results.flatMap((entry, outcomes, _) => List("", s"### ${entry.title}", "") ++ entry.tables(outcomes)) ++
      (if floats.isEmpty then Nil else List("", "### Floating point", "") ++ floats.map(l => s"- $l")) ++
      (if problems.isEmpty then Nil else List("", "### Problems", "") ++ problems.map(p => s"- $p"))
    Files.writeString(out.resolve("results.md"), md.mkString("", "\n", "\n"), StandardCharsets.UTF_8)

    println(s"harness: $suiteLine")
    results.foreach((entry, outcomes, _) => entry.tables(outcomes).filter(_.nonEmpty).foreach(l => println(s"harness: $l")))
    problems.foreach(p => println(s"harness: PROBLEM: $p"))
    println(s"harness: ${if ok then "all good" else "FAILED"}; wrote $base.json and ${out.resolve("results.md")}")
    if ok then 0 else 1

end Harness
