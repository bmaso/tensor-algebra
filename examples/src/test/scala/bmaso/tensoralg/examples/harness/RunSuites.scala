package bmaso.tensoralg.examples.harness

import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Path}
import scala.jdk.CollectionConverters.*

import org.junit.runner.{Description, JUnitCore, Result}
import org.junit.runner.notification.{Failure, RunListener}

/** Runs the test suites listed in a file, one class name per line, with JUnit 4, which munit's
  * suites run under, and writes their counts to a JSON file: the harness's way to run the suite
  * from its bundle, with no sbt.
  *
  * {{{
  * RunSuites suites.txt suites.json
  * }}}
  *
  * Exits with 1 if a test failed, or a suite couldn't be loaded.
  */
object RunSuites:

  def main(args: Array[String]): Unit =
    if args.length != 2 then
      System.err.println("usage: RunSuites SUITES-FILE JSON-FILE")
      sys.exit(2)
    val names = Files.readAllLines(Path.of(args(0)), StandardCharsets.UTF_8).asScala.map(_.trim).filter(_.nonEmpty).toList
    val (missing, loaded) = names.partitionMap(n => scala.util.Try(Class.forName(n)).toEither.left.map(_ => n))
    missing.foreach(n => println(s"MISSING suite $n: it couldn't be loaded"))

    // how long each suite took, for the slowest ones
    val started = scala.collection.mutable.Map.empty[String, Long]
    val took    = scala.collection.mutable.Map.empty[String, Double]

    val junit = new JUnitCore
    junit.addListener(new RunListener {
      override def testSuiteStarted(d: Description): Unit =
        if d.getTestClass != null then
          println(s"suite ${d.getClassName}")
          started(d.getClassName) = System.nanoTime
      override def testSuiteFinished(d: Description): Unit =
        if d.getTestClass != null then
          started.get(d.getClassName).foreach(t => took(d.getClassName) = (System.nanoTime - t) / 1e9)
      override def testFailure(f: Failure): Unit =
        println(s"FAILED ${f.getTestHeader}: ${f.getMessage}")
      override def testAssumptionFailure(f: Failure): Unit =
        println(s"SKIPPED ${f.getTestHeader}: ${f.getMessage}")
    })
    val t0             = System.nanoTime
    val result: Result = junit.run(loaded*)
    val seconds        = (System.nanoTime - t0) / 1e9

    val failed = result.getFailureCount + missing.size
    val slowest = took.toList.sortBy(-_._2).take(10).map((n, t) => s"${n.split('.').last} ${String.format(java.util.Locale.ROOT, "%.1f", t)} s")
    slowest.headOption.foreach(_ => println(s"slowest suites: ${slowest.mkString(", ")}"))
    val json = FlatJson.render(
      FlatJson.Obj(
        "suites"  -> names.size,
        "missing" -> missing.size,
        "run"     -> result.getRunCount,
        "passed"  -> (result.getRunCount - result.getFailureCount - result.getAssumptionFailureCount),
        "failed"  -> failed,
        "ignored" -> (result.getIgnoreCount + result.getAssumptionFailureCount),
        "seconds" -> seconds,
        "slowest" -> slowest.mkString(", ")
      )
    )
    Files.writeString(Path.of(args(1)), json + "\n", StandardCharsets.UTF_8)
    println(
      s"${names.size} suites: ${result.getRunCount} tests run, $failed failed, " +
        s"${result.getIgnoreCount + result.getAssumptionFailureCount} ignored, in ${String.format(java.util.Locale.ROOT, "%.1f", seconds)} s"
    )
    sys.exit(if failed == 0 then 0 else 1)

end RunSuites
