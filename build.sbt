ThisBuild / version      := "0.1.0-SNAPSHOT"
ThisBuild / scalaVersion := "3.3.9"
ThisBuild / organization := "bmaso"

// The library uses the Foreign Function & Memory API (java.lang.foreign), final in JDK 22.
val MinimumJdk = 22

Global / onLoad := {
  val previous = (Global / onLoad).value
  previous.andThen { state =>
    val spec  = sys.props.getOrElse("java.specification.version", "0")
    val major = spec.takeWhile(_.isDigit).toIntOption.getOrElse(0)
    if (major < MinimumJdk)
      sys.error(s"tensor-algebra requires JDK $MinimumJdk or later; this sbt is running on Java $spec")
    state
  }
}

lazy val commonSettings = Seq(
  scalacOptions ++= Seq(
    "-deprecation",
    "-feature",
    "-unchecked",
    "-Wunused:all"
  ),
  // Scaladoc warnings (such as a broken [[link]]) fail `sbt doc`
  Compile / doc / scalacOptions += "-Werror"
)

val testDependencies = Seq(
  // munit itself comes in transitively from both of these
  "org.typelevel" %% "munit-cats-effect" % "2.2.1" % Test,
  "org.scalameta" %% "munit-scalacheck"  % "1.3.1" % Test
)

// The root project only aggregates the others, so `sbt test` and `sbt compile` cover them all.
lazy val root = (project in file("."))
  .aggregate(core, pjrt, examples)
  .settings(
    name           := "tensor-algebra-root",
    publish / skip := true
  )

// The library.
lazy val core = (project in file("core"))
  .settings(
    commonSettings,
    name := "tensor-algebra",
    libraryDependencies ++= Seq(
      "org.typelevel" %% "cats-core"   % "2.13.0",
      "org.typelevel" %% "cats-effect" % "3.7.1",
      "co.fs2"        %% "fs2-core"    % "3.16.0"
    ) ++ testDependencies
  )

// The PJRT executor, and its bindings to the PJRT C API through the Foreign Function & Memory
// API. Its tests load the plugin named by the TENSORALG_PJRT_PLUGIN environment variable, and
// are skipped when it isn't set.
lazy val pjrt = (project in file("pjrt"))
  // its tests reuse core's operation suites, generators and reference model
  .dependsOn(core % "compile->compile;test->test")
  .settings(
    commonSettings,
    name := "tensor-algebra-pjrt",
    libraryDependencies ++= testDependencies,
    // Native calls need --enable-native-access, so the tests get their own JVM. It inherits
    // sbt's environment, TENSORALG_PJRT_PLUGIN included.
    Test / fork := true,
    Test / javaOptions += "--enable-native-access=ALL-UNNAMED"
  )

// Programs built on the library's public API: Conway's Game of Life.
lazy val examples = (project in file("examples"))
  // its tests run Life on the PJRT executor too, with pjrt's test fixtures
  .dependsOn(core, pjrt % "compile->compile;test->test")
  .settings(
    commonSettings,
    name := "tensor-algebra-examples",
    libraryDependencies ++= Seq("co.fs2" %% "fs2-io" % "3.16.0") ++ testDependencies,
    publish / skip := true,
    // the big run gets its own JVM, so Ctrl-C stops it cleanly; the PJRT executor's native
    // calls need native access, in runs and in tests
    run / fork := true,
    run / javaOptions += "--enable-native-access=ALL-UNNAMED",
    Test / fork := true,
    Test / javaOptions += "--enable-native-access=ALL-UNNAMED"
  )
