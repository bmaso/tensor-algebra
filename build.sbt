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

// The root project only aggregates the others, so `sbt test` and `sbt compile` cover both.
lazy val root = (project in file("."))
  .aggregate(core, examples)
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

// Programs built on the library's public API: Conway's Game of Life.
lazy val examples = (project in file("examples"))
  .dependsOn(core)
  .settings(
    commonSettings,
    name := "tensor-algebra-examples",
    libraryDependencies ++= Seq("co.fs2" %% "fs2-io" % "3.16.0") ++ testDependencies,
    publish / skip := true,
    // the big run gets its own JVM, so Ctrl-C stops it cleanly
    run / fork := true
  )
