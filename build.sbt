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

lazy val root = (project in file("."))
  .settings(
    name := "tensor-algebra",
    scalacOptions ++= Seq(
      "-deprecation",
      "-feature",
      "-unchecked",
      "-Wunused:all"
    ),
    libraryDependencies ++= Seq(
      "org.typelevel" %% "cats-core"   % "2.13.0",
      "org.typelevel" %% "cats-effect" % "3.7.1",
      "co.fs2"        %% "fs2-core"    % "3.16.0",
      // munit itself comes in transitively from both of these
      "org.typelevel" %% "munit-cats-effect" % "2.2.1" % Test,
      "org.scalameta" %% "munit-scalacheck"  % "1.3.1" % Test
    )
  )
