ThisBuild / version      := "0.1.0-SNAPSHOT"
ThisBuild / scalaVersion := "3.3.9"
ThisBuild / organization := "bmaso"

lazy val root = (project in file("."))
  .settings(
    name := "tensor-algebra",
    libraryDependencies ++= Seq(
      "org.typelevel" %% "cats-core"   % "2.13.0",
      "org.typelevel" %% "cats-effect" % "3.7.1",
      "co.fs2"        %% "fs2-core"    % "3.16.0"
    )
  )
