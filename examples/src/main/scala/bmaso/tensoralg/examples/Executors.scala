package bmaso.tensoralg.examples

import cats.effect.{IO, Resource}

import bmaso.tensoralg.*
import bmaso.tensoralg.pjrt.{Lowering, PjrtExecutor}

/** The executor a benchmark's `--executor` and `--lowering` options name, and what its
  * description says about the device it runs on. */
object Executors:

  /** The CPU executor for `cpu`; for `pjrt`, the PJRT executor on the plugin named by
    * `TENSORALG_PJRT_PLUGIN`, lowering as `lowering` names, one of `Lowering.names`, or as
    * its platform's if it's empty. */
  def named(executor: String, lowering: Option[String]): Resource[IO, Executor[IO]] =
    if executor == "pjrt" then PjrtExecutor.fromEnvironmentWith[IO](lowering = lowering.flatMap(Lowering.byName))
    else CpuExecutor.resource[IO]

  /** The device's kind and the lowering in a PJRT executor's description, `PJRT executor
    * (cuda, NVIDIA L4, lowering gpu)`; empty for another executor's. The kind is the
    * platform's name when the device's says no more, as on the CPU plugin. */
  def deviceAndLowering(description: String): (String, String) =
    val inside = description.stripPrefix("PJRT executor (").stripSuffix(")")
    if inside == description then ("", "")
    else
      val parts    = inside.split(", ").toList
      val lowering = parts.lastOption.filter(_.startsWith("lowering ")).map(_.stripPrefix("lowering ")).getOrElse("")
      val kind     = if parts.size >= 3 then parts(1) else parts.headOption.getOrElse("")
      (kind, lowering)

end Executors
