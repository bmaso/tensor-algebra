package bmaso.tensoralg.pjrt

import cats.effect.{IO, Resource}

import bmaso.tensoralg.*

/** Mixed into suites that need a PJRT plugin: ignores the whole suite when
  * `TENSORALG_PJRT_PLUGIN` isn't set, unless `TENSORALG_REQUIRE_PLUGIN` is, which fails it. */
trait NeedsPlugin extends munit.FunSuite:
  PjrtTesting.failIfRequired()
  override def munitIgnore: Boolean = PjrtTesting.noPlugin

object PjrtTesting:

  /** The environment variable that, when set (as in CI), makes a missing plugin an error
    * rather than a reason to skip the PJRT suites. */
  val RequireVariable = "TENSORALG_REQUIRE_PLUGIN"

  /** Whether no plugin is configured. */
  val noPlugin: Boolean = sys.env.get(Plugin.EnvironmentVariable).forall(_.trim.isEmpty)

  /** The problem, if any, with the plugin variable's value `plugin` when the require
    * variable's value is `require`. */
  def missing(plugin: Option[String], require: Option[String]): Option[String] =
    if plugin.forall(_.trim.isEmpty) && require.exists(_.trim.nonEmpty) then
      Some(s"$RequireVariable is set, but ${Plugin.EnvironmentVariable} isn't: the PJRT suites can't run")
    else None

  /** Throws, failing the suite being built, if a plugin is required but not configured. */
  def failIfRequired(): Unit =
    missing(sys.env.get(Plugin.EnvironmentVariable), sys.env.get(RequireVariable))
      .foreach(message => throw new IllegalStateException(message))

  /** A PJRT executor on the configured plugin. */
  def executor: Resource[IO, Executor[IO]] = PjrtExecutor.fromEnvironment[IO]

end PjrtTesting

// The operation suites every executor passes, on the PJRT executor.

class PjrtSliceSpec        extends SliceSuite(PjrtTesting.executor) with NeedsPlugin
class PjrtBroadcastSpec    extends BroadcastSuite(PjrtTesting.executor) with NeedsPlugin
class PjrtReshapeSpec      extends ReshapeSuite(PjrtTesting.executor) with NeedsPlugin
class PjrtPivotSpec        extends PivotSuite(PjrtTesting.executor) with NeedsPlugin
class PjrtJoinSpec         extends JoinSuite(PjrtTesting.executor) with NeedsPlugin
class PjrtDeviceTensorSpec extends DeviceTensorSuite(PjrtTesting.executor) with NeedsPlugin
class PjrtTranslateSpec      extends TranslateSuite(PjrtTesting.executor) with NeedsPlugin
class PjrtReduceSpec         extends ReduceSuite(PjrtTesting.executor) with NeedsPlugin
class PjrtCastSpec           extends CastSuite(PjrtTesting.executor) with NeedsPlugin
class PjrtGatherSpec         extends GatherSuite(PjrtTesting.executor) with NeedsPlugin
class PjrtMatmulSpec         extends MatmulSuite(PjrtTesting.executor) with NeedsPlugin
class PjrtCrossCorrelateSpec extends CrossCorrelateSuite(PjrtTesting.executor) with NeedsPlugin
class PjrtCompareSpec        extends CompareSuite(PjrtTesting.executor) with NeedsPlugin
class PjrtSelectSpec         extends SelectSuite(PjrtTesting.executor) with NeedsPlugin
class PjrtWindowSpec         extends WindowSuite(PjrtTesting.executor) with NeedsPlugin
class PjrtLoopSpec           extends LoopSuite(PjrtTesting.executor) with NeedsPlugin
