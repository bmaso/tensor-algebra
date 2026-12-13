package bmaso.tensoralg.pjrt

import cats.effect.{IO, Resource}

import bmaso.tensoralg.*

/** Mixed into suites that need a PJRT plugin: ignores the whole suite when
  * `TENSORALG_PJRT_PLUGIN` isn't set. */
trait NeedsPlugin extends munit.FunSuite:
  override def munitIgnore: Boolean = PjrtTesting.noPlugin

object PjrtTesting:

  /** Whether no plugin is configured. */
  val noPlugin: Boolean = sys.env.get(Plugin.EnvironmentVariable).forall(_.trim.isEmpty)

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
