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

  /** A PJRT executor on the configured plugin, lowering with `lowering` whatever the platform,
    * to test every lowering on any device. */
  def executor(lowering: Lowering): Resource[IO, Executor[IO]] = PjrtExecutor.fromEnvironmentWith[IO](lowering = Some(lowering))

  /** The configured plugin's platform, from its file's name: `tpu` for libtpu, `cuda` for a CUDA
    * plugin, `cpu` otherwise, and empty with no plugin. Worked out without opening a client: a
    * TPU allows only one at a time, and the tests open plenty of their own. */
  lazy val platform: String =
    platformOf(sys.env.get(Plugin.EnvironmentVariable).map(_.trim).filter(_.nonEmpty))

  /** The platform of the plugin at `path`, from its file's name (see [[platform]]). */
  def platformOf(path: Option[String]): String =
    path.fold("") { p =>
      val name = java.nio.file.Path.of(p).getFileName.toString.toLowerCase
      if name.contains("libtpu") then "tpu" else if name.contains("cuda") then "cuda" else "cpu"
    }

  /** Whether the platform computes `F64` as IEEE 754 doubles. A TPU emulates `F64` with pairs
    * of float32s: float32's range, about 48 bits of precision, and not IEEE 754's rules for NaN
    * and -0.0 (see the guide's "Differences between platforms"). */
  lazy val exactF64: Boolean = platform != "tpu"

  /** How this platform's floating-point results compare with the reference: the ulp bounds
    * measured by [[PjrtUlpSpec]] (see the guide's "Differences between platforms"). */
  lazy val rules: FloatRules = PlatformRules.of(platform)

end PjrtTesting

// The operation suites every executor passes, on the PJRT executor.

class PjrtSliceSpec        extends SliceSuite(PjrtTesting.executor) with NeedsPlugin
class PjrtBroadcastSpec    extends BroadcastSuite(PjrtTesting.executor) with NeedsPlugin
class PjrtReshapeSpec      extends ReshapeSuite(PjrtTesting.executor) with NeedsPlugin
class PjrtPivotSpec        extends PivotSuite(PjrtTesting.executor) with NeedsPlugin
class PjrtJoinSpec         extends JoinSuite(PjrtTesting.executor) with NeedsPlugin
class PjrtDeviceTensorSpec extends DeviceTensorSuite(PjrtTesting.executor, exactF64 = PjrtTesting.exactF64) with NeedsPlugin
class PjrtTranslateSpec      extends TranslateSuite(PjrtTesting.executor) with NeedsPlugin
class PjrtReduceSpec         extends ReduceSuite(PjrtTesting.executor) with NeedsPlugin
class PjrtCastSpec           extends CastSuite(PjrtTesting.executor, exactF64 = PjrtTesting.exactF64) with NeedsPlugin
class PjrtGatherSpec         extends GatherSuite(PjrtTesting.executor) with NeedsPlugin
class PjrtMatmulSpec         extends MatmulSuite(PjrtTesting.executor) with NeedsPlugin
class PjrtCrossCorrelateSpec
    extends CrossCorrelateSuite(PjrtTesting.executor, exactFloats = false, sampled = PjrtTesting.platform == "tpu") with NeedsPlugin:
  override val munitIOTimeout = scala.concurrent.duration.Duration(10, "min")
class PjrtCompareSpec        extends CompareSuite(PjrtTesting.executor, exactF64 = PjrtTesting.exactF64) with NeedsPlugin
class PjrtSelectSpec         extends SelectSuite(PjrtTesting.executor) with NeedsPlugin
class PjrtWindowSpec         extends WindowSuite(PjrtTesting.executor) with NeedsPlugin
class PjrtLoopSpec           extends LoopSuite(PjrtTesting.executor) with NeedsPlugin
class PjrtMapSpec            extends MapSuite(PjrtTesting.executor, rules = PjrtTesting.rules) with NeedsPlugin
// These compile dozens of programs in one test, which takes minutes on a TPU.
class PjrtBlocksSpec extends BlocksSuite(PjrtTesting.executor) with NeedsPlugin:
  override val munitIOTimeout = scala.concurrent.duration.Duration(10, "min")
class PjrtCompositesSpec extends CompositesSuite(PjrtTesting.executor) with NeedsPlugin:
  override val munitIOTimeout = scala.concurrent.duration.Duration(10, "min")

// Every lowering on whatever device the plugin drives: here, gpu's, whose wrapped borders have no barrier.
class PjrtGpuLoweringCompositesSpec extends CompositesSuite(PjrtTesting.executor(Lowering.gpu)) with NeedsPlugin:
  override val munitIOTimeout = scala.concurrent.duration.Duration(10, "min")
class PjrtGpuLoweringCrossCorrelateSpec
    extends CrossCorrelateSuite(PjrtTesting.executor(Lowering.gpu), exactFloats = false, sampled = PjrtTesting.platform == "tpu")
    with NeedsPlugin:
  override val munitIOTimeout = scala.concurrent.duration.Duration(10, "min")
