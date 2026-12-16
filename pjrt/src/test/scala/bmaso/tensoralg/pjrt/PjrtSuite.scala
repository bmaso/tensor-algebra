package bmaso.tensoralg.pjrt

import java.lang.foreign.{Arena, MemorySegment}
import java.lang.foreign.ValueLayout.{JAVA_BYTE, JAVA_DOUBLE, JAVA_FLOAT, JAVA_INT, JAVA_LONG}

import cats.effect.{IO, Resource}
import munit.{AnyFixture, CatsEffectSuite, Location}

/** A suite of tests that need a PJRT plugin: the one named by `TENSORALG_PJRT_PLUGIN`.
  *
  * The plugin is loaded, and one client created, once per suite. When the variable isn't set,
  * each `pjrtTest` is reported as skipped rather than failed, unless `TENSORALG_REQUIRE_PLUGIN`
  * is set, which fails the suite.
  */
abstract class PjrtSuite extends CatsEffectSuite:

  PjrtTesting.failIfRequired()

  private val pjrt = ResourceSuiteLocalFixture("pjrt", PjrtSuite.pluginAndClient)

  override def munitFixtures: Seq[AnyFixture[?]] = List(pjrt)

  /** A test run with the suite's plugin and client, skipped if there is no plugin. */
  def pjrtTest(name: String)(body: (Plugin, Client) => IO[Any])(using Location): Unit =
    test(name):
      val loaded = pjrt()
      assume(loaded.isDefined, s"${Plugin.EnvironmentVariable} is not set")
      val (plugin, client) = loaded.get
      body(plugin, client)

end PjrtSuite

object PjrtSuite:

  val pluginAndClient: Resource[IO, Option[(Plugin, Client)]] =
    sys.env.get(Plugin.EnvironmentVariable).filter(_.trim.nonEmpty) match
      case None => Resource.pure(None)
      case Some(_) =>
        for
          plugin <- Plugin.fromEnvironment[IO]
          client <- plugin.client[IO](ClientOptions.fromEnvironment)
        yield Some((plugin, client))

end PjrtSuite

/** Host memory for tests, in automatic arenas: readable from any thread, freed by the GC. */
object Host:

  def bytes(values: Byte*): MemorySegment     = Arena.ofAuto().allocateFrom(JAVA_BYTE, values*)
  def ints(values: Int*): MemorySegment       = Arena.ofAuto().allocateFrom(JAVA_INT, values*)
  def longs(values: Long*): MemorySegment     = Arena.ofAuto().allocateFrom(JAVA_LONG, values*)
  def floats(values: Float*): MemorySegment   = Arena.ofAuto().allocateFrom(JAVA_FLOAT, values*)
  def doubles(values: Double*): MemorySegment = Arena.ofAuto().allocateFrom(JAVA_DOUBLE, values*)

  /** `size` zeroed bytes. */
  def zeros(size: Long): MemorySegment = Arena.ofAuto().allocate(size, 8)

  /** The bytes of `segment`, for comparing memory exactly, NaNs included. */
  def contents(segment: MemorySegment): List[Byte] = segment.toArray(JAVA_BYTE).toList

end Host

/** StableHLO modules used by the tests. */
object Modules:

  /** Adds two 4-element f32 arrays. */
  val add: String =
    """module @add {
      |  func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
      |    %sum = stablehlo.add %a, %b : tensor<4xf32>
      |    func.return %sum : tensor<4xf32>
      |  }
      |}
      |""".stripMargin

  /** Doubles and negates a 2-element i32 array: two outputs. */
  val doubleAndNegate: String =
    """module @double_and_negate {
      |  func.func @main(%a: tensor<2xi32>) -> (tensor<2xi32>, tensor<2xi32>) {
      |    %doubled = stablehlo.add %a, %a : tensor<2xi32>
      |    %negated = stablehlo.negate %a : tensor<2xi32>
      |    func.return %doubled, %negated : tensor<2xi32>, tensor<2xi32>
      |  }
      |}
      |""".stripMargin

end Modules
