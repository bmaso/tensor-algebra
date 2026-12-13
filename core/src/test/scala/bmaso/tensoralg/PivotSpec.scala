package bmaso.tensoralg

import cats.effect.IO

/** The pivot tests on the CPU executor, with views and with views materialized. */
class PivotSpec extends PivotSuite(CpuExecutor.resource[IO], bothWays = true)
