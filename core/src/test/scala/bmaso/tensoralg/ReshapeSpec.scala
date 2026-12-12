package bmaso.tensoralg

import cats.effect.IO

/** The reshape tests on the CPU executor, with views and with views materialized. */
class ReshapeSpec extends ReshapeSuite(CpuExecutor.resource[IO], bothWays = true)
