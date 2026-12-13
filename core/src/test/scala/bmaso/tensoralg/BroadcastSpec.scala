package bmaso.tensoralg

import cats.effect.IO

/** The broadcast tests on the CPU executor, with views and with views materialized. */
class BroadcastSpec extends BroadcastSuite(CpuExecutor.resource[IO], bothWays = true)
