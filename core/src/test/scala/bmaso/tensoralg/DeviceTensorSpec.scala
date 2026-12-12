package bmaso.tensoralg

import cats.effect.IO

/** The device tensor tests on the CPU executor. */
class DeviceTensorSpec extends DeviceTensorSuite(CpuExecutor.resource[IO])
