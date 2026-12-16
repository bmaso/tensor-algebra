package bmaso.tensoralg.pjrt

import cats.effect.IO

class ClientSpec extends PjrtSuite:

  pjrtTest("a client reports its platform"): (_, client) =>
    IO(assert(client.platformName.nonEmpty))

  pjrtTest("a client has devices, with distinct ids and a kind each"): (_, client) =>
    IO:
      assert(client.devices.nonEmpty)
      assertEquals(client.devices.map(_.id).distinct.size, client.devices.size)
      assert(client.devices.forall(_.kind.nonEmpty), client.devices.map(_.kind).toString)

  pjrtTest("a second client can be created and released alongside the first"): (plugin, client) =>
    plugin.client[IO](ClientOptions.fromEnvironment).use(other => IO(assertEquals(other.platformName, client.platformName)))

end ClientSpec
