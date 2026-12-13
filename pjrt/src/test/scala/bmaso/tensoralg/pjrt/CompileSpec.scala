package bmaso.tensoralg.pjrt

import cats.effect.IO

class CompileSpec extends PjrtSuite:

  pjrtTest("a module adding two arrays compiles, with one output"): (_, client) =>
    client.compile[IO](Modules.add).use(e => IO(assertEquals(e.numOutputs, 1)))

  pjrtTest("a module with two results has two outputs"): (_, client) =>
    client.compile[IO](Modules.doubleAndNegate).use(e => IO(assertEquals(e.numOutputs, 2)))

  pjrtTest("text that isn't StableHLO is reported with the plugin's message"): (_, client) =>
    interceptIO[PjrtException](client.compile[IO]("this is not a module").use_).map: e =>
      assertEquals(e.function, "PJRT_Client_Compile")
      assertNotEquals(e.code, ErrorCode.Ok) // the CPU plugin reports parse errors as Unknown
      assert(e.detail.nonEmpty)

end CompileSpec
