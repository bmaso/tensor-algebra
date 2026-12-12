package bmaso.tensoralg.pjrt

import java.lang.foreign.ValueLayout.{JAVA_FLOAT, JAVA_INT}

import cats.effect.IO

import bmaso.tensoralg.ElemKind

class ExecuteSpec extends PjrtSuite:

  pjrtTest("adding [1, 2, 3, 4] and [10, 20, 30, 40] gives [11, 22, 33, 44]"): (_, client) =>
    val device = client.devices.head
    val run =
      for
        add <- client.compile[IO](Modules.add)
        a   <- client.toDevice[IO](Host.floats(1, 2, 3, 4), ElemKind.F32, Seq(4), device)
        b   <- client.toDevice[IO](Host.floats(10, 20, 30, 40), ElemKind.F32, Seq(4), device)
        out <- add.execute[IO](Seq(a, b))
      yield out
    run.use: outputs =>
      val sum = Host.zeros(16)
      outputs.head.toHost[IO](sum).map(_ => assertEquals(sum.toArray(JAVA_FLOAT).toList, List(11f, 22f, 33f, 44f)))

  pjrtTest("a module with two results returns both, in order"): (_, client) =>
    val run =
      for
        exe <- client.compile[IO](Modules.doubleAndNegate)
        a   <- client.toDevice[IO](Host.ints(3, -5), ElemKind.I32, Seq(2), client.devices.head)
        out <- exe.execute[IO](Seq(a))
      yield out
    run.use: outputs =>
      val doubled = Host.zeros(8)
      val negated = Host.zeros(8)
      for
        _ <- outputs(0).toHost[IO](doubled)
        _ <- outputs(1).toHost[IO](negated)
      yield
        assertEquals(outputs.size, 2)
        assertEquals(doubled.toArray(JAVA_INT).toList, List(6, -10))
        assertEquals(negated.toArray(JAVA_INT).toList, List(-3, 5))

  pjrtTest("the wrong number of arguments is reported by the plugin"): (_, client) =>
    val run =
      for
        add <- client.compile[IO](Modules.add)
        a   <- client.toDevice[IO](Host.floats(1, 2, 3, 4), ElemKind.F32, Seq(4), client.devices.head)
        out <- add.execute[IO](Seq(a))
      yield out
    interceptIO[PjrtException](run.use_).map(e => assertEquals(e.function, "PJRT_LoadedExecutable_Execute"))

end ExecuteSpec
