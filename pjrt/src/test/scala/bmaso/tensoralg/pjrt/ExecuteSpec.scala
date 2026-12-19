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
      outputs.head.toHost[IO](sum, 1).map(_ => assertEquals(sum.toArray(JAVA_FLOAT).toList, List(11f, 22f, 33f, 44f)))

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
        _ <- outputs(0).toHost[IO](doubled, 1)
        _ <- outputs(1).toHost[IO](negated, 1)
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

  pjrtTest("a transposed result comes back in row-major order, whatever order the device keeps it in"): (_, client) =>
    // [2, 3, 4] to [4, 3, 2]: a device such as a TPU can transpose by choosing the result's
    // memory order rather than moving elements, so this is copied back with an explicit layout
    val module =
      """module {
        |  func.func @main(%arg0: tensor<2x3x4xi32>) -> (tensor<4x3x2xi32>) {
        |    %0 = "stablehlo.transpose"(%arg0) {permutation = array<i64: 2, 1, 0>} : (tensor<2x3x4xi32>) -> tensor<4x3x2xi32>
        |    func.return %0 : tensor<4x3x2xi32>
        |  }
        |}
        |""".stripMargin
    val input = (0 until 24).toArray
    val run =
      for
        exe <- client.compile[IO](module)
        a   <- client.toDevice[IO](Host.ints(input*), ElemKind.I32, Seq(2, 3, 4), client.devices.head)
        out <- exe.execute[IO](Seq(a))
      yield out
    run.use: outputs =>
      val back = Host.zeros(24 * 4)
      outputs.head.toHost[IO](back, 3).map: _ =>
        // element [i, j, k] of the result is element [k, j, i] of the input, row-major
        val expected = for i <- 0 until 4; j <- 0 until 3; k <- 0 until 2 yield input(k * 12 + j * 4 + i)
        assertEquals(back.toArray(JAVA_INT).toList, expected.toList)

end ExecuteSpec
