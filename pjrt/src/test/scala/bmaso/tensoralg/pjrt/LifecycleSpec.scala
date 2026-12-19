package bmaso.tensoralg.pjrt

import java.lang.foreign.ValueLayout.JAVA_FLOAT

import cats.effect.IO

import bmaso.tensoralg.ElemKind

/** Acquiring and releasing native handles many times, from many fibers at once. A use after
  * release or a double release would crash the JVM rather than fail a test. */
class LifecycleSpec extends PjrtSuite:

  // An executable runs on the device it was loaded onto, the first, so its inputs go there too.
  pjrtTest("1,000 runs, eight at a time, each acquiring and releasing its own buffers"): (_, client) =>
    val device = client.devices.head
    client.compile[IO](Modules.add).use: add =>
      def once(k: Int): IO[List[Float]] =
        val run =
          for
            a   <- client.toDevice[IO](Host.floats(k.toFloat, 0, 0, 0), ElemKind.F32, Seq(4), device)
            b   <- client.toDevice[IO](Host.floats(1, 2, 3, 4), ElemKind.F32, Seq(4), device)
            out <- add.execute[IO](Seq(a, b))
          yield out
        run.use: outputs =>
          val sum = Host.zeros(16)
          outputs.head.toHost[IO](sum, 1).map(_ => sum.toArray(JAVA_FLOAT).toList)
      for sums <- IO.parTraverseN(8)((1 to 1000).toList)(once)
      yield sums.zip(1 to 1000).foreach((sum, k) => assertEquals(sum, List((k + 1).toFloat, 2f, 3f, 4f)))

  pjrtTest("100 copies of one buffer to the host, waited on all at once"): (_, client) =>
    client.toDevice[IO](Host.ints(1, 2, 3), ElemKind.I32, Seq(3), client.devices.head).use: buffer =>
      def once: IO[List[Byte]] =
        val back = Host.zeros(12)
        buffer.toHost[IO](back, 1).map(_ => Host.contents(back))
      for all <- IO.parTraverseN(100)(List.fill(100)(()))(_ => once)
      yield assert(all.forall(_ == Host.contents(Host.ints(1, 2, 3))))

  pjrtTest("50 compilations, each released"): (_, client) =>
    val compiles = IO.parTraverseN(4)(List.fill(50)(()))(_ => client.compile[IO](Modules.add).use(e => IO(e.numOutputs)))
    compiles.map(counts => assert(counts.forall(_ == 1)))

end LifecycleSpec
