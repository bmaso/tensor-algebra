package bmaso.tensoralg.examples.life

import bmaso.tensoralg.*
import cats.effect.{IO, Resource}

/** Life with the grid kept on the device: each generation's output is the next one's input,
  * and the previous grid is released, as a GPU or TPU run would do it. */

/** Life tests every executor must pass. */
abstract class LifeOnDeviceSuite(executor: Resource[IO, Executor[IO]], cpu: Boolean = false)
    extends LifeTesting(executor, cpu):

  private val width  = 64
  private val height = 64
  private val start  = Grid.place(width, height, (Pattern.Glider, 1, 1), (Pattern.RPentomino, 30, 30))

  // Generations 0, 10, …, 100, computed on the device and copied back every tenth generation.
  private def onDevice: IO[List[List[Byte]]] =
    lifeExecutor.use { ex =>
      val shape = Shape(_X := width, _Y := height)
      ex.compile(Life.program, Sizing(Life.Width := width, Life.Height := height)).flatMap { compiled =>
        def snapshot(d: DeviceTensor[U8]): IO[List[Byte]] = ex.toHost(d).use(t => IO(t.toBytes.toList))

        def loop(current: DeviceTensor[U8], release: IO[Unit], generation: Int, acc: List[List[Byte]]): IO[List[List[Byte]]] =
          if generation == 100 then release.map(_ => acc.reverse)
          else
            compiled.runOnDevice(current).allocated.flatMap { (next, releaseNext) =>
              val n = generation + 1
              release *>
                (if n % 10 == 0 then snapshot(next).map(_ :: acc) else IO.pure(acc))
                  .flatMap(loop(next, releaseNext, n, _))
            }

        HostTensor.fromBytes[IO](shape)(start).use { host =>
          ex.toDevice(host).allocated.flatMap { (grid, release) =>
            loop(grid, release, 0, List(start.toList))
          }
        }
      }
    }

  test("100 generations on the device match 100 generations on the host"):
    for
      device <- onDevice
      host   <- snapshots(width, height, start, every = 10).take(11).compile.toList
    yield
      assertEquals(device.size, 11)
      assertEquals(device, host.map(_.cells.toList))
      assertEquals(device.last, LifeReference.run(width, height, start, 100).last.toList)

end LifeOnDeviceSuite

/** On the CPU executor. */
class LifeOnDeviceSpec extends LifeOnDeviceSuite(CpuExecutor.resource[IO], cpu = true)

