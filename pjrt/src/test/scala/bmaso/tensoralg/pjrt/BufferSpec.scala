package bmaso.tensoralg.pjrt

import java.lang.foreign.MemorySegment

import cats.effect.IO
import cats.syntax.all.*

import bmaso.tensoralg.ElemKind

class BufferSpec extends PjrtSuite:

  // Copies `data` to the first device and back, returning what came back.
  private def roundTrip(client: Client, data: MemorySegment, kind: ElemKind, dims: Long*): IO[MemorySegment] =
    client.toDevice[IO](data, kind, dims, client.devices.head).use: buffer =>
      val back = Host.zeros(data.byteSize)
      buffer.toHost[IO](back, dims.size).as(back)

  private val cases: List[(ElemKind, MemorySegment)] = List(
    ElemKind.U8  -> Host.bytes(0, 1, 127, -128, -1),
    ElemKind.I32 -> Host.ints(Int.MinValue, -1, 0, 1, Int.MaxValue),
    ElemKind.I64 -> Host.longs(Long.MinValue, -1L, 0L, 1L, Long.MaxValue),
    ElemKind.F32 -> Host.floats(Float.NaN, Float.NegativeInfinity, -0.0f, Float.MinPositiveValue, Float.MaxValue),
    ElemKind.F64 -> Host.doubles(Double.NaN, Double.PositiveInfinity, -0.0, Double.MinPositiveValue, -1.5)
  )

  cases.foreach: (kind, data) =>
    pjrtTest(s"${kind.name} elements survive a round trip, bit for bit"): (_, client) =>
      if kind == ElemKind.F64 && !PjrtTesting.exactF64 then
        // emulated F64 (a TPU): float32's range, and close but not bit for bit
        val values = List(Double.NaN, Double.PositiveInfinity, 0.0, 3.0e30, -1.5)
        val inRange = Host.doubles(values*)
        roundTrip(client, inRange, kind, 5).map { back =>
          val got = back.toArray(java.lang.foreign.ValueLayout.JAVA_DOUBLE).toList
          assert(bmaso.tensoralg.OperationTesting.close(got, values), got)
        }
      else roundTrip(client, data, kind, 5).map(back => assertEquals(Host.contents(back), Host.contents(data)))

  pjrtTest("a two-dimensional array survives a round trip"): (_, client) =>
    val data = Host.ints(0, 1, 2, 3, 4, 5)
    roundTrip(client, data, ElemKind.I32, 2, 3).map(back => assertEquals(Host.contents(back), Host.contents(data)))

  pjrtTest("a buffer reports its size in bytes"): (_, client) =>
    client.toDevice[IO](Host.doubles(1, 2, 3), ElemKind.F64, Seq(3), client.devices.head).use: buffer =>
      buffer.byteSize[IO](1).map(assertEquals(_, 24L))

  pjrtTest("data of the wrong size for its dimensions is rejected"): (_, client) =>
    interceptMessageIO[IllegalArgumentException](
      "i32 data of dimensions [4] needs 16 bytes, but there are 12"
    )(client.toDevice[IO](Host.ints(1, 2, 3), ElemKind.I32, Seq(4), client.devices.head).use_)

  pjrtTest("a destination of the wrong size is rejected"): (_, client) =>
    client.toDevice[IO](Host.ints(1, 2, 3), ElemKind.I32, Seq(3), client.devices.head).use: buffer =>
      interceptMessageIO[IllegalArgumentException]("the buffer has 12 bytes, but its destination has 8")(
        buffer.toHost[IO](Host.zeros(8), 1)
      )

  pjrtTest("heap memory is rejected"): (_, client) =>
    interceptIO[IllegalArgumentException](
      client.toDevice[IO](MemorySegment.ofArray(Array(1, 2)), ElemKind.I32, Seq(2), client.devices.head).use_
    ).void

  pjrtTest("copies to every device work"): (_, client) =>
    client.devices.traverse_ { device =>
      client.toDevice[IO](Host.ints(7, 8), ElemKind.I32, Seq(2), device).use: buffer =>
        val back = Host.zeros(8)
        buffer.toHost[IO](back, 1).map(_ => assertEquals(Host.contents(back), Host.contents(Host.ints(7, 8))))
    }

end BufferSpec
