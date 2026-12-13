package bmaso.tensoralg.pjrt

import munit.FunSuite

class CompileOptionsSpec extends FunSuite:

  private def hex(bytes: Array[Byte]): String = bytes.map(b => f"${b & 0xff}%02x").mkString(" ")

  test("the default options encode one replica, one partition and any device"):
    // executable_build_options { device_ordinal: -1, num_replicas: 1, num_partitions: 1 },
    // the encoding the PJRT spike's plugin accepted
    assertEquals(hex(CompileOptions().encode), "1a 0f 08 ff ff ff ff ff ff ff ff ff 01 20 01 28 01")

  test("other values change only their fields, and the nested message's length"):
    assertEquals(hex(CompileOptions(numReplicas = 2, deviceOrdinal = 3).encode), "1a 06 08 03 20 02 28 01")

  test("varints take as many bytes as they need, ten for a negative number"):
    assertEquals(hex(Protobuf.varint(0)), "00")
    assertEquals(hex(Protobuf.varint(127)), "7f")
    assertEquals(hex(Protobuf.varint(128)), "80 01")
    assertEquals(hex(Protobuf.varint(300)), "ac 02")
    assertEquals(Protobuf.varint(-1).length, 10)

end CompileOptionsSpec
