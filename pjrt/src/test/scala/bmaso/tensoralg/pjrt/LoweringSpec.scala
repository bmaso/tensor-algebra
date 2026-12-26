package bmaso.tensoralg.pjrt

import munit.FunSuite

/** Choosing a lowering for a platform, and naming it. These tests need no plugin. */
class LoweringSpec extends FunSuite:

  test("each platform's lowering: gpu for CUDA and ROCm, tpu for TPUs, cpu for the CPU plugin and any other"):
    assertEquals(Lowering.forPlatform("cpu"), Lowering.cpu)
    assertEquals(Lowering.forPlatform("cuda"), Lowering.gpu)
    assertEquals(Lowering.forPlatform("ROCm"), Lowering.gpu)
    assertEquals(Lowering.forPlatform("tpu"), Lowering.tpu)
    assertEquals(Lowering.forPlatform("metal"), Lowering.cpu)

  test("gpu's wrapped border has no barrier; cpu's and tpu's has, and they lower the rest alike"):
    assert(Lowering.cpu.wrappedBarrier)
    assert(!Lowering.gpu.wrappedBarrier)
    assert(Lowering.tpu.wrappedBarrier)
    assertEquals(Lowering.gpu.copy(wrappedBarrier = true), Lowering.cpu)
    assertEquals(Lowering.cpu.correlation, Lowering.Correlation.Convolution)
    assertEquals(Lowering.cpu.precision, Lowering.Precision.Highest)

  test("a lowering is named for its platform, or by its fields when it is none of them"):
    assertEquals(Lowering.gpu.toString, "gpu")
    assertEquals(Lowering.cpu.toString, "cpu")
    assertEquals(Lowering.describe(Lowering.tpu, "tpu"), "tpu")
    assertEquals(Lowering.describe(Lowering.gpu, "cuda"), "gpu")
    assertEquals(Lowering.describe(Lowering.gpu, "cpu"), "gpu")
    assertEquals(Lowering.describe(Lowering.cpu, "cuda"), "cpu")

  test("choosing a device by id or by kind"):
    val l4 = PjrtDevice(1, "NVIDIA L4", "cuda")
    assert(PjrtDevice.withId(1)(l4))
    assert(!PjrtDevice.withId(0)(l4))
    assert(PjrtDevice.ofKind("l4")(l4))
    assert(!PjrtDevice.ofKind("5070")(l4))
    assertEquals(l4.toString, "device 1 (NVIDIA L4)")

end LoweringSpec
