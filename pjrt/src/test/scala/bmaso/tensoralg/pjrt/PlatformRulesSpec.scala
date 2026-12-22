package bmaso.tensoralg.pjrt

import munit.FunSuite

import bmaso.tensoralg.*

/** The platforms' floating-point rules, on cases measured on each platform: here so that a
  * change to the rules is checked without the platform's hardware. */
class PlatformRulesSpec extends FunSuite:

  import ElemKind.{F32, F64}

  private val tpu = PlatformRules.tpu
  private val Inf = Double.PositiveInfinity

  test("the TPU's F64 keeps F32's range: values beyond it are outside its limits"):
    assert(tpu.outOfRange(1e300) && tpu.outOfRange(-1e300) && tpu.outOfRange(1e39))
    assert(tpu.outOfRange(1e-300) && tpu.outOfRange(1e-40))
    assert(!tpu.outOfRange(1.0) && !tpu.outOfRange(0.0) && !tpu.outOfRange(-0.0) && !tpu.outOfRange(3e38))
    assert(!tpu.outOfRange(Inf) && !tpu.outOfRange(Double.NaN) && !tpu.outOfRange(1e300.toFloat))
    assert(!PlatformRules.cpu.outOfRange(1e300) && !PlatformRules.cuda.outOfRange(1e-300))

  test("on the TPU, an F64 result beyond the range must be an infinity of its sign (measured on a v5e)"):
    assert(tpu.agrees(F64, 2.6881171418161356e43, Inf, 0))            // exp(100)
    assert(tpu.agrees(F64, -6.372515321371004e38, -Inf, 0))
    assert(!tpu.agrees(F64, 2.6881171418161356e43, -Inf, 0))
    assert(!tpu.agrees(F64, 2.6881171418161356e43, 2.6881171418161356e43, 0))
    assert(!PlatformRules.cpu.agrees(F64, 2.6881171418161356e43, Inf, 3))

  test("on the TPU, a result below the range may be zero, or kept with less precision"):
    assert(tpu.agrees(F64, 1e-300, 0.0, 0) && tpu.agrees(F64, -1e-300, -0.0, 0))
    assert(tpu.agrees(F64, 1e-40, 9.99994610111476e-41, 0))                 // abs(1e-40), measured
    assert(!tpu.agrees(F64, 1e-300, 1.0, 0) && !tpu.agrees(F64, 1e-40, -1e-40, 0))

  test("on the TPU, F64 results agree within 1e-12 of their size"):
    assert(tpu.agrees(F64, 2.511886431509582e7, 2.5118864315095812e7, 0))  // pow(100, 3.7)
    assert(tpu.agrees(F64, -0.8268795405320025, -0.8268795405320031, 0))   // sin(-1000)
    assert(!tpu.agrees(F64, 2.511886431509582e7, 2.5118865e7, 0))
    assert(tpu.agrees(F32, 0.5f, 0.5f, 1) && !tpu.agrees(F32, 0.5f, Math.nextUp(Math.nextUp(0.5f)), 1))

  test("on the TPU, a formula whose intermediates go beyond F64's range isn't checked"):
    assert(tpu.formulaAgrees(8.498938204219086e73, Inf, 8.498938204219086e73))
    assert(!tpu.formulaAgrees(1.5, 1.6, 2.0))
    assert(!PlatformRules.cpu.formulaAgrees(8.498938204219086e73, Inf, 8.498938204219086e73))

  test("pow is the only operation that mishandles subnormal values, on every platform measured"):
    for rules <- List(PlatformRules.cpu, PlatformRules.cuda, tpu) do
      assert(rules.flushesSubnormals("pow") && !rules.flushesSubnormals("/") && !rules.flushesSubnormals("exp"))

  test("each platform's rules, by its name"):
    assertEquals(PlatformRules.of("tpu"), tpu)
    assertEquals(PlatformRules.of("cuda"), PlatformRules.cuda)
    assert(PlatformRules.of("rocm").flushesSubnormals("+"))

end PlatformRulesSpec
