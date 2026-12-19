package bmaso.tensoralg.pjrt

import bmaso.tensoralg.*

/** Each platform's floating-point rules: the ulp bounds measured by [[PjrtUlpSpec]] over its
  * sweeps, a little above the worst case found, and the operations that don't handle subnormal
  * values. The guide's "Differences between platforms" gives the same figures. */
object PlatformRules:

  import ElemKind.{F32, F64}

  /** A bound for each function and element type. */
  private def table(entries: ((String, ElemKind), Int)*): Map[(String, ElemKind), Int] = entries.toMap

  /** XLA's CPU plugin. Worst cases measured on Linux x86-64: 0 ulps for every F32 function,
    * 1 for exp, log, sin, cos and pow in F64, 0 for tanh; on macOS on Apple silicon (M3 Max),
    * the same except 1 for pow in F32 and 2 for tanh in F64. `pow` doesn't handle subnormal
    * arguments. */
  val cpu: FloatRules = FloatRules(
    bounds = table(
      ("exp", F32) -> 2, ("log", F32) -> 2, ("sin", F32) -> 2, ("cos", F32) -> 2, ("tanh", F32) -> 2, ("pow", F32) -> 2,
      ("exp", F64) -> 3, ("log", F64) -> 3, ("sin", F64) -> 3, ("cos", F64) -> 3, ("tanh", F64) -> 3, ("pow", F64) -> 3
    ),
    defaultBound = 64,
    flushes = Set("pow"),
    exactF64 = true,
    f32Tolerance = 1e-5,
    f64Tolerance = 1e-12
  )

  /** JAX's CUDA plugin. Worst cases measured on an NVIDIA L4: 0 ulps for every F32 function,
    * 1 for exp, log, sin, cos and pow in F64, 0 for tanh. Subnormal values haven't been checked
    * on a GPU yet, so results with subnormal arguments aren't. */
  val cuda: FloatRules = FloatRules(
    bounds = table(
      ("exp", F32) -> 1, ("log", F32) -> 1, ("sin", F32) -> 1, ("cos", F32) -> 1, ("tanh", F32) -> 1, ("pow", F32) -> 1,
      ("exp", F64) -> 2, ("log", F64) -> 2, ("sin", F64) -> 2, ("cos", F64) -> 2, ("tanh", F64) -> 2, ("pow", F64) -> 2
    ),
    defaultBound = 64,
    flushes = Set("*"),
    exactF64 = true,
    f32Tolerance = 1e-5,
    f64Tolerance = 1e-12
  )

  /** A platform whose bounds haven't been measured yet: generous, and the measurements print. */
  def unmeasured(exactF64: Boolean): FloatRules =
    FloatRules(Map.empty, defaultBound = 64, flushes = Set("*"), exactF64 = exactF64, f32Tolerance = 1e-5, f64Tolerance = 1e-11)

  def of(platform: String): FloatRules = platform match
    case "cpu"  => cpu
    case "cuda" => cuda
    case "tpu" => unmeasured(exactF64 = false)
    case _     => unmeasured(exactF64 = true)

end PlatformRules
