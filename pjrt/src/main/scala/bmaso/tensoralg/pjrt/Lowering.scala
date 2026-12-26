package bmaso.tensoralg.pjrt

/** How the PJRT executor lowers programs to StableHLO, where the best choice depends on the
  * device. XLA, behind each plugin, optimizes the StableHLO it is given for its own hardware,
  * but it can't undo a choice made in the StableHLO itself, such as a barrier against fusion;
  * these are those choices.
  *
  * The executor picks one from its device's platform with [[Lowering.forPlatform]], unless
  * one is given when the executor is built. Any of them runs correctly on any device: they
  * differ only in speed.
  *
  * @param wrappedBarrier whether a wrapped border, built by `wrapped` or inside a `crossCorrelate`
  *   that wraps around, is held behind an `optimization_barrier`. On XLA's CPU plugin and on
  *   TPUs the barrier keeps the border built once (3c.1); on GPUs it keeps XLA from fusing the
  *   border into the `map`s that read it, and costs reaction–diffusion's step 43% to 46% (3c.6)
  * @param correlation how a floating-point `crossCorrelate` is computed
  * @param precision   the precision of a `convolution`'s operands
  */
final case class Lowering(
    wrappedBarrier: Boolean,
    correlation: Lowering.Correlation,
    precision: Lowering.Precision
):

  /** The name of the platform's lowering this is, such as `gpu`, or its fields. */
  override def toString: String =
    Lowering.named.collectFirst { case (name, l) if l == this => name }.getOrElse(
      s"Lowering(wrappedBarrier = $wrappedBarrier, correlation = $correlation, precision = $precision)"
    )

end Lowering

object Lowering:

  /** How a floating-point `crossCorrelate` is computed. */
  enum Correlation:
    /** As StableHLO's `convolution`. */
    case Convolution

  /** The precision of a `convolution`'s operands, StableHLO's `precision_config`. */
  enum Precision:
    /** Full precision: on a TPU, several passes of its bfloat16 units. */
    case Highest

  /** For XLA's CPU plugin. */
  val cpu: Lowering = Lowering(wrappedBarrier = true, Correlation.Convolution, Precision.Highest)

  /** For GPUs: wrapped borders without a barrier, which GPUs fuse into their readers. */
  val gpu: Lowering = cpu.copy(wrappedBarrier = false)

  /** For TPUs: for now, the CPU plugin's. */
  val tpu: Lowering = cpu

  // In this order, so that a lowering equal to two of them is named for the first: `tpu` is `cpu`'s.
  private val named = List("cpu" -> cpu, "gpu" -> gpu, "tpu" -> tpu)

  /** The platforms' lowerings' names: `cpu`, `gpu` and `tpu`. */
  val names: List[String] = named.map(_._1)

  /** The platform's lowering called `name`, one of [[names]]. */
  def byName(name: String): Option[Lowering] = named.collectFirst { case (n, l) if n == name => l }

  /** The lowering for a PJRT plugin's platform, as the plugin names it: `gpu` for `cuda` and
    * `rocm`, `tpu` for `tpu`, and `cpu` for `cpu` and any other, since it's what every device
    * ran before lowerings were chosen. */
  def forPlatform(platform: String): Lowering = forPlatformNamed(platform)._2

  /** `lowering`'s name on `platform`: the platform's own name for it when it is the platform's
    * lowering, so `tpu` on a TPU though it equals `cpu`, and otherwise its `toString`. */
  private[pjrt] def describe(lowering: Lowering, platform: String): String =
    val (name, own) = forPlatformNamed(platform)
    if lowering == own then name else lowering.toString

  private def forPlatformNamed(platform: String): (String, Lowering) = platform.toLowerCase match
    case "cuda" | "rocm" | "gpu" => ("gpu", gpu)
    case "tpu"                   => ("tpu", tpu)
    case _                       => ("cpu", cpu)

end Lowering
