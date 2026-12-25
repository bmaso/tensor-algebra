package bmaso.tensoralg.examples.reaction

import bmaso.tensoralg.*

/** The reaction–diffusion step taken apart, for measuring what its parts cost: the full step,
  * each of its two `map`s alone, and diffusion alone with windows that wrap around or are
  * filled beyond the edges. [[ReactionBench]] times them on coral.
  *
  *  - **`full`:** the scenario's step, [[ReactionModel.loop]].
  *  - **`only-u` and `only-v`:** one field's `map`; the other field passes through unchanged.
  *    Beside `full`, they show whether the two `map`s cost the sum of their parts, as two
  *    separate passes do, or less, as one fused pass does.
  *  - **`diffusion-wrapped` and `diffusion-filled`:** both fields diffusing, without the
  *    reaction, on the torus and with 0 beyond the edges. Between them, they price wrapping.
  *  - **`one-map`:** the full step as one `map` with two results, [[ReactionModel.nextBoth]]:
  *    the same numbers as `full`, in one pass where `full` has two.
  *
  * They're timed from the uniform state `u = 1`, `v = 0`, not from coral's patches: with `u`
  * held fixed, nothing consumes `U`, so `v` grows without bound where it starts above
  * `(F + k)`, until it overflows. A step's cost doesn't depend on the values, as long as none
  * is subnormal, which the uniform state's never are.
  */
object ReactionVariants:

  /** The variants' names, as `--variant` takes them. */
  val names: List[String] = List("full", "only-u", "only-v", "diffusion-wrapped", "diffusion-filled", "one-map")

  /** A line on each variant, for the harness's tables. */
  val descriptions: Map[String, String] = Map(
    "full"              -> "the full step, both maps",
    "only-u"            -> "u's map alone",
    "only-v"            -> "v's map alone",
    "diffusion-wrapped" -> "diffusion alone, wrapping around",
    "diffusion-filled"  -> "diffusion alone, 0 beyond the edges",
    "one-map"           -> "the full step, one map with two results"
  )

  /** The variant called `name` of `model`'s step, as a loop over the model's state.
    * @throws IllegalArgumentException if there is no such variant
    */
  def loop(name: String, model: ReactionModel): Loop[model.State] =
    if name == "full" then model.loop
    else
      Loop(s"reaction ${model.scenario.name} $name")(ReactionModel.state(model.grid)) { (u, v, step) =>
        val (nu, nv) = name match
          case "only-u"            => (model.nextU(u, v), v)
          case "only-v"            => (u, model.nextV(u, v))
          case "diffusion-wrapped" => (model.nextU(u, v, react = false), model.nextV(u, v, react = false))
          case "diffusion-filled"  => (model.nextU(u, v, wrap = false, react = false), model.nextV(u, v, wrap = false, react = false))
          case "one-map"           => model.nextBoth(u, v)
          case _                   => throw new IllegalArgumentException(s"no variant called $name; there are ${names.mkString(", ")}")
        (nu, nv, map(step)(_ + 1))
      }

  /** Bytes a step of the variant reads and writes per cell, nominally: each field it updates
    * read and written, and the other read, 4 bytes each. */
  def nominalBytesPerCell(name: String): Int = name match
    case "only-u" | "only-v" => 12
    case _                   => 16

end ReactionVariants
