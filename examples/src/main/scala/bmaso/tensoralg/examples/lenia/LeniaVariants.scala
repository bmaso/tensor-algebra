package bmaso.tensoralg.examples.lenia

import bmaso.tensoralg.*

/** The Lenia example's step taken apart for the harness's lenia entry: each variant changes
  * one thing about a scenario's step, so that its time beside the real step's prices that one
  * thing.
  *
  *  - **The kernel three ways,** on Orbium's rule: `kernel-composite`, the real step, a
  *    `crossCorrelate` that wraps around, a convolution on PJRT and a sum of weighted views on
  *    the CPU executor; `kernel-expanded`, the same loop with its composites expanded, a
  *    translation of the field for every kernel weight, joined and reduced; and
  *    `kernel-windows`, wrapping 25 × 25 windows along `_U` and `_V` and one `map` taking each
  *    window's `dot` with the kernel, as the earlier examples computed their neighbourhoods.
  *  - **Wrapping,** on Orbium's rule: `wrap-wrapped`, the real step; `wrap-filled`, the same
  *    with 0 beyond the edges; and `wrap-unpinned`, the same border as `wrapped` but built by
  *    hand from slices and joins, without the barrier that keeps XLA from folding it into its
  *    readers, then a `crossCorrelate` that fills and a slice back.
  *  - **Several outputs,** on M limus: `limus-one-map`, the real step, one `map` writing all
  *    three channels; and `limus-by-channel`, a `map` for each.
  */
object LeniaVariants:

  /** The variants' names. */
  val names: List[String] = List(
    "kernel-composite", "kernel-expanded", "kernel-windows",
    "wrap-wrapped", "wrap-filled", "wrap-unpinned",
    "limus-one-map", "limus-by-channel"
  )

  /** Each variant's description, for the harness's tables. */
  val descriptions: Map[String, String] = Map(
    "kernel-composite" -> "the kernel by crossCorrelate, the composite",
    "kernel-expanded"  -> "the kernel by crossCorrelate's expansion",
    "kernel-windows"   -> "the kernel by windows and a block's dot",
    "wrap-wrapped"     -> "wrapping, by wrapped's border",
    "wrap-filled"      -> "no wrapping, 0 beyond the edges",
    "wrap-unpinned"    -> "wrapping, by a border without the barrier",
    "limus-one-map"    -> "one map writing three channels",
    "limus-by-channel" -> "a map for each channel"
  )

  /** The scenario a variant runs: `limus-` variants M limus's, the rest Orbium's rule, each on
    * an `n × n` torus from its start. */
  def scenario(variant: String, n: Int): Scenario =
    if variant.startsWith("limus-") then Scenarios.limus(n) else LeniaBench.orbiumRule(n)

  /** The variant's loop for `model`, whose scenario is [[scenario]]'s.
    * @throws IllegalArgumentException if there's no variant called `variant`
    */
  def loop(variant: String, model: LeniaModel): Loop[model.State] = variant match
    case "kernel-composite" | "wrap-wrapped" | "limus-one-map" => model.loop
    case "kernel-expanded"  => model.loop.expandingComposites
    case "kernel-windows"   => stepping(model, s"lenia $variant")(windowsStep(model.scenario))
    case "wrap-filled"      => stepping(model, s"lenia $variant")(singleStep(model.scenario, (a, k) => a.crossCorrelate(k)))
    case "wrap-unpinned"    => stepping(model, s"lenia $variant")(singleStep(model.scenario, unpinned(model.scenario.kernelOf(0))))
    case "limus-by-channel" => stepping(model, s"lenia $variant")(model.nextByChannel)
    case _                  => throw new IllegalArgumentException(s"no variant called $variant")

  private def stepping(model: LeniaModel, name: String)(next: Expr[F32] => Expr[F32]): Loop[model.State] =
    Loop(name)(LeniaModel.state(model.field))((a, step) => (next(a), map(step)(_ + 1)))

  // A one-channel, one-rule step with its weighted sum made by `sum` from the field and the
  // kernel, as LeniaModel's real step does with crossCorrelate(wrap = true).
  private def singleStep(s: Scenario, sum: (Expr[F32], Const[F32]) => Expr[F32]): Expr[F32] => Expr[F32] =
    val rule = s.rules.head
    val k    = rule.kernel.asConst
    a => map(a, sum(a, k))((a, u) => (a + rule.growth(u) * s.dt).max(0.0).min(1.0))

  // Orbium's rule by wrapping windows and a dot with the kernel, laid along the windows' _U, _V.
  private def windowsStep(s: Scenario): Expr[F32] => Expr[F32] =
    val rule = s.rules.head
    val side = rule.kernel.side
    val k    = Const.fromArray[F32](Shape(_U := side, _V := side))(Array.tabulate(side * side)(i => rule.kernel.values(i).toFloat))
    a =>
      val near = a.windows(Shape(_X := side, _Y := side), Map(_X -> _U, _Y -> _V), wrap = true)
      map(near.over(_X, _Y), a)((w, a) => (a + rule.growth(w.dot(k)) * s.dt).max(0.0).min(1.0))

  // The kernel's weighted sum around the torus with the border built by hand: copies of the
  // far edge before each dimension and of the near edge after, joined, with no barrier; then a
  // crossCorrelate that fills, and the input's part sliced back out.
  private def unpinned(kernel: Kernel)(a: Expr[F32], k: Const[F32]): Expr[F32] =
    val r     = kernel.reach
    val sizes = a.shape.entries.collect { case (d, SizeTerm.Fixed(n)) => d -> n }.toMap
    val bordered = List(_X, _Y).foldLeft(a) { (t, d) =>
      val n    = sizes(d)
      val full = t.shape.entries.collect { case (e, SizeTerm.Fixed(m)) => e -> m }.toMap
      def part(from: Long, count: Long) = t.slice(Index(d := from), Shape(full.toList.map((e, m) => e := (if e == d then count else m))*))
      part(n - r, r).join(d, t, part(0, r))
    }
    bordered.crossCorrelate(k).slice(Index(_X := r.toLong, _Y := r.toLong), Shape(_X := sizes(_X), _Y := sizes(_Y)))

end LeniaVariants
