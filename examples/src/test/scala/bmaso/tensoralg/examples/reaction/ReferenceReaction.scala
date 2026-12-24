package bmaso.tensoralg.examples.reaction

import bmaso.tensoralg.examples.Laplacian

/** Reaction–diffusion computed plainly in `Double`: the model the tensor programs are checked
  * against. The same scheme as [[ReactionModel]], forward Euler with the 9-point Laplacian on a
  * torus, written the obvious way, cell by cell, with each reaction's formulas written again. */
object ReferenceReaction:

  /** The rates of change of `u` and `v` at the cell `(x, y)`, apart from diffusion. */
  def rates(reaction: Reaction, u: Double, v: Double, x: Int, y: Int): (Double, Double) = reaction match
    case Reaction.Inert => (0.0, 0.0)
    case Reaction.GrayScott(feed, kill) =>
      val (f, k) = (feed.at(x, y), kill.at(x, y))
      val uvv    = u * v * v
      (-uvv + f * (1 - u), uvv - (f + k) * v)
    case Reaction.PredatorPrey(kappa, h, m) =>
      val eaten = u * v / (u + h)
      (u * (1 - u) - eaten, kappa * eaten - m * v)
    case other => throw new IllegalArgumentException(s"no plain model of ${other.name}")

  /** The two fields `steps` steps after `(u0, v0)`. */
  def run(scenario: Scenario, u0: Array[Double], v0: Array[Double], steps: Int): (Array[Double], Array[Double]) =
    val m      = scenario.medium
    val (w, h) = (m.width, m.height)
    def laplacian(f: Array[Double], x: Int, y: Int): Double =
      var sum = 0.0
      for b <- 0 until 3; a <- 0 until 3 do
        sum += f(Math.floorMod(x + a - 1, w) + w * Math.floorMod(y + b - 1, h)) * Laplacian.weight(a)(b)
      sum / Laplacian.Divisor
    var u = u0
    var v = v0
    for _ <- 0 until steps do
      val next = Array.tabulate(w * h) { i =>
        val (x, y)   = (i % w, i / w)
        val (du, dv) = rates(scenario.reaction, u(i), v(i), x, y)
        (u(i) + m.dt * (m.du * laplacian(u, x, y) + du), v(i) + m.dt * (m.dv * laplacian(v, x, y) + dv))
      }
      u = next.map(_._1)
      v = next.map(_._2)
    (u, v)

  /** The two fields `steps` steps after `(u0, v0)` with diffusion alone and 0 beyond the
    * grid's edges, instead of wrapping around. */
  def diffuseFilled(m: Medium, u0: Array[Double], v0: Array[Double], steps: Int): (Array[Double], Array[Double]) =
    val (w, h) = (m.width, m.height)
    def laplacian(f: Array[Double], x: Int, y: Int): Double =
      var sum = 0.0
      for b <- 0 until 3; a <- 0 until 3 do
        val (xx, yy) = (x + a - 1, y + b - 1)
        if xx >= 0 && xx < w && yy >= 0 && yy < h then sum += f(xx + w * yy) * Laplacian.weight(a)(b)
      sum / Laplacian.Divisor
    var u = u0
    var v = v0
    for _ <- 0 until steps do
      val (pu, pv) = (u, v)
      u = Array.tabulate(w * h)(i => pu(i) + m.dt * m.du * laplacian(pu, i % w, i / w))
      v = Array.tabulate(w * h)(i => pv(i) + m.dt * m.dv * laplacian(pv, i % w, i / w))
    (u, v)

  /** Each field's mean, variance, minimum and maximum, as [[ReactionModel.statistics]] gives them. */
  def statistics(u: Array[Double], v: Array[Double]): Array[Double] =
    def summary(f: Array[Double]) =
      val mean = f.sum / f.length
      Array(mean, f.map(a => (a - mean) * (a - mean)).sum / f.length, f.min, f.max)
    summary(u) ++ summary(v)

end ReferenceReaction
