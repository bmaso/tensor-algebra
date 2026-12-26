package bmaso.tensoralg.examples.wave

import bmaso.tensoralg.examples.Laplacian

/** The wave step, computed plainly in `Double`: the model the tensor programs are checked
  * against. The same scheme, damping, walls and sources as [[WaveModel]], written the obvious
  * way, cell by cell. */
object ReferenceWave:

  /** The state `steps` steps after `(u, prev)` at step `step0`. */
  def run(scenario: Scenario, u0: Array[Double], prev0: Array[Double], steps: Int, step0: Int = 0): (Array[Double], Array[Double]) =
    val pond = scenario.pond
    val (w, h) = (pond.width, pond.height)
    var u    = u0
    var prev = prev0
    for k <- 0 until steps do
      val step = step0 + k
      val next = Array.tabulate(w * h) { i =>
        val (x, y) = (i % w, i / w)
        if pond.inWall(x, y) then 0.0
        else
          def at(a: Int, b: Int) = if a < 0 || b < 0 || a >= w || b >= h then 0.0 else u(a + w * b)
          var lap = 0.0
          for b <- 0 until 3; a <- 0 until 3 do lap += at(x + a - 1, y + b - 1) * Laplacian.weight(a)(b)
          val src = scenario.sources.map(_.heightAt(pond)(x, y, step)).sum
          u(i) + (u(i) - prev(i)) * (1 - pond.dampingAt(x, y)) + lap / 6 * pond.c2 + src
      }
      prev = u
      u = next
    (u, prev)

  /** The energy of a state, as [[WaveModel.statistics]] computes it. */
  def energy(pond: Pond, u: Array[Double], prev: Array[Double]): Double =
    val (w, h) = (pond.width, pond.height)
    def at(a: Int, b: Int) = if a < 0 || b < 0 || a >= w || b >= h then 0.0 else prev(a + w * b)
    var kinetic, potential = 0.0
    for i <- u.indices do
      val (x, y) = (i % w, i / w)
      kinetic += (u(i) - prev(i)) * (u(i) - prev(i))
      var lap = 0.0
      for b <- 0 until 3; a <- 0 until 3 do lap += at(x + a - 1, y + b - 1) * Laplacian.weight(a)(b)
      potential += u(i) * lap / 6
    kinetic - pond.c2 * potential

end ReferenceWave
