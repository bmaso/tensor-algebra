package bmaso.tensoralg.examples.lenia

/** Lenia's step, plainly, in `Double`: each rule's weighted sum by a direct sum on the torus,
  * then each channel's weighted growth and the clip, as Chan's model computes it. The
  * reference the executors are checked against. */
object ReferenceLenia:

  /** The field `steps` steps after `a0`, `scenario.channels` channels stacked one after another
    * on an `n × n` torus, by `scenario`'s rules. */
  def run(scenario: Scenario, a0: Array[Double], n: Int, steps: Int): Array[Double] =
    val cells = n * n
    var a     = a0.clone()
    for _ <- 0 until steps do
      val growth = new Array[Double](cells * scenario.channels)
      for (rule, k) <- scenario.rules.zipWithIndex do
        val kernel = rule.kernel
        val c      = kernel.reach
        val src    = cells * rule.source
        val dst    = cells * rule.destination
        for y <- 0 until n; x <- 0 until n do
          var u = 0.0
          for j <- -c to c; i <- -c to c do
            val w = kernel(i, j)
            if w != 0 then u += w * a(src + Math.floorMod(x + i, n) + n * Math.floorMod(y + j, n))
          growth(dst + x + n * y) += scenario.weights(k) * rule.growth.of(u)
      val written = scenario.rules.map(_.destination).toSet
      a = Array.tabulate(a.length) { i =>
        if written(i / cells) then math.max(0.0, math.min(1.0, a(i) + scenario.dt * growth(i))) else a(i)
      }
    a

end ReferenceLenia
