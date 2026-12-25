package bmaso.tensoralg.examples.lenia

/** Lenia's step, plainly, in `Double`: the kernel's weighted sum by a direct sum on the torus,
  * then the growth and the clip. The reference the executors are checked against. */
object ReferenceLenia:

  /** The field `steps` steps after `a0`, on an `n × n` torus, by `scenario`'s rule. */
  def run(scenario: Scenario, a0: Array[Double], n: Int, steps: Int): Array[Double] =
    val k = scenario.kernel
    val c = k.radius - 1
    var a = a0.clone()
    for _ <- 0 until steps do
      val next = new Array[Double](n * n)
      for y <- 0 until n; x <- 0 until n do
        var u = 0.0
        for j <- -c to c; i <- -c to c do
          val w = k(i, j)
          if w != 0 then u += w * a(Math.floorMod(x + i, n) + n * Math.floorMod(y + j, n))
        val v = a(x + n * y) + scenario.dt * scenario.growth.of(u)
        next(x + n * y) = math.max(0.0, math.min(1.0, v))
      a = next
    a

end ReferenceLenia
