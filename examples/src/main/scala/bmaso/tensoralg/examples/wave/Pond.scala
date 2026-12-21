package bmaso.tensoralg.examples.wave

import bmaso.tensoralg.*

/** A rectangle of grid cells, from `(x0, y0)` up to but not including `(x1, y1)`. */
final case class Rect(x0: Int, y0: Int, x1: Int, y1: Int):
  Pond.check(x0 < x1 && y0 < y1, s"a rectangle must have a positive size, but ($x0, $y0) to ($x1, $y1) hasn't")

  /** Whether the cell `(x, y)` lies inside. */
  def contains(x: Int, y: Int): Boolean = x >= x0 && x < x1 && y >= y0 && y < y1

  /** The same test, as a formula of two positions. */
  def contains(x: Scalar[I32], y: Scalar[I32]): Scalar[Bool] = x >= x0 && x < x1 && y >= y0 && y < y1

/** An edge of the pond: `Left` is `x = 0`, `Top` is `y = 0`, the first row of a frame. */
enum Edge:
  case Left, Right, Top, Bottom

/** A pond: a `width × height` grid of water, its walls, and how waves behave at its edges.
  *
  * The grid's own edges are fixed walls: the water just outside reads 0, so waves reflect.
  * Along an `absorbing` edge, a band `border` cells wide damps waves more and more towards
  * the edge, quadratically, up to `borderDamping`, so that they fade out instead of
  * reflecting and the water looks open. Everywhere, `damping` takes that fraction of each
  * cell's motion away every step, so the pond slowly settles.
  *
  * The `courant` number is how far a wave travels per step, in cells. Beyond `MaxCourant`
  * (√3/2, the 9-point Laplacian's limit) the simulation is unstable: waves would grow
  * without bound.
  *
  * @throws IllegalArgumentException if any of these is out of its range, or a wall lies
  *   outside the pond
  */
final case class Pond(
    width: Int,
    height: Int,
    walls: List[Rect] = Nil,
    absorbing: Set[Edge] = Set.empty,
    border: Int = 0,
    damping: Double = 0.0,
    borderDamping: Double = 0.0,
    courant: Double = 0.5
):
  import Pond.check

  check(width >= 8 && height >= 8, s"a pond needs at least 8 × 8 cells, but this one is $width × $height")
  check(
    courant > 0 && courant <= Pond.MaxCourant,
    f"a Courant number of $courant%.3f is unstable: waves would grow without bound; it must be more than 0 and at most ${Pond.MaxCourant}%.3f"
  )
  check(damping >= 0 && damping < 1, s"a damping must be at least 0 and less than 1, but it is $damping")
  check(borderDamping >= 0 && borderDamping < 1, s"a border damping must be at least 0 and less than 1, but it is $borderDamping")
  check(
    absorbing.isEmpty || (border >= 1 && 2 * border < math.min(width, height)),
    s"an absorbing border must be at least 1 cell and less than half the pond wide, but it is $border cells in a $width × $height pond"
  )
  walls.foreach { r =>
    check(
      r.x0 >= 0 && r.y0 >= 0 && r.x1 <= width && r.y1 <= height,
      s"a wall from (${r.x0}, ${r.y0}) to (${r.x1}, ${r.y1}) lies outside the $width × $height pond"
    )
  }

  /** The courant number squared: the Laplacian's weight in the step. */
  def c2: Double = courant * courant

  /** Whether the cell `(x, y)` is in a wall. */
  def inWall(x: Int, y: Int): Boolean = walls.exists(_.contains(x, y))

  /** Whether the cell at `(x, y)` is in a wall, as a formula. */
  def inWall(x: Scalar[I32], y: Scalar[I32]): Scalar[Bool] =
    walls.map(_.contains(x, y)).reduceOption(_ || _).getOrElse(x < 0)

  /** How far `(x, y)` lies into an absorbing border, from 0 at its inner edge to `border` at
    * the pond's edge: 0 outside every border. */
  def depth(x: Int, y: Int): Int =
    absorbing.toList.map {
      case Edge.Left   => border - x
      case Edge.Right  => x - (width - 1 - border)
      case Edge.Top    => border - y
      case Edge.Bottom => y - (height - 1 - border)
    }.foldLeft(0)(math.max)

  /** The damping at `(x, y)`: the uniform damping, plus the border's. */
  def dampingAt(x: Int, y: Int): Double =
    if border == 0 then damping
    else
      val d = depth(x, y).toDouble / border
      damping + borderDamping * d * d

  /** The damping at `(x, y)`, as a formula. */
  def dampingAt(x: Scalar[I32], y: Scalar[I32]): Scalar[F32] =
    val uniform = (x * 0).cast[F32] + damping
    if absorbing.isEmpty || borderDamping == 0 then uniform
    else
      val depths = absorbing.toList.map {
        case Edge.Left   => x * -1 + border
        case Edge.Right  => x - (width - 1 - border)
        case Edge.Top    => y * -1 + border
        case Edge.Bottom => y - (height - 1 - border)
      }
      val d = (depths.reduce(_.max(_)).max(0).cast[F32]) * (1.0 / border)
      uniform + d * d * borderDamping

end Pond

object Pond:

  /** The largest stable Courant number for the 9-point Laplacian: √3/2. */
  val MaxCourant: Double = math.sqrt(3) / 2

  private[wave] def check(ok: Boolean, message: => String): Unit =
    if !ok then throw new IllegalArgumentException(message)

/** Something that disturbs the water: added to each cell's next height, as a formula of the
  * cell's position and the step number. Sources are *soft*: waves passing back through them
  * go on undisturbed. */
sealed trait Source:

  /** What this source adds to the cell `(x, y)` of `pond` at `step`, as a formula. */
  def height(pond: Pond)(x: Scalar[I32], y: Scalar[I32], step: Scalar[I32]): Scalar[F32]

  /** The same, computed plainly: what the tests check the formula against. */
  def heightAt(pond: Pond)(x: Int, y: Int, step: Int): Double

  /** Checks this source against the pond it's in.
    * @throws IllegalArgumentException if it doesn't fit
    */
  def checkIn(pond: Pond): Unit

object Source:

  /** The size of a steady source's push each step, for water moving by `amplitude` with a
    * period of `period` steps: `amplitude · ω²`, with `ω = 2π/period`. */
  def strength(amplitude: Double, period: Int): Double =
    val w = 2 * math.Pi / period
    amplitude * w * w

  private def bump(dx: Scalar[F32], dy: Scalar[F32], radius: Double): Scalar[F32] =
    (-(dx * dx + dy * dy) / (radius * radius)).exp

  /** A point moving up and down by about `amplitude` at its centre, falling off over `radius`
    * cells: it adds `amplitude · ω² · cos(ω·step)` each step, with `ω = 2π/period`. The phase
    * is computed from `step % period`, in integers, so it stays exact however long the run. A
    * whole number of steps per cycle makes the wavelength `courant × period` cells.
    *
    * What a source adds each step is a push, and the pushes add up to the water's speed:
    *
    *  - **a cosine:** they add up to a sine, which averages zero, so the source adds no water.
    *    From a sine they would add up to `1 − cos`, which never goes below zero, and the
    *    water would drift one way for as long as the source runs.
    *  - **`ω²`:** pushes of size `a` at frequency `ω` move the water by about `a/ω²`, so the
    *    `ω²` makes `amplitude` the height the water moves by, whatever the period. Without
    *    it a scenario's waves would grow with the square of its period, and so of its size. */
  final case class Point(cx: Int, cy: Int, radius: Double, amplitude: Double, period: Int) extends Source:
    Pond.check(radius > 0 && period >= 2, s"a point source needs a positive radius and a period of at least 2 steps")

    def height(pond: Pond)(x: Scalar[I32], y: Scalar[I32], step: Scalar[I32]): Scalar[F32] =
      val phase = (step % period).cast[F32] * (2 * math.Pi / period)
      phase.cos * Source.strength(amplitude, period) * bump((x - cx).cast[F32], (y - cy).cast[F32], radius)

    def heightAt(pond: Pond)(x: Int, y: Int, step: Int): Double =
      val phase = (step % period) * (2 * math.Pi / period)
      math.cos(phase) * Source.strength(amplitude, period) * math.exp(-((x - cx).toDouble * (x - cx) + (y - cy).toDouble * (y - cy)) / (radius * radius))

    def checkIn(pond: Pond): Unit =
      Pond.check(cx >= 0 && cy >= 0 && cx < pond.width && cy < pond.height, s"a point source at ($cx, $cy) lies outside the pond")
      Pond.check(!pond.inWall(cx, cy), s"a point source at ($cx, $cy) lies in a wall")

  /** A straight wave front: a strip along `x0`, `width` cells wide, every row moving up and
    * down together as a [[Point]] does, by a cosine for the same reason. */
  final case class PlaneWave(x0: Int, width: Double, amplitude: Double, period: Int) extends Source:
    Pond.check(width > 0 && period >= 2, s"a plane wave needs a positive width and a period of at least 2 steps")

    def height(pond: Pond)(x: Scalar[I32], y: Scalar[I32], step: Scalar[I32]): Scalar[F32] =
      val phase = (step % period).cast[F32] * (2 * math.Pi / period)
      val dx    = (x - x0).cast[F32]
      phase.cos * Source.strength(amplitude, period) * (-(dx * dx) / (width * width)).exp

    def heightAt(pond: Pond)(x: Int, y: Int, step: Int): Double =
      val phase = (step % period) * (2 * math.Pi / period)
      math.cos(phase) * Source.strength(amplitude, period) * math.exp(-((x - x0).toDouble * (x - x0)) / (width * width))

    def checkIn(pond: Pond): Unit =
      Pond.check(x0 >= 0 && x0 < pond.width, s"a plane wave at x = $x0 lies outside the pond")

  /** Drops of rain: one every `every` steps, each disturbing the water for `duration` steps
    * by `amplitude · sin(2π·age/duration)`, falling off over `radius` cells: a push one way,
    * then the other, so that a drop adds no water overall and the pond's level stays put.
    *
    * Where drop number `d = step / every` lands comes from `d` and `seed` by a fixed integer
    * hash, computed in the formula in `I64`: `t = (48271·d² + 16807·d + s) mod p` gives `x`,
    * and `(t² + 2531011) mod p` gives `y`, for the prime `p = 2147483629`. Squaring makes the
    * spots scatter evenly over the pond, where a linear hash would put them on a few lines;
    * integer arithmetic wraps the same way on every executor, so they all make the same drops.
    * Drops land at least `3·radius + 1` cells from the pond's edges.
    */
  final case class Raindrops(every: Int, duration: Int, radius: Double, amplitude: Double, seed: Int) extends Source:
    Pond.check(
      every >= 1 && duration >= 2 && duration <= every && radius > 0,
      s"raindrops need a positive interval, a duration of 2 to $every steps and a positive radius"
    )
    Pond.check(seed >= 0 && seed < 100000, s"a raindrops seed must be from 0 to 99999, not $seed")

    /** How far drops land from the pond's edges. */
    val margin: Int = (3 * radius).ceil.toInt + 1

    private val offset: Int = seed * 7919 + 12345

    def height(pond: Pond)(x: Scalar[I32], y: Scalar[I32], step: Scalar[I32]): Scalar[F32] =
      val age = step % every
      val d   = (step / every).cast[I64]
      val t   = ((d * d * 48271 + d * 16807 + offset) % Raindrops.P + Raindrops.P) % Raindrops.P
      val u   = ((t * t + 2531011) % Raindrops.P + Raindrops.P) % Raindrops.P
      val cx  = (t % (pond.width - 2 * margin)).cast[I32] + margin
      val cy  = (u % (pond.height - 2 * margin)).cast[I32] + margin
      val envelope = (age.cast[F32] * (2 * math.Pi / duration)).sin * amplitude
      (age < duration).select[F32](envelope * bump((x - cx).cast[F32], (y - cy).cast[F32], radius), 0f)

    def heightAt(pond: Pond)(x: Int, y: Int, step: Int): Double =
      val age = step % every
      if age >= duration then 0.0
      else
        val (cx, cy) = drop(pond.width, pond.height, step / every)
        math.sin(age * (2 * math.Pi / duration)) * amplitude *
          math.exp(-((x - cx).toDouble * (x - cx) + (y - cy).toDouble * (y - cy)) / (radius * radius))

    /** Where drop `d` lands, in a pond of `width × height`. */
    def drop(width: Int, height: Int, d: Int): (Int, Int) =
      val dl = d.toLong
      val t  = ((dl * dl * 48271 + dl * 16807 + offset) % Raindrops.P + Raindrops.P) % Raindrops.P
      val u  = ((t * t + 2531011) % Raindrops.P + Raindrops.P) % Raindrops.P
      ((t % (width - 2 * margin)).toInt + margin, (u % (height - 2 * margin)).toInt + margin)

    def checkIn(pond: Pond): Unit =
      Pond.check(
        pond.width > 2 * margin && pond.height > 2 * margin,
        s"raindrops of radius $radius need a pond wider than ${2 * margin} cells"
      )

  object Raindrops:
    /** The hash's prime modulus, below 2³¹, so that its square fits in an `I64`. */
    val P = 2147483629

end Source
