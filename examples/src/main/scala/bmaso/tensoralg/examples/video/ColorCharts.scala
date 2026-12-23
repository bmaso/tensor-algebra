package bmaso.tensoralg.examples.video

import bmaso.tensoralg.*
import bmaso.tensoralg.pjrt.PjrtExecutor
import cats.effect.{ExitCode, IO, IOApp, Resource}
import cats.syntax.all.*

import java.nio.file.{Files, Path}

/** Draft pictures of [[Colormap.lagoon]] and [[Blend.pursuit]], for judging colors before a
  * simulation uses them:
  *
  *  - `lagoon-ramp.png`, the colormap as a bar, none on the left and the most on the right;
  *  - `pursuit-square.png`, the blend's table, the first field rising to the right and the
  *    second upwards;
  *  - `lagoon-spots.png`, soft spots and, on the right, stripes, like Gray–Scott's patterns;
  *  - `pursuit-fronts.png`, spiral bands of prey with predators just behind them.
  *
  * {{{
  * sbt "examples/runMain bmaso.tensoralg.examples.video.ColorCharts [DIR] [cpu|pjrt]"
  * }}}
  *
  * The pictures go in `DIR` (`charts` by default). The fields are made on the host and colored
  * by frame programs on the executor, the CPU executor by default.
  */
object ColorCharts extends IOApp:

  private val Side = 512

  /** A field of `w × h` values, `f(x, y)` with `y` 0 at the top. */
  private def field(w: Int, h: Int)(f: (Double, Double) => Double): Const[F32] =
    Const.tabulate[F32](Shape(_X := w, _Y := h))(i => f(i(_X).toDouble, i(_Y).toDouble).toFloat)

  private def bump(d: Double, width: Double): Double = math.exp(-(d * d) / (2 * width * width))

  /** Soft spots on a lattice on the left, wavy stripes on the right, blending across the
    * middle: 0 to about 1. */
  private def spots(x: Double, y: Double): Double =
    val cell = 40.0
    def near(v: Double) = v - cell * math.round(v / cell)
    val spot   = bump(math.hypot(near(x + 0.25 * y), near(y)), 9)
    val stripe = math.pow(0.5 + 0.5 * math.sin((x + 0.4 * y + 6 * math.sin(y / 30)) / 7), 3)
    val t      = (x / Side - 0.35) / 0.3
    val mix    = math.min(1.0, math.max(0.0, t))
    spot * (1 - mix) + stripe * mix

  /** The phase, from 0 to 1, of a two-armed spiral around the middle. */
  private def spiral(x: Double, y: Double): Double =
    val (dx, dy) = (x - Side / 2.0, y - Side / 2.0)
    val p        = math.hypot(dx, dy) / 36 + 2 * math.atan2(dy, dx) / (2 * math.Pi)
    p - math.floor(p)

  private def band(phase: Double, at: Double, width: Double): Double =
    val d = phase - at
    bump(d - math.round(d), width)

  /** The pictures, as names and frames. */
  def charts: List[(String, Expr[U8])] =
    val lo = (0.0, 1.0)
    List(
      "lagoon-ramp.png"    -> Frames.colored(field(Side, 64)((x, _) => x / (Side - 1)), Colormap.lagoon, 0.0, 1.0),
      "pursuit-square.png" -> Frames.blended(
        field(Side, Side)((x, _) => x / (Side - 1)),
        field(Side, Side)((_, y) => (Side - 1 - y) / (Side - 1)),
        Blend.pursuit, lo, lo
      ),
      "lagoon-spots.png"   -> Frames.colored(field(Side, Side)(spots), Colormap.lagoon, 0.0, 1.0),
      "pursuit-fronts.png" -> Frames.blended(
        field(Side, Side)((x, y) => band(spiral(x, y), 0.5, 0.11)),
        field(Side, Side)((x, y) => 0.9 * band(spiral(x, y), 0.3, 0.08)),
        Blend.pursuit, lo, lo
      )
    )

  /** Writes the pictures into the directory `args` names, on the executor it names. */
  def run(args: List[String]): IO[ExitCode] =
    val dir = Path.of(args.headOption.getOrElse("charts"))
    val executor: Resource[IO, Executor[IO]] =
      if args.drop(1).headOption.contains("pjrt") then PjrtExecutor.fromEnvironment[IO] else CpuExecutor.resource[IO]
    executor.use { ex =>
      IO.blocking(Files.createDirectories(dir)) >>
        charts.traverse_ { (name, frame) =>
          ex.compile(Program(name)(EmptyTuple)(_ => frame), Sizing.empty).flatMap(c =>
            c.run(EmptyTuple).use(out => Png.write[IO](out.asInstanceOf[HostTensor[U8]], dir.resolve(name)))
          ) >> IO.println(s"wrote ${dir.resolve(name)}")
        }
    }.as(ExitCode.Success)

end ColorCharts
