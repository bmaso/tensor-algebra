package bmaso.tensoralg.examples.video

/** A color, each channel from 0 to 255. */
final case class Rgb(r: Int, g: Int, b: Int):
  require(Seq(r, g, b).forall(c => c >= 0 && c <= 255), s"a color's channels are 0 to 255, not ($r, $g, $b)")

/** A colormap: 256 colors for the values of a range, from its low end to its high end, and a
  * color for NaN. [[Frames.colored]] uses one to color a field.
  *
  * @param name   for messages
  * @param colors the 256 colors, low end first
  * @param nan    the color for NaN
  */
final case class Colormap(name: String, colors: IArray[Rgb], nan: Rgb):
  require(colors.length == Colormap.Size, s"a colormap has ${Colormap.Size} colors, but $name has ${colors.length}")

  /** The same colormap with another color for NaN. */
  def withNaN(color: Rgb): Colormap = copy(nan = color)

object Colormap:

  /** The number of colors in a colormap. */
  val Size = 256

  /** Magenta: the NaN color of the colormaps here, so that a NaN stands out. */
  val Magenta: Rgb = Rgb(255, 0, 255)

  /** A colormap interpolating, in straight lines between neighbouring control points, the
    * colors at positions from 0.0 (the low end) to 1.0 (the high end), each channel rounded to
    * the nearest whole value. The points must start at 0.0, end at 1.0 and increase.
    */
  def fromPoints(name: String, points: (Double, Rgb)*): Colormap =
    require(points.size >= 2, s"$name needs at least two control points")
    require(points.head._1 == 0.0 && points.last._1 == 1.0, s"$name's control points must run from 0.0 to 1.0")
    require(points.zip(points.tail).forall((a, b) => a._1 < b._1), s"$name's control points must increase")
    val colors = IArray.tabulate(Size) { k =>
      val t        = k.toDouble / (Size - 1)
      val upper    = points.indexWhere(_._1 >= t)
      val (p1, c1) = points(math.max(upper - 1, 0))
      val (p2, c2) = points(upper)
      val f        = if p2 == p1 then 0.0 else (t - p1) / (p2 - p1)
      def mix(a: Int, b: Int): Int = math.round(a + f * (b - a)).toInt
      Rgb(mix(c1.r, c2.r), mix(c1.g, c2.g), mix(c1.b, c2.b))
    }
    Colormap(name, colors, Magenta)

  /** Deep blue through white to deep red, for signed fields such as a wave's height: with a
    * range symmetric about 0, 0 is white. */
  val diverging: Colormap =
    fromPoints("diverging", 0.0 -> Rgb(30, 80, 170), 0.5 -> Rgb(255, 255, 255), 1.0 -> Rgb(180, 30, 40))

  /** Black through deep purple and orange to pale yellow, for magnitudes such as an energy:
    * brightness rises steadily, so it also reads correctly in gray. */
  val sequential: Colormap =
    fromPoints(
      "sequential",
      0.0  -> Rgb(0, 0, 4),
      0.35 -> Rgb(90, 20, 110),
      0.7  -> Rgb(235, 110, 40),
      1.0  -> Rgb(252, 250, 200)
    )

  /** The header's navy: the color of calm water in [[dolphin]]. */
  val Navy: Rgb = Rgb(14, 22, 43)

  /** The header's muted teal, for walls and barriers drawn over [[dolphin]]. */
  val Wall: Rgb = Rgb(25, 130, 151)

  /** Dark diverging colors from the author's header image, for signed fields such as a wave's
    * height: navy at the middle (entries 127 and 128 both exactly [[Navy]], so 0 in a symmetric
    * range is the header's background), warm crests through plum, magenta, pink, orange and
    * yellow above it, and cool troughs through indigo, blue and cyan below. Brightness rises
    * from the middle out to both ends, so the bigger a wave, the brighter it glows. NaN is a
    * bright green, which appears nowhere else in it. */
  val dolphin: Colormap =
    fromPoints(
      "dolphin",
      0.0         -> Rgb(150, 225, 240),
      0.1         -> Rgb(28, 175, 212),
      0.22        -> Rgb(27, 119, 208),
      0.33        -> Rgb(67, 47, 178),
      0.43        -> Rgb(30, 30, 80),
      127.0 / 255 -> Navy,
      128.0 / 255 -> Navy,
      0.57        -> Rgb(70, 25, 85),
      0.67        -> Rgb(171, 47, 197),
      0.76        -> Rgb(217, 62, 141),
      0.84        -> Rgb(222, 86, 56),
      0.91        -> Rgb(243, 143, 47),
      1.0         -> Rgb(250, 225, 90)
    ).withNaN(Rgb(0, 255, 80))

  /** Black to white. */
  val grayscale: Colormap = fromPoints("grayscale", 0.0 -> Rgb(0, 0, 0), 1.0 -> Rgb(255, 255, 255))

  /** Two colors, for cells that are off (0) or on (1), such as Life's dead and alive: for
    * [[Frames.discrete]]. */
  def twoColor(off: Rgb = Rgb(18, 18, 28), on: Rgb = Rgb(240, 225, 180)): IArray[Rgb] = IArray(off, on)

end Colormap
