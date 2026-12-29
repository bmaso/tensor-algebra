package bmaso.tensoralg.examples.video

import bmaso.tensoralg.*

/** Frame programs: expressions that color a field and scale it to a video's size, to compile
  * and run on any executor, the simulation's own included.
  *
  * A *frame* is a `U8` tensor with the color channels along `_X` (red, green, blue), the
  * image's columns along `_Y` and its rows along `_Z`, so `{_X: 3, _Y: width, _Z: height}`.
  * `_X` varies fastest in layout order, so a frame's bytes are red, green and blue for each pixel,
  * row by row: the `rgb24` format that [[Video]] gives `ffmpeg`, with nothing rearranged.
  *
  * Fields are 2-D, `{_X: width, _Y: height}`, with numeric sizes: the reshapes these
  * expressions are made of need numbers, so a frame program is built for a video's size.
  */
object Frames:

  /** A frame's shape: `{_X: 3, _Y: width, _Z: height}`. */
  def shape(width: Long, height: Long): Shape = Shape(_X := 3, _Y := width, _Z := height)

  /** `field` colored by `colormap`, as a frame: the range `lo` to `hi` is divided into the
    * colormap's 256 equal parts, a value below the range takes the first color and one above
    * it the last, and NaN takes the colormap's NaN color. With an `overlay`, a mask of the
    * field's shape and a color, every cell where the mask is true takes that color instead,
    * as walls do in the wave example.
    *
    * @throws IllegalArgumentException if `lo` isn't less than `hi`, or `field` isn't a 2-D
    *   field with numeric sizes
    */
  def colored(field: Expr[F32], colormap: Colormap, lo: Double, hi: Double, overlay: Option[(Expr[Bool], Rgb)] = None): Expr[U8] =
    require(lo < hi, s"a colormap's range must run upwards, but it is $lo to $hi")
    val (w, h) = sizes(field, "colored")
    def bucket(v: Scalar[F32]): Scalar[I32] = (v =!= v).select[I32](Colormap.Size, level(v, lo, hi, Colormap.Size))
    overlay match
      case None => channels(map(field)(bucket), colormap.colors :+ colormap.nan, w, h)
      case Some((mask, color)) =>
        // masked cells take the entry after NaN's
        val index = map(field, mask)((v, m) => m.select[I32](Colormap.Size + 1, bucket(v)))
        channels(index, colormap.colors :+ colormap.nan :+ color, w, h)

  /** Two fields colored together by `blend`, as a frame: each field's range is divided into
    * 256 equal levels, as [[colored]] divides one, values outside it taking the first or last,
    * and the pair of levels picks a color from [[Blend.table]]. Where either field is NaN, the
    * blend's NaN color. With an `overlay`, a mask of the fields' shape and a color, every cell
    * where the mask is true takes that color instead.
    *
    * @throws IllegalArgumentException if either range doesn't run upwards, the fields' shapes
    *   differ, the mask's shape isn't theirs, or they aren't 2-D fields with numeric sizes
    */
  def blended(
      first: Expr[F32],
      second: Expr[F32],
      blend: Blend,
      firstRange: (Double, Double),
      secondRange: (Double, Double),
      overlay: Option[(Expr[Bool], Rgb)] = None
  ): Expr[U8] =
    val ((lo1, hi1), (lo2, hi2)) = (firstRange, secondRange)
    require(lo1 < hi1, s"the first field's range must run upwards, but it is $lo1 to $hi1")
    require(lo2 < hi2, s"the second field's range must run upwards, but it is $lo2 to $hi2")
    val (w, h) = sizes(first, "blended")
    require(second.shape == first.shape, s"blended needs two fields of one shape, but they are ${first.shape.render} and ${second.shape.render}")
    overlay.foreach((mask, _) =>
      require(mask.shape == first.shape, s"blended needs a mask of the fields' shape, ${first.shape.render}, but it is ${mask.shape.render}")
    )
    val n      = Blend.Levels
    val nanAt  = n * n
    val colors = blend.table(n) :+ blend.nan
    def index(a: Scalar[F32], b: Scalar[F32]): Scalar[I32] =
      (a =!= a || b =!= b).select[I32](nanAt, level(b, lo2, hi2, n) * n + level(a, lo1, hi1, n))
    overlay match
      case None => channels(map(first, second)(index), colors, w, h)
      case Some((mask, color)) =>
        // masked cells take the entry after NaN's
        channels(map(first, second, mask)((a, b, m) => m.select[I32](nanAt + 1, index(a, b))), colors :+ color, w, h)

  /** `cells` colored by their values, as a frame: value `k` takes `colors(k)`, and a value past
    * the last color takes the last, as Life's 0s and 1s take [[Colormap.twoColor]]'s.
    *
    * @throws IllegalArgumentException if there are no colors, or more than 256, or `cells`
    *   isn't a 2-D field with numeric sizes
    */
  def discrete(cells: Expr[U8], colors: IArray[Rgb]): Expr[U8] =
    require(colors.nonEmpty && colors.length <= 256, s"discrete needs 1 to 256 colors, not ${colors.length}")
    val (w, h) = sizes(cells, "discrete")
    channels(cells, colors, w, h)

  /** `field` scaled down by `k`: each block of `k × k` cells becomes their average.
    *
    * @throws IllegalArgumentException if `k` is less than 1 or doesn't divide both sizes
    */
  def downscale(field: Expr[F32], k: Int): Expr[F32] =
    require(k >= 1, s"a scale factor must be at least 1, not $k")
    val (w, h) = sizes(field, "downscale")
    require(w % k == 0 && h % k == 0,
      s"downscale by $k needs sizes divisible by $k, but the field is ${if w % k != 0 then s"$w along _X" else s"$h along _Y"}")
    if k == 1 then field
    else
      // each k × k block's sum, one per block: a window starting at each k-th cell
      val sums = field.reduceWindow(Shape(_X := k, _Y := k), step = Shape(_X := k, _Y := k), offset = Some(Offset.zero))(Sum)
      map(sums)(s => s * (1.0 / (k.toDouble * k)))

  /** Several fields mixed into one frame: `stacked` holds them along `along`, each from 0 to 1,
    * and each pixel is `background` plus each field's value times its color's difference from
    * the background, each channel rounded and kept within 0 to 255. Where the values sum to more
    * than 1 they are scaled to sum to 1, so that where fields overlap their colors blend rather
    * than add up to white. Each cell becomes `zoom × zoom` pixels.
    *
    * @throws IllegalArgumentException if there isn't one color per field, `zoom` is less than
    *   1, or the fields aren't 2-D with numeric sizes
    */
  def mixed(stacked: Expr[F32], along: Dim, colors: List[Rgb], background: Rgb, zoom: Int): Expr[U8] =
    val count = stacked.shape.entries.collectFirst { case (d, SizeTerm.Fixed(k)) if d == along => k.toInt }.getOrElse(1)
    require(colors.size == count, s"mixed needs a color for each of the $count fields, but there are ${colors.size}")
    val planes = List[Rgb => Int](_.r, _.g, _.b).map { channel =>
      val base  = channel(background).toDouble
      val plane = map(stacked.over(_X, _Y)) { b =>
        val values = colors.indices.map(k => b(along := k))
        val total  = values.reduceLeft(_ + _).max(1.0)
        val mix    = colors.zip(values).map((c, v) => v * (channel(c) - base)).reduceLeft(_ + _)
        ((mix / total + base) + 0.5).floor.max(0.0).min(255.0).cast[U8]
      }
      val big    = upscale(plane, zoom)
      val (w, h) = sizes(big, "mixed")
      big.reshape(Shape(_Y := w, _Z := h))
    }
    planes.head.join(_X, planes.tail*)

  /** `field` scaled up by `k`: each cell becomes a block of `k × k` cells of its value.
    *
    * @throws IllegalArgumentException if `k` is less than 1
    */
  def upscale[E](field: Expr[E], k: Int): Expr[E] =
    require(k >= 1, s"a scale factor must be at least 1, not $k")
    val (w, h) = sizes(field, "upscale")
    if k == 1 then field
    else
      // the field along _Y and _W, repeated along _X and _Z: each cell's copies are a block
      field.reshape(Shape(_Y := w, _W := h)).broadcast(_X := k, _Z := k).reshape(Shape(_X := w * k, _Y := h * k))

  /** `v`'s level among `levels` equal parts of the range `lo` to `hi`: below it the first,
    * above it the last. (NaN's level is meaningless; callers test for it first.) */
  private def level(v: Scalar[F32], lo: Double, hi: Double, levels: Int): Scalar[I32] =
    ((v - lo) * (levels / (hi - lo))).floor.max(0.0).min(levels - 1.0).cast[I32]

  /** The frame of `indices` looked up in `colors`, one table per channel. */
  private def channels[I](indices: Expr[I], colors: IArray[Rgb], w: Long, h: Long)(using IndexType[I]): Expr[U8] =
    def table(channel: Rgb => Int): Const[U8] = Const.fromArray[U8](Shape(_X := colors.length))(Array.tabulate(colors.length)(k => channel(colors(k))))
    def plane(channel: Rgb => Int): Expr[U8] =
      table(channel).gather(indices, OutOfBounds.Clamp).reshape(Shape(_Y := w, _Z := h))
    plane(_.r).join(_X, plane(_.g), plane(_.b))

  /** A 2-D field's numeric width and height. */
  private def sizes(field: Expr[?], op: String): (Long, Long) =
    val s = field.shape
    def size(d: Dim): Long = s(d) match
      case SizeTerm.Fixed(n) => n
      case other             => throw new IllegalArgumentException(s"$op needs a field of numeric sizes, but it has $other along ${d.name}")
    require(s.declaredSupport.forall(d => d == _X || d == _Y), s"$op needs a field along _X and _Y, but its shape is ${s.render}")
    (size(_X), size(_Y))

end Frames
