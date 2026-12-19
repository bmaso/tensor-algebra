package bmaso.tensoralg

/** Deliberately simple versions of the operations, one `Index` at a time, for checking the
  * CPU kernels against. A tensor is represented as a function from index to value. */
object ReferenceModel:

  /** `values` translated by `offset` within `shape`, with `fill` outside. */
  def translate[A](shape: Shape, values: Index => A, offset: Offset, fill: A): Index => A =
    i =>
      val dims = (shape.support.toList ++ offset.support.toList ++ i.support.toList).distinct
      // BigInt, so that extreme offsets cannot overflow
      val source = dims.map(d => d -> (BigInt(i(d)) - BigInt(offset(d))))
      val inside = source.forall((d, c) => c >= 0 && c < BigInt(shape(d)))
      if inside then values(Index(source.map((d, c) => d := c.toLong)*)) else fill

  /** The part of `values` starting at `from`. */
  def slice[A](values: Index => A, from: Index): Index => A =
    i =>
      val dims = (i.support.toList ++ from.support.toList).distinct
      values(Index(dims.map(d => d := i(d) + from(d))*))

  /** `values` of `inShape` repeated: each coordinate taken modulo the input's size. */
  def broadcast[A](inShape: Shape, values: Index => A): Index => A =
    i => values(Index(i.support.toList.map(d => d := i(d) % inShape(d))*))

  /** `values` of `inShape` with shape `outShape`, keeping layout order. */
  def reshape[A](inShape: Shape, values: Index => A, outShape: Shape): Index => A =
    val inIndices = inShape.indices.toVector
    val position  = outShape.indices.zipWithIndex.toMap
    i => values(inIndices(position(i)))

  /** `values` with dimensions `d1` and `d2` exchanged. */
  def pivot[A](values: Index => A, d1: Dim, d2: Dim): Index => A =
    def swap(d: Dim): Dim = if d == d1 then d2 else if d == d2 then d1 else d
    i =>
      val dims = (i.support.toList ++ List(d1, d2)).distinct
      values(Index(dims.map(d => swap(d) := i(d))*))

  /** Parts placed one after another along `d`: each part given by its shape and values. */
  def join[A](d: Dim, parts: List[(Shape, Index => A)]): Index => A =
    val starts = parts.scanLeft(0L)((acc, p) => acc + p._1(d))
    i =>
      val c = i(d)
      val k = starts.indexWhere(_ > c) - 1
      val (_, values) = parts(k)
      val dims = (i.support.toList :+ d).distinct
      values(Index(dims.map(x => if x == d then x := c - starts(k) else x := i(x))*))

  /** `values` of `inShape` combined along `dims` with `combine`: each result element is a left
    * fold of its inputs in layout order. */
  def reduce[A](inShape: Shape, values: Index => A, dims: Set[Dim], combine: (A, A) => A): Index => A =
    val reduced = Shape(inShape.support.toList.filter(dims).map(d => d := inShape(d))*)
    i =>
      reduced.indices
        .map { j =>
          val all = (i.support.toList ++ j.support.toList).distinct
          values(Index(all.map(d => d := (if dims(d) then j(d) else i(d)))*))
        }
        .reduceLeft(combine)

  /** `a op b` at each index, for host values of kind `kind`, by IEEE rules for floating point. */
  def compare[A](a: Index => A, b: Index => A, kind: ElemKind, op: Comparison): Index => Boolean =
    i =>
      val (x, y) = (a(i), b(i))
      kind match
        case ElemKind.F32 | ElemKind.F64 =>
          val (p, q) = (x.asInstanceOf[Any] match { case f: Float => f.toDouble; case d => d.asInstanceOf[Double] },
            y.asInstanceOf[Any] match { case f: Float => f.toDouble; case d => d.asInstanceOf[Double] })
          op match
            case Comparison.Eq => p == q
            case Comparison.Ne => p != q
            case Comparison.Lt => p < q
            case Comparison.Le => p <= q
            case Comparison.Gt => p > q
            case Comparison.Ge => p >= q
        case _ =>
          val c = (x.asInstanceOf[Any], y.asInstanceOf[Any]) match
            case (m: Int, n: Int)         => m.compare(n)
            case (m: Long, n: Long)       => m.compare(n)
            case (m: Boolean, n: Boolean) => m.compare(n)
            case other                    => throw new IllegalArgumentException(s"not comparable: $other")
          op match
            case Comparison.Eq => c == 0
            case Comparison.Ne => c != 0
            case Comparison.Lt => c < 0
            case Comparison.Le => c <= 0
            case Comparison.Gt => c > 0
            case Comparison.Ge => c >= 0

  /** Each element of `f` (of `shape`) combined with `combine` over `window`, anchored at
    * `anchor`: at `i`, the fold, in `window`'s layout order, of `f(i + j − anchor)` for each
    * `j` of the window, or `fill` where that lies outside `shape`. */
  def reduceWindow[A](shape: Shape, f: Index => A, window: Shape, anchor: Index, fill: A, combine: (A, A) => A): Index => A =
    i =>
      window.indices.toList
        .map { j =>
          val dims   = (shape.support.toList ++ window.support.toList ++ i.support.toList).distinct
          val coords = dims.map(d => d -> (i(d) + j(d) - anchor(d)))
          if coords.forall((d, c) => c >= 0 && c < shape(d)) then f(Index(coords.map((d, c) => d := c)*)) else fill
        }
        .reduceLeft(combine)

  /** `onTrue(i)` where `p(i)` holds, `onFalse(i)` elsewhere. */
  def select[A](p: Index => Boolean, onTrue: Index => A, onFalse: Index => A): Index => A =
    i => if p(i) then onTrue(i) else onFalse(i)

  /** A host value of kind `from` converted to kind `to`, worked out with exact arithmetic
    * (`BigInt`, `BigDecimal`) rather than with Scala's conversions. */
  def cast(from: ElemKind, to: ElemKind, v: Any): Any =
    def range(k: ElemKind): (BigInt, BigInt) = k match
      case ElemKind.U8  => (BigInt(0), BigInt(255))
      case ElemKind.I32 => (BigInt(Int.MinValue), BigInt(Int.MaxValue))
      case _            => (BigInt(Long.MinValue), BigInt(Long.MaxValue))
    def integer(b: BigInt): Any = to match
      case ElemKind.U8  => b.toInt // b is in range
      case ElemKind.I32 => b.toInt
      case _            => b.toLong
    def wrap(b: BigInt): Any =
      val (lo, hi) = range(to)
      val m        = hi - lo + 1
      integer(((b - lo) mod m) + lo)
    from match
      case ElemKind.U8 | ElemKind.I32 | ElemKind.I64 | ElemKind.Bool =>
        val b = v match
          case n: Int     => BigInt(n)
          case n: Long    => BigInt(n)
          case x: Boolean => if x then BigInt(1) else BigInt(0)
          case _          => throw new IllegalArgumentException(s"not an integer: $v")
        to match
          case ElemKind.Bool => b != 0
          case ElemKind.F32 => new java.math.BigDecimal(b.bigInteger).floatValue // correctly rounded
          case ElemKind.F64 => new java.math.BigDecimal(b.bigInteger).doubleValue
          case _            => wrap(b)
      case ElemKind.F32 | ElemKind.F64 =>
        val d = v match
          case f: Float  => f.toDouble
          case x: Double => x
          case _         => throw new IllegalArgumentException(s"not floating point: $v")
        to match
          case ElemKind.Bool => d != 0.0 // NaN is true
          case ElemKind.F32 => d.toFloat
          case ElemKind.F64 => d
          case _ =>
            val (lo, hi) = range(to)
            if d.isNaN then integer(BigInt(0))
            else if d.isPosInfinity then integer(hi)
            else if d.isNegInfinity then integer(lo)
            else
              val t = BigDecimal(new java.math.BigDecimal(d)).setScale(0, BigDecimal.RoundingMode.DOWN).toBigInt // exact
              integer(t.max(lo).min(hi))

  /** `values` of `shape` cross-correlated with `kernel` of `kernelShape`: each result is
    * `Σ values(i + j - anchor) · kernel(j)` over kernel indices `j` in layout order (a left
    * fold), with `fill` outside `shape`. */
  def crossCorrelate[A](
      shape: Shape, values: Index => A,
      kernelShape: Shape, kernel: Index => A,
      anchor: Index, fill: A,
      add: (A, A) => A, mul: (A, A) => A
  ): Index => A =
    i =>
      kernelShape.indices
        .map { j =>
          val dims   = (shape.support.toList ++ kernelShape.support.toList ++ i.support.toList).distinct
          val source = dims.map(d => d -> (i(d) + j(d) - anchor(d)))
          val v =
            if source.forall((d, c) => c >= 0 && c < shape(d)) then values(Index(source.map((d, c) => d := c)*))
            else fill
          mul(v, kernel(j))
        }
        .reduceLeft(add)

  /** `table` (of `tableSize` entries, by position) looked up at `indices`, with
    * `outOfBounds` for positions outside it. */
  def gather[A](indices: Index => Long, tableSize: Long, table: Long => A, outOfBounds: OutOfBounds[A]): Index => A =
    i =>
      val k = indices(i)
      if k >= 0 && k < tableSize then table(k)
      else
        outOfBounds match
          case OutOfBounds.Fill(v) => v
          case OutOfBounds.Clamp   => table(if k < 0 then 0L else tableSize - 1)

  /** The values of `f` over `shape`, in layout order. */
  def toList[A](shape: Shape, f: Index => A): List[A] = shape.indices.map(f).toList

end ReferenceModel
