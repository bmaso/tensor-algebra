package bmaso.tensoralg

import java.lang.foreign.MemorySegment
import scala.annotation.nowarn
import java.lang.foreign.ValueLayout.{JAVA_BYTE, JAVA_DOUBLE, JAVA_FLOAT, JAVA_INT, JAVA_LONG}

/** How the CPU executor evaluates a `map`'s formula: compiled once, when the program is,
  * into a list of typed instructions, each a loop over a block of up to [[MapEvaluator.Block]]
  * elements. A run loads each operand's block into a primitive array, runs the instructions in
  * dependency order, and stores the result's block: one pass over memory, the block staying in
  * cache, and no value ever boxed. Nodes used twice are computed once per block.
  *
  * Every element kind lives in a primitive *lane*: `Int` for `U8`, `I32` and `Bool` (0 or 1),
  * `Long` for `I64`, `Float` for `F32` and `Double` for `F64`. The semantics are those of the
  * operations reference's "The scalar-function language"; the functions are `StrictMath`'s,
  * computed in `Double` for `F32` and rounded once.
  *
  * A block-valued map's formulas are compiled together, so a node several of them use is
  * computed once, and each result is stored at its own offset.
  *
  * @param formulas     the formulas, one per result
  * @param operandKinds each operand's element kind, by parameter index
  */
private[tensoralg] final class MapEvaluator(formulas: IArray[Scalar[?]], operandKinds: IArray[ElemKind]):
  import MapEvaluator.*

  private val nodes: IArray[Scalar[?]] = IArray.from(ScalarNodes.inOrderAll(formulas.toSeq))
  private val slotOf: java.util.IdentityHashMap[Scalar[?], Integer] =
    val m = new java.util.IdentityHashMap[Scalar[?], Integer]()
    nodes.indices.foreach(k => m.put(nodes(k), Integer.valueOf(k)))
    m
  private def slot(s: Scalar[?]): Int = slotOf.get(s).intValue

  /** The operands the formula reads, as (parameter index, slot). */
  private val params: IArray[(Int, Int)] =
    IArray.from(nodes.indices.collect { case k if nodes(k).isInstanceOf[ScalarParam[?]] => (nodes(k).asInstanceOf[ScalarParam[?]].index, k) })

  /** The positions the formula reads, as (dimension, slot). */
  private val positionSlots: IArray[(Dim, Int)] =
    IArray.from(nodes.indices.collect { case k if nodes(k).isInstanceOf[ScalarPosition] => (nodes(k).asInstanceOf[ScalarPosition].dim, k) })

  private val resultSlots: IArray[Int] = formulas.map(slot)
  private val resultKind               = formulas(0).elemType.kind

  /** The evaluator's working memory for one job: a job runs on one thread at a time, but a
    * compiled program can run several jobs at once, so each gets its own. */
  def instance(): Instance = new Instance

  final class Instance:
    private val lanes: Array[AnyRef] = Array.tabulate(nodes.length)(k => newLane(nodes(k).elemType.kind))
    nodes.indices.foreach { k =>
      nodes(k) match
        case l: ScalarLiteral[?] => fillLane(lanes(k), l.elemType.kind, l.value)
        case _                   => ()
    }
    private val instructions: Array[Instruction] =
      nodes.indices.iterator.flatMap(k => instruction(nodes(k), k).iterator).toArray

    private def lane[A](k: Int): A          = lanes(k).asInstanceOf[A]
    private def laneOf[A](s: Scalar[?]): A  = lanes(slot(s)).asInstanceOf[A]

    /** Computes `n` elements: operand `k`'s are at `positions(k) + i·strides(k)` in
      * `segments(k)`, and result `r`'s go to `dstPos + dstOffsets(r) + i·dstStride` in `dst`,
      * positions, offsets and strides counted in elements.
      *
      * The elements lie along `rowDim`, from index `rowStart`; along each of `others` they are
      * at the coordinate in `coords`, and along any other dimension at 0. Only `position`s use
      * these. */
    def run(
        segments: Array[MemorySegment], positions: Array[Long], strides: Array[Long],
        n: Long, dst: MemorySegment, dstPos: Long, dstStride: Long, dstOffsets: Array[Long],
        rowDim: Dim, rowStart: Long, others: IArray[Dim], coords: Array[Long]
    ): Unit =
      var done = 0L
      while done < n do
        val m = math.min(Block.toLong, n - done).toInt
        var q = 0
        while q < positionSlots.length do
          val (d, k) = positionSlots(q)
          val lane   = lanes(k).asInstanceOf[Array[Int]]
          if d == rowDim then
            val start = (rowStart + done).toInt
            var i     = 0
            while i < m do
              lane(i) = start + i
              i += 1
          else
            var c = 0L
            var j = 0
            while j < others.length do
              if others(j) == d then c = coords(j)
              j += 1
            java.util.Arrays.fill(lane, 0, m, c.toInt)
          q += 1
        var p = 0
        while p < params.length do
          val (operand, k) = params(p)
          load(operandKinds(operand), segments(operand), positions(operand) + done * strides(operand), strides(operand), m, lanes(k))
          p += 1
        var i = 0
        while i < instructions.length do
          instructions(i).run(m)
          i += 1
        var r = 0
        while r < resultSlots.length do
          store(resultKind, lanes(resultSlots(r)), m, dst, dstPos + dstOffsets(r) + done * dstStride, dstStride)
          r += 1
        done += m

    /** The instruction computing node `s` into slot `k`; none for parameters and literals. */
    private def instruction(s: Scalar[?], k: Int): Option[Instruction] =
      s match
        case _: ScalarParam[?] | _: ScalarLiteral[?] | _: ScalarPosition => None
        case u: ScalarUnary[?]   => Some(unaryInstruction(u.op, u.elemType.kind, laneOf(u.a), lane(k)))
        case b: ScalarBinary[?]  => Some(binaryInstruction(b.op, b.elemType.kind, laneOf(b.a), laneOf(b.b), lane(k)))
        case c: ScalarCompare[?] => Some(compareInstruction(c.op, c.a.elemType.kind, laneOf(c.a), laneOf(c.b), lane(k)))
        case sel: ScalarSelect[?] =>
          Some(selectInstruction(sel.elemType.kind, laneOf(sel.p), laneOf(sel.onTrue), laneOf(sel.onFalse), lane(k)))
        case c: ScalarCast[?] => Some(castInstruction(c.a.elemType.kind, c.elemType.kind, laneOf(c.a), lane(k)))

  end Instance

end MapEvaluator

// Each instruction shape is an inline method creating a class, so that every operation gets a
// loop of its own with the operation inlined, rather than one loop calling a function.
@nowarn("msg=duplicated at each inline site")
private[tensoralg] object MapEvaluator:

  /** The most elements an instruction handles at a time. */
  val Block = 512

  /** One node's computation over the first `n` elements of its lanes. */
  abstract class Instruction:
    def run(n: Int): Unit

  private enum Lane:
    case Ints, Longs, Floats, Doubles

  private def laneKind(kind: ElemKind): Lane = kind match
    case ElemKind.U8 | ElemKind.I32 | ElemKind.Bool => Lane.Ints
    case ElemKind.I64                              => Lane.Longs
    case ElemKind.F32                              => Lane.Floats
    case ElemKind.F64                              => Lane.Doubles

  private def newLane(kind: ElemKind): AnyRef = laneKind(kind) match
    case Lane.Ints    => new Array[Int](Block)
    case Lane.Longs   => new Array[Long](Block)
    case Lane.Floats  => new Array[Float](Block)
    case Lane.Doubles => new Array[Double](Block)

  private def fillLane(lane: AnyRef, kind: ElemKind, value: Any): Unit = kind match
    case ElemKind.U8 | ElemKind.I32 => java.util.Arrays.fill(lane.asInstanceOf[Array[Int]], value.asInstanceOf[Int])
    case ElemKind.Bool              => java.util.Arrays.fill(lane.asInstanceOf[Array[Int]], if value.asInstanceOf[Boolean] then 1 else 0)
    case ElemKind.I64               => java.util.Arrays.fill(lane.asInstanceOf[Array[Long]], value.asInstanceOf[Long])
    case ElemKind.F32               => java.util.Arrays.fill(lane.asInstanceOf[Array[Float]], value.asInstanceOf[Float])
    case ElemKind.F64               => java.util.Arrays.fill(lane.asInstanceOf[Array[Double]], value.asInstanceOf[Double])

  // --- loading and storing -------------------------------------------------------------------

  private def load(kind: ElemKind, seg: MemorySegment, pos: Long, stride: Long, n: Int, lane: AnyRef): Unit =
    kind match
      case ElemKind.U8 =>
        val a = lane.asInstanceOf[Array[Int]]
        var i = 0
        while i < n do { a(i) = seg.get(JAVA_BYTE, pos + i * stride) & 0xff; i += 1 }
      case ElemKind.Bool =>
        val a = lane.asInstanceOf[Array[Int]]
        var i = 0
        while i < n do { a(i) = if seg.get(JAVA_BYTE, pos + i * stride) != 0 then 1 else 0; i += 1 }
      // contiguous runs are copied in bulk; a stride of 0 (a broadcast or a fill) is one value
      case ElemKind.I32 =>
        val a = lane.asInstanceOf[Array[Int]]
        if stride == 1L then MemorySegment.copy(seg, JAVA_INT, pos * 4L, a, 0, n)
        else if stride == 0L then java.util.Arrays.fill(a, 0, n, seg.get(JAVA_INT, pos * 4L))
        else
          var i = 0
          while i < n do { a(i) = seg.get(JAVA_INT, (pos + i * stride) * 4L); i += 1 }
      case ElemKind.I64 =>
        val a = lane.asInstanceOf[Array[Long]]
        if stride == 1L then MemorySegment.copy(seg, JAVA_LONG, pos * 8L, a, 0, n)
        else if stride == 0L then java.util.Arrays.fill(a, 0, n, seg.get(JAVA_LONG, pos * 8L))
        else
          var i = 0
          while i < n do { a(i) = seg.get(JAVA_LONG, (pos + i * stride) * 8L); i += 1 }
      case ElemKind.F32 =>
        val a = lane.asInstanceOf[Array[Float]]
        if stride == 1L then MemorySegment.copy(seg, JAVA_FLOAT, pos * 4L, a, 0, n)
        else if stride == 0L then java.util.Arrays.fill(a, 0, n, seg.get(JAVA_FLOAT, pos * 4L))
        else
          var i = 0
          while i < n do { a(i) = seg.get(JAVA_FLOAT, (pos + i * stride) * 4L); i += 1 }
      case ElemKind.F64 =>
        val a = lane.asInstanceOf[Array[Double]]
        if stride == 1L then MemorySegment.copy(seg, JAVA_DOUBLE, pos * 8L, a, 0, n)
        else if stride == 0L then java.util.Arrays.fill(a, 0, n, seg.get(JAVA_DOUBLE, pos * 8L))
        else
          var i = 0
          while i < n do { a(i) = seg.get(JAVA_DOUBLE, (pos + i * stride) * 8L); i += 1 }

  private def store(kind: ElemKind, lane: AnyRef, n: Int, seg: MemorySegment, pos: Long, stride: Long): Unit =
    kind match
      case ElemKind.U8 | ElemKind.Bool =>
        val a = lane.asInstanceOf[Array[Int]]
        var i = 0
        while i < n do { seg.set(JAVA_BYTE, pos + i * stride, a(i).toByte); i += 1 }
      case ElemKind.I32 =>
        val a = lane.asInstanceOf[Array[Int]]
        if stride == 1L then MemorySegment.copy(a, 0, seg, JAVA_INT, pos * 4L, n)
        else
          var i = 0
          while i < n do { seg.set(JAVA_INT, (pos + i * stride) * 4L, a(i)); i += 1 }
      case ElemKind.I64 =>
        val a = lane.asInstanceOf[Array[Long]]
        if stride == 1L then MemorySegment.copy(a, 0, seg, JAVA_LONG, pos * 8L, n)
        else
          var i = 0
          while i < n do { seg.set(JAVA_LONG, (pos + i * stride) * 8L, a(i)); i += 1 }
      case ElemKind.F32 =>
        val a = lane.asInstanceOf[Array[Float]]
        if stride == 1L then MemorySegment.copy(a, 0, seg, JAVA_FLOAT, pos * 4L, n)
        else
          var i = 0
          while i < n do { seg.set(JAVA_FLOAT, (pos + i * stride) * 4L, a(i)); i += 1 }
      case ElemKind.F64 =>
        val a = lane.asInstanceOf[Array[Double]]
        if stride == 1L then MemorySegment.copy(a, 0, seg, JAVA_DOUBLE, pos * 8L, n)
        else
          var i = 0
          while i < n do { seg.set(JAVA_DOUBLE, (pos + i * stride) * 8L, a(i)); i += 1 }

  // --- instruction shapes: each call site gets a loop of its own -------------------------------

  private inline def ints1(a: Array[Int], d: Array[Int])(inline f: Int => Int): Instruction =
    new Instruction { def run(n: Int): Unit = { var i = 0; while i < n do { d(i) = f(a(i)); i += 1 } } }
  private inline def ints2(a: Array[Int], b: Array[Int], d: Array[Int])(inline f: (Int, Int) => Int): Instruction =
    new Instruction { def run(n: Int): Unit = { var i = 0; while i < n do { d(i) = f(a(i), b(i)); i += 1 } } }
  private inline def longs1(a: Array[Long], d: Array[Long])(inline f: Long => Long): Instruction =
    new Instruction { def run(n: Int): Unit = { var i = 0; while i < n do { d(i) = f(a(i)); i += 1 } } }
  private inline def longs2(a: Array[Long], b: Array[Long], d: Array[Long])(inline f: (Long, Long) => Long): Instruction =
    new Instruction { def run(n: Int): Unit = { var i = 0; while i < n do { d(i) = f(a(i), b(i)); i += 1 } } }
  private inline def floats1(a: Array[Float], d: Array[Float])(inline f: Float => Float): Instruction =
    new Instruction { def run(n: Int): Unit = { var i = 0; while i < n do { d(i) = f(a(i)); i += 1 } } }
  private inline def floats2(a: Array[Float], b: Array[Float], d: Array[Float])(inline f: (Float, Float) => Float): Instruction =
    new Instruction { def run(n: Int): Unit = { var i = 0; while i < n do { d(i) = f(a(i), b(i)); i += 1 } } }
  private inline def doubles1(a: Array[Double], d: Array[Double])(inline f: Double => Double): Instruction =
    new Instruction { def run(n: Int): Unit = { var i = 0; while i < n do { d(i) = f(a(i)); i += 1 } } }
  private inline def doubles2(a: Array[Double], b: Array[Double], d: Array[Double])(inline f: (Double, Double) => Double): Instruction =
    new Instruction { def run(n: Int): Unit = { var i = 0; while i < n do { d(i) = f(a(i), b(i)); i += 1 } } }

  /** An `F32` function computed in `F64` with `StrictMath`, rounded once. */
  private inline def viaDouble(inline f: Double => Double): Float => Float = x => f(x.toDouble).toFloat

  private def unaryInstruction(op: UnaryOp, kind: ElemKind, a: AnyRef, d: AnyRef): Instruction =
    def fail = throw new IllegalStateException(s"no ${op.name} for $kind")
    laneKind(kind) match
      case Lane.Ints =>
        val (x, y) = (a.asInstanceOf[Array[Int]], d.asInstanceOf[Array[Int]])
        (op, kind) match
          case (UnaryOp.Neg, ElemKind.U8)  => ints1(x, y)(v => (-v) & 0xff)
          case (UnaryOp.Neg, _)            => ints1(x, y)(v => -v)
          case (UnaryOp.Abs, ElemKind.U8)  => ints1(x, y)(v => v)
          case (UnaryOp.Abs, _)            => ints1(x, y)(v => math.abs(v))
          case (UnaryOp.Not, _)            => ints1(x, y)(v => v ^ 1)
          case _                           => fail
      case Lane.Longs =>
        val (x, y) = (a.asInstanceOf[Array[Long]], d.asInstanceOf[Array[Long]])
        op match
          case UnaryOp.Neg => longs1(x, y)(v => -v)
          case UnaryOp.Abs => longs1(x, y)(v => math.abs(v))
          case _           => fail
      case Lane.Floats =>
        val (x, y) = (a.asInstanceOf[Array[Float]], d.asInstanceOf[Array[Float]])
        op match
          case UnaryOp.Neg   => floats1(x, y)(v => -v)
          case UnaryOp.Abs   => floats1(x, y)(v => java.lang.Math.abs(v))
          case UnaryOp.Sqrt  => floats1(x, y)(viaDouble(StrictMath.sqrt))
          case UnaryOp.Exp   => floats1(x, y)(viaDouble(StrictMath.exp))
          case UnaryOp.Log   => floats1(x, y)(viaDouble(StrictMath.log))
          case UnaryOp.Sin   => floats1(x, y)(viaDouble(StrictMath.sin))
          case UnaryOp.Cos   => floats1(x, y)(viaDouble(StrictMath.cos))
          case UnaryOp.Tanh  => floats1(x, y)(viaDouble(StrictMath.tanh))
          case UnaryOp.Floor => floats1(x, y)(viaDouble(StrictMath.floor))
          case UnaryOp.Not   => fail
      case Lane.Doubles =>
        val (x, y) = (a.asInstanceOf[Array[Double]], d.asInstanceOf[Array[Double]])
        op match
          case UnaryOp.Neg   => doubles1(x, y)(v => -v)
          case UnaryOp.Abs   => doubles1(x, y)(v => java.lang.Math.abs(v))
          case UnaryOp.Sqrt  => doubles1(x, y)(StrictMath.sqrt)
          case UnaryOp.Exp   => doubles1(x, y)(StrictMath.exp)
          case UnaryOp.Log   => doubles1(x, y)(StrictMath.log)
          case UnaryOp.Sin   => doubles1(x, y)(StrictMath.sin)
          case UnaryOp.Cos   => doubles1(x, y)(StrictMath.cos)
          case UnaryOp.Tanh  => doubles1(x, y)(StrictMath.tanh)
          case UnaryOp.Floor => doubles1(x, y)(StrictMath.floor)
          case UnaryOp.Not   => fail

  private def binaryInstruction(op: BinaryOp, kind: ElemKind, a: AnyRef, b: AnyRef, d: AnyRef): Instruction =
    def fail = throw new IllegalStateException(s"no ${op.name} for $kind")
    laneKind(kind) match
      case Lane.Ints =>
        val (x, y, z) = (a.asInstanceOf[Array[Int]], b.asInstanceOf[Array[Int]], d.asInstanceOf[Array[Int]])
        (op, kind) match
          case (BinaryOp.Add, ElemKind.U8) => ints2(x, y, z)((p, q) => (p + q) & 0xff)
          case (BinaryOp.Sub, ElemKind.U8) => ints2(x, y, z)((p, q) => (p - q) & 0xff)
          case (BinaryOp.Mul, ElemKind.U8) => ints2(x, y, z)((p, q) => (p * q) & 0xff)
          case (BinaryOp.Div, ElemKind.U8) => ints2(x, y, z)((p, q) => if q == 0 then 255 else p / q)
          case (BinaryOp.Add, ElemKind.I32) => ints2(x, y, z)(_ + _)
          case (BinaryOp.Sub, ElemKind.I32) => ints2(x, y, z)(_ - _)
          case (BinaryOp.Mul, ElemKind.I32) => ints2(x, y, z)(_ * _)
          case (BinaryOp.Div, ElemKind.I32) => ints2(x, y, z)((p, q) => if q == 0 then -1 else p / q) // MIN / -1 is MIN
          case (BinaryOp.Rem, ElemKind.U8 | ElemKind.I32) => ints2(x, y, z)((p, q) => if q == 0 then p else p % q)
          case (BinaryOp.Min, ElemKind.U8 | ElemKind.I32) => ints2(x, y, z)((p, q) => math.min(p, q))
          case (BinaryOp.Max, ElemKind.U8 | ElemKind.I32) => ints2(x, y, z)((p, q) => math.max(p, q))
          case (BinaryOp.And, ElemKind.Bool) => ints2(x, y, z)(_ & _)
          case (BinaryOp.Or, ElemKind.Bool)  => ints2(x, y, z)(_ | _)
          case (BinaryOp.Xor, ElemKind.Bool) => ints2(x, y, z)(_ ^ _)
          case _                             => fail
      case Lane.Longs =>
        val (x, y, z) = (a.asInstanceOf[Array[Long]], b.asInstanceOf[Array[Long]], d.asInstanceOf[Array[Long]])
        op match
          case BinaryOp.Add => longs2(x, y, z)(_ + _)
          case BinaryOp.Sub => longs2(x, y, z)(_ - _)
          case BinaryOp.Mul => longs2(x, y, z)(_ * _)
          case BinaryOp.Div => longs2(x, y, z)((p, q) => if q == 0L then -1L else p / q)
          case BinaryOp.Rem => longs2(x, y, z)((p, q) => if q == 0L then p else p % q)
          case BinaryOp.Min => longs2(x, y, z)((p, q) => math.min(p, q))
          case BinaryOp.Max => longs2(x, y, z)((p, q) => math.max(p, q))
          case _            => fail
      case Lane.Floats =>
        val (x, y, z) = (a.asInstanceOf[Array[Float]], b.asInstanceOf[Array[Float]], d.asInstanceOf[Array[Float]])
        op match
          case BinaryOp.Add => floats2(x, y, z)(_ + _)
          case BinaryOp.Sub => floats2(x, y, z)(_ - _)
          case BinaryOp.Mul => floats2(x, y, z)(_ * _)
          case BinaryOp.Div => floats2(x, y, z)(_ / _)
          case BinaryOp.Rem => floats2(x, y, z)(_ % _)
          case BinaryOp.Min => floats2(x, y, z)((p, q) => java.lang.Math.min(p, q))
          case BinaryOp.Max => floats2(x, y, z)((p, q) => java.lang.Math.max(p, q))
          case BinaryOp.Pow => floats2(x, y, z)((p, q) => StrictMath.pow(p.toDouble, q.toDouble).toFloat)
          case _            => fail
      case Lane.Doubles =>
        val (x, y, z) = (a.asInstanceOf[Array[Double]], b.asInstanceOf[Array[Double]], d.asInstanceOf[Array[Double]])
        op match
          case BinaryOp.Add => doubles2(x, y, z)(_ + _)
          case BinaryOp.Sub => doubles2(x, y, z)(_ - _)
          case BinaryOp.Mul => doubles2(x, y, z)(_ * _)
          case BinaryOp.Div => doubles2(x, y, z)(_ / _)
          case BinaryOp.Rem => doubles2(x, y, z)(_ % _)
          case BinaryOp.Min => doubles2(x, y, z)((p, q) => java.lang.Math.min(p, q))
          case BinaryOp.Max => doubles2(x, y, z)((p, q) => java.lang.Math.max(p, q))
          case BinaryOp.Pow => doubles2(x, y, z)((p, q) => StrictMath.pow(p, q))
          case _            => fail

  private inline def bools[A](a: Array[A], b: Array[A], d: Array[Int])(inline f: (A, A) => Boolean): Instruction =
    new Instruction { def run(n: Int): Unit = { var i = 0; while i < n do { d(i) = if f(a(i), b(i)) then 1 else 0; i += 1 } } }

  private def compareInstruction(op: Comparison, kind: ElemKind, a: AnyRef, b: AnyRef, d: AnyRef): Instruction =
    val z = d.asInstanceOf[Array[Int]]
    // integer lanes hold U8 and Bool as their non-negative values, so they compare as numbers
    laneKind(kind) match
      case Lane.Ints =>
        val (x, y) = (a.asInstanceOf[Array[Int]], b.asInstanceOf[Array[Int]])
        op match
          case Comparison.Eq => bools(x, y, z)(_ == _)
          case Comparison.Ne => bools(x, y, z)(_ != _)
          case Comparison.Lt => bools(x, y, z)(_ < _)
          case Comparison.Le => bools(x, y, z)(_ <= _)
          case Comparison.Gt => bools(x, y, z)(_ > _)
          case Comparison.Ge => bools(x, y, z)(_ >= _)
      case Lane.Longs =>
        val (x, y) = (a.asInstanceOf[Array[Long]], b.asInstanceOf[Array[Long]])
        op match
          case Comparison.Eq => bools(x, y, z)(_ == _)
          case Comparison.Ne => bools(x, y, z)(_ != _)
          case Comparison.Lt => bools(x, y, z)(_ < _)
          case Comparison.Le => bools(x, y, z)(_ <= _)
          case Comparison.Gt => bools(x, y, z)(_ > _)
          case Comparison.Ge => bools(x, y, z)(_ >= _)
      case Lane.Floats =>
        val (x, y) = (a.asInstanceOf[Array[Float]], b.asInstanceOf[Array[Float]])
        op match
          case Comparison.Eq => bools(x, y, z)(_ == _)
          case Comparison.Ne => bools(x, y, z)(_ != _)
          case Comparison.Lt => bools(x, y, z)(_ < _)
          case Comparison.Le => bools(x, y, z)(_ <= _)
          case Comparison.Gt => bools(x, y, z)(_ > _)
          case Comparison.Ge => bools(x, y, z)(_ >= _)
      case Lane.Doubles =>
        val (x, y) = (a.asInstanceOf[Array[Double]], b.asInstanceOf[Array[Double]])
        op match
          case Comparison.Eq => bools(x, y, z)(_ == _)
          case Comparison.Ne => bools(x, y, z)(_ != _)
          case Comparison.Lt => bools(x, y, z)(_ < _)
          case Comparison.Le => bools(x, y, z)(_ <= _)
          case Comparison.Gt => bools(x, y, z)(_ > _)
          case Comparison.Ge => bools(x, y, z)(_ >= _)

  private inline def chosen[A](p: Array[Int], t: Array[A], f: Array[A], d: Array[A]): Instruction =
    new Instruction { def run(n: Int): Unit = { var i = 0; while i < n do { d(i) = if p(i) != 0 then t(i) else f(i); i += 1 } } }

  private def selectInstruction(kind: ElemKind, p: AnyRef, t: AnyRef, f: AnyRef, d: AnyRef): Instruction =
    val c = p.asInstanceOf[Array[Int]]
    laneKind(kind) match
      case Lane.Ints    => chosen(c, t.asInstanceOf[Array[Int]], f.asInstanceOf[Array[Int]], d.asInstanceOf[Array[Int]])
      case Lane.Longs   => chosen(c, t.asInstanceOf[Array[Long]], f.asInstanceOf[Array[Long]], d.asInstanceOf[Array[Long]])
      case Lane.Floats  => chosen(c, t.asInstanceOf[Array[Float]], f.asInstanceOf[Array[Float]], d.asInstanceOf[Array[Float]])
      case Lane.Doubles => chosen(c, t.asInstanceOf[Array[Double]], f.asInstanceOf[Array[Double]], d.asInstanceOf[Array[Double]])

  // --- casts, by the cast primitive's rules ---------------------------------------------------

  private inline def converted[A, B](a: Array[A], d: Array[B])(inline f: A => B): Instruction =
    new Instruction { def run(n: Int): Unit = { var i = 0; while i < n do { d(i) = f(a(i)); i += 1 } } }

  private def castInstruction(from: ElemKind, to: ElemKind, a: AnyRef, d: AnyRef): Instruction =
    // every source as a Long (integers and Bool, exactly) or a Double (floating point, exactly)
    laneKind(from) match
      case Lane.Ints    => fromInteger(to, d)(buf => converted(a.asInstanceOf[Array[Int]], buf)(v => v.toLong))
      case Lane.Longs   => fromInteger(to, d)(buf => converted(a.asInstanceOf[Array[Long]], buf)(v => v))
      case Lane.Floats  => fromFloating(to, d)(buf => converted(a.asInstanceOf[Array[Float]], buf)(v => v.toDouble))
      case Lane.Doubles => fromFloating(to, d)(buf => converted(a.asInstanceOf[Array[Double]], buf)(v => v))

  // Converts through a staging lane: `stage(buffer)` copies the source into `buffer` as Longs
  // or Doubles, then the conversion to the target follows.
  private def fromInteger(to: ElemKind, d: AnyRef)(stage: Array[Long] => Instruction): Instruction =
    val buffer = new Array[Long](Block)
    val first  = stage(buffer)
    val second: Instruction = to match
      case ElemKind.U8   => converted(buffer, d.asInstanceOf[Array[Int]])(v => (v & 0xffL).toInt)
      case ElemKind.I32  => converted(buffer, d.asInstanceOf[Array[Int]])(_.toInt)
      case ElemKind.I64  => converted(buffer, d.asInstanceOf[Array[Long]])(v => v)
      case ElemKind.F32  => converted(buffer, d.asInstanceOf[Array[Float]])(_.toFloat)
      case ElemKind.F64  => converted(buffer, d.asInstanceOf[Array[Double]])(_.toDouble)
      case ElemKind.Bool => converted(buffer, d.asInstanceOf[Array[Int]])(v => if v != 0L then 1 else 0)
    new Instruction { def run(n: Int): Unit = { first.run(n); second.run(n) } }

  private def fromFloating(to: ElemKind, d: AnyRef)(stage: Array[Double] => Instruction): Instruction =
    val buffer = new Array[Double](Block)
    val first  = stage(buffer)
    val second: Instruction = to match
      case ElemKind.U8 =>
        converted(buffer, d.asInstanceOf[Array[Int]])(v => if v.isNaN then 0 else math.max(0.0, math.min(255.0, v)).toInt)
      case ElemKind.I32  => converted(buffer, d.asInstanceOf[Array[Int]])(_.toInt) // truncates, saturates, NaN to 0
      case ElemKind.I64  => converted(buffer, d.asInstanceOf[Array[Long]])(_.toLong)
      case ElemKind.F32  => converted(buffer, d.asInstanceOf[Array[Float]])(_.toFloat)
      case ElemKind.F64  => converted(buffer, d.asInstanceOf[Array[Double]])(v => v)
      case ElemKind.Bool => converted(buffer, d.asInstanceOf[Array[Int]])(v => if v != 0.0 then 1 else 0) // NaN is true
    new Instruction { def run(n: Int): Unit = { first.run(n); second.run(n) } }

end MapEvaluator
