package bmaso.tensoralg.pjrt

import java.lang.foreign.Arena
import java.lang.foreign.ValueLayout.JAVA_BYTE

import scala.collection.mutable

import bmaso.tensoralg.*

/** Translates a program, compiled for particular sizes, into a StableHLO module: MLIR text,
  * with one function, `@main`, taking the program's inputs and returning its outputs, in port
  * order.
  *
  * '''Axes.''' StableHLO's tensors have positional axes, laid out row-major (the last axis
  * varies fastest); ours have named dimensions, with `_X` varying fastest. A tensor's axes are
  * the dimensions of its support, highest first, so the two layouts agree and memory is copied
  * between them unchanged: `Shape(_X := 3, _Y := 2)` is `tensor<2x3xT>`, and a scalar
  * `tensor<T>`. Dimensions of size 1 have no axis, so an operation that adds or removes one
  * also reshapes.
  *
  * '''Syntax.''' Operations are written in MLIR's generic form,
  * `"stablehlo.slice"(%v1) {…} : (tensor<…>) -> tensor<…>`, which every StableHLO version
  * parses.
  */
private[pjrt] object StableHlo:

  /** The StableHLO element type of `kind`. */
  def elementType(kind: ElemKind): String = kind match
    case ElemKind.U8  => "ui8"
    case ElemKind.I32 => "i32"
    case ElemKind.I64 => "i64"
    case ElemKind.F32 => "f32"
    case ElemKind.F64 => "f64"
    case ElemKind.Bool => "i1"

  /** How `stablehlo.compare` compares elements of `kind`. */
  def comparisonType(kind: ElemKind): String = kind match
    case ElemKind.F32 | ElemKind.F64  => "FLOAT"
    case ElemKind.I32 | ElemKind.I64  => "SIGNED"
    case ElemKind.U8 | ElemKind.Bool  => "UNSIGNED"

  /** The dimensions of `shape` that have axes, outermost first. */
  def axes(shape: Shape): List[Dim] = shape.support.toList.reverse

  /** The sizes of `shape`'s axes, outermost first: the array dimensions PJRT buffers use. */
  def sizes(shape: Shape): List[Long] = axes(shape).map(shape(_))

  /** `tensor<2x3xui8>`, or `tensor<f32>` for no axes. */
  def tensorType(sizes: List[Long], kind: ElemKind): String = tensorTypeOf(sizes, elementType(kind))

  /** A tensor type with any element type, such as `i1` for the results of comparisons. */
  def tensorTypeOf(sizes: List[Long], element: String): String =
    if sizes.isEmpty then s"tensor<$element>" else s"tensor<${sizes.mkString("x")}x$element>"

  /** The StableHLO type of a tensor of `shape` and `kind`. */
  def tensorType(shape: Shape, kind: ElemKind): String = tensorType(sizes(shape), kind)

  /** Windows of at most this many positions are written as shifted copies, stacked and
    * reduced; larger ones as a `reduce_window`. */
  val UnrolledWindowLimit: Long = 32L

  /** The module for `program`, with each node's concrete shape in `shapes`. */
  /** Kernels of more elements than this are correlated by a `convolution`; smaller ones are
    * expanded, which XLA fuses into one loop. Measured on XLA's CPU plugin in 3c.3, where the
    * convolution was faster at every size from 3 × 3 (36–45 ms against 48–52 ms at 1024 ×
    * 1024) to 27 × 27, so every floating-point kernel is a convolution. */
  val ConvolutionThreshold: Long = 0L

  /** The composites the PJRT executor implements directly: `reduceWindow`, as shifted copies
    * or a `reduce_window`; `wrapped`, as concatenations, behind an `optimization_barrier` if the [[Lowering]] asks for one; and
    * `crossCorrelate` of floating-point tensors with kernels of more than
    * [[ConvolutionThreshold]] elements, as a `convolution` at the highest precision. It
    * expands any other. */
  def implementsDirectly(c: Composite[?]): Boolean = implementsDirectly(Lowering.cpu)(c)

  /** The composites the PJRT executor implements directly under `lowering`: as
    * [[implementsDirectly]], for every lowering so far. */
  def implementsDirectly(@annotation.unused lowering: Lowering)(c: Composite[?]): Boolean = c.params match
    case _: ReduceWindowParams => true
    case _: WrappedParams      => true
    case p: CrossCorrelateParams =>
      val kind = c.elemType.kind
      (kind == ElemKind.F32 || kind == ElemKind.F64) && p.dims.nonEmpty && p.kernel.elementCount > ConvolutionThreshold

  def module(program: Program[?, ?], shapes: Map[Expr[?], Shape], lowering: Lowering = Lowering.cpu): String =
    Emitter(program, shapes, lowering).emit()

  /** The module running a chunk of `loop`'s iterations as one `while`, with each node's
    * concrete shape in `bodyShapes` and `conditionShapes`.
    *
    * `@main` takes the state's tensors and a scalar `i64`, the most iterations to run. Before
    * each iteration, including the first, it stops if the loop's condition holds for the
    * state. It returns the new state, the number of iterations run, and whether the condition
    * holds for the new state. The body and the condition are private functions, called from
    * the `while`'s regions; with no condition, a constant `false` takes its place.
    */
  def loopModule(
      loop: Loop[?], bodyShapes: Map[Expr[?], Shape], conditionShapes: Map[Expr[?], Shape], lowering: Lowering = Lowering.cpu
  ): String =
    val state   = loop.state.map(in => tensorType(bodyShapes(in), in.elemType.kind))
    val n       = state.size
    val i64     = "tensor<i64>"
    val i1      = "tensor<i1>"
    val carried = List(i64, i64, i1) ++ state
    def tuple(ts: List[String]) = ts.mkString("(", ", ", ")")
    def call(result: String, f: String, args: List[String], results: List[String], indent: String): String =
      val out = if results.size == 1 then results.head else tuple(results)
      s"$indent$result = func.call @$f(${args.mkString(", ")}) : ${tuple(state)} -> $out"
    val falseConst = s""""stablehlo.constant"() {value = dense<false> : $i1} : () -> $i1"""
    def held(result: String, args: List[String], indent: String): String =
      if loop.condition.isDefined then call(result, "condition", args, List(i1), indent)
      else s"$indent$result = $falseConst"

    val args   = state.indices.map(k => s"%arg$k").toList
    val sArgs  = state.indices.map(k => s"%s$k").toList
    val next   = if n == 1 then List("%next") else (0 until n).map(k => s"%next#$k").toList
    val nextDecl = if n == 1 then "%next" else s"%next:$n"
    val block  = s"^bb0(%k: $i64, %n: $i64, %h: $i1, ${sArgs.zip(state).map((a, t) => s"$a: $t").mkString(", ")}):"
    val results = (3 until 3 + n).map(k => s"%loop#$k").toList ++ List("%loop#0", "%loop#2")

    val body = Emitter(loop.body, bodyShapes, lowering).function("body", isPrivate = true)
    val condition =
      loop.condition.toList.flatMap(c => Emitter(c, conditionShapes, lowering).function("condition", isPrivate = true))
    val main = List(
      s"  func.func @main(${args.zip(state).map((a, t) => s"$a: $t").mkString(", ")}, %steps: $i64) -> ${tuple(state ++ List(i64, i1))} {",
      s"""    %zero = "stablehlo.constant"() {value = dense<0> : $i64} : () -> $i64""",
      held("%held", args, "    "),
      s"""    %loop:${carried.size} = "stablehlo.while"(%zero, %steps, %held, ${args.mkString(", ")}) ({""",
      s"    $block",
      s"""      %more = "stablehlo.compare"(%k, %n) {comparison_direction = #stablehlo<comparison_direction LT>, compare_type = #stablehlo<comparison_type SIGNED>} : ($i64, $i64) -> $i1""",
      s"""      %go = "stablehlo.not"(%h) : ($i1) -> $i1""",
      s"""      %c = "stablehlo.and"(%more, %go) : ($i1, $i1) -> $i1""",
      s"""      "stablehlo.return"(%c) : ($i1) -> ()""",
      "    }, {",
      s"    $block",
      call(nextDecl, "body", sArgs, state, "      "),
      held("%h2", next, "      "),
      s"""      %one = "stablehlo.constant"() {value = dense<1> : $i64} : () -> $i64""",
      s"""      %k2 = "stablehlo.add"(%k, %one) : ($i64, $i64) -> $i64""",
      s"""      "stablehlo.return"(%k2, %n, %h2, ${next.mkString(", ")}) : ${tuple(carried)} -> ()""",
      s"    }) : ${tuple(carried)} -> ${tuple(carried)}",
      s"    func.return ${results.mkString(", ")} : ${(state ++ List(i64, i1)).mkString(", ")}",
      "  }"
    )
    (List("module {") ++ body ++ condition ++ main ++ List("}")).mkString("", "\n", "\n")

  /** `module` with every constant over 64 bytes shortened, for reading in `explain`. */
  def abbreviated(module: String): String =
    """dense<"0x([0-9A-F]+)">""".r.replaceAllIn(
      module,
      m =>
        val hex = m.group(1)
        if hex.length <= 128 then java.util.regex.Matcher.quoteReplacement(m.matched)
        else java.util.regex.Matcher.quoteReplacement(s"""dense<"0x${hex.take(16)}…"> /* ${hex.length / 2} bytes */""")
    )

  /** The raw bytes of `values`, host values of `et`, as upper-case hex. */
  private def hex(et: ElemType[?], values: Seq[Any]): String =
    val step  = et.byteSize.toLong
    val arena = Arena.ofConfined()
    try
      val segment = arena.allocate(math.max(1L, values.length * step), 8)
      var k       = 0
      while k < values.length do
        et.write(segment, k * step, values(k).asInstanceOf[et.Host])
        k += 1
      segment.asSlice(0, values.length * step).toArray(JAVA_BYTE).map(b => f"${b & 0xff}%02X").mkString
    finally arena.close()

  /** The initial value of a reduction: the identity of its combining operation. */
  def initial(op: Reduction, kind: ElemKind): Any = Reduction.identity(op, kind)

  /** The StableHLO operation combining elements for a reduction. */
  def combiner(op: Reduction): String = op match
    case Reduction.Sum     => "add"
    case Reduction.Product => "multiply"
    case Reduction.Max     => "maximum"
    case Reduction.Min     => "minimum"

  /** The lowest and highest values of an integer element type, as host values. */
  def integerRange(kind: ElemKind): (Any, Any) = kind match
    case ElemKind.U8  => (0, 255)
    case ElemKind.I32 => (Int.MinValue, Int.MaxValue)
    case ElemKind.I64 => (Long.MinValue, Long.MaxValue)
    case ElemKind.Bool => (false, true)
    case other        => throw new IllegalArgumentException(s"$other is not an integer type")

  /** For a cast from floating-point `from` to integer `to`: the bound at and above which the
    * result saturates to the highest value (`hi + 1`, a power of two, always exact), and the
    * comparison and bound below which it saturates to the lowest: `LE lo − 1` when `lo − 1` is
    * exactly representable, otherwise `LT lo` (no value lies between them then), as host
    * values of `from`. */
  def saturationBounds(to: ElemKind, from: ElemKind): (Any, (String, Any)) =
    val bounds: (Double, Double) = to match
      case ElemKind.U8  => (256.0, 0.0)
      case ElemKind.I32 => (2147483648.0, -2147483648.0)
      case ElemKind.I64 => (9.223372036854775808e18, -9.223372036854775808e18)
      case other        => throw new IllegalArgumentException(s"$other is not an integer type")
    val (hiPlus1, lo) = bounds
    def asFrom(d: Double): Any = if from == ElemKind.F32 then d.toFloat else d
    def exact(d: Double): Boolean = if from == ElemKind.F32 then d.toFloat.toDouble == d else true
    val loMinus1 = BigDecimal(lo) - 1
    val belowRule =
      if exact(loMinus1.toDouble) && BigDecimal(loMinus1.toDouble) == loMinus1 then ("LE", asFrom(loMinus1.toDouble))
      else ("LT", asFrom(lo))
    (asFrom(hiPlus1), belowRule)

  /** A dense literal of `values`, host values of `kind` in layout order, for a tensor whose axes
    * have `sizes`: raw bytes in hex, exact for every value, NaN and -0.0 included; or, for
    * `Bool`, whose packing MLIR's hex form leaves to the implementation, `true` and `false`,
    * nested by axis (or one value for a splat). */
  def dense(kind: ElemKind, values: Seq[Any], sizes: List[Long]): String =
    if kind != ElemKind.Bool then s"""dense<"0x${hex(ElemType.of(kind), values)}">"""
    else if values.distinct.size == 1 then s"dense<${values.head}>"
    else
      def nest(from: Int, dims: List[Long]): String = dims match
        case Nil => values(from).toString
        case n :: rest =>
          val step = rest.product.toInt
          (0 until n.toInt).map(k => nest(from + k * step, rest)).mkString("[", ", ", "]")
      s"dense<${nest(0, sizes)}>"

  private def i64s(values: Seq[Long]): String = s"array<i64${if values.isEmpty then "" else values.mkString(": ", ", ", "")}>"

  /** Writes one module. */
  private final class Emitter(program: Program[?, ?], shapes: Map[Expr[?], Shape], lowering: Lowering):

    private val lines  = mutable.ArrayBuffer.empty[String]
    private val values = mutable.HashMap.empty[Expr[?], String]
    private var indent = "    " // deeper inside a region, such as a reduction's body

    private def typeOf(e: Expr[?]): String = tensorType(shapes(e), e.elemType.kind)

    // One operation, in generic form, giving `result`.
    private def op(result: String, name: String, operands: List[(String, String)], attrs: String, out: String): String =
      val attributes = if attrs.isEmpty then "" else s" {$attrs}"
      lines += s"""$indent$result = "stablehlo.$name"(${operands.map(_._1).mkString(", ")})$attributes : """ +
        s"""(${operands.map(_._2).mkString(", ")}) -> $out"""
      result

    // A tensor with `sizes` and every element `value`, a host value of `kind`: a scalar
    // constant, broadcast to the shape. (A constant of the whole shape would be kept in memory
    // by XLA, and read like any other tensor; a broadcast scalar is folded into the kernels.)
    private def splat(result: String, kind: ElemKind, value: Any, sizes: List[Long]): String =
      val scalar = tensorType(Nil, kind)
      if sizes.isEmpty then op(result, "constant", Nil, s"""value = ${StableHlo.dense(kind, List(value), Nil)} : $scalar""", scalar)
      else
        val c = op(s"${result}_c", "constant", Nil, s"""value = ${StableHlo.dense(kind, List(value), Nil)} : $scalar""", scalar)
        op(result, "broadcast_in_dim", List((c, scalar)), s"broadcast_dimensions = ${i64s(Nil)}", tensorType(sizes, kind))

    // A comparison of `a` and `b`, both of type `t` with `sizes`, giving booleans; with
    // `kind`, the comparison type is written out.
    private def compare(
        result: String, direction: String, a: String, b: String, t: String, sizes: List[Long],
        kind: Option[ElemKind] = None
    ): String =
      val compareType = kind.fold("")(k => s", compare_type = #stablehlo<comparison_type ${StableHlo.comparisonType(k)}>")
      op(
        result,
        "compare",
        List((a, t), (b, t)),
        s"comparison_direction = #stablehlo<comparison_direction $direction>$compareType",
        tensorTypeOf(sizes, "i1")
      )

    private def select(result: String, pred: String, onTrue: String, onFalse: String, t: String, sizes: List[Long]): String =
      op(result, "select", List((pred, tensorTypeOf(sizes, "i1")), (onTrue, t), (onFalse, t)), "", t)

    // A reduction's body region: `^bb0(a, b):`, the combination, and its return, for the lines
    // between a reduce's `({` and `})`.
    private def body(name: String, op: Reduction, kind: ElemKind): Unit =
      val scalar = tensorType(Nil, kind)
      val (a, b) = (s"${name}_a", s"${name}_b")
      lines += s"""    ^bb0($a: $scalar, $b: $scalar):"""
      indent = "      "
      val result = (op, kind.isInteger) match
        case (Reduction.Max, _) if kind == ElemKind.Bool =>
          this.op(s"${name}_r", "or", List((a, scalar), (b, scalar)), "", scalar)
        case (Reduction.Min, _) if kind == ElemKind.Bool =>
          this.op(s"${name}_r", "and", List((a, scalar), (b, scalar)), "", scalar)
        case (Reduction.Max | Reduction.Min, false) => floatingExtreme(name, op == Reduction.Max, a, b, kind)
        case (other, _) => this.op(s"${name}_r", StableHlo.combiner(other), List((a, scalar), (b, scalar)), "", scalar)
      lines += s"""$indent"stablehlo.return"($result) : ($scalar) -> ()"""
      indent = "    "

    // The larger (`max`) or smaller of `a` and `b` (scalars, or tensors with `sizes`), written out with comparisons
    // and selects: NaN wins, and -0.0 is smaller than 0.0. StableHLO's own `maximum` and
    // `minimum` don't promise either (XLA's CPU backend drops NaNs by default), comparisons do.
    private def floatingExtreme(name: String, max: Boolean, a: String, b: String, kind: ElemKind, sizes: List[Long] = Nil): String =
      val t       = tensorType(sizes, kind)
      def bool    = tensorTypeOf(sizes, "i1")
      val nanA    = compare(s"${name}_nana", "NE", a, a, t, sizes)
      val nanB    = compare(s"${name}_nanb", "NE", b, b, t, sizes)
      val aWins   = compare(s"${name}_awins", if max then "GT" else "LT", a, b, t, sizes)
      val bWins   = compare(s"${name}_bwins", if max then "LT" else "GT", a, b, t, sizes)
      // a tie: equal values have the same bits, except +0.0 and -0.0, which the sign bit
      // resolves, read through a bitcast to the integer of the same width: for `max` the
      // one without it, for `min` the one with it. (Arithmetic, such as +0 + -0 being +0,
      // isn't safe here: XLA's GPU compiler doesn't keep signed zeros through it.)
      val bitsKind = if kind == ElemKind.F32 then ElemKind.I32 else ElemKind.I64
      val bitsT    = tensorType(sizes, bitsKind)
      val bitsA    = op(s"${name}_bitsa", "bitcast_convert", List((a, t)), "", bitsT)
      val bitsZero = splat(s"${name}_bitszero", bitsKind, ElemType.of(bitsKind).zero, sizes)
      val signA    = compare(s"${name}_signa", "LT", bitsA, bitsZero, bitsT, sizes, Some(bitsKind))
      val tie =
        if max then op(s"${name}_tie", "select", List((signA, bool), (b, t), (a, t)), "", t)
        else op(s"${name}_tie", "select", List((signA, bool), (a, t), (b, t)), "", t)
      val r1  = op(s"${name}_r1", "select", List((bWins, bool), (b, t), (tie, t)), "", t)
      val r2  = op(s"${name}_r2", "select", List((aWins, bool), (a, t), (r1, t)), "", t)
      val r3  = op(s"${name}_r3", "select", List((nanB, bool), (b, t), (r2, t)), "", t)
      op(s"${name}_r", "select", List((nanA, bool), (a, t), (r3, t)), "", t)

    // A map: one value of the result's shape per node of its formula, in dependency order, so
    // a node used twice is computed once; XLA fuses them. Scalar operands are broadcast, and
    // literals are constants of the result's shape. Where StableHLO leaves a result to the
    // implementation, or differs from the operations reference, it is written out. A
    // block-valued map computes each result over the shape iterated over, sharing the nodes
    // the formulas share, and concatenates them along the result block's dimensions.
    private def mapped(m: Mapped[?], name: String): String =
      val full = shapes(m)
      val out  = Shape(full.support.toList.filterNot(m.result.support.contains).map(d => d := full(d))*)
      val sz   = sizes(out)
      val bt  = tensorTypeOf(sz, "i1")
      def t(kind: ElemKind): String = tensorType(sz, kind)
      val operands = m.operands.zipWithIndex.map { (e, k) =>
        if shapes(e) == out then values(e)
        else op(s"${name}_op$k", "broadcast_in_dim", List((values(e), typeOf(e))), s"broadcast_dimensions = ${i64s(Nil)}", t(e.elemType.kind))
      }
      val roots = m.formulas.toList.asInstanceOf[List[Scalar[?]]]
      val nodes = ScalarNodes.inOrderAll(roots)
      val names = new java.util.IdentityHashMap[Scalar[?], String]()
      def v(s: Scalar[?]): String = names.get(s)
      def constant(n: String, kind: ElemKind, value: Any): String = splat(n, kind, value, sz)
      def isSigned(kind: ElemKind): Boolean = kind == ElemKind.I32 || kind == ElemKind.I64

      // Integer division or remainder: the divisor is made safe (1) where it is 0, or where the
      // most negative value is divided by -1, which can trap; then the results the operations
      // reference gives: x / 0 is -1 (255 for U8), MIN / -1 is MIN, x % 0 is x, MIN % -1 is 0.
      def integerDivision(n: String, divide: Boolean, a: String, b: String, kind: ElemKind): String =
        val ty     = t(kind)
        val et     = ElemType.of(kind)
        val zero   = constant(s"${n}_zero", kind, et.zero)
        val one    = constant(s"${n}_one", kind, et.one)
        val byZero = compare(s"${n}_byzero", "EQ", b, zero, ty, sz, Some(kind))
        val overflow =
          if !isSigned(kind) then None
          else
            val (lowest, _) = StableHlo.integerRange(kind)
            val minusOne    = constant(s"${n}_m1", kind, if kind == ElemKind.I64 then -1L else -1)
            val isLowest    = compare(s"${n}_islow", "EQ", a, constant(s"${n}_low", kind, lowest), ty, sz, Some(kind))
            val byMinusOne  = compare(s"${n}_bym1", "EQ", b, minusOne, ty, sz, Some(kind))
            Some((op(s"${n}_ovf", "and", List((isLowest, bt), (byMinusOne, bt)), "", bt), lowest))
        val unsafe = overflow.fold(byZero)((o, _) => op(s"${n}_unsafe", "or", List((byZero, bt), (o, bt)), "", bt))
        val safe   = select(s"${n}_safe", unsafe, one, b, ty, sz)
        val q      = op(s"${n}_q", if divide then "divide" else "remainder", List((a, ty), (safe, ty)), "", ty)
        if divide then
          val r1 = overflow.fold(q)((o, lowest) => select(s"${n}_r1", o, constant(s"${n}_lowr", kind, lowest), q, ty, sz))
          val byZeroResult = constant(s"${n}_dz", kind, if kind == ElemKind.U8 then 255 else if kind == ElemKind.I64 then -1L else -1)
          select(n, byZero, byZeroResult, r1, ty, sz)
        else
          val r1 = overflow.fold(q)((o, _) => select(s"${n}_r1", o, zero, q, ty, sz))
          select(n, byZero, a, r1, ty, sz)

      def unary(n: String, u: ScalarUnary[?]): String =
        val kind = u.elemType.kind
        val a    = v(u.a)
        val ty   = t(kind)
        def plain(opName: String) = op(n, opName, List((a, ty)), "", ty)
        u.op match
          case UnaryOp.Neg if kind == ElemKind.U8 =>
            op(n, "subtract", List((constant(s"${n}_zero", kind, 0), ty), (a, ty)), "", ty)
          case UnaryOp.Neg => plain("negate")
          case UnaryOp.Abs if kind == ElemKind.U8 => a
          case UnaryOp.Abs if isSigned(kind) =>
            // the most negative value is its own absolute value: negate wraps
            val negative = compare(s"${n}_neg", "LT", a, constant(s"${n}_zero", kind, ElemType.of(kind).zero), ty, sz, Some(kind))
            select(n, negative, op(s"${n}_minus", "negate", List((a, ty)), "", ty), a, ty, sz)
          case UnaryOp.Abs   => plain("abs")
          case UnaryOp.Not   => plain("not")
          case UnaryOp.Sqrt  => plain("sqrt")
          case UnaryOp.Exp   => plain("exponential")
          case UnaryOp.Log   => plain("log")
          case UnaryOp.Sin   => plain("sine")
          case UnaryOp.Cos   => plain("cosine")
          case UnaryOp.Tanh  => plain("tanh")
          case UnaryOp.Floor => plain("floor")

      def binary(n: String, b: ScalarBinary[?]): String =
        val kind = b.elemType.kind
        val (x, y) = (v(b.a), v(b.b))
        val ty   = t(kind)
        def plain(opName: String) = op(n, opName, List((x, ty), (y, ty)), "", ty)
        val floating = !kind.isInteger
        b.op match
          case BinaryOp.Add => plain("add")
          case BinaryOp.Sub => plain("subtract")
          case BinaryOp.Mul => plain("multiply")
          case BinaryOp.Div => if floating then plain("divide") else integerDivision(n, divide = true, x, y, kind)
          case BinaryOp.Rem => if floating then plain("remainder") else integerDivision(n, divide = false, x, y, kind)
          case BinaryOp.Min => if floating then floatingExtreme(n, max = false, x, y, kind, sz) else plain("minimum")
          case BinaryOp.Max => if floating then floatingExtreme(n, max = true, x, y, kind, sz) else plain("maximum")
          case BinaryOp.Pow =>
            // StrictMath.pow's corners where XLA's power, following C, differs: ±1 to an
            // infinite or NaN power is NaN, not 1
            val r       = op(s"${n}_pow", "power", List((x, ty), (y, ty)), "", ty)
            val one     = constant(s"${n}_one", kind, if kind == ElemKind.F32 then 1f else 1.0)
            val inf     = constant(s"${n}_inf", kind, if kind == ElemKind.F32 then Float.PositiveInfinity else Double.PositiveInfinity)
            val nan     = constant(s"${n}_nan", kind, if kind == ElemKind.F32 then Float.NaN else Double.NaN)
            val unit    = compare(s"${n}_unit", "EQ", op(s"${n}_absx", "abs", List((x, ty)), "", ty), one, ty, sz, Some(kind))
            val infY    = compare(s"${n}_infy", "EQ", op(s"${n}_absy", "abs", List((y, ty)), "", ty), inf, ty, sz, Some(kind))
            val nanY    = compare(s"${n}_nany", "NE", y, y, ty, sz, Some(kind))
            val special = op(s"${n}_special", "or", List((infY, bt), (nanY, bt)), "", bt)
            val corner  = op(s"${n}_corner", "and", List((unit, bt), (special, bt)), "", bt)
            select(n, corner, nan, r, ty, sz)
          case BinaryOp.And => plain("and")
          case BinaryOp.Or  => plain("or")
          case BinaryOp.Xor => plain("xor")

      nodes.zipWithIndex.foreach { (s, k) =>
        val n = if !m.blockValued && (s eq m.formula) then name else s"${name}_node$k"
        val value = s match
          case p: ScalarParam[?]   => operands(p.index)
          case l: ScalarLiteral[?] => constant(n, l.elemType.kind, l.value)
          case p: ScalarPosition   =>
            // the index along the dimension's axis, or 0 along a dimension outside the support
            axes(out).indexOf(p.dim) match
              case -1   => constant(n, ElemKind.I32, 0)
              case axis => op(n, "iota", Nil, s"iota_dimension = $axis : i64", t(ElemKind.I32))
          case u: ScalarUnary[?]   => unary(n, u)
          case b: ScalarBinary[?]  => binary(n, b)
          case c: ScalarCompare[?] =>
            val direction = c.op match
              case Comparison.Eq => "EQ"
              case Comparison.Ne => "NE"
              case Comparison.Lt => "LT"
              case Comparison.Le => "LE"
              case Comparison.Gt => "GT"
              case Comparison.Ge => "GE"
            val kind = c.a.elemType.kind
            compare(n, direction, v(c.a), v(c.b), t(kind), sz, Some(kind))
          case sel: ScalarSelect[?] => select(n, v(sel.p), v(sel.onTrue), v(sel.onFalse), t(sel.elemType.kind), sz)
          case c: ScalarCast[?]     => castValue(n, v(c.a), c.a.elemType.kind, c.elemType.kind, sz)
        names.put(s, value)
      }
      if !m.blockValued then v(m.formula)
      else
        // each result with size-1 axes for the block's dimensions, then joined along them
        val kind      = m.elemType.kind
        val blockDims = m.result.support.toList
        val resultAt  = m.result.indices.toList.zip(roots).map((i, f) => (blockDims.map(i(_)), f)).toMap
        val fullAxes  = axes(full)
        def sizesWith(expanded: Set[Dim]): List[Long] =
          fullAxes.map(d => if blockDims.contains(d) && !expanded(d) then 1L else full(d))
        var count = 0
        def fresh(): String =
          count += 1
          s"${name}_part$count"
        def assemble(ds: List[Dim], at: Map[Dim, Long], last: Boolean): String = ds match
          case Nil =>
            val f = resultAt(blockDims.map(d => at.getOrElse(d, 0L)))
            reshaped(fresh(), v(f), tensorType(sz, kind), tensorType(sizesWith(Set.empty), kind))
          case d :: rest =>
            val parts = (0L until m.result(d)).toList.map(j => assemble(rest, at + (d -> j), last = false))
            val in    = tensorType(sizesWith(rest.toSet), kind)
            val joined = tensorType(sizesWith(rest.toSet + d), kind)
            op(if last then name else fresh(), "concatenate", parts.map((_, in)), s"dimension = ${fullAxes.indexOf(d)} : i64", joined)
        assemble(blockDims, Map.empty, last = true)

    // `in`, of element kind `from` with `sz`, converted to `to` by the cast primitive's rules.
    private def castValue(name: String, in: String, from: ElemKind, to: ElemKind, sz: List[Long]): String =
      val kind   = to
      val t      = tensorType(sz, from)
      val target = tensorType(sz, to)
      if from == kind then in
      else if kind == ElemKind.Bool then
        // to Bool: whether the value isn't zero (NaN is true, -0.0 false)
        val zero = splat(s"${name}_zero", from, ElemType.of(from).zero, sz)
        compare(name, "NE", in, zero, t, sz, Some(from))
      else if from.isInteger || !kind.isInteger then op(name, "convert", List((in, t)), "", target)
      else
        // Floating point to integer: truncate, saturate, NaN to 0. `convert` is only relied
        // on for values in range; out-of-range conversions are implementation-defined.
        val (lo, hi)        = StableHlo.integerRange(kind)
        val (above, below)  = StableHlo.saturationBounds(kind, from)
        val converted       = op(s"${name}_conv", "convert", List((in, t)), "", target)
        val aboveBound      = splat(s"${name}_hib", from, above, sz)
        val big             = compare(s"${name}_big", "GE", in, aboveBound, t, sz)
        val (dir, belowVal) = below
        val belowBound      = splat(s"${name}_lob", from, belowVal, sz)
        val small           = compare(s"${name}_small", dir, in, belowBound, t, sz)
        val nan             = compare(s"${name}_nan", "NE", in, in, t, sz)
        val hiValue         = splat(s"${name}_hi", kind, hi, sz)
        val loValue         = splat(s"${name}_lo", kind, lo, sz)
        val zero            = splat(s"${name}_zero", kind, ElemType.of(kind).zero, sz)
        val s1              = select(s"${name}_s1", small, loValue, converted, target, sz)
        val s2              = select(s"${name}_s2", big, hiValue, s1, target, sz)
        select(name, nan, zero, s2, target, sz)

    /** `wrapped`: along each bordered dimension, the last `before` elements, the tensor and the
      * first `after`, concatenated, and then, if the lowering's `wrappedBarrier` holds, an
      * `optimization_barrier`. Without the barrier, XLA's CPU plugin rewrites each slice of the
      * bordered tensor into a concatenation of slices of its parts, and writes several
      * full-size tensors where one would do; with it, the border is built once and the slices
      * taken of it fuse into their users. A GPU fuses the border into its readers well without
      * it, and the barrier only stops that (see [[Lowering]]). */
    private def wrapped(c: Composite[?], w: WrappedParams, name: String, kind: ElemKind): String =
      val input   = c.operands.head
      val in      = shapes(input)
      val out     = shapes(c)
      val outAxes = axes(out)
      var sizes   = outAxes.map(in(_)).toArray
      var current = reshaped(s"${name}_in", values(input), typeOf(input), tensorType(sizes.toList, kind))
      w.dims.zipWithIndex.foreach { (d, k) =>
        val axis  = outAxes.indexOf(d)
        val n     = sizes(axis)
        val curT  = tensorType(sizes.toList, kind)
        def part(tag: String, from: Long, count: Long): (String, String) =
          val t = tensorType(sizes.toList.updated(axis, count), kind)
          val v = op(
            s"${name}_${k}$tag",
            "slice",
            List((current, curT)),
            s"start_indices = ${i64s(sizes.indices.toList.map(a => if a == axis then from else 0L))}, " +
              s"limit_indices = ${i64s(sizes.indices.toList.map(a => if a == axis then from + count else sizes(a)))}, " +
              s"strides = ${i64s(sizes.toList.map(_ => 1L))}",
            t
          )
          (v, t)
        val parts =
          (if w.before(d) > 0 then List(part("b", n - w.before(d), w.before(d))) else Nil) ++ List((current, curT)) ++
            (if w.after(d) > 0 then List(part("a", 0, w.after(d))) else Nil)
        sizes = sizes.updated(axis, w.before(d) + n + w.after(d))
        current = op(s"${name}_$k", "concatenate", parts, s"dimension = $axis : i64", tensorType(sizes.toList, kind))
      }
      val t = tensorType(sizes.toList, kind)
      reshaped(name, pinned(name, current, t), t, typeOf(c))

    /** `x`, of type `t`, behind an `optimization_barrier` if the lowering asks for one. */
    // The lowering's precision for a `convolution`, as StableHLO names it.
    private def precision: String = lowering.precision match
      case Lowering.Precision.Highest => "HIGHEST"

    private def pinned(name: String, x: String, t: String): String =
      if lowering.wrappedBarrier then op(s"${name}_barrier", "optimization_barrier", List((x, t)), "", t) else x

    /** `x`, with axes `axes` and `sizes`, grown along each of `dims` by `before` cells copied
      * from its far end and `after` from its near end, as `wrapped` is, behind a barrier if the
      * lowering asks for one. */
    private def bordered(
        name: String, x: String, axes: List[Dim], sizes0: List[Long], dims: List[Dim],
        before: Offset, after: Offset, kind: ElemKind
    ): (String, List[Long]) =
      var sizes   = sizes0.toArray
      var current = x
      dims.filter(d => before(d) > 0 || after(d) > 0).zipWithIndex.foreach { (d, k) =>
        val axis = axes.indexOf(d)
        val n    = sizes(axis)
        val curT = tensorType(sizes.toList, kind)
        def part(tag: String, from: Long, count: Long): (String, String) =
          val t = tensorType(sizes.toList.updated(axis, count), kind)
          val v = op(
            s"${name}_w${k}$tag",
            "slice",
            List((current, curT)),
            s"start_indices = ${i64s(sizes.indices.toList.map(a => if a == axis then from else 0L))}, " +
              s"limit_indices = ${i64s(sizes.indices.toList.map(a => if a == axis then from + count else sizes(a)))}, " +
              s"strides = ${i64s(sizes.toList.map(_ => 1L))}",
            t
          )
          (v, t)
        val parts =
          (if before(d) > 0 then List(part("b", n - before(d), before(d))) else Nil) ++ List((current, curT)) ++
            (if after(d) > 0 then List(part("a", 0, after(d))) else Nil)
        sizes = sizes.updated(axis, before(d) + n + after(d))
        current = op(s"${name}_w$k", "concatenate", parts, s"dimension = $axis : i64", tensorType(sizes.toList, kind))
      }
      if current == x then (x, sizes0)
      else
        val t = tensorType(sizes.toList, kind)
        (pinned(name, current, t), sizes.toList)

    /** `crossCorrelate`, implemented directly, as a `convolution`, StableHLO's
      * cross-correlation, at the highest precision of both operands. The input is arranged as
      * `[batch, spatial…, feature]`: its dimensions the kernel lacks folded into the batch,
      * the kernel's (with size-1 axes where the input lacks one) as the spatial axes, and one
      * feature. It is bordered by the kernel's reach before and after each correlated
      * dimension, by a `pad` with the fill or, with `wrap`, by copies of its opposite edges, and
      * convolved with no padding of the convolution's own, which XLA's CPU backend computes more
      * slowly (311 against 241 ms for a 27 × 27 kernel on 1024 × 1024, in 3c.3). The result is
      * sliced where the offset puts it and arranged back. */
    private def correlation(c: Composite[?], p: CrossCorrelateParams, name: String, kind: ElemKind): String =
      val input  = c.operands.head
      val kernel = c.operands(1)
      val in     = shapes(input)
      val work   = (in.support.toList ++ p.dims).distinct.sortBy(_.ordinal).reverse
      val batch  = work.filterNot(p.dims.contains)
      val sp     = p.dims.reverse
      val (low, high) = p.margins
      val x0     = reshaped(s"${name}_in", values(input), typeOf(input), tensorType(work.map(in(_)), kind))
      val (x1, sizes1) =
        if p.wrap then bordered(name, x0, work, work.map(in(_)), sp, low, high, kind)
        else
          val fill  = splat(s"${name}_fill", kind, p.fill, Nil)
          val grown = work.map(d => in(d) + low(d) + high(d))
          val v = op(
            s"${name}_pad",
            "pad",
            List((x0, tensorType(work.map(in(_)), kind)), (fill, tensorType(Nil, kind))),
            s"edge_padding_low = ${i64s(work.map(low(_)))}, edge_padding_high = ${i64s(work.map(high(_)))}, " +
              s"interior_padding = ${i64s(work.map(_ => 0L))}",
            tensorType(grown, kind)
          )
          (v, grown)
      val size1  = work.zip(sizes1).toMap
      val order  = batch ++ sp
      val perm   = order.map(d => work.indexOf(d).toLong)
      val orderT = tensorType(order.map(size1), kind)
      val xt =
        if perm == work.indices.map(_.toLong).toList then x1
        else op(s"${name}_t", "transpose", List((x1, tensorType(sizes1, kind))), s"permutation = ${i64s(perm)}", orderT)
      val batchN  = batch.map(in(_)).product
      val lhsSz   = (batchN :: sp.map(size1)) :+ 1L
      val lhsT    = tensorType(lhsSz, kind)
      val lhs     = reshaped(s"${name}_lhs", xt, orderT, lhsT)
      val rhsT    = tensorType(sp.map(p.kernel(_)) ++ List(1L, 1L), kind)
      val rhs     = reshaped(s"${name}_rhs", values(kernel), typeOf(kernel), rhsT)
      val convSp  = sp.map(d => size1(d) - p.kernel(d) + 1)
      val convT   = tensorType((batchN :: convSp) :+ 1L, kind)
      val axesOf  = sp.indices.mkString(", ")
      val numbers = s"#stablehlo.conv<[b, $axesOf, f]x[$axesOf, i, o]->[b, $axesOf, f]>"
      val ones    = i64s(sp.map(_ => 1L))
      val padding = s"dense<0> : tensor<${sp.size}x2xi64>"
      val conv = op(
        s"${name}_conv",
        "convolution",
        List((lhs, lhsT), (rhs, rhsT)),
        s"batch_group_count = 1 : i64, dimension_numbers = $numbers, feature_group_count = 1 : i64, " +
          s"lhs_dilation = $ones, padding = $padding, " +
          s"precision_config = [#stablehlo<precision $precision>, #stablehlo<precision $precision>], " +
          s"rhs_dilation = $ones, window_strides = $ones",
        convT
      )
      // back to the batch's own axes, then the part the offset puts at each result index
      val outOrder = batch.map(in(_)) ++ convSp
      val unfolded = reshaped(s"${name}_unfold", conv, convT, tensorType(outOrder, kind))
      val starts   = batch.map(_ => 0L) ++ sp.map(d => p.offset(d) + low(d))
      val wanted   = order.map(in(_))
      val sliced =
        if starts.forall(_ == 0L) && outOrder == wanted then unfolded
        else
          op(
            s"${name}_slice",
            "slice",
            List((unfolded, tensorType(outOrder, kind))),
            s"start_indices = ${i64s(starts)}, limit_indices = ${i64s(starts.zip(wanted).map(_ + _))}, strides = ${i64s(wanted.map(_ => 1L))}",
            tensorType(wanted, kind)
          )
      val back = order.indices.map(k => order.indexOf(work(k)).toLong).toList
      val workT = tensorType(work.map(in(_)), kind)
      val restored =
        if back == work.indices.map(_.toLong).toList then sliced
        else op(s"${name}_back", "transpose", List((sliced, tensorType(wanted, kind))), s"permutation = ${i64s(back)}", workT)
      reshaped(name, restored, workT, typeOf(c))

    /** `reduceWindow`, implemented directly: on the axes of the input's support and the
      * window's dimensions, highest first (dimensions the input lacks get size-1 axes, which
      * come off again at the end). A small window is written as what it stands for, one copy
      * of the input per window element, shifted by that element's offset and padded with the
      * fill value, stacked along a new outer axis and reduced over it, then strided by the
      * step: XLA fuses this into one loop, where its CPU backend computes `reduce_window` much
      * more slowly. A larger window is a `reduce_window`, with the step as its strides. */
    private def reduceWindow(c: Composite[?], w: ReduceWindowParams, name: String, kind: ElemKind): String =
      val input     = c.operands.head
      val in        = shapes(input)
      val scalar    = tensorType(Nil, kind)
      val workDims  = (in.support.toList ++ w.dims).distinct.sortBy(_.ordinal).reverse
      val workSizes = workDims.map(in(_))
      val workT     = tensorType(workSizes, kind)
      val steps     = workDims.map(w.step(_))
      val outSizes  = workDims.zip(steps).map((d, s) => (in(d) + s - 1) / s)
      val outT      = tensorType(outSizes, kind)
      val x         = reshaped(s"${name}_in", values(input), typeOf(input), workT)
      if w.size.elementCount <= StableHlo.UnrolledWindowLimit then
        val fill   = splat(s"${name}_fill", kind, w.fill, Nil)
        val stackT = tensorType(1L :: workSizes, kind)
        val parts = w.shifts.zipWithIndex.map { (o, k) =>
          val shifted =
            if workDims.forall(d => o(d) == 0L) then x
            else if workDims.exists(d => math.abs(o(d)) >= in(d)) then
              // shifted out entirely: the fill value everywhere
              op(s"${name}_$k", "broadcast_in_dim", List((fill, scalar)), s"broadcast_dimensions = ${i64s(Nil)}", workT)
            else
              op(
                s"${name}_$k",
                "pad",
                List((x, workT), (fill, scalar)),
                s"edge_padding_low = ${i64s(workDims.map(o(_)))}, edge_padding_high = ${i64s(workDims.map(d => -o(d)))}, " +
                  s"interior_padding = ${i64s(workDims.map(_ => 0L))}",
                workT
              )
          (op(s"${name}_${k}s", "reshape", List((shifted, workT)), "", stackT), stackT)
        }
        val stackedT = tensorType(parts.size.toLong :: workSizes, kind)
        val stacked  = op(s"${name}_stack", "concatenate", parts, "dimension = 0 : i64", stackedT)
        val init     = splat(s"${name}_init", kind, StableHlo.initial(w.op, kind), Nil)
        val reduced  = if workT == typeOf(c) then name else s"${name}_w"
        lines += s"""    $reduced = "stablehlo.reduce"($stacked, $init) ({"""
        body(name, w.op, kind)
        lines += s"""    }) {dimensions = ${i64s(List(0L))}} : ($stackedT, $scalar) -> $workT"""
        if !w.stepped then reshaped(name, reduced, workT, typeOf(c))
        else
          val result = if outT == typeOf(c) then name else s"${name}_st"
          op(
            result,
            "slice",
            List((reduced, workT)),
            s"start_indices = ${i64s(workDims.map(_ => 0L))}, limit_indices = ${i64s(workSizes)}, strides = ${i64s(steps)}",
            outT
          )
          reshaped(name, result, outT, typeOf(c))
      else
        val lo       = workDims.map(d => -w.offset(d))
        val hi       = workDims.map(d => w.size(d) - 1 + w.offset(d))
        val identity = Reduction.identity(w.op, kind)
        val init     = splat(s"${name}_init", kind, identity, Nil)
        // reduce_window pads with its initial value, which must be the identity, and only
        // outwards; any other fill, or an offset outside the window, is padded in first
        val (operand, operandT, padding) =
          if w.fill.equals(identity) && lo.forall(_ >= 0) && hi.forall(_ >= 0) then (x, workT, lo.zip(hi)) // bit for bit: -0.0 isn't 0.0 here
          else
            val fill   = splat(s"${name}_fill", kind, w.fill, Nil)
            val padT   = tensorType(workSizes.indices.toList.map(k => workSizes(k) + lo(k) + hi(k)), kind)
            val padded = op(
              s"${name}_pad",
              "pad",
              List((x, workT), (fill, scalar)),
              s"edge_padding_low = ${i64s(lo)}, edge_padding_high = ${i64s(hi)}, interior_padding = ${i64s(lo.map(_ => 0L))}",
              padT
            )
            (padded, padT, lo.map(_ => (0L, 0L)))
        val result      = if outT == typeOf(c) then name else s"${name}_w"
        val paddingAttr = padding.map((l, h) => s"[$l, $h]").mkString("dense<[", ", ", s"]> : tensor<${padding.size}x2xi64>")
        lines += s"""    $result = "stablehlo.reduce_window"($operand, $init) ({"""
        body(name, w.op, kind)
        lines += s"""    }) {window_dimensions = ${i64s(workDims.map(w.size(_)))}, window_strides = ${i64s(steps)}, padding = $paddingAttr} : ($operandT, $scalar) -> $outT"""
        reshaped(name, result, outT, typeOf(c))

    // `value`, of type `from`, reshaped to type `to`, unless they are the same.
    private def reshaped(result: String, value: String, from: String, to: String): String =
      if from == to then value else op(result, "reshape", List((value, from)), "", to)

    def emit(): String = (List("module {") ++ function("main", isPrivate = false) ++ List("}")).mkString("", "\n", "\n")

    /** The program as a function named `name`, one line per element, indented for a module. */
    def function(name: String, isPrivate: Boolean): List[String] =
      val args = program.inputs.zipWithIndex.map((in, k) => (in, s"%arg$k"))
      args.foreach((in, arg) => values(in) = arg)
      program.nodes.iterator.zipWithIndex.foreach { (node, k) =>
        if !values.contains(node) then values(node) = translate(node, s"%v$k")
      }
      val signature  = args.map((in, arg) => s"$arg: ${typeOf(in)}").mkString(", ")
      val results    = program.outputs.map((_, e) => typeOf(e))
      val returned   = program.outputs.map((_, e) => values(e))
      val visibility = if isPrivate then "private " else ""
      List(s"  func.func $visibility@$name($signature) -> (${results.mkString(", ")}) {") ++ lines ++ List(
        s"    func.return ${returned.mkString(", ")} : ${results.mkString(", ")}",
        "  }"
      )

    private def translate(node: Expr[?], name: String): String =
      val kind = node.elemType.kind
      val out  = shapes(node)
      node match
        case in: Input[?] =>
          throw new IllegalStateException(s"input \"${in.name}\" is not one of program ${program.name}'s declared inputs")

        case c: Const[?] =>
          val t = typeOf(c)
          op(name, "constant", Nil, s"""value = ${StableHlo.dense(c.elemType.kind, c.valuesInLayoutOrder.toSeq, sizes(out))} : $t""", t)

        case s: Slice[?] =>
          val in     = shapes(s.input)
          val inAxes = axes(in)
          val sliced = tensorType(inAxes.map(s.size(_)), kind)
          val v = op(
            if sliced == typeOf(s) then name else s"${name}_a",
            "slice",
            List((values(s.input), typeOf(s.input))),
            s"start_indices = ${i64s(inAxes.map(s.from(_)))}, " +
              s"limit_indices = ${i64s(inAxes.map(d => s.from(d) + (s.size(d) - 1) * s.step(d) + 1))}, " +
              s"strides = ${i64s(inAxes.map(s.step(_)))}",
            sliced
          )
          reshaped(name, v, sliced, typeOf(s))

        case b: Broadcast[?] =>
          // Each axis repeated k times from size n splits into [k, n], with the input's axis
          // on n; merging them again row-major gives each coordinate modulo n.
          val in       = shapes(b.input)
          val sizes    = mutable.ArrayBuffer.empty[Long]
          val position = mutable.HashMap.empty[Dim, Int]
          axes(out).foreach { d =>
            if in(d) > 1 && out(d) != in(d) then
              sizes += out(d) / in(d)
              position(d) = sizes.size
              sizes += in(d)
            else
              if in(d) > 1 then position(d) = sizes.size
              sizes += out(d)
          }
          val spread = tensorType(sizes.toList, kind)
          val v = op(
            if spread == typeOf(b) then name else s"${name}_a",
            "broadcast_in_dim",
            List((values(b.input), typeOf(b.input))),
            s"broadcast_dimensions = ${i64s(axes(in).map(d => position(d).toLong))}",
            spread
          )
          reshaped(name, v, spread, typeOf(b))

        case r: Reshape[?] =>
          op(name, "reshape", List((values(r.input), typeOf(r.input))), "", typeOf(r))

        case p: Pivot[?] =>
          val inAxes = axes(shapes(p.input))
          val perm   = axes(out).map(d => inAxes.indexOf(p.swap(d)).toLong)
          op(name, "transpose", List((values(p.input), typeOf(p.input))), s"permutation = ${i64s(perm)}", typeOf(p))

        case j: Join[?] =>
          // Each part gets the output's axes, with its own size along the join dimension.
          val outAxes = axes(out)
          val parts = j.parts.zipWithIndex.map { (part, k) =>
            val partShape = shapes(part)
            val t         = tensorType(outAxes.map(d => if d == j.dim then partShape(d) else out(d)), kind)
            (reshaped(s"${name}_$k", values(part), typeOf(part), t), t)
          }
          op(name, "concatenate", parts, s"dimension = ${outAxes.indexOf(j.dim)} : i64", typeOf(j))

        case t: Translate[?] =>
          val in    = shapes(t.input)
          val fill  = splat(s"${name}_fill", kind, t.fillAny, Nil)
          val outer = in.support.toList.exists(d => BigInt(t.offset(d)).abs >= BigInt(in(d))) ||
            t.offset.support.exists(d => in(d) == 1)
          if outer then
            // everything is shifted out: the fill value everywhere
            op(name, "broadcast_in_dim", List((fill, tensorType(Nil, kind))), s"broadcast_dimensions = ${i64s(Nil)}", typeOf(t))
          else
            val offsets = axes(in).map(t.offset(_))
            op(
              name,
              "pad",
              List((values(t.input), typeOf(t.input)), (fill, tensorType(Nil, kind))),
              s"edge_padding_low = ${i64s(offsets)}, edge_padding_high = ${i64s(offsets.map(-_))}, " +
                s"interior_padding = ${i64s(offsets.map(_ => 0L))}",
              typeOf(t)
            )

        case r: Reduce[?] =>
          val in      = shapes(r.input)
          val inAxes  = axes(in)
          val reduced = inAxes.zipWithIndex.collect { case (d, k) if r.dims.contains(d) => k.toLong }
          if reduced.isEmpty then values(r.input)
          else
            val scalar = tensorType(Nil, kind)
            val init   = splat(s"${name}_init", kind, StableHlo.initial(r.op, kind), Nil)
            lines += s"""    $name = "stablehlo.reduce"(${values(r.input)}, $init) ({"""
            body(name, r.op, kind)
            lines += s"""    }) {dimensions = ${i64s(reduced)}} : (${typeOf(r.input)}, $scalar) -> ${typeOf(r)}"""
            name

        case c: Composite[?] if program.expanded(c) => values(c.decomposition)

        case c: Composite[?] =>
          c.params match
            case w: ReduceWindowParams => reduceWindow(c, w, name, kind)
            case w: WrappedParams      => wrapped(c, w, name, kind)
            case p: CrossCorrelateParams => correlation(c, p, name, kind)

        case c: Cast[?] =>
          castValue(name, values(c.input), c.input.elemType.kind, kind, sizes(out))

        case c: Compare[?] =>
          val t = typeOf(c.a)
          val direction = c.op match
            case Comparison.Eq => "EQ"
            case Comparison.Ne => "NE"
            case Comparison.Lt => "LT"
            case Comparison.Le => "LE"
            case Comparison.Gt => "GT"
            case Comparison.Ge => "GE"
          compare(name, direction, values(c.a), values(c.b), t, sizes(out), Some(c.a.elemType.kind))

        case s: Select[?] =>
          val t = typeOf(s)
          op(name, "select", List((values(s.p), typeOf(s.p)), (values(s.onTrue), t), (values(s.onFalse), t)), "", t)

        case m: Mapped[?] => mapped(m, name)

        case g: Gather[?] =>
          val n         = shapes(g.table).elementCount
          val tableT    = tensorType(List(n), kind)
          val table     = reshaped(s"${name}_table", values(g.table), typeOf(g.table), tableT)
          val iSizes    = sizes(shapes(g.indices))
          val i64       = tensorType(iSizes, ElemKind.I64)
          val indices =
            if g.indexKind == ElemKind.I64 then values(g.indices)
            else op(s"${name}_i64", "convert", List((values(g.indices), typeOf(g.indices))), "", i64)
          val scalarI64 = tensorType(Nil, ElemKind.I64)
          val zeroI     = splat(s"${name}_zero", ElemKind.I64, 0L, Nil)
          val lastI     = splat(s"${name}_last", ElemKind.I64, n - 1, Nil)
          val safe =
            op(s"${name}_safe", "clamp", List((zeroI, scalarI64), (indices, i64), (lastI, scalarI64)), "", i64)
          val withVector = tensorType(iSizes :+ 1L, ElemKind.I64)
          val starts     = op(s"${name}_starts", "reshape", List((safe, i64)), "", withVector)
          val gathered = op(
            if g.outOfBounds == OutOfBounds.Clamp then name else s"${name}_gathered",
            "gather",
            List((table, tableT), (starts, withVector)),
            s"dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], " +
              s"index_vector_dim = ${iSizes.size}>, slice_sizes = ${i64s(List(1L))}, indices_are_sorted = false",
            typeOf(g)
          )
          g.outOfBounds match
            case OutOfBounds.Clamp => gathered
            case OutOfBounds.Fill(v) =>
              val zeros   = splat(s"${name}_zeros", ElemKind.I64, 0L, iSizes)
              val bound   = splat(s"${name}_n", ElemKind.I64, n, iSizes)
              val neg     = compare(s"${name}_neg", "LT", indices, zeros, i64, iSizes)
              val past    = compare(s"${name}_past", "GE", indices, bound, i64, iSizes)
              val outside = op(s"${name}_outside", "or", List((neg, tensorTypeOf(iSizes, "i1")), (past, tensorTypeOf(iSizes, "i1"))), "", tensorTypeOf(iSizes, "i1"))
              val fill    = splat(s"${name}_fill", kind, v, iSizes)
              select(name, outside, fill, gathered, typeOf(g), iSizes)

  end Emitter

end StableHlo
