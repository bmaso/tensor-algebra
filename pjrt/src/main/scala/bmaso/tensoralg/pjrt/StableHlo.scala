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
  def module(program: Program[?, ?], shapes: Map[Expr[?], Shape]): String =
    Emitter(program, shapes).emit()

  /** The module running a chunk of `loop`'s iterations as one `while`, with each node's
    * concrete shape in `bodyShapes` and `conditionShapes`.
    *
    * `@main` takes the state's tensors and a scalar `i64`, the most iterations to run. Before
    * each iteration, including the first, it stops if the loop's condition holds for the
    * state. It returns the new state, the number of iterations run, and whether the condition
    * holds for the new state. The body and the condition are private functions, called from
    * the `while`'s regions; with no condition, a constant `false` takes its place.
    */
  def loopModule(loop: Loop[?], bodyShapes: Map[Expr[?], Shape], conditionShapes: Map[Expr[?], Shape]): String =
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

    val body = Emitter(loop.body, bodyShapes).function("body", isPrivate = true)
    val condition = loop.condition.toList.flatMap(c => Emitter(c, conditionShapes).function("condition", isPrivate = true))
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
  private final class Emitter(program: Program[?, ?], shapes: Map[Expr[?], Shape]):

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

    // A constant of type `t` with every element `value`, a host value of `kind` (a splat:
    // the hex of one element fills the whole tensor).
    private def splat(result: String, kind: ElemKind, value: Any, sizes: List[Long]): String =
      val t = tensorType(sizes, kind)
      op(result, "constant", Nil, s"""value = ${StableHlo.dense(kind, List(value), Nil)} : $t""", t)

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

    // The larger (`max`) or smaller of the scalars `a` and `b`, written out with comparisons
    // and selects: NaN wins, and -0.0 is smaller than 0.0. StableHLO's own `maximum` and
    // `minimum` don't promise either (XLA's CPU backend drops NaNs by default), comparisons do.
    private def floatingExtreme(name: String, max: Boolean, a: String, b: String, kind: ElemKind): String =
      val t       = tensorType(Nil, kind)
      def bool    = tensorTypeOf(Nil, "i1")
      val nanA    = compare(s"${name}_nana", "NE", a, a, t, Nil)
      val nanB    = compare(s"${name}_nanb", "NE", b, b, t, Nil)
      val aWins   = compare(s"${name}_awins", if max then "GT" else "LT", a, b, t, Nil)
      val bWins   = compare(s"${name}_bwins", if max then "LT" else "GT", a, b, t, Nil)
      // a tie: equal values have the same bits, except +0.0 and -0.0, which the sign bit
      // resolves, read through a bitcast to the integer of the same width: for `max` the
      // one without it, for `min` the one with it. (Arithmetic, such as +0 + -0 being +0,
      // isn't safe here: XLA's GPU compiler doesn't keep signed zeros through it.)
      val bitsKind = if kind == ElemKind.F32 then ElemKind.I32 else ElemKind.I64
      val bitsT    = tensorType(Nil, bitsKind)
      val bitsA    = op(s"${name}_bitsa", "bitcast_convert", List((a, t)), "", bitsT)
      val bitsZero = splat(s"${name}_bitszero", bitsKind, ElemType.of(bitsKind).zero, Nil)
      val signA    = compare(s"${name}_signa", "LT", bitsA, bitsZero, bitsT, Nil, Some(bitsKind))
      val tie =
        if max then op(s"${name}_tie", "select", List((signA, bool), (b, t), (a, t)), "", t)
        else op(s"${name}_tie", "select", List((signA, bool), (a, t), (b, t)), "", t)
      val r1  = op(s"${name}_r1", "select", List((bWins, bool), (b, t), (tie, t)), "", t)
      val r2  = op(s"${name}_r2", "select", List((aWins, bool), (a, t), (r1, t)), "", t)
      val r3  = op(s"${name}_r3", "select", List((nanB, bool), (b, t), (r2, t)), "", t)
      op(s"${name}_r", "select", List((nanA, bool), (a, t), (r3, t)), "", t)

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
              s"limit_indices = ${i64s(inAxes.map(d => s.from(d) + s.size(d)))}, " +
              s"strides = ${i64s(inAxes.map(_ => 1L))}",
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

        case w: ReduceWindow[?] if w.window.elementCount <= StableHlo.UnrolledWindowLimit =>
          // A small window as what it stands for: one copy of the input per window position,
          // shifted by that position's offset and padded with the fill value, stacked along a
          // new outer axis and reduced over it. XLA fuses this into one loop, where its CPU
          // backend computes `reduce_window` much more slowly. On the axes of the input's
          // support and the window's dimensions, as below.
          val in        = shapes(w.input)
          val scalar    = tensorType(Nil, kind)
          val workDims  = (in.support.toList ++ w.window.support.toList).distinct.sortBy(_.ordinal).reverse
          val workSizes = workDims.map(in(_))
          val workT     = tensorType(workSizes, kind)
          val x         = reshaped(s"${name}_in", values(w.input), typeOf(w.input), workT)
          val fill      = splat(s"${name}_fill", kind, w.fillAny, Nil)
          val stackT    = tensorType(1L :: workSizes, kind)
          val parts = w.offsets.zipWithIndex.map { (o, k) =>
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
          val result   = if workT == typeOf(w) then name else s"${name}_w"
          lines += s"""    $result = "stablehlo.reduce"($stacked, $init) ({"""
          body(name, w.op, kind)
          lines += s"""    }) {dimensions = ${i64s(List(0L))}} : ($stackedT, $scalar) -> $workT"""
          reshaped(name, result, workT, typeOf(w))

        case w: ReduceWindow[?] =>
          // On the axes of the input's support and the window's dimensions, highest first;
          // dimensions the input lacks get size-1 axes, and come off again at the end.
          val in        = shapes(w.input)
          val scalar    = tensorType(Nil, kind)
          val workDims  = (in.support.toList ++ w.window.support.toList).distinct.sortBy(_.ordinal).reverse
          val workSizes = workDims.map(in(_))
          val workT     = tensorType(workSizes, kind)
          val x         = reshaped(s"${name}_in", values(w.input), typeOf(w.input), workT)
          val lo        = workDims.map(w.anchor(_))
          val hi        = workDims.map(d => w.window(d) - 1 - w.anchor(d))
          val identity  = Reduction.identity(w.op, kind)
          val init      = splat(s"${name}_init", kind, identity, Nil)
          // reduce_window pads with its initial value, which must be the identity; any other
          // fill is padded in first
          val (operand, operandT, padding) =
            if w.fillAny.equals(identity) then (x, workT, lo.zip(hi)) // bit for bit: -0.0 isn't 0.0 here
            else
              val fill   = splat(s"${name}_fill", kind, w.fillAny, Nil)
              val padT   = tensorType(workSizes.indices.toList.map(k => workSizes(k) + lo(k) + hi(k)), kind)
              val padded = op(
                s"${name}_pad",
                "pad",
                List((x, workT), (fill, scalar)),
                s"edge_padding_low = ${i64s(lo)}, edge_padding_high = ${i64s(hi)}, interior_padding = ${i64s(lo.map(_ => 0L))}",
                padT
              )
              (padded, padT, lo.map(_ => (0L, 0L)))
          val result      = if workT == typeOf(w) then name else s"${name}_w"
          val paddingAttr = padding.map((l, h) => s"[$l, $h]").mkString("dense<[", ", ", s"]> : tensor<${padding.size}x2xi64>")
          lines += s"""    $result = "stablehlo.reduce_window"($operand, $init) ({"""
          body(name, w.op, kind)
          lines += s"""    }) {window_dimensions = ${i64s(workDims.map(w.window(_)))}, padding = $paddingAttr} : ($operandT, $scalar) -> $workT"""
          reshaped(name, result, workT, typeOf(w))

        case c: Cast[?] =>
          val from = c.input.elemType.kind
          val in   = values(c.input)
          val t    = typeOf(c.input)
          if from == kind then in
          else if kind == ElemKind.Bool then
            // to Bool: whether the value isn't zero (NaN is true, -0.0 false)
            val zero = splat(s"${name}_zero", from, ElemType.of(from).zero, sizes(out))
            compare(name, "NE", in, zero, t, sizes(out), Some(from))
          else if from.isInteger || !kind.isInteger then op(name, "convert", List((in, t)), "", typeOf(c))
          else
            // Floating point to integer: truncate, saturate, NaN to 0. `convert` is only relied
            // on for values in range; out-of-range conversions are implementation-defined.
            val sz              = sizes(out)
            val (lo, hi)        = StableHlo.integerRange(kind)
            val (above, below)  = StableHlo.saturationBounds(kind, from)
            val converted       = op(s"${name}_conv", "convert", List((in, t)), "", typeOf(c))
            val aboveBound      = splat(s"${name}_hib", from, above, sz)
            val big             = compare(s"${name}_big", "GE", in, aboveBound, t, sz)
            val (dir, belowVal) = below
            val belowBound      = splat(s"${name}_lob", from, belowVal, sz)
            val small           = compare(s"${name}_small", dir, in, belowBound, t, sz)
            val nan             = compare(s"${name}_nan", "NE", in, in, t, sz)
            val hiValue         = splat(s"${name}_hi", kind, hi, sz)
            val loValue         = splat(s"${name}_lo", kind, lo, sz)
            val zero            = splat(s"${name}_zero", kind, ElemType.of(kind).zero, sz)
            val target          = typeOf(c)
            val s1              = select(s"${name}_s1", small, loValue, converted, target, sz)
            val s2              = select(s"${name}_s2", big, hiValue, s1, target, sz)
            select(name, nan, zero, s2, target, sz)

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

        case _: Mapped[?] =>
          throw new CompileException("map isn't supported by the PJRT executor yet")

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
