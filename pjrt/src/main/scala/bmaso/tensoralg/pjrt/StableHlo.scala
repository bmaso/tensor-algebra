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

  /** The dimensions of `shape` that have axes, outermost first. */
  def axes(shape: Shape): List[Dim] = shape.support.toList.reverse

  /** The sizes of `shape`'s axes, outermost first: the array dimensions PJRT buffers use. */
  def sizes(shape: Shape): List[Long] = axes(shape).map(shape(_))

  /** `tensor<2x3xui8>`, or `tensor<f32>` for no axes. */
  def tensorType(sizes: List[Long], kind: ElemKind): String =
    if sizes.isEmpty then s"tensor<${elementType(kind)}>"
    else s"tensor<${sizes.mkString("x")}x${elementType(kind)}>"

  /** The StableHLO type of a tensor of `shape` and `kind`. */
  def tensorType(shape: Shape, kind: ElemKind): String = tensorType(sizes(shape), kind)

  /** The name of the first operation in `program` that can't be translated yet, if any. */
  def untranslated(program: Program[?, ?]): Option[String] =
    program.nodes.iterator.collectFirst {
      case _: Translate[?] => "translate"
      case _: Reduce[?]    => "reduce"
      case _: Cast[?]      => "cast"
      case _: Gather[?]    => "gather"
    }

  /** The module for `program`, with each node's concrete shape in `shapes`.
    *
    * @throws CompileException if the program uses an operation that can't be translated yet
    */
  def module(program: Program[?, ?], shapes: Map[Expr[?], Shape]): String =
    untranslated(program).foreach(op => throw new CompileException(s"the PJRT executor can't run `$op` yet"))
    Emitter(program, shapes).emit()

  /** `module` with every constant over 64 bytes shortened, for reading in `explain`. */
  def abbreviated(module: String): String =
    """dense<"0x([0-9A-F]+)">""".r.replaceAllIn(
      module,
      m =>
        val hex = m.group(1)
        if hex.length <= 128 then java.util.regex.Matcher.quoteReplacement(m.matched)
        else java.util.regex.Matcher.quoteReplacement(s"""dense<"0x${hex.take(16)}…"> /* ${hex.length / 2} bytes */""")
    )

  /** The raw bytes of `c`'s values, in layout order, as upper-case hex. */
  private def hex(c: Const[?]): String =
    val values = c.valuesInLayoutOrder
    val et     = c.elemType
    val step   = et.byteSize.toLong
    val arena  = Arena.ofConfined()
    try
      val segment = arena.allocate(math.max(1L, values.length * step), 8)
      var k       = 0
      while k < values.length do
        et.write(segment, k * step, values(k).asInstanceOf[et.Host])
        k += 1
      segment.asSlice(0, values.length * step).toArray(JAVA_BYTE).map(b => f"${b & 0xff}%02X").mkString
    finally arena.close()

  private def i64s(values: Seq[Long]): String = s"array<i64${if values.isEmpty then "" else values.mkString(": ", ", ", "")}>"

  /** Writes one module. */
  private final class Emitter(program: Program[?, ?], shapes: Map[Expr[?], Shape]):

    private val lines  = mutable.ArrayBuffer.empty[String]
    private val values = mutable.HashMap.empty[Expr[?], String]

    private def typeOf(e: Expr[?]): String = tensorType(shapes(e), e.elemType.kind)

    // One operation, in generic form, giving `result`.
    private def op(result: String, name: String, operands: List[(String, String)], attrs: String, out: String): String =
      val attributes = if attrs.isEmpty then "" else s" {$attrs}"
      lines += s"""    $result = "stablehlo.$name"(${operands.map(_._1).mkString(", ")})$attributes : """ +
        s"""(${operands.map(_._2).mkString(", ")}) -> $out"""
      result

    // `value`, of type `from`, reshaped to type `to`, unless they are the same.
    private def reshaped(result: String, value: String, from: String, to: String): String =
      if from == to then value else op(result, "reshape", List((value, from)), "", to)

    def emit(): String =
      val args = program.inputs.zipWithIndex.map((in, k) => (in, s"%arg$k"))
      args.foreach((in, name) => values(in) = name)
      program.nodes.iterator.zipWithIndex.foreach { (node, k) =>
        if !values.contains(node) then values(node) = translate(node, s"%v$k")
      }
      val signature = args.map((in, name) => s"$name: ${typeOf(in)}").mkString(", ")
      val results   = program.outputs.map((_, e) => typeOf(e))
      val returned  = program.outputs.map((_, e) => values(e))
      (List(
        "module {",
        s"  func.func @main($signature) -> (${results.mkString(", ")}) {"
      ) ++ lines ++ List(
        s"    func.return ${returned.mkString(", ")} : ${results.mkString(", ")}",
        "  }",
        "}"
      )).mkString("", "\n", "\n")

    private def translate(node: Expr[?], name: String): String =
      val kind = node.elemType.kind
      val out  = shapes(node)
      node match
        case c: Const[?] =>
          val t = typeOf(c)
          op(name, "constant", Nil, s"""value = dense<"0x${hex(c)}"> : $t""", t)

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

        case other =>
          throw new IllegalStateException(s"$other has no translation")

  end Emitter

end StableHlo
