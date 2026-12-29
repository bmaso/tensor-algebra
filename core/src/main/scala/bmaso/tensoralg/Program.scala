package bmaso.tensoralg

import scala.collection.mutable

/** A computation described as a value: typed inputs, a graph of [[Expr]] nodes, and typed
  * outputs.
  *
  * Building a program runs nothing. An executor (next slice) compiles a program for concrete
  * sizes and runs it.
  *
  * {{{
  * val H = Size("h")
  * val W = Size("w")
  * val grid = Input[U8]("grid", ShapeExpr(_X := H, _Y := W))
  *
  * val identity = Program("identity")(grid)(g => g)                  // Program[Input[U8], Input[U8]]
  * val swap     = Program("swap")((a, b)) { (x, y) => (y, x) }       // tuple in, tuple out
  * val labelled = Program("labelled")(grid)(g => g.named("next"))
  * }}}
  *
  * `I` and `O` are the exact types of the input and output ports: a single [[Input]] or a
  * tuple of them, and a single [[Expr]] (or [[Named]] expression) or a tuple of them.
  *
  * @param inputs  the declared inputs, in declaration order
  * @param outputs the outputs with their labels (`out0`, `out1`, … unless named)
  * @param nodes   every node the program uses, each once, in dependency order: the declared
  *                inputs first, then every other node after the nodes it depends on
  */
final class Program[I, O] private (
    val name: String,
    val inputs: List[Input[?]],
    val outputs: List[(String, Expr[?])],
    val nodes: IArray[Expr[?]],
    private[tensoralg] val inputPorts: InputPorts[I],
    private[tensoralg] val outputPorts: OutputPorts[O],
    private[tensoralg] val expandAll: Boolean = false,
    private[tensoralg] val expanded: Set[Composite[?]] = Set.empty
):

  /** This program, to be compiled with every composite expanded into its decomposition, even
    * those an executor implements directly: the same results, by the core operations alone.
    * For testing a direct implementation against its decomposition, and for measuring
    * whether it's faster on a platform. */
  def expandingComposites: Program[I, O] =
    new Program[I, O](name, inputs, outputs, nodes, inputPorts, outputPorts, expandAll = true)

  /** This program as an executor compiles it: each composite it doesn't implement directly
    * (all of them, after [[expandingComposites]]) expanded, its decomposition's nodes placed
    * before it, so that it stands for its decomposition's value. */
  private[tensoralg] def prepared(direct: Composite[?] => Boolean): Program[I, O] =
    val expand = (c: Composite[?]) => expandAll || !direct(c)
    val seen   = mutable.LinkedHashSet.empty[Expr[?]]
    inputs.foreach(seen += _)
    def visit(e: Expr[?]): Unit =
      if !seen.contains(e) then
        e.children.foreach(visit)
        e match
          case c: Composite[?] if expand(c) => visit(c.decomposition)
          case _                            => ()
        seen += e
    outputs.foreach((_, e) => visit(e))
    val all = IArray.from(seen)
    new Program[I, O](name, inputs, outputs, all, inputPorts, outputPorts, expandAll,
      all.iterator.collect { case c: Composite[?] if expand(c) => c }.toSet)

  /** The size variables used anywhere in the program. */
  lazy val sizes: Set[Size] = nodes.iterator.flatMap(_.shape.sizes).toSet

  /** A readable listing of the program, one node per line:
    *
    * {{{
    * program demo
    *   %0 = input "grid" : u8{_X: h, _Y: w}
    *   %1 = const : u8{_X: 3, _Y: 3} = [2, 2, 2, 2, 1, 2, 2, 2, 2]
    *   out "next" = %0
    * }}}
    *
    * Nodes are numbered in dependency order, so the listing is the same on every run.
    */
  def show: String =
    val number = mutable.HashMap.empty[Expr[?], Int]
    nodes.iterator.zipWithIndex.foreach((e, k) => number(e) = k)
    def ref(e: Expr[?]): String = s"%${number(e)}"
    def typeOf(e: Expr[?]): String = s"${e.elemType.name}${e.shape.render}"

    val lines = mutable.ArrayBuffer(s"program $name")
    nodes.foreach { e =>
      val suffix = e match
        case c: Const[?] => s" = ${Program.renderValues(c.valuesInLayoutOrder)}"
        case _           => ""
      lines += s"  ${ref(e)} = ${Program.describe(e, ref)} : ${typeOf(e)}$suffix"
    }
    outputs.foreach((label, e) => lines += s"  out \"$label\" = ${ref(e)}")
    lines.mkString("\n")

  /** `Program(identity)`. Use [[show]] for the full listing. */
  override def toString: String = s"Program($name)"

end Program

/** Building programs: `Program(name)(inputs)(body)`. */
object Program:

  /** Builds a program from its inputs and a body that computes its outputs.
    *
    * The body receives the inputs themselves (an [[Input]] is an [[Expr]]) and returns a
    * single output expression or a tuple of them; outputs can be labelled with `named`.
    *
    * @throws IllegalArgumentException if
    *   - the name is empty, or the body returns no outputs
    *   - the same input is declared twice, or two inputs share a name
    *   - two outputs share a label
    *   - an output depends on an [[Input]] that is not one of the declared inputs
    *   - two different size variables share a name
    */
  def apply[I, O](name: String)(inputs: I)(body: I => O)(
      using ip: InputPorts[I],
      op: OutputPorts[O]
  ): Program[I, O] =
    def fail(message: String): Nothing = throw new IllegalArgumentException(message)

    if name.isEmpty then fail("a program needs a non-empty name")

    // --- inputs ---
    val declared = ip.list(inputs)
    declared.groupBy(_.id).values.find(_.size > 1).foreach { dup =>
      fail(s"program $name declares input \"${dup.head.name}\" more than once")
    }
    declared.groupBy(_.name).find(_._2.size > 1).foreach { (n, _) =>
      fail(s"program $name has two inputs named \"$n\"")
    }

    // --- outputs ---
    val raw = op.list(body(inputs))
    if raw.isEmpty then fail(s"program $name has no outputs")
    val outputs = raw.zipWithIndex.map { case ((label, e), k) => (label.getOrElse(s"out$k"), e) }
    outputs.groupBy(_._1).find(_._2.size > 1).foreach { (l, _) =>
      fail(s"program $name has two outputs labelled \"$l\"")
    }

    // --- nodes, in dependency order ---
    val seen = mutable.LinkedHashSet.empty[Expr[?]]
    declared.foreach(seen += _)
    def visit(e: Expr[?]): Unit =
      if !seen.contains(e) then
        e.children.foreach(visit)
        seen += e
    outputs.foreach((_, e) => visit(e))

    // --- every input used must be declared ---
    val declaredIds = declared.map(_.id).toSet
    seen.iterator.collect { case in: Input[?] if !declaredIds(in.id) => in }.nextOption().foreach { in =>
      fail(s"program $name uses input \"${in.name}\", which is not one of its inputs")
    }

    // --- size-variable names must be unambiguous ---
    seen.iterator
      .flatMap(_.shape.sizes)
      .toSet
      .groupBy(_.name)
      .find(_._2.size > 1)
      .foreach { (n, _) => fail(s"program $name uses two different size variables named \"$n\"") }

    new Program[I, O](name, declared, outputs, IArray.from(seen), ip, op)

  /** What a node is, e.g. `input "grid"` or `translate %0 by {_X: 1} fill 0`, for printouts.
    *
    * @param ref how to refer to another node, e.g. `%0`
    */
  private[tensoralg] def describe(e: Expr[?], ref: Expr[?] => String): String =
    e match
      case in: Input[?]    => s"input \"${in.name}\""
      case _: Const[?]     => "const"
      case t: Translate[?] => s"translate ${ref(t.input)} by ${t.offset.render} fill ${t.fillAny}"
      case sl: Slice[?] =>
        val step = if sl.contiguous then "" else s" step ${sl.step.toExpr.render}"
        s"slice ${ref(sl.input)} from ${sl.from.render} size ${sl.size.toExpr.render}$step"
      case b: Broadcast[?] => s"broadcast ${ref(b.input)} to ${b.renderTargets}"
      case r: Reshape[?]   => s"reshape ${ref(r.input)} to ${r.to.toExpr.render}"
      case p: Pivot[?]     => s"pivot ${ref(p.input)} ${p.d1.name} <-> ${p.d2.name}"
      case j: Join[?]      => s"join ${j.parts.map(ref).mkString(", ")} along ${j.dim.name}"
      case r: Reduce[?] =>
        s"reduce ${ref(r.input)} over ${r.dims.map(_.name).mkString(", ")} with ${r.op.name}"
      case c: Cast[?] => s"cast ${ref(c.input)} to ${c.elemType.name}"
      case g: Gather[?] =>
        s"gather ${ref(g.indices)} from ${ref(g.table)}, out of bounds ${g.outOfBounds.render}"
      case c: Composite[?] => s"${c.name} ${c.operands.map(ref).mkString(", ")} ${c.params.describe}"
      case c: Compare[?] => s"compare ${ref(c.a)} ${c.op.name} ${ref(c.b)}"
      case s: Select[?]  => s"select ${ref(s.p)}, ${ref(s.onTrue)}, ${ref(s.onFalse)}"
      case m: Mapped[?] =>
        val operands = m.written.map {
          case b: Blocked[?] => s"${ref(b.expr)} over(${b.over.toList.sortBy(_.ordinal).map(_.name).mkString(", ")})"
          case e: Expr[?]    => ref(e)
        }
        if !m.blockValued then s"map ${operands.mkString(", ")} { ${ScalarPrinter.render(m.formula, m.paramName)} }"
        else
          val labels = m.result.indices.toList.map(i => m.result.support.toList.map(d => s"${d.name} := ${i(d)}").mkString(", "))
          s"map ${operands.mkString(", ")} block ${m.result.toExpr.render} " +
            s"{ ${ScalarPrinter.renderAll(m.formulas.toList.zip(labels), m.paramName)} }"

  /** At most this many values of a constant are printed in full. */
  private val MaxPrintedValues = 16

  private def renderValues(values: IArray[Any]): String =
    if values.length <= MaxPrintedValues then values.mkString("[", ", ", "]")
    else values.iterator.take(3).mkString("[", ", ", s", …] (${values.length} values)")

end Program

/** Evidence that `I` is a valid set of program inputs: a single [[Input]], or a tuple of them. */
trait InputPorts[I]:

  /** The inputs, in port order. */
  def list(inputs: I): List[Input[?]]

  /** The tensors in a value of type `InputsOf[T, I]`, for any tensor type `T`, in port order. */
  private[tensoralg] def elements(data: Any): List[Any]

  /** A value of type `InputsOf[T, I]` holding `tensors`, in port order. */
  private[tensoralg] def assemble(tensors: List[Any]): Any

/** Instances for a single input, no inputs, and tuples of inputs. */
object InputPorts:

  /** One input. */
  given single[E]: InputPorts[Input[E]] with
    def list(inputs: Input[E]): List[Input[?]] = List(inputs)
    private[tensoralg] def elements(data: Any): List[Any] = List(data)
    private[tensoralg] def assemble(tensors: List[Any]): Any = tensors.head

  /** No inputs. */
  given empty: InputPorts[EmptyTuple] with
    def list(inputs: EmptyTuple): List[Input[?]] = Nil
    private[tensoralg] def elements(data: Any): List[Any] = Nil
    private[tensoralg] def assemble(tensors: List[Any]): Any = EmptyTuple

  /** A tuple of inputs: the first, then the rest. */
  given cons[E, T <: Tuple](using tail: InputPorts[T]): InputPorts[Input[E] *: T] with
    def list(inputs: Input[E] *: T): List[Input[?]] = inputs.head :: tail.list(inputs.tail)
    private[tensoralg] def elements(data: Any): List[Any] =
      val t = data.asInstanceOf[Any *: Tuple]
      t.head :: tail.elements(t.tail)
    private[tensoralg] def assemble(tensors: List[Any]): Any =
      tensors.head *: tail.assemble(tensors.tail).asInstanceOf[Tuple]

end InputPorts

/** Evidence that `X` is a single program output: an [[Expr]], or a [[Named]] expression. */
trait OutputPort[X]:

  /** The output's label, if it has one, and its expression. */
  def describe(output: X): (Option[String], Expr[?])

/** Instances for expressions and named expressions. */
object OutputPort:

  /** An expression, labelled by its position. */
  given expr[X <: Expr[?]]: OutputPort[X] with
    def describe(output: X): (Option[String], Expr[?]) = (None, output)

  /** An expression with its own label. */
  given named[E]: OutputPort[Named[E]] with
    def describe(output: Named[E]): (Option[String], Expr[?]) = (Some(output.label), output.expr)

end OutputPort

/** Evidence that `O` is a valid set of program outputs: a single output, or a tuple of them. */
trait OutputPorts[O]:

  /** Each output's label, if it has one, and its expression, in port order. */
  def list(outputs: O): List[(Option[String], Expr[?])]

  /** The tensors in a value of type `OutputsOf[T, O]`, for any tensor type `T`, in port order. */
  private[tensoralg] def elements(data: Any): List[Any]

  /** A value of type `OutputsOf[T, O]` holding `tensors`, in port order. */
  private[tensoralg] def assemble(tensors: List[Any]): Any

/** Instances for a single output, no outputs, and tuples of outputs. */
object OutputPorts:

  /** One output. */
  given single[X](using port: OutputPort[X]): OutputPorts[X] with
    def list(outputs: X): List[(Option[String], Expr[?])] = List(port.describe(outputs))
    private[tensoralg] def elements(data: Any): List[Any]   = List(data)
    private[tensoralg] def assemble(tensors: List[Any]): Any = tensors.head

  /** No outputs (rejected when a program is built, which needs at least one). */
  given empty: OutputPorts[EmptyTuple] with
    def list(outputs: EmptyTuple): List[(Option[String], Expr[?])] = Nil
    private[tensoralg] def elements(data: Any): List[Any]   = Nil
    private[tensoralg] def assemble(tensors: List[Any]): Any = EmptyTuple

  /** A tuple of outputs: the first, then the rest. */
  given cons[H, T <: Tuple](using head: OutputPort[H], tail: OutputPorts[T]): OutputPorts[H *: T] with
    def list(outputs: H *: T): List[(Option[String], Expr[?])] =
      head.describe(outputs.head) :: tail.list(outputs.tail)
    private[tensoralg] def elements(data: Any): List[Any] =
      val t = data.asInstanceOf[Any *: Tuple]
      t.head :: tail.elements(t.tail)
    private[tensoralg] def assemble(tensors: List[Any]): Any =
      tensors.head *: tail.assemble(tensors.tail).asInstanceOf[Tuple]

end OutputPorts
