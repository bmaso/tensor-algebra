package bmaso.tensoralg

/** A loop: a state of one or more tensors, a body computing the next state from the current
  * one, and optionally a condition that stops it.
  *
  * {{{
  * val grid = Input[U8]("grid", ShapeExpr(_X := W, _Y := H))
  *
  * val life = Loop("life")(grid)(Life.generation)
  *   .until(g => g.reduce(_X, _Y)(Max) === 0)       // stop when every cell is dead
  * }}}
  *
  * Building a loop runs nothing: [[Executor.compileLoop]] compiles it for concrete sizes, and
  * the [[CompiledLoop]] runs it as a stream of [[LoopSnapshot]]s.
  *
  * The loop runs like a `while` loop: before each iteration, including the first, it checks
  * its condition, and stops if the condition holds. So a loop whose condition holds at the
  * start runs no iterations. The number of iterations can also be limited by each run.
  *
  * `S` is the exact type of the state: a single [[Input]] or a tuple of them. The body returns
  * an expression for each state tensor, with the same element type and shape: for a state of
  * type `(Input[U8], Input[I64])`, it returns an `(Expr[U8], Expr[I64])`.
  *
  * See the "Loops" section of the guide.
  */
final class Loop[S] private (
    val name: String,
    val state: List[Input[?]],
    private val stateValue: S,
    private[tensoralg] val body: Program[S, InputsOf[Expr, S]],
    private[tensoralg] val condition: Option[Program[S, Expr[Bool]]],
    private[tensoralg] val statePorts: InputPorts[S]
):

  /** This loop, stopping before any iteration at which `condition` holds for the state.
    *
    * The condition must be a scalar: reduce it with `Max` for "any element" or `Min` for
    * "every element". Calling `until` again replaces the condition.
    *
    * @throws IllegalArgumentException if the condition isn't a scalar, or uses an input that
    *   isn't part of the state
    */
  def until(condition: S => Expr[Bool]): Loop[S] =
    val program = Program(s"$name until")(stateValue)(condition)(using statePorts, OutputPorts.single[Expr[Bool]])
    val shape   = program.outputs.head._2.shape
    if shape.declaredSupport.nonEmpty then
      throw new IllegalArgumentException(s"until needs a scalar condition, but it has shape ${shape.render}")
    new Loop[S](name, state, stateValue, body, Some(program), statePorts)

  /** This loop, to be compiled with every composite expanded into its decomposition: see
    * [[Program.expandingComposites]]. */
  def expandingComposites: Loop[S] =
    new Loop[S](name, state, stateValue, body.expandingComposites, condition.map(_.expandingComposites), statePorts)

  /** This loop as an executor compiles it: see [[Program.prepared]]. */
  private[tensoralg] def prepared(direct: Composite[?] => Boolean): Loop[S] =
    new Loop[S](name, state, stateValue, body.prepared(direct), condition.map(_.prepared(direct)), statePorts)

  /** A readable listing of the loop: its body's program, then its condition's, if it has one. */
  def show: String =
    def indent(text: String) = text.linesIterator.map("  " + _).mkString("\n")
    val parts = List(s"loop $name", indent(body.show)) ++ condition.map(c => indent(c.show))
    parts.mkString("\n")

  /** `Loop(life)`. Use [[show]] for the full listing. */
  override def toString: String = s"Loop($name)"

end Loop

/** Building loops: `Loop(name)(state)(body)`, then `.until(condition)` if it has one. */
object Loop:

  /** Builds a loop from its state's inputs and a body that computes the next state.
    *
    * The body receives the state's inputs and returns the next state: an expression for each
    * input, in the same order, of the same element type and shape. Shapes are checked here
    * when they are concrete, and when the loop is compiled otherwise.
    *
    * @throws IllegalArgumentException if
    *   - the name is empty
    *   - the body gives a state tensor a different concrete shape than it has
    *   - anything that [[Program.apply]] rejects: inputs declared twice or sharing a name, an
    *     input used that isn't part of the state, size variables sharing a name
    */
  def apply[S](name: String)(state: S)(body: S => InputsOf[Expr, S])(
      using ip: InputPorts[S],
      op: OutputPorts[InputsOf[Expr, S]]
  ): Loop[S] =
    if name.isEmpty then throw new IllegalArgumentException("a loop needs a non-empty name")
    val program = Program(name)(state)(body)
    program.inputs.zip(program.outputs).foreach { case (in, (_, out)) =>
      if in.shape.isConcrete && out.shape.isConcrete && in.shape != out.shape then
        throw new IllegalArgumentException(mismatch(name, in.name, out.shape.render, in.shape.render))
    }
    new Loop[S](name, program.inputs, state, program, None, ip)

  /** The message for a body that changes a state tensor's shape. */
  private[tensoralg] def mismatch(loop: String, state: String, gives: String, has: String): String =
    s"loop $loop's body gives state \"$state\" the shape $gives, but the state has $has"

end Loop
