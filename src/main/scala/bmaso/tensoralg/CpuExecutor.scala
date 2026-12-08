package bmaso.tensoralg

import cats.effect.{Resource, Sync}
import cats.syntax.all.*

import java.util.Locale

/** The reference executor: runs programs on the CPU, in dependency order, into host tensors.
  *
  * When a program is compiled, the executor decides how each node is stored (see
  * [[Storage]]): inputs, constants and value-producing operations get their own tensors,
  * while index-only operations that can be described by a base and strides (slices, pivots,
  * broadcasts from size 1, reshapes of contiguous data) are views of another node's tensor,
  * costing no memory and no copying.
  */
object CpuExecutor:

  /** A CPU executor. It holds no resources yet, but is acquired like any executor. */
  def resource[F[_]](using Sync[F]): Resource[F, Executor[F]] =
    Resource.pure(new CpuExecutor[F])

  /** How each node is stored, decided in dependency order from the concrete shapes. */
  private def plan(program: Program[?, ?], shapes: Map[Expr[?], Shape]): Map[Expr[?], Placement] =
    program.nodes.foldLeft(Map.empty[Expr[?], Placement]) { (placed, node) =>
      def own: Placement = Placement(Storage.Own, ViewShape.dense(shapes(node)))
      def rootOf(e: Expr[?]): Expr[?] = placed(e).storage match
        case Storage.Own          => e
        case Storage.ViewOf(root) => root
      def viewOf(input: Expr[?], layout: ViewShape): Placement =
        Placement(Storage.ViewOf(rootOf(input)), layout)

      val placement = node match
        case _: Input[?] | _: Const[?] => own
        // Translate is a new tensor. It could instead become a *masked* view -- a view whose
        // elements outside a mask read as the fill value -- so that it costs no memory, at the
        // price of every kernel reading a view having to check the mask.
        case _: Translate[?] => own
        case sl: Slice[?]    => viewOf(sl.input, placed(sl.input).layout.sliced(sl.from, sl.size))
        // Pivot is a view with two strides exchanged. If a general `permute` operation is
        // added, pivot can be redefined as a permute of two dimensions.
        case p: Pivot[?] => viewOf(p.input, placed(p.input).layout.pivoted(p.d1, p.d2, shapes(p)))
        case b: Broadcast[?] =>
          val in  = shapes(b.input)
          val out = shapes(b)
          if b.dims.forall(d => in(d) == 1L || in(d) == out(d)) then
            viewOf(b.input, placed(b.input).layout.broadcastFromOne(out))
          else own // repeats of a size greater than 1 can't be described by strides
        case r: Reshape[?] =>
          placed(r.input).layout.reshaped(r.to) match
            case Some(layout) => viewOf(r.input, layout)
            case None         => own // not contiguous: copied

      placed + (node -> placement)
    }


private final class CpuExecutor[F[_]](using S: Sync[F]) extends Executor[F]:

  def compile[I, O](program: Program[I, O], sizing: Sizing): F[Compiled[F, I, O]] =
    S.delay {
      val used = program.sizes
      program.sizes.toList.sortBy(_.name).find(s => !sizing.values.contains(s)).foreach { s =>
        throw new CompileException(s"no value for size ${s.name}")
      }
      sizing.values.keys.toList.sortBy(_.name).find(s => !used(s)).foreach { s =>
        throw new CompileException(
          s"Sizing gives a value for size ${s.name}, which program ${program.name} doesn't use"
        )
      }
      val shapes: Map[Expr[?], Shape] =
        program.nodes.iterator.map { e =>
          e -> e.shape.bind(sizing.values).fold(msg => throw new CompileException(msg), identity)
        }.toMap
      program.nodes.foreach { e =>
        e.checkSizes(shapes).foreach(message => throw new CompileException(message))
      }
      new CpuCompiled[F, I, O](program, sizing, shapes, CpuExecutor.plan(program, shapes))
    }

end CpuExecutor


private final class CpuCompiled[F[_], I, O](
    val program: Program[I, O],
    val sizing: Sizing,
    shapes: Map[Expr[?], Shape],
    placements: Map[Expr[?], Placement]
)(using S: Sync[F])
    extends Compiled[F, I, O]:

  private type Env = Map[Expr[?], HostTensor[?]]

  def shapeOf(e: Expr[?]): Shape =
    shapes.getOrElse(e, throw new IllegalArgumentException(s"$e is not a node of program ${program.name}"))

  // --- running ----------------------------------------------------------------------------

  def run(inputs: InputData[I]): Resource[F, OutputData[O]] =
    program.outputs
      .traverse((_, e) => allocateFor(e))
      .flatMap { outs =>
        Resource
          .eval(runWith(inputs, outs))
          .map(_ => program.outputPorts.assemble(outs).asInstanceOf[OutputData[O]])
      }

  def runInto(inputs: InputData[I])(outputs: OutputData[O]): F[Unit] =
    S.defer(runWith(inputs, program.outputPorts.tensors(outputs)))

  private def allocateFor[E](e: Expr[E]): Resource[F, HostTensor[?]] =
    HostTensor.allocate[F, E](shapes(e))(using e.elemType, S)

  /** Validates the tensors, evaluates every node, and copies the outputs into `outs`. */
  private def runWith(inputs: Any, outs: List[HostTensor[?]]): F[Unit] =
    S.defer {
      val ins = program.inputPorts.tensors(inputs)
      validate(ins, outs)
      evaluate(program.inputs.zip(ins).toMap).use { tensors =>
        S.delay {
          program.outputs.zip(outs).foreach { case ((_, e), out) =>
            CpuKernels.copyView(viewOf(e, tensors), View.of(out))
          }
        }
      }
    }

  private def validate(ins: List[HostTensor[?]], outs: List[HostTensor[?]]): Unit =
    def fail(message: String): Nothing = throw new RunException(message)

    program.inputs.zip(ins).foreach { (in, t) =>
      if !t.isAlive then fail(s"input \"${in.name}\" has already been released")
      if t.shape != shapes(in) then fail(s"input \"${in.name}\" should be ${shapes(in)}, got ${t.shape}")
    }

    val labelled = program.outputs.zip(outs).map { case ((label, e), t) => (label, e, t) }
    labelled.foreach { (label, e, t) =>
      if !t.isAlive then fail(s"output \"$label\" has already been released")
      if t.shape != shapes(e) then fail(s"output \"$label\" should be ${shapes(e)}, got ${t.shape}")
      if ins.exists(_ eq t) then
        fail(s"output \"$label\" is also an input; outputs must be distinct from inputs")
    }
    labelled.tails.foreach {
      case (label, _, t) :: rest =>
        rest.find(_._3 eq t).foreach { (other, _, _) =>
          fail(s"the same tensor is given for outputs \"$label\" and \"$other\"")
        }
      case Nil => ()
    }

  /** The node's elements: its root's tensor with its planned layout. */
  private def viewOf(e: Expr[?], tensors: Env): View =
    val placement = placements(e)
    val root = placement.storage match
      case Storage.Own          => e
      case Storage.ViewOf(root) => root
    val t = tensors(root)
    View(t.segment, t.elemType, placement.layout)

  /** Evaluates every node with its own storage, in dependency order, one node per step, so
    * that cancellation can take effect between nodes. Nodes that are views need no work.
    * Tensors allocated here are released with the resource. */
  private def evaluate(inputs: Env): Resource[F, Env] =
    program.nodes.toList.foldLeft(Resource.pure[F, Env](Map.empty)) { (acc, node) =>
      placements(node).storage match
        case Storage.ViewOf(_) => acc
        case Storage.Own =>
          acc.flatMap(tensors => evaluateNode(node, inputs, tensors).map(t => tensors + (node -> t)))
    }

  /** A new tensor (or the caller's, for an input) for a node with its own storage. */
  private def evaluateNode(node: Expr[?], inputs: Env, tensors: Env): Resource[F, HostTensor[?]] =
    node match
      case in: Input[?] => Resource.pure(inputs(in))
      case c: Const[?]  => constTensor(c)
      case t: Translate[?] =>
        computed(t)(dst => CpuKernels.translate(viewOf(t.input, tensors), dst, t.offset, t.fillAny))
      case b: Broadcast[?] =>
        computed(b)(dst => CpuKernels.repeat(viewOf(b.input, tensors), dst))
      case r: Reshape[?] =>
        // a reshape of non-contiguous data: copy it, in layout order, into the new tensor
        computed(r)(dst => CpuKernels.copyView(viewOf(r.input, tensors), View.asShape(dst, shapes(r.input))))
      case _: Slice[?] | _: Pivot[?] =>
        throw new IllegalStateException(s"$node is always a view")

  /** A new tensor for `node`, filled by `kernel`. */
  private def computed(node: Expr[?])(kernel: HostTensor[?] => Unit): Resource[F, HostTensor[?]] =
    allocateFor(node).evalTap(dst => S.delay(kernel(dst)))

  private def constTensor[E](c: Const[E]): Resource[F, HostTensor[?]] =
    HostTensor.fromConst[F, E](c)

  // --- explain ----------------------------------------------------------------------------

  def explain: String =
    val number = program.nodes.iterator.zipWithIndex.toMap
    def ref(e: Expr[?]): String = s"%${number(e)}"
    def bytes(e: Expr[?]): Long = shapes(e).elementCount * e.elemType.byteSize
    def size(e: Expr[?]): String = CpuCompiled.formatBytes(bytes(e))

    val header =
      if sizing.values.isEmpty then s"compiled ${program.name} on cpu"
      else
        val bound = sizing.values.toList.sortBy(_._1.name).map((s, v) => s"${s.name} = $v")
        s"compiled ${program.name} for ${bound.mkString(", ")}, on cpu"

    val nodeRows = program.nodes.toList.map { e =>
      val note = (e, placements(e).storage) match
        case (_, Storage.ViewOf(root)) => s"view of ${ref(root)}, no memory"
        case (_: Input[?], _)          => s"caller's tensor, ${size(e)}"
        case (r: Reshape[?], _)        => s"copy of ${ref(r.input)} (not contiguous), ${size(e)}"
        case _                         => s"new tensor per run, ${size(e)}"
      val typed = s"${e.elemType.name}${shapes(e).toExpr.render}"
      (s"  ${ref(e)} = ${Program.describe(e, ref)} : $typed", note)
    }
    val outputRows = program.outputs.map { (label, e) =>
      (s"  out \"$label\" = ${ref(e)}", s"copied into the output tensor, ${size(e)}")
    }
    val rows  = nodeRows ++ outputRows
    val width = rows.map(_._1.length).max + 3
    val body  = rows.map((left, note) => left.padTo(width, ' ') + note)

    val constBytes        = program.nodes.iterator.collect { case c: Const[?] => bytes(c) }.sum
    val intermediateBytes = program.nodes.iterator.collect {
      case e
          if placements(e).storage == Storage.Own && !e.isInstanceOf[Input[?]] && !e.isInstanceOf[Const[?]] =>
        bytes(e)
    }.sum
    val outputBytes = program.outputs.map((_, e) => bytes(e)).sum
    val memory =
      s"  memory per run: ${CpuCompiled.formatBytes(constBytes)} for constants, " +
        s"${CpuCompiled.formatBytes(intermediateBytes)} for intermediates, " +
        s"${CpuCompiled.formatBytes(outputBytes)} for outputs (run only)"

    (header :: body ::: List(memory)).mkString("\n")

end CpuCompiled

private object CpuCompiled:

  /** `512 B`, `9.8 KiB`, `95.4 MiB`, `1.5 GiB`. */
  def formatBytes(n: Long): String =
    def fmt(value: Double, unit: String) = String.format(Locale.ROOT, "%.1f %s", value, unit)
    if n < 1024L then s"$n B"
    else if n < 1024L * 1024 then fmt(n / 1024.0, "KiB")
    else if n < 1024L * 1024 * 1024 then fmt(n / (1024.0 * 1024), "MiB")
    else fmt(n / (1024.0 * 1024 * 1024), "GiB")
