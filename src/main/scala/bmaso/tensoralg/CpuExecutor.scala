package bmaso.tensoralg

import cats.effect.{Resource, Sync}
import cats.syntax.all.*

import java.util.Locale

/** The reference executor: runs programs on the CPU, computing each node in full, in
  * dependency order, into host tensors.
  */
object CpuExecutor:

  /** A CPU executor. It holds no resources yet, but is acquired like any executor. */
  def resource[F[_]](using Sync[F]): Resource[F, Executor[F]] =
    Resource.pure(new CpuExecutor[F])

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
      new CpuCompiled[F, I, O](program, sizing, shapes)
    }

end CpuExecutor

private final class CpuCompiled[F[_], I, O](
    val program: Program[I, O],
    val sizing: Sizing,
    shapes: Map[Expr[?], Shape]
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
      evaluate(program.inputs.zip(ins).toMap).use { values =>
        S.delay {
          program.outputs.zip(outs).foreach { case ((_, e), out) => out.copyFrom(values(e)) }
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

  /** Evaluates every node in dependency order, one node per step, so that cancellation can
    * take effect between nodes. Tensors allocated here are released with the resource. */
  private def evaluate(inputs: Env): Resource[F, Env] =
    program.nodes.toList.foldLeft(Resource.pure[F, Env](Map.empty)) { (acc, node) =>
      acc.flatMap(env => evaluateNode(node, inputs, env).map(t => env + (node -> t)))
    }

  private def evaluateNode(node: Expr[?], inputs: Env, env: Env): Resource[F, HostTensor[?]] =
    node match
      case in: Input[?] => Resource.pure(inputs(in))
      case c: Const[?]  => constTensor(c)
      case t: Translate[?] =>
        unary(t, t.input, env)((src, dst) => CpuKernels.translate(src, dst, t.offset, t.fillAny))
      case sl: Slice[?] =>
        unary(sl, sl.input, env)((src, dst) => CpuKernels.slice(src, dst, sl.from))

  /** A new tensor for `node`, computed from the tensor already evaluated for `input`. */
  private def unary(node: Expr[?], input: Expr[?], env: Env)(
      kernel: (HostTensor[?], HostTensor[?]) => Unit
  ): Resource[F, HostTensor[?]] =
    allocateFor(node).evalTap(dst => S.delay(kernel(env(input), dst)))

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
      val note = e match
        case _: Input[?] => s"caller's tensor, ${size(e)}"
        case _           => s"new tensor per run, ${size(e)}"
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
      case e if !e.isInstanceOf[Input[?]] && !e.isInstanceOf[Const[?]] => bytes(e)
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
