package bmaso.tensoralg

import cats.effect.{Async, Resource}
import cats.syntax.all.*

import java.lang.foreign.{Arena, MemorySegment}
import java.util.Locale

/** The reference executor: runs programs on the CPU, in dependency order, into host tensors.
  *
  * When a program is compiled, the executor decides how each node is stored: inputs,
  * constants and value-producing operations get their own tensors,
  * while index-only operations (slices, pivots, joins, broadcasts from size 1, reshapes of
  * contiguous data) are views of other nodes' tensors, costing no memory and no copying.
  * (Tests can have such nodes materialized into their own tensors instead, to check both
  * ways of computing them.) `explain` shows the decisions.
  *
  * Each node with its own tensor is computed in chunks of about [[ChunkElements]] source
  * elements, with a `cede` between chunks: a long run shares the compute pool with other work,
  * and can be cancelled between chunks.
  */
object CpuExecutor:

  /** `t`, of `shape`, rolled by `shift`: its element at `i` is `t`'s at `i - shift`, taken
    * modulo the size along each dimension. Along each dimension, a join of two slices. */
  private[tensoralg] def rolled(t: ViewTree, shape: Shape, shift: Offset): ViewTree =
    shift.support.toList.foldLeft(t) { (tree, d) =>
      val n = shape(d)
      val r = Math.floorMod(shift(d), n)
      if r == 0 then tree
      else
        def part(from: Long, count: Long) =
          ViewTree.slice(tree, Index(d := from), Shape(shape.support.toList.map(e => e := (if e == d then count else shape(e)))*))
        ViewTree.join(d, shape, List(part(n - r, r), part(0, n - r)))
    }

  /** About how many source elements a kernel reads between yields to other work. */
  val ChunkElements: Long = 1L << 20

  /** A CPU executor. It holds no resources yet, but is acquired like any executor. */
  def resource[F[_]: Async]: Resource[F, Executor[F]] =
    resourceWith[F](StoragePolicy.viewWherePossible)

  /** A CPU executor with a particular storage policy and chunk size, for tests. */
  private[tensoralg] def resourceWith[F[_]: Async](
      policy: StoragePolicy,
      chunkElements: Long = ChunkElements
  ): Resource[F, Executor[F]] =
    // a new executor each time the resource is acquired, so device tensors from two
    // acquisitions belong to different executors
    Resource.eval(Async[F].delay(new CpuExecutor[F](policy, chunkElements)))

  /** The composites this executor implements directly: `reduceWindow`, folding views of its
    * input's translations, and `crossCorrelate`, summing weighted views of its input's
    * translations or rolls, with no stack of products. It expands any other, such as
    * `wrapped`, whose expansion is views. */
  def implementsDirectly(c: Composite[?]): Boolean = c.params match
    case _: ReduceWindowParams   => true
    case _: CrossCorrelateParams => true
    case _                       => false

  /** How each node is stored, decided in dependency order from the concrete shapes. */
  private def plan(
      program: Program[?, ?],
      shapes: Map[Expr[?], Shape],
      policy: StoragePolicy
  ): Map[Expr[?], Placement] =
    program.nodes.foldLeft(Map.empty[Expr[?], Placement]) { (placed, node) =>
      def tree(e: Expr[?]): ViewTree = placed(e).tree

      // The node's elements as a view of other nodes' tensors, if it is index-only and its
      // elements can be described that way.
      val asView: Option[ViewTree] = node match
        case _: Input[?] | _: Const[?] => None
        // Reduce and cast compute new values. A reduce of a join or of translations could
        // later be fused, reading the translations' sources directly with no intermediates:
        // a job for a planner, after phase 1.
        case _: Reduce[?] | _: Cast[?] => None
        // A gather could later be fused with whatever computes its indices.
        case _: Gather[?] => None
        // Comparisons and selects compute new values, reading their operands through views.
        case _: Compare[?] | _: Select[?] => None
        // A map computes new values, in one pass, reading its operands through views.
        case _: Mapped[?] => None
        // A composite the executor expands stands for its decomposition's value: a view of it.
        // One it implements directly computes a new tensor: a windowed reduction folds views
        // of its input's translations.
        case c: Composite[?] => if program.expanded(c) then Some(tree(c.decomposition)) else None
        // A translate is a *masked* view: elements shifted in from outside read the fill
        // value. It costs no memory, at the price of a mask check for each row read.
        case t: Translate[?] =>
          Some(ViewTree.translate(tree(t.input), shapes(t), t.offset, FillValue.of(t.elemType, t.fillAny)))
        case sl: Slice[?]    => Some(ViewTree.sliceStrided(tree(sl.input), sl.from, sl.size, sl.step))
        // Pivot is a view with two strides exchanged. If a general `permute` operation is
        // added, pivot can be redefined as a permute of two dimensions.
        case p: Pivot[?] => Some(ViewTree.pivot(tree(p.input), p.d1, p.d2, shapes(p)))
        // A broadcast from size 1 is a stride-0 view; repeats are a *tiled* view, whose
        // coordinates wrap around.
        case b: Broadcast[?] => Some(ViewTree.broadcast(tree(b.input), shapes(b.input), shapes(b)))
        case r: Reshape[?] => ViewTree.reshape(tree(r.input), r.to) // None if not contiguous
        // A join is a view of its parts, wherever they are; they are copied only when a later
        // reshape or repeat needs contiguous data, or the policy materializes the join.
        case j: Join[?] => Some(ViewTree.join(j.dim, shapes(j), j.parts.map(tree)))

      val own = Strided(node, ViewShape.dense(shapes(node)))
      val placement = asView match
        case Some(view) if policy.view(node) => Placement(Storage.Viewed, view)
        case Some(view)                      => Placement(Storage.Materialized(view), own)
        case None                            => Placement(Storage.Own, own)

      placed + (node -> placement)
    }

end CpuExecutor


private final class CpuExecutor[F[_]](policy: StoragePolicy, chunkElements: Long)(using S: Async[F]) extends Executor[F]:

  override def toString: String = "CPU executor"

  def compileLoop[S](loop: Loop[S], sizing: Sizing): F[CompiledLoop[F, S]] =
    Loops.compile(this, loop, sizing)

  def compile[I, O](program: Program[I, O], sizing: Sizing): F[Compiled[F, I, O]] =
    S.delay {
      val prepared = program.prepared(CpuExecutor.implementsDirectly)
      val shapes   = Checks.bindShapes(prepared, sizing)
      new CpuCompiled[F, I, O](this, prepared, sizing, shapes, CpuExecutor.plan(prepared, shapes, policy), chunkElements)
    }

  // --- device tensors: on the CPU, device memory is host memory ----------------------------

  def toDevice[E](t: HostTensor[E]): Resource[F, DeviceTensor[E]] =
    Resource
      .eval(S.delay(if !t.isAlive then throw new RunException("the host tensor has already been released")))
      .flatMap(_ => HostTensor.allocate[F, E](t.shape)(using t.elemType, S))
      .evalTap(copy => S.delay(copy.copyFrom(t)))
      .map(copy => new CpuDeviceTensor[E](this, copy))

  def toHost[E](d: DeviceTensor[E], into: HostTensor[E]): F[Unit] =
    S.delay {
      val src = own(d)
      if !into.isAlive then throw new RunException(s"the host tensor to copy $d into has already been released")
      if into.shape != d.shape || into.elemType.kind != d.elemType.kind then
        throw new RunException(s"cannot copy $d into $into: the shapes or element types differ")
      into.copyFrom(src.host)
    }

  def toHost[E](d: DeviceTensor[E]): Resource[F, HostTensor[E]] =
    Resource
      .eval(S.delay(own(d)))
      .flatMap(src => HostTensor.allocate[F, E](src.shape)(using src.elemType, S).evalTap(t => S.delay(t.copyFrom(src.host))))

  /** `d` as this executor's device tensor.
    * @throws RunException if `d` belongs to another executor or has been released
    */
  private[tensoralg] def own[E](d: DeviceTensor[E], what: => String = "the device tensor"): CpuDeviceTensor[E] =
    d match
      case c: CpuDeviceTensor[E] @unchecked if c.owner eq this =>
        if !c.isAlive then throw new RunException(s"$what has already been released")
        c
      case _ => throw new RunException(s"$what belongs to another executor: $d")

end CpuExecutor


/** A device tensor of the CPU executor: a host tensor of its own, which nothing else can see. */
private final class CpuDeviceTensor[E](val owner: Executor[?], val host: HostTensor[E]) extends DeviceTensor[E]:
  def shape: Shape                       = host.shape
  def elemType: ElemType[E]              = host.elemType
  private[tensoralg] def isAlive: Boolean = host.isAlive


private final class CpuCompiled[F[_], I, O](
    executor: CpuExecutor[F],
    val program: Program[I, O],
    val sizing: Sizing,
    shapes: Map[Expr[?], Shape],
    placements: Map[Expr[?], Placement],
    chunkElements: Long
)(using S: Async[F])
    extends Compiled[F, I, O]:

  private type Env   = Map[Expr[?], HostTensor[?]]
  private type Fills = Map[FillValue, MemorySegment]

  /** Each windowed reduction implemented directly, as one view of its windows: its input
    * translated by each window element's shift (fill outside), strided by the step, and joined
    * along a dimension the input doesn't use, which the reduction folds. */
  private val windows: Map[Expr[?], (ViewTree, Dim)] =
    program.nodes.iterator.collect { case c: Composite[?] if !program.expanded(c) => (c, c.params) }.collect {
      case (c, w: ReduceWindowParams) =>
        val input   = c.operands.head
        val in      = shapes(input)
        val out     = shapes(c)
        val scratch = Derived.scratchDims(1, input).head
        val fill    = FillValue.of(c.elemType, w.fill)
        val terms = w.shifts.map { o =>
          val shifted = if o == Offset.zero then placements(input).tree else ViewTree.translate(placements(input).tree, in, o, fill)
          if w.stepped then ViewTree.sliceStrided(shifted, Index.origin, out, w.step) else shifted
        }
        val joined = Shape((out.support.toList.map(d => d := out(d)) :+ (scratch := terms.size.toLong))*)
        (c: Expr[?]) -> (ViewTree.join(scratch, joined, terms), scratch)
    }.toMap

  /** Each cross-correlation implemented directly: a view of its input for each kernel
    * element, in the kernel's layout order, translated (fill outside) or rolled (with `wrap`)
    * so that its element at `i` is the input's at `i + offset + j`. */
  private val correlations: Map[Expr[?], List[ViewTree]] =
    program.nodes.iterator.collect { case c: Composite[?] if !program.expanded(c) => (c, c.params) }.collect {
      case (c, p: CrossCorrelateParams) =>
        val input = c.operands.head
        val in    = shapes(input)
        val fill  = FillValue.of(c.elemType, p.fill)
        val terms = p.kernel.indices.toList.map { j =>
          val dims  = (p.dims ++ p.offset.support.toList).distinct
          val shift = Offset(dims.map(d => d := -(p.offset(d) + j(d)))*)
          val tree  = placements(input).tree
          if shift == Offset.zero then tree
          else if p.wrap then CpuExecutor.rolled(tree, in, shift)
          else ViewTree.translate(tree, in, shift, fill)
        }
        (c: Expr[?]) -> terms
    }.toMap

  /** Each map's formula, compiled for evaluation. */
  private val evaluators: Map[Expr[?], MapEvaluator] =
    program.nodes.iterator.collect { case m: Mapped[?] =>
      (m: Expr[?]) -> new MapEvaluator(m.formulas.asInstanceOf[IArray[Scalar[?]]], IArray.from(m.operands.map(_.elemType.kind)))
    }.toMap

  /** Every fill value the program's views read, each once. */
  private val fillValues: List[FillValue] =
    (program.nodes.toList.flatMap { e =>
      val p = placements(e)
      val materialized = p.storage match
        case Storage.Materialized(view) => ViewTree.fills(view)
        case _                          => Nil
      ViewTree.fills(p.tree) ++ materialized
    } ++ windows.values.toList.flatMap((tree, _) => ViewTree.fills(tree)) ++
      correlations.values.toList.flatMap(_.flatMap(ViewTree.fills))).distinct

  def shapeOf(e: Expr[?]): Shape =
    shapes.getOrElse(e, throw new IllegalArgumentException(s"$e is not a node of program ${program.name}"))

  // --- running ----------------------------------------------------------------------------

  def run(inputs: InputData[I]): Resource[F, OutputData[O]] =
    program.outputs
      .traverse((_, e) => allocateFor(e))
      .flatMap { outs =>
        Resource
          .eval(runWith(hostTensors(program.inputPorts.elements(inputs)), outs))
          .map(_ => program.outputPorts.assemble(outs).asInstanceOf[OutputData[O]])
      }

  def runInto(inputs: InputData[I])(outputs: OutputData[O]): F[Unit] =
    S.defer(runWith(hostTensors(program.inputPorts.elements(inputs)), hostTensors(program.outputPorts.elements(outputs))))

  // Device tensors are host tensors here, so a run on the device is a run on their host
  // tensors, with the outputs wrapped as device tensors.
  def runOnDevice(inputs: DeviceInputData[I]): Resource[F, DeviceOutputData[O]] =
    Resource
      .eval(S.delay {
        program.inputs.zip(program.inputPorts.elements(inputs)).map { (in, d) =>
          executor.own(d.asInstanceOf[DeviceTensor[?]], s"input \"${in.name}\"").host
        }
      })
      .flatMap { hosts =>
        program.outputs
          .traverse((_, e) => allocateFor(e))
          .evalTap(outs => runWith(hosts, outs))
          .map { outs =>
            program.outputPorts
              .assemble(outs.map(t => new CpuDeviceTensor(executor, t)))
              .asInstanceOf[DeviceOutputData[O]]
          }
      }

  private def allocateFor[E](e: Expr[E]): Resource[F, HostTensor[?]] =
    HostTensor.allocate[F, E](shapes(e))(using e.elemType, S)

  private def hostTensors(elements: List[Any]): List[HostTensor[?]] = elements.map(_.asInstanceOf[HostTensor[?]])

  /** Validates the tensors, evaluates every node, and copies the outputs into `outs`. */
  private def runWith(inputs: => List[HostTensor[?]], outs: List[HostTensor[?]]): F[Unit] =
    S.defer {
      val ins = inputs
      Checks.validateRun(program, shapes, ins, outs)
      val evaluated =
        for
          fills   <- fillMemory
          tensors <- evaluate(program.inputs.zip(ins).toMap, fills)
        yield (fills, tensors)
      evaluated.use { (fills, tensors) =>
        program.outputs.zip(outs).traverse_ { case ((_, e), out) =>
          runJob(S.delay(CpuKernels.copyView(placements(e).tree, memoryOf(tensors, fills), View.of(out))))
        }
      }
    }

  /** The memory of the tensors evaluated so far, and of the run's fill values. */
  private def memoryOf(tensors: Env, fills: Fills): Memory = new Memory:
    def apply(root: Expr[?]): MemorySegment = tensors(root).segment
    def fill(f: FillValue): MemorySegment   = fills(f)

  /** The run's fill values, each stored once in native memory (in its own 8-byte slot, so
    * aligned for any element type), released with the run. */
  private def fillMemory: Resource[F, Fills] =
    if fillValues.isEmpty then Resource.pure(Map.empty)
    else
      Resource.make(S.delay(Arena.ofShared()))(a => S.delay(a.close())).evalMap { arena =>
        S.delay {
          val block = arena.allocate(8L * fillValues.size, 8L)
          fillValues.zipWithIndex.map { (f, k) =>
            val slot = block.asSlice(8L * k, 8L)
            f.elemType.write(slot, 0L, f.value.asInstanceOf[f.elemType.Host])
            f -> slot
          }.toMap
        }
      }

  /** Runs `job` in chunks of whole rows, each about `chunkElements` source elements, yielding
    * between chunks so that other work gets a turn and cancellation can take effect. */
  private def runJob(makeJob: F[Job]): F[Unit] =
    makeJob.flatMap { job =>
      val perChunk = math.max(1L, chunkElements / math.max(1L, job.elementsPerRow))
      def loop(from: Long): F[Unit] =
        if from >= job.rows then S.unit
        else
          val until = math.min(job.rows, from + perChunk)
          S.delay(job.run(from, until)) *> S.cede *> loop(until)
      loop(0L)
    }

  /** Evaluates every node with its own tensor, in dependency order. Nodes that are views
    * need no work. Tensors allocated here are released with the resource. */
  private def evaluate(inputs: Env, fills: Fills): Resource[F, Env] =
    program.nodes.toList.foldLeft(Resource.pure[F, Env](Map.empty)) { (acc, node) =>
      placements(node).storage match
        case Storage.Viewed => acc
        case _ => acc.flatMap(tensors => evaluateNode(node, inputs, tensors, fills).map(t => tensors + (node -> t)))
    }

  /** The tensor (the caller's, for an input) of a node with its own storage. */
  private def evaluateNode(node: Expr[?], inputs: Env, tensors: Env, fills: Fills): Resource[F, HostTensor[?]] =
    def treeOf(e: Expr[?]): ViewTree = placements(e).tree
    val memory = memoryOf(tensors, fills)
    placements(node).storage match
      case Storage.Materialized(view) =>
        computed(node)(dst => CpuKernels.copyView(view, memory, View.of(dst)))
      case _ =>
        node match
          case in: Input[?] => Resource.pure(inputs(in))
          case c: Const[?]  => constTensor(c)
          case r: Reshape[?] =>
            // a reshape of data that isn't contiguous: copy it, in layout order, into the new tensor
            computed(r)(dst => CpuKernels.copyView(treeOf(r.input), memory, View.asShape(dst, shapes(r.input))))
          case r: Reduce[?] =>
            computed(r)(dst => CpuKernels.reduce(treeOf(r.input), memory, dst, r.dims.toSet, r.op))
          case c: Cast[?] =>
            val convert = Cast.converter(c.input.elemType.kind, c.elemType.kind)
            computed(c)(dst => CpuKernels.cast(treeOf(c.input), memory, c.input.elemType, dst, convert))
          case g: Gather[?] =>
            computed(g)(dst =>
              CpuKernels.gather(
                treeOf(g.table), g.tableDim, treeOf(g.indices), g.indexKind, memory, dst, g.outOfBounds
              )
            )
          case c: Composite[?] =>
            c.params match
              case w: ReduceWindowParams =>
                val (tree, scratch) = windows(c)
                computed(c)(dst => CpuKernels.reduce(tree, memory, dst, Set(scratch), w.op))
              case _: CrossCorrelateParams =>
                computed(c)(dst => CpuKernels.weightedSum(correlations(c), treeOf(c.operands(1)), memory, dst))
              case other =>
                // implementsDirectly expands every other composite before it gets here
                throw new IllegalStateException(s"the CPU executor doesn't implement ${other.name} directly")
          case c: Compare[?] =>
            computed(c)(dst => CpuKernels.compare(treeOf(c.a), treeOf(c.b), memory, c.a.elemType, c.op, dst))
          case s: Select[?] =>
            computed(s)(dst => CpuKernels.select(treeOf(s.p), treeOf(s.onTrue), treeOf(s.onFalse), memory, dst))
          case m: Mapped[?] =>
            val full    = shapes(m)
            val out     = Shape(full.support.toList.filterNot(m.result.support.contains).map(d => d := full(d))*)
            val sources = m.operands.map { e =>
              if shapes(e) == out then treeOf(e) else ViewTree.broadcast(treeOf(e), shapes(e), out) // a scalar operand
            }
            computed(m)(dst => CpuKernels.map(sources, memory, evaluators(m), dst, m.result))
          case _: Translate[?] | _: Slice[?] | _: Broadcast[?] | _: Pivot[?] | _: Join[?] =>
            throw new IllegalStateException(s"$node is always a view or materialized")

  /** A new tensor for `node`, filled by the job `kernel` makes. */
  private def computed(node: Expr[?])(kernel: HostTensor[?] => Job): Resource[F, HostTensor[?]] =
    allocateFor(node).evalTap(dst => runJob(S.delay(kernel(dst))))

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
        case (c: Composite[?], Storage.Viewed) =>
          s"expanded: the value of ${ref(c.decomposition)}, no memory"
        case (_, Storage.Viewed) =>
          val roots = placements(e).tree.roots.sortBy(number).map(ref).mkString(", ")
          if roots.isEmpty then "fill only, no memory" else s"view of $roots, no memory"
        case (_, Storage.Materialized(_)) => s"materialized view, new tensor per run, ${size(e)}"
        case (_: Input[?], _)             => s"caller's tensor, ${size(e)}"
        case (r: Reshape[?], _)           => s"copy of ${ref(r.input)} (not contiguous), ${size(e)}"
        case (m: Mapped[?], _) =>
          val n       = m.operands.size
          val reading = if n == 1 then "1 operand" else s"$n operands"
          val writing = if m.blockValued then s", writing ${m.formulas.length} results" else ""
          s"new tensor per run, ${size(e)} (one pass, reading $reading$writing)"
        case (c: Composite[?], _) =>
          c.params match
            case w: ReduceWindowParams =>
              s"new tensor per run, ${size(e)} (implemented directly: a window of ${w.shifts.size} views of ${ref(c.operands.head)})"
            case p: CrossCorrelateParams =>
              val how = if p.wrap then "rolls" else "translations"
              s"new tensor per run, ${size(e)} (implemented directly: a sum of ${p.kernel.elementCount} weighted $how of ${ref(c.operands.head)})"
            case other => s"new tensor per run, ${size(e)} (implemented directly: ${other.name})"
        case _                            => s"new tensor per run, ${size(e)}"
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
          if placements(e).storage != Storage.Viewed && !e.isInstanceOf[Input[?]] && !e.isInstanceOf[Const[?]] =>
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
