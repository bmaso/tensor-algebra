package bmaso.tensoralg

/** The checks every executor makes when compiling and running a program, so that every
  * executor reports the same mistakes with the same messages. */
private[tensoralg] object Checks:

  /** The concrete shape of every node of `program`, for the sizes in `sizing`.
    *
    * @throws CompileException if `sizing` has no value for a size variable the program uses,
    *   has a value for one it doesn't use, or gives sizes a node can't have
    */
  def bindShapes(program: Program[?, ?], sizing: Sizing): Map[Expr[?], Shape] =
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
    shapes

  /** Checks the host tensors given for a run of `program`: inputs `ins` and, for `runInto`,
    * outputs `outs`, in port order.
    *
    * @throws RunException if a tensor has been released or has the wrong shape, or an output
    *   is also an input or another output
    */
  def validateRun(
      program: Program[?, ?],
      shapes: Map[Expr[?], Shape],
      ins: List[HostTensor[?]],
      outs: List[HostTensor[?]]
  ): Unit =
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

  /** Checks the device tensors given for a run on the device: each input belongs to `owner`,
    * is alive and has its port's shape.
    *
    * @throws RunException otherwise
    */
  def validateDeviceInputs(
      program: Program[?, ?],
      shapes: Map[Expr[?], Shape],
      ins: List[DeviceTensor[?]],
      owner: Executor[?]
  ): Unit =
    program.inputs.zip(ins).foreach { (in, d) =>
      if d.owner ne owner then throw new RunException(s"input \"${in.name}\" belongs to another executor: $d")
      if !d.isAlive then throw new RunException(s"input \"${in.name}\" has already been released")
      if d.shape != shapes(in) then
        throw new RunException(s"input \"${in.name}\" should be ${shapes(in)}, got ${d.shape}")
    }

end Checks
