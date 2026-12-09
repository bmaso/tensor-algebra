package bmaso.tensoralg

/** The data supplied for a program's inputs: a [[HostTensor]] for each [[Input]] port.
  *
  * For a program with input ports `Input[U8]`, this is `HostTensor[U8]`; for
  * `(Input[U8], Input[F32])`, it is `(HostTensor[U8], HostTensor[F32])`.
  */
type InputData[I] = I match
  case Input[e]      => HostTensor[e]
  case EmptyTuple    => EmptyTuple
  case Input[e] *: t => HostTensor[e] *: InputData[t]

/** The tensor for one output port: `HostTensor[e]` for an `Expr[e]` or a `Named[e]`. */
type OutputTensor[X] = X match
  case Named[e] => HostTensor[e]
  case Expr[e]  => HostTensor[e]

/** The data produced by a program's outputs: a [[HostTensor]] for each output.
  *
  * For a program whose body returns an `Expr[F64]`, this is `HostTensor[F64]`; for one
  * returning `(Named[U8], Const[I32])`, it is `(HostTensor[U8], HostTensor[I32])`.
  */
type OutputData[O] = O match
  case EmptyTuple => EmptyTuple
  case h *: t     => OutputTensor[h] *: OutputData[t]
  case _          => OutputTensor[O]
