package bmaso.tensoralg

/** The tensors supplied for a program's inputs: a `T[e]` for each [[Input]] port of type
  * `Input[e]`, where `T` is [[HostTensor]] or [[DeviceTensor]].
  *
  * For a program with input ports `Input[U8]`, this is `T[U8]`; for
  * `(Input[U8], Input[F32])`, it is `(T[U8], T[F32])`.
  */
type InputsOf[T[_], I] = I match
  case Input[e]      => T[e]
  case EmptyTuple    => EmptyTuple
  case Input[e] *: t => T[e] *: InputsOf[T, t]

/** The tensor for one output port: `T[e]` for an `Expr[e]` or a `Named[e]`. */
type OutputTensorOf[T[_], X] = X match
  case Named[e] => T[e]
  case Expr[e]  => T[e]

/** The tensors produced for a program's outputs: a `T[e]` for each output, where `T` is
  * [[HostTensor]] or [[DeviceTensor]].
  *
  * For a program whose body returns an `Expr[F64]`, this is `T[F64]`; for one returning
  * `(Named[U8], Const[I32])`, it is `(T[U8], T[I32])`.
  */
type OutputsOf[T[_], O] = O match
  case EmptyTuple => EmptyTuple
  case h *: t     => OutputTensorOf[T, h] *: OutputsOf[T, t]
  case _          => OutputTensorOf[T, O]

/** The data supplied for a program's inputs: a [[HostTensor]] for each [[Input]] port.
  *
  * For a program with input ports `Input[U8]`, this is `HostTensor[U8]`; for
  * `(Input[U8], Input[F32])`, it is `(HostTensor[U8], HostTensor[F32])`.
  */
type InputData[I] = InputsOf[HostTensor, I]

/** The tensor for one output port: `HostTensor[e]` for an `Expr[e]` or a `Named[e]`. */
type OutputTensor[X] = OutputTensorOf[HostTensor, X]

/** The data produced by a program's outputs: a [[HostTensor]] for each output.
  *
  * For a program whose body returns an `Expr[F64]`, this is `HostTensor[F64]`; for one
  * returning `(Named[U8], Const[I32])`, it is `(HostTensor[U8], HostTensor[I32])`.
  */
type OutputData[O] = OutputsOf[HostTensor, O]

/** The device tensors supplied for a program's inputs, for [[Compiled.runOnDevice]]: a
  * [[DeviceTensor]] for each [[Input]] port. */
type DeviceInputData[I] = InputsOf[DeviceTensor, I]

/** The device tensors produced by a program's outputs, by [[Compiled.runOnDevice]]: a
  * [[DeviceTensor]] for each output. */
type DeviceOutputData[O] = OutputsOf[DeviceTensor, O]
