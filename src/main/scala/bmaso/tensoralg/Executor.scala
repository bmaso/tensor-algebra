package bmaso.tensoralg

import cats.effect.Resource

/** Compiles [[Program]]s for particular sizes, to run them.
  *
  * Executors are acquired as `Resource`s (see [[CpuExecutor.resource]]), so that executors
  * that hold devices or caches are used the same way as the CPU executor.
  */
trait Executor[F[_]]:

  /** Prepares `program` to run with the sizes in `sizing`.
    *
    * @note raises [[CompileException]] if `sizing` has no value for a size variable the
    *   program uses, or has a value for one it doesn't use
    */
  def compile[I, O](program: Program[I, O], sizing: Sizing): F[Compiled[F, I, O]]

/** A program compiled for particular sizes, ready to run.
  *
  * Inputs are supplied positionally, typed by the program's input ports: one
  * [[HostTensor]] for a single input, or a tuple of them. Outputs come back the same way.
  * A `Compiled` holds no mutable state, so it can be run concurrently.
  */
trait Compiled[F[_], I, O]:

  /** The program that was compiled. */
  def program: Program[I, O]

  /** The sizes it was compiled for. */
  def sizing: Sizing

  /** The concrete shape of a node of the program, for these sizes.
    * @throws IllegalArgumentException if `e` is not a node of the program
    */
  def shapeOf(e: Expr[?]): Shape

  /** A readable description of how the program will run: concrete shapes and memory use. */
  def explain: String

  /** Runs the program, returning its outputs as new tensors.
    *
    * The outputs are never the input tensors; inputs are not modified. The output tensors
    * are released when the returned `Resource` is.
    *
    * @note raises [[RunException]] if an input tensor has the wrong shape or has been released
    */
  def run(inputs: InputData[I]): Resource[F, OutputData[O]]

  /** Runs the program, writing its outputs into tensors supplied by the caller.
    *
    * Useful for repeated runs that alternate between buffers. Each output tensor must have
    * the output's shape, and must not be one of the inputs or another output.
    *
    * @note raises [[RunException]] if an input or output tensor has the wrong shape or has
    *   been released, or if an output tensor is also an input or another output
    */
  def runInto(inputs: InputData[I])(outputs: OutputData[O]): F[Unit]

end Compiled

/** A program could not be compiled, e.g. because a size variable has no value. */
final class CompileException(message: String) extends RuntimeException(message)

/** A compiled program could not be run with the tensors supplied. */
final class RunException(message: String) extends RuntimeException(message)
