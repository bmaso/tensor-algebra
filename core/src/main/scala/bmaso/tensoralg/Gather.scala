package bmaso.tensoralg

/** Evidence that `I` is an integer element type, usable for the indices of
  * [[Expr.gather]]: `U8`, `I32` or `I64`.
  *
  * There are no instances for `F32` and `F64`, so gathering with floating-point indices is a
  * compile-time error ("No given instance of type IndexType[F32]") rather than a question of
  * how to round at run time. Cast them first if that's what you mean.
  */
sealed trait IndexType[I]:
  /** The kind of the index elements, for reading them in kernels. */
  def kind: ElemKind

/** The three integer element types usable as indices. */
object IndexType:

  /** `U8` indices, 0 to 255. */
  given u8: IndexType[U8] with
    def kind: ElemKind = ElemKind.U8

  /** `I32` indices; negative ones are out of bounds. */
  given i32: IndexType[I32] with
    def kind: ElemKind = ElemKind.I32

  /** `I64` indices; negative ones are out of bounds. */
  given i64: IndexType[I64] with
    def kind: ElemKind = ElemKind.I64

/** What [[Expr.gather]] gives for an index outside the table: negative, or at least the
  * table's size.
  *
  * @tparam H the table's host type, for `Fill`'s value
  */
enum OutOfBounds[+H]:

  /** The value `value`. The default policy, with the element type's zero. */
  case Fill(value: H)

  /** The nearest end of the table: its first element for a negative index, its last for an
    * index past the end. */
  case Clamp

  /** `fill 0` or `clamp`, for printouts. */
  private[tensoralg] def render: String = this match
    case Fill(v) => s"fill $v"
    case Clamp   => "clamp"
