package bmaso.tensoralg.pjrt

/** The status code of a PJRT error: the canonical error codes PJRT shares with Abseil and gRPC.
  *
  * @param code the value of `PJRT_Error_Code` in the PJRT C API
  */
enum ErrorCode(val code: Int):
  case Ok                 extends ErrorCode(0)
  case Cancelled          extends ErrorCode(1)
  case Unknown            extends ErrorCode(2)
  case InvalidArgument    extends ErrorCode(3)
  case DeadlineExceeded   extends ErrorCode(4)
  case NotFound           extends ErrorCode(5)
  case AlreadyExists      extends ErrorCode(6)
  case PermissionDenied   extends ErrorCode(7)
  case ResourceExhausted  extends ErrorCode(8)
  case FailedPrecondition extends ErrorCode(9)
  case Aborted            extends ErrorCode(10)
  case OutOfRange         extends ErrorCode(11)
  case Unimplemented      extends ErrorCode(12)
  case Internal           extends ErrorCode(13)
  case Unavailable        extends ErrorCode(14)
  case DataLoss           extends ErrorCode(15)
  case Unauthenticated    extends ErrorCode(16)

object ErrorCode:

  /** The error code with the given value; `Unknown` for a value PJRT doesn't define. */
  def fromCode(code: Int): ErrorCode = values.find(_.code == code).getOrElse(Unknown)

/** A PJRT plugin reported an error.
  *
  * @param function the PJRT C API function that reported it, such as `PJRT_Client_Compile`
  * @param code     the error's status code
  * @param detail   the plugin's own message
  */
final class PjrtException(val function: String, val code: ErrorCode, val detail: String)
    extends RuntimeException(s"$function failed ($code): $detail")
