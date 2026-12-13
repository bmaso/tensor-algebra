package bmaso.tensoralg.pjrt

import munit.FunSuite

import Layout.*

class ErrorCodeSpec extends FunSuite:

  test("each PJRT error code maps to its case"):
    val expected = List(
      PJRT_Error_Code_OK                  -> ErrorCode.Ok,
      PJRT_Error_Code_CANCELLED           -> ErrorCode.Cancelled,
      PJRT_Error_Code_UNKNOWN             -> ErrorCode.Unknown,
      PJRT_Error_Code_INVALID_ARGUMENT    -> ErrorCode.InvalidArgument,
      PJRT_Error_Code_DEADLINE_EXCEEDED   -> ErrorCode.DeadlineExceeded,
      PJRT_Error_Code_NOT_FOUND           -> ErrorCode.NotFound,
      PJRT_Error_Code_ALREADY_EXISTS      -> ErrorCode.AlreadyExists,
      PJRT_Error_Code_PERMISSION_DENIED   -> ErrorCode.PermissionDenied,
      PJRT_Error_Code_RESOURCE_EXHAUSTED  -> ErrorCode.ResourceExhausted,
      PJRT_Error_Code_FAILED_PRECONDITION -> ErrorCode.FailedPrecondition,
      PJRT_Error_Code_ABORTED             -> ErrorCode.Aborted,
      PJRT_Error_Code_OUT_OF_RANGE        -> ErrorCode.OutOfRange,
      PJRT_Error_Code_UNIMPLEMENTED       -> ErrorCode.Unimplemented,
      PJRT_Error_Code_INTERNAL            -> ErrorCode.Internal,
      PJRT_Error_Code_UNAVAILABLE         -> ErrorCode.Unavailable,
      PJRT_Error_Code_DATA_LOSS           -> ErrorCode.DataLoss,
      PJRT_Error_Code_UNAUTHENTICATED     -> ErrorCode.Unauthenticated
    )
    expected.foreach((code, errorCode) => assertEquals(ErrorCode.fromCode(code), errorCode))
    assertEquals(expected.size, ErrorCode.values.length)

  test("a code PJRT doesn't define is Unknown"):
    assertEquals(ErrorCode.fromCode(99), ErrorCode.Unknown)

  test("a PjrtException names the function, the code and the plugin's message"):
    val e = PjrtException("PJRT_Client_Compile", ErrorCode.InvalidArgument, "bad module")
    assertEquals(e.getMessage, "PJRT_Client_Compile failed (InvalidArgument): bad module")

end ErrorCodeSpec
