package bmaso.tensoralg

/** A runtime description of an element type.
  *
  * Executors and diagnostics use this to inspect a tensor's element type with a plain `match`,
  * without needing the tensor's type parameter. The compile-time counterpart is [[ElemType]].
  *
  * @param name      the short name used in output: `u8`, `i32`, `i64`, `f32`, `f64`, `bool`
  * @param byteSize  the size of one element in memory, in bytes
  * @param isInteger whether values are exact (integers and booleans) or floating-point (IEEE 754)
  */
enum ElemKind(val name: String, val byteSize: Int, val isInteger: Boolean):
  case U8  extends ElemKind("u8", 1, true)
  case I32 extends ElemKind("i32", 4, true)
  case I64 extends ElemKind("i64", 8, true)
  case F32 extends ElemKind("f32", 4, false)
  case F64 extends ElemKind("f64", 8, false)
  case Bool extends ElemKind("bool", 1, true)
