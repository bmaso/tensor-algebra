package bmaso.tensoralg

import java.lang.foreign.{MemorySegment, ValueLayout}
import scala.reflect.ClassTag

/** Unsigned 8-bit integer elements, 0 to 255. Host type `Int`. */
sealed trait U8

/** Signed 32-bit integer elements. Host type `Int`. */
sealed trait I32

/** Signed 64-bit integer elements. Host type `Long`. */
sealed trait I64

/** 32-bit IEEE 754 floating-point elements. Host type `Float`. */
sealed trait F32

/** 64-bit IEEE 754 floating-point elements. Host type `Double`. */
sealed trait F64

/** Boolean elements: the results of comparisons, and the conditions of `select`. Host type
  * `Boolean`, stored as one byte, 0 or 1. */
sealed trait Bool

/** The Scala type an element type's values are written in: `Int` for [[U8]] and [[I32]], `Long`
  * for [[I64]], `Float` for [[F32]], `Double` for [[F64]] and `Boolean` for [[Bool]]. It is the
  * same type as `ElemType[E]#Host`, as a match type, so that a method can take a plain value of
  * a tensor's element type (see the guide's "Plain values in operations"). */
type HostOf[E] = E match
  case U8   => Int
  case I32  => Int
  case I64  => Long
  case F32  => Float
  case F64  => Double
  case Bool => Boolean

/** Everything the library knows about the element type `E`.
  *
  * `E` is one of the tags [[U8]], [[I32]], [[I64]], [[F32]], [[F64]] or [[Bool]]: types with no values,
  * used only as type parameters. Each tag has exactly one given `ElemType`, and no other type
  * has one, so `ElemType[String]` does not compile.
  *
  * `Host` is the Scala type you write element values in: `Int` for `U8` and `I32`, `Long`
  * for `I64`, `Float` for `F32`, `Double` for `F64` and `Boolean` for `Bool`. `U8` uses `Int` because Scala's
  * `Byte` is signed, and because Scala arithmetic produces `Int` anyway.
  *
  * Arithmetic matches GPU semantics:
  *  - integer `add` and `mul` wrap around (for `U8`, 200 + 100 = 44);
  *  - floating-point arithmetic is IEEE 754.
  *
  * Arithmetic assumes its operands are valid values (see [[isValid]]); it does not re-check
  * them. Use [[check]] on values from untrusted sources.
  *
  * {{{
  * val u8 = ElemType[U8]
  * u8.check(200)      // 200: an Int
  * u8.add(200, 100)   // 44
  * u8.check(256)      // throws IllegalArgumentException: 256 is not a valid u8
  * }}}
  */
trait ElemType[E]:

  /** The Scala type element values are written in. */
  type Host

  /** The runtime description of this element type. */
  def kind: ElemKind

  /** `u8`, `i32`, `i64`, `f32`, `f64` or `bool`. */
  final def name: String = kind.name

  /** The size of one element in memory, in bytes. */
  final def byteSize: Int = kind.byteSize

  /** Whether `h` is a valid element value. Only `U8` restricts its host type (to 0–255); every
    * value of the other host types is valid, including NaN and infinities for floats. */
  def isValid(h: Host): Boolean

  /** Returns `h` if it is valid.
    * @throws IllegalArgumentException if it is not, e.g. "256 is not a valid u8"
    */
  final def check(h: Host): Host =
    if !isValid(h) then throw new IllegalArgumentException(s"$h is not a valid $name")
    h

  /** The identity for [[add]]. */
  def zero: Host

  /** The identity for [[mul]]. */
  def one: Host

  /** Sum; wraps around for integer types. */
  def add(a: Host, b: Host): Host

  /** Product; wraps around for integer types. */
  def mul(a: Host, b: Host): Host

  /** The smaller of two values. For floats this follows `java.lang.Math.min`: NaN if either
    * operand is NaN, and -0.0 is smaller than +0.0. (GPU `fmin` differs on NaN; to be
    * reconciled when a GPU executor exists.) */
  def min(a: Host, b: Host): Host

  /** The larger of two values; for floats this follows `java.lang.Math.max`. */
  def max(a: Host, b: Host): Host

  /** A total ordering of host values. For floats this is the IEEE total order, in which NaN
    * sorts above +∞; it is for sorting and comparison, not arithmetic. */
  def ordering: Ordering[Host]

  /** Reads one element stored `offset` bytes into `seg`, in native byte order.
    *
    * A low-level operation used by [[HostTensor]]; `offset` must be aligned to [[byteSize]].
    */
  def read(seg: MemorySegment, offset: Long): Host

  /** Writes one element `offset` bytes into `seg`, in native byte order.
    *
    * Does not range-check `value`; callers use [[check]] first. A low-level operation used by
    * [[HostTensor]]; `offset` must be aligned to [[byteSize]].
    */
  def write(seg: MemorySegment, offset: Long, value: Host): Unit

  /** A `ClassTag` for the host type, so generic code can create an `Array[Host]`. */
  def hostClassTag: ClassTag[Host]

  final override def toString: String = name

end ElemType

/** The five element types' descriptions, as givens, and ways to look one up. */
object ElemType:

  /** An `ElemType[E]` whose host type is known to be `H`. */
  type Aux[E, H] = ElemType[E] { type Host = H }

  /** The `ElemType` for `E`, with its host type visible: `ElemType[U8].check(7)` is an `Int`. */
  def apply[E](using et: ElemType[E]): et.type = et

  /** The `ElemType` described by `kind`, for code that only has the runtime description. */
  def of(kind: ElemKind): ElemType[?] = kind match
    case ElemKind.U8  => u8
    case ElemKind.I32 => i32
    case ElemKind.I64 => i64
    case ElemKind.F32 => f32
    case ElemKind.F64 => f64
    case ElemKind.Bool => bool

  // Each given is declared with its host type spelled out (Aux[U8, Int], not just
  // ElemType[U8]), so that code taking `using et: ElemType[E]` sees `et.Host` as the concrete
  // host type at a call site.
  /** Unsigned bytes, written as `Int`s from 0 to 255. */
  given u8: Aux[U8, Int] = U8Type

  /** Signed 32-bit integers, written as `Int`s. */
  given i32: Aux[I32, Int] = I32Type

  /** Signed 64-bit integers, written as `Long`s. */
  given i64: Aux[I64, Long] = I64Type

  /** 32-bit floating point, written as `Float`s. */
  given f32: Aux[F32, Float] = F32Type

  /** 64-bit floating point, written as `Double`s. */
  given f64: Aux[F64, Double] = F64Type

  /** Booleans, written as `Boolean`s: `false` is the smaller, `max` is "or" and `min` "and". */
  given bool: Aux[Bool, Boolean] = BoolType

  private object U8Type extends ElemType[U8]:
    type Host = Int
    def kind: ElemKind                 = ElemKind.U8
    def isValid(h: Int): Boolean       = h >= 0 && h <= 255
    def zero: Int                      = 0
    def one: Int                       = 1
    def add(a: Int, b: Int): Int       = (a + b) & 0xff
    def mul(a: Int, b: Int): Int       = (a * b) & 0xff
    def min(a: Int, b: Int): Int       = math.min(a, b)
    def max(a: Int, b: Int): Int       = math.max(a, b)
    val ordering: Ordering[Int]        = Ordering.Int
    def read(seg: MemorySegment, offset: Long): Int =
      seg.get(ValueLayout.JAVA_BYTE, offset) & 0xff
    def write(seg: MemorySegment, offset: Long, value: Int): Unit =
      seg.set(ValueLayout.JAVA_BYTE, offset, value.toByte)
    val hostClassTag: ClassTag[Int]   = ClassTag.Int

  private object I32Type extends ElemType[I32]:
    type Host = Int
    def kind: ElemKind                 = ElemKind.I32
    def isValid(h: Int): Boolean       = true
    def zero: Int                      = 0
    def one: Int                       = 1
    def add(a: Int, b: Int): Int       = a + b // Int arithmetic wraps
    def mul(a: Int, b: Int): Int       = a * b
    def min(a: Int, b: Int): Int       = math.min(a, b)
    def max(a: Int, b: Int): Int       = math.max(a, b)
    val ordering: Ordering[Int]        = Ordering.Int
    def read(seg: MemorySegment, offset: Long): Int =
      seg.get(ValueLayout.JAVA_INT, offset)
    def write(seg: MemorySegment, offset: Long, value: Int): Unit =
      seg.set(ValueLayout.JAVA_INT, offset, value)
    val hostClassTag: ClassTag[Int]   = ClassTag.Int

  private object I64Type extends ElemType[I64]:
    type Host = Long
    def kind: ElemKind                 = ElemKind.I64
    def isValid(h: Long): Boolean      = true
    def zero: Long                     = 0L
    def one: Long                      = 1L
    def add(a: Long, b: Long): Long    = a + b // Long arithmetic wraps
    def mul(a: Long, b: Long): Long    = a * b
    def min(a: Long, b: Long): Long    = math.min(a, b)
    def max(a: Long, b: Long): Long    = math.max(a, b)
    val ordering: Ordering[Long]       = Ordering.Long
    def read(seg: MemorySegment, offset: Long): Long =
      seg.get(ValueLayout.JAVA_LONG, offset)
    def write(seg: MemorySegment, offset: Long, value: Long): Unit =
      seg.set(ValueLayout.JAVA_LONG, offset, value)
    val hostClassTag: ClassTag[Long]  = ClassTag.Long

  private object F32Type extends ElemType[F32]:
    type Host = Float
    def kind: ElemKind                    = ElemKind.F32
    def isValid(h: Float): Boolean        = true
    def zero: Float                       = 0f
    def one: Float                        = 1f
    def add(a: Float, b: Float): Float    = a + b
    def mul(a: Float, b: Float): Float    = a * b
    def min(a: Float, b: Float): Float    = java.lang.Math.min(a, b)
    def max(a: Float, b: Float): Float    = java.lang.Math.max(a, b)
    val ordering: Ordering[Float]         = Ordering.Float.TotalOrdering
    def read(seg: MemorySegment, offset: Long): Float =
      seg.get(ValueLayout.JAVA_FLOAT, offset)
    def write(seg: MemorySegment, offset: Long, value: Float): Unit =
      seg.set(ValueLayout.JAVA_FLOAT, offset, value)
    val hostClassTag: ClassTag[Float] = ClassTag.Float

  private object F64Type extends ElemType[F64]:
    type Host = Double
    def kind: ElemKind                       = ElemKind.F64
    def isValid(h: Double): Boolean          = true
    def zero: Double                         = 0.0
    def one: Double                          = 1.0
    def add(a: Double, b: Double): Double    = a + b
    def mul(a: Double, b: Double): Double    = a * b
    def min(a: Double, b: Double): Double    = java.lang.Math.min(a, b)
    def max(a: Double, b: Double): Double    = java.lang.Math.max(a, b)
    val ordering: Ordering[Double]           = Ordering.Double.TotalOrdering
    def read(seg: MemorySegment, offset: Long): Double =
      seg.get(ValueLayout.JAVA_DOUBLE, offset)
    def write(seg: MemorySegment, offset: Long, value: Double): Unit =
      seg.set(ValueLayout.JAVA_DOUBLE, offset, value)
    val hostClassTag: ClassTag[Double] = ClassTag.Double

  private object BoolType extends ElemType[Bool]:
    type Host = Boolean
    def kind: ElemKind                            = ElemKind.Bool
    def isValid(h: Boolean): Boolean              = true
    def zero: Boolean                             = false
    def one: Boolean                              = true
    // "or" and "and"; `reduce` doesn't use them for Bool, which rejects Sum and Product
    def add(a: Boolean, b: Boolean): Boolean      = a || b
    def mul(a: Boolean, b: Boolean): Boolean      = a && b
    def min(a: Boolean, b: Boolean): Boolean      = a && b
    def max(a: Boolean, b: Boolean): Boolean      = a || b
    val ordering: Ordering[Boolean]               = Ordering.Boolean
    def read(seg: MemorySegment, offset: Long): Boolean =
      seg.get(ValueLayout.JAVA_BYTE, offset) != 0
    def write(seg: MemorySegment, offset: Long, value: Boolean): Unit =
      seg.set(ValueLayout.JAVA_BYTE, offset, if value then 1.toByte else 0.toByte)
    val hostClassTag: ClassTag[Boolean] = ClassTag.Boolean

end ElemType
