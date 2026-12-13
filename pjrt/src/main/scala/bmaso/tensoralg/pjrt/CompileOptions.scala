package bmaso.tensoralg.pjrt

import scala.collection.mutable.ArrayBuffer

/** Options for compiling a program, sent to the plugin as a serialized `CompileOptionsProto`.
  *
  * Only the fields of its `executable_build_options` that the bindings need are written, and
  * the protobuf encoding is done by hand, so that there is no dependency on protobuf.
  *
  * @param numReplicas   how many copies of the program run, in lockstep (field 4)
  * @param numPartitions how many parts the program is split into (field 5)
  * @param deviceOrdinal the device to compile for; -1 lets the plugin choose (field 1)
  */
private[pjrt] final case class CompileOptions(numReplicas: Int = 1, numPartitions: Int = 1, deviceOrdinal: Long = -1L):

  /** The serialized `CompileOptionsProto`. */
  def encode: Array[Byte] =
    val buildOptions =
      Protobuf.varintField(1, deviceOrdinal) ++
        Protobuf.varintField(4, numReplicas.toLong) ++
        Protobuf.varintField(5, numPartitions.toLong)
    Protobuf.bytesField(3, buildOptions) // CompileOptionsProto.executable_build_options

/** Just enough of the protobuf wire format to write `CompileOptions`. */
private[pjrt] object Protobuf:

  /** `value` as a base-128 varint; a negative value takes ten bytes, as protobuf's `int64` does. */
  def varint(value: Long): Array[Byte] =
    val out = ArrayBuffer.empty[Byte]
    var rest = value
    while java.lang.Long.compareUnsigned(rest, 0x80L) >= 0 do
      out += ((rest & 0x7fL) | 0x80L).toByte
      rest = rest >>> 7
    out += rest.toByte
    out.toArray

  /** Field `number` holding the integer `value` (wire type 0). */
  def varintField(number: Int, value: Long): Array[Byte] = varint(number.toLong << 3) ++ varint(value)

  /** Field `number` holding `bytes`, such as a nested message (wire type 2). */
  def bytesField(number: Int, bytes: Array[Byte]): Array[Byte] =
    varint((number.toLong << 3) | 2L) ++ varint(bytes.length.toLong) ++ bytes

end Protobuf
