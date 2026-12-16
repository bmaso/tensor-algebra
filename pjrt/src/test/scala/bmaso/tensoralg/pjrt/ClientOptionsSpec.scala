package bmaso.tensoralg.pjrt

import java.lang.foreign.{Arena, MemorySegment}
import java.lang.foreign.ValueLayout.{ADDRESS, JAVA_BOOLEAN, JAVA_FLOAT, JAVA_INT, JAVA_LONG}
import java.nio.charset.StandardCharsets.UTF_8

import munit.FunSuite

import Layout.*

/** Client creation options: parsing them from the environment variable's text, and laying them
  * out as PJRT named values. These tests need no plugin. */
class ClientOptionsSpec extends FunSuite:

  test("options are name=value pairs, typed by how they look"):
    assertEquals(
      ClientOptions.parse(" preallocate=false, memory_fraction=0.5,allocator=platform,count=3,big=1e3 "),
      Right(List(
        "preallocate"     -> OptionValue.Flag(false),
        "memory_fraction" -> OptionValue.Decimal(0.5f),
        "allocator"       -> OptionValue.Text("platform"),
        "count"           -> OptionValue.Integer(3L),
        "big"             -> OptionValue.Decimal(1000f)
      ))
    )

  test("no text, no options"):
    assertEquals(ClientOptions.parse(""), Right(Nil))
    assertEquals(ClientOptions.parse(" , "), Right(Nil))

  test("malformed options are rejected"):
    assertEquals(
      ClientOptions.parse("preallocate"),
      Left("TENSORALG_PJRT_CREATE_OPTIONS should be name=value pairs separated by commas, but has \"preallocate\"")
    )
    assert(ClientOptions.parse("=1").isLeft)
    assertEquals(
      ClientOptions.parse("a=1,a=2"),
      Left("TENSORALG_PJRT_CREATE_OPTIONS gives the option \"a\" more than once")
    )

  test("no options are a null pointer"):
    val arena = Arena.ofConfined()
    try assertEquals(ClientOptions.namedValues(arena, Nil), MemorySegment.NULL)
    finally arena.close()

  test("each option is a PJRT_NamedValue: its name, type and value"):
    val arena = Arena.ofConfined()
    try
      val options = List(
        "allocator"       -> OptionValue.Text("platform"),
        "count"           -> OptionValue.Integer(-7L),
        "memory_fraction" -> OptionValue.Decimal(0.25f),
        "preallocate"     -> OptionValue.Flag(true)
      )
      val array = ClientOptions.namedValues(arena, options)
      def value(k: Int) = array.asSlice(k * PJRT_NamedValue_SIZE, PJRT_NamedValue_SIZE)
      def text(v: MemorySegment, at: Long, size: Long) =
        new String(v.get(ADDRESS, at).reinterpret(size).toArray(java.lang.foreign.ValueLayout.JAVA_BYTE), UTF_8)
      options.indices.foreach { k =>
        val v = value(k)
        assertEquals(v.get(JAVA_LONG, 0L), PJRT_NamedValue_SIZE)
        assertEquals(text(v, PJRT_NamedValue_name, v.get(JAVA_LONG, PJRT_NamedValue_name_size)), options(k)._1)
      }
      assertEquals(value(0).get(JAVA_INT, PJRT_NamedValue_type), PJRT_NamedValue_kString)
      assertEquals(text(value(0), PJRT_NamedValue_string_value, value(0).get(JAVA_LONG, PJRT_NamedValue_value_size)), "platform")
      assertEquals(value(1).get(JAVA_INT, PJRT_NamedValue_type), PJRT_NamedValue_kInt64)
      assertEquals(value(1).get(JAVA_LONG, PJRT_NamedValue_int64_value), -7L)
      assertEquals(value(2).get(JAVA_INT, PJRT_NamedValue_type), PJRT_NamedValue_kFloat)
      assertEquals(value(2).get(JAVA_FLOAT, PJRT_NamedValue_float_value), 0.25f)
      assertEquals(value(3).get(JAVA_INT, PJRT_NamedValue_type), PJRT_NamedValue_kBool)
      assertEquals(value(3).get(JAVA_BOOLEAN, PJRT_NamedValue_bool_value), true)
      (1 to 3).foreach(k => assertEquals(value(k).get(JAVA_LONG, PJRT_NamedValue_value_size), 1L))
    finally arena.close()

end ClientOptionsSpec
