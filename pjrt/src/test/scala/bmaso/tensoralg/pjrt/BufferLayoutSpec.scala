package bmaso.tensoralg.pjrt

import java.lang.foreign.{Arena, MemorySegment}
import java.lang.foreign.ValueLayout.{ADDRESS, JAVA_INT, JAVA_LONG}

import munit.FunSuite

import Layout.*

/** The row-major memory layout buffers are copied to the host in. These tests need no plugin. */
class BufferLayoutSpec extends FunSuite:

  private def withLayout[A](rank: Int)(check: MemorySegment => A): A =
    val arena = Arena.ofConfined()
    try check(Buffer.rowMajorLayout(arena, rank))
    finally arena.close()

  private def minorToMajor(layout: MemorySegment): List[Long] =
    val tiled = layout.asSlice(PJRT_Buffer_MemoryLayout_tiled, PJRT_Buffer_MemoryLayout_Tiled_SIZE)
    val size  = tiled.get(JAVA_LONG, PJRT_Buffer_MemoryLayout_Tiled_minor_to_major_size)
    val dims  = tiled.get(ADDRESS, PJRT_Buffer_MemoryLayout_Tiled_minor_to_major).reinterpret(8L * size)
    (0L until size).map(k => dims.getAtIndex(JAVA_LONG, k)).toList

  test("a tiled layout, with no tiles, and the struct sizes set"):
    withLayout(3) { layout =>
      val tiled = layout.asSlice(PJRT_Buffer_MemoryLayout_tiled, PJRT_Buffer_MemoryLayout_Tiled_SIZE)
      assertEquals(layout.get(JAVA_LONG, 0L), PJRT_Buffer_MemoryLayout_SIZE)
      assertEquals(layout.get(JAVA_INT, PJRT_Buffer_MemoryLayout_type), PJRT_Buffer_MemoryLayout_Type_Tiled)
      assertEquals(tiled.get(JAVA_LONG, 0L), PJRT_Buffer_MemoryLayout_Tiled_SIZE)
      assertEquals(tiled.get(JAVA_LONG, PJRT_Buffer_MemoryLayout_Tiled_num_tiles), 0L)
      assertEquals(tiled.get(ADDRESS, PJRT_Buffer_MemoryLayout_Tiled_tile_dims), MemorySegment.NULL)
    }

  test("row-major: the last dimension is the most minor"):
    withLayout(3)(layout => assertEquals(minorToMajor(layout), List(2L, 1L, 0L)))
    withLayout(1)(layout => assertEquals(minorToMajor(layout), List(0L)))

  test("a scalar has no dimensions to order"):
    withLayout(0)(layout => assertEquals(minorToMajor(layout), Nil))

end BufferLayoutSpec
