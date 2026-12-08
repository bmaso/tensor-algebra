package bmaso.tensoralg

import java.lang.foreign.{MemorySegment, ValueLayout}

/** The CPU executor's loops for each operation.
  *
  * Kernels work directly on tensors' memory and byte offsets, the same way for every
  * element type, so element values are never boxed. Where an operation maps a contiguous run
  * of input elements to a contiguous run of output elements, the run is copied in one bulk
  * `MemorySegment.copy`.
  */
private[tensoralg] object CpuKernels:

  /** Sets every element of `t` to `value`.
    *
    * Precondition: `t` is newly allocated, so all zero. A value whose bytes are all zero then
    * needs no work; any other value is written once and the filled region doubled with bulk
    * copies until the tensor is full.
    */
  def fillAll(t: HostTensor[?], value: Any): Unit =
    val et    = t.elemType
    val elem  = et.byteSize.toLong
    val total = t.layout.byteSize
    val seg   = t.segment
    et.write(seg, 0L, value.asInstanceOf[et.Host])
    val allZero = (0L until elem).forall(k => seg.get(ValueLayout.JAVA_BYTE, k) == 0)
    if !allZero then
      var filled = elem
      while filled < total do
        val n = math.min(filled, total - filled)
        MemorySegment.copy(seg, 0L, seg, filled, n)
        filled += n

  /** `dst` = `src` translated by `offset`, with `fill` for cells shifted in from outside.
    *
    * Precondition: `dst` is newly allocated, with the same shape and element type as `src`.
    */
  def translate(src: HostTensor[?], dst: HostTensor[?], offset: Offset, fill: Any): Unit =
    fillAll(dst, fill)
    val shape = src.shape
    val elem  = src.elemType.byteSize.toLong
    val dims  = shape.support
    val n     = dims.length

    // A non-zero offset along a dimension of size 1 shifts every element out: all fill.
    val shiftedOutEntirely = offset.support.exists(d => shape(d) == 1L)

    if !shiftedOutEntirely then
      if n == 0 then MemorySegment.copy(src.segment, 0L, dst.segment, 0L, elem)
      else
        val sizes   = Array.tabulate(n)(k => shape(dims(k)))
        val offs    = Array.tabulate(n)(k => offset(dims(k)))
        val strides = Array.tabulate(n)(k => src.layout.stride(dims(k)))

        // Per dimension, the output coordinates [lo, hi) whose source lies inside `src`.
        // Checked before computing lo and hi, so extreme offsets cannot overflow.
        val empty = (0 until n).exists(k => offs(k) >= sizes(k) || offs(k) <= -sizes(k))
        if !empty then
          val lo = Array.tabulate(n)(k => math.max(0L, offs(k)))
          val hi = Array.tabulate(n)(k => math.min(sizes(k), sizes(k) + offs(k)))

          // Copy row by row along the lowest dimension (stride 1); walk the others with an
          // odometer over their valid ranges.
          val rowBytes = (hi(0) - lo(0)) * elem
          val coords   = Array.tabulate(n)(k => lo(k))
          var done     = false
          while !done do
            var dstPos = lo(0)
            var srcPos = lo(0) - offs(0)
            var k      = 1
            while k < n do
              dstPos += coords(k) * strides(k)
              srcPos += (coords(k) - offs(k)) * strides(k)
              k += 1
            MemorySegment.copy(src.segment, srcPos * elem, dst.segment, dstPos * elem, rowBytes)

            k = 1
            var carry = true
            while carry && k < n do
              coords(k) += 1
              if coords(k) == hi(k) then
                coords(k) = lo(k)
                k += 1
              else carry = false
            if carry then done = true

  /** `dst` = the part of `src` starting at `from`, with `dst`'s shape.
    *
    * Precondition: the slice fits inside `src`, and `dst` has the slice's shape and `src`'s
    * element type.
    */
  def slice(src: HostTensor[?], dst: HostTensor[?], from: Index): Unit =
    val elem = src.elemType.byteSize.toLong
    val out  = dst.shape
    val dims = out.support
    val n    = dims.length

    // Position in `src` of the slice's origin.
    var base = 0L
    from.support.foreach(d => base += from(d) * src.layout.stride(d))

    if n == 0 then MemorySegment.copy(src.segment, base * elem, dst.segment, 0L, elem)
    else
      val sizes      = Array.tabulate(n)(k => out(dims(k)))
      val srcStrides = Array.tabulate(n)(k => src.layout.stride(dims(k)))
      val dstStrides = Array.tabulate(n)(k => dst.layout.stride(dims(k)))
      val contiguous = srcStrides(0) == 1L // rows along the lowest output dimension are runs in src

      val coords = new Array[Long](n)
      var done   = false
      while !done do
        var srcRow = base
        var dstRow = 0L
        var k      = 1
        while k < n do
          srcRow += coords(k) * srcStrides(k)
          dstRow += coords(k) * dstStrides(k)
          k += 1

        if contiguous then
          MemorySegment.copy(src.segment, srcRow * elem, dst.segment, dstRow * elem, sizes(0) * elem)
        else
          var x = 0L
          while x < sizes(0) do
            MemorySegment.copy(
              src.segment, (srcRow + x * srcStrides(0)) * elem,
              dst.segment, (dstRow + x) * elem,
              elem
            )
            x += 1

        k = 1
        var carry = true
        while carry && k < n do
          coords(k) += 1
          if coords(k) == sizes(k) then
            coords(k) = 0
            k += 1
          else carry = false
        if carry then done = true

end CpuKernels
