package bmaso.tensoralg.pjrt

import munit.FunSuite

import bmaso.tensoralg.*

/** The StableHLO the translator writes. These tests need no plugin. */
class StableHloSpec extends FunSuite:

  // as the executor prepares it: composites expanded or not
  private def moduleOf(program: Program[?, ?], lowering: Lowering = Lowering.cpu): String =
    val prepared = program.prepared(StableHlo.implementsDirectly(lowering))
    StableHlo.module(prepared, Checks.bindShapes(prepared, Sizing.empty), lowering)

  private def expect(program: Program[?, ?], body: String): Unit =
    assertEquals(moduleOf(program), body.stripMargin + "\n")

  test("types: one axis per dimension of the support, highest first"):
    assertEquals(StableHlo.tensorType(Shape(_X := 3, _Y := 2), ElemKind.U8), "tensor<2x3xui8>")
    assertEquals(StableHlo.tensorType(Shape(_X := 2, _P := 3), ElemKind.F32), "tensor<3x2xf32>")
    assertEquals(StableHlo.tensorType(Shape(_X := 5, _Y := 1), ElemKind.I32), "tensor<5xi32>")
    assertEquals(StableHlo.tensorType(Shape.scalar, ElemKind.I64), "tensor<i64>")
    assertEquals(StableHlo.tensorType(Shape(_Z := 4), ElemKind.F64), "tensor<4xf64>")

  test("slicing one row: a slice, then a reshape dropping the size-1 axis"):
    val p = Program("row")(Input[I32]("m", Shape(_X := 4, _Y := 4)))(_.slice(Index(_Y := 2), Shape(_X := 4)))
    expect(
      p,
      """module {
        |  func.func @main(%arg0: tensor<4x4xi32>) -> (tensor<4xi32>) {
        |    %v1_a = "stablehlo.slice"(%arg0) {start_indices = array<i64: 2, 0>, limit_indices = array<i64: 3, 4>, strides = array<i64: 1, 1>} : (tensor<4x4xi32>) -> tensor<1x4xi32>
        |    %v1 = "stablehlo.reshape"(%v1_a) : (tensor<1x4xi32>) -> tensor<4xi32>
        |    func.return %v1 : tensor<4xi32>
        |  }
        |}"""
    )

  test("broadcasting from size 1: broadcast_in_dim alone"):
    val p = Program("b")(Input[U8]("v", Shape(_Y := 3)))(_.broadcast(_X := 2))
    expect(
      p,
      """module {
        |  func.func @main(%arg0: tensor<3xui8>) -> (tensor<3x2xui8>) {
        |    %v1 = "stablehlo.broadcast_in_dim"(%arg0) {broadcast_dimensions = array<i64: 0>} : (tensor<3xui8>) -> tensor<3x2xui8>
        |    func.return %v1 : tensor<3x2xui8>
        |  }
        |}"""
    )

  test("repeating: broadcast onto a new outer axis, then merge it with a reshape"):
    val p = Program("r")(Input[U8]("v", Shape(_X := 3)))(_.broadcast(_X := 6, _Y := 2))
    expect(
      p,
      """module {
        |  func.func @main(%arg0: tensor<3xui8>) -> (tensor<2x6xui8>) {
        |    %v1_a = "stablehlo.broadcast_in_dim"(%arg0) {broadcast_dimensions = array<i64: 2>} : (tensor<3xui8>) -> tensor<2x2x3xui8>
        |    %v1 = "stablehlo.reshape"(%v1_a) : (tensor<2x2x3xui8>) -> tensor<2x6xui8>
        |    func.return %v1 : tensor<2x6xui8>
        |  }
        |}"""
    )

  test("reshape"):
    val p = Program("flat")(Input[I32]("m", Shape(_X := 3, _Y := 3)))(_.reshape(Shape(_Z := 9)))
    expect(
      p,
      """module {
        |  func.func @main(%arg0: tensor<3x3xi32>) -> (tensor<9xi32>) {
        |    %v1 = "stablehlo.reshape"(%arg0) : (tensor<3x3xi32>) -> tensor<9xi32>
        |    func.return %v1 : tensor<9xi32>
        |  }
        |}"""
    )

  test("pivot: a transpose"):
    val p = Program("t")(Input[I32]("m", Shape(_X := 3, _Y := 2)))(_.pivot(_X, _Y))
    expect(
      p,
      """module {
        |  func.func @main(%arg0: tensor<2x3xi32>) -> (tensor<3x2xi32>) {
        |    %v1 = "stablehlo.transpose"(%arg0) {permutation = array<i64: 1, 0>} : (tensor<2x3xi32>) -> tensor<3x2xi32>
        |    func.return %v1 : tensor<3x2xi32>
        |  }
        |}"""
    )

  test("pivoting with a dimension outside the support moves the axis"):
    val p = Program("t")(Input[I32]("m", Shape(_X := 3, _Y := 2)))(_.pivot(_X, _Z))
    expect(
      p,
      """module {
        |  func.func @main(%arg0: tensor<2x3xi32>) -> (tensor<3x2xi32>) {
        |    %v1 = "stablehlo.transpose"(%arg0) {permutation = array<i64: 1, 0>} : (tensor<2x3xi32>) -> tensor<3x2xi32>
        |    func.return %v1 : tensor<3x2xi32>
        |  }
        |}"""
    )

  test("joining parts that lack the dimension: each gains a size-1 axis first; constants in hex"):
    val b = Const.fromArray[U8](Shape(_X := 3))(Array(4, 5, 6))
    val p = Program("j")(Input[U8]("v", Shape(_X := 3)))(_.join(_Y, b))
    expect(
      p,
      """module {
        |  func.func @main(%arg0: tensor<3xui8>) -> (tensor<2x3xui8>) {
        |    %v1 = "stablehlo.constant"() {value = dense<"0x040506"> : tensor<3xui8>} : () -> tensor<3xui8>
        |    %v2_0 = "stablehlo.reshape"(%arg0) : (tensor<3xui8>) -> tensor<1x3xui8>
        |    %v2_1 = "stablehlo.reshape"(%v1) : (tensor<3xui8>) -> tensor<1x3xui8>
        |    %v2 = "stablehlo.concatenate"(%v2_0, %v2_1) {dimension = 0 : i64} : (tensor<1x3xui8>, tensor<1x3xui8>) -> tensor<2x3xui8>
        |    func.return %v2 : tensor<2x3xui8>
        |  }
        |}"""
    )

  test("constants are written as their raw bytes, NaN and -0.0 included"):
    val c = Const.fromArray[F32](Shape(_X := 2))(Array(Float.NaN, -0.0f))
    val p = Program("c")(Input[F32]("v", Shape(_X := 2)))(_.join(_Y, c))
    assert(moduleOf(p).contains("""dense<"0x0000C07F00000080"> : tensor<2xf32>"""), moduleOf(p))

  test("two inputs and two outputs, in port order"):
    val a = Input[I32]("a", Shape(_X := 2))
    val b = Input[F64]("b", Shape(_Y := 3))
    val p = Program("swap")((a, b))((x, y) => (y, x))
    expect(
      p,
      """module {
        |  func.func @main(%arg0: tensor<2xi32>, %arg1: tensor<3xf64>) -> (tensor<3xf64>, tensor<2xi32>) {
        |    func.return %arg1, %arg0 : tensor<3xf64>, tensor<2xi32>
        |  }
        |}"""
    )

  test("translate: one pad, with the fill value, padding one side and cropping the other"):
    val p = Program("t")(Input[U8]("g", Shape(_X := 4, _Y := 3)))(_.translate(Offset(_X := 1, _Y := -1), fill = 9))
    expect(
      p,
      """module {
        |  func.func @main(%arg0: tensor<3x4xui8>) -> (tensor<3x4xui8>) {
        |    %v1_fill = "stablehlo.constant"() {value = dense<"0x09"> : tensor<ui8>} : () -> tensor<ui8>
        |    %v1 = "stablehlo.pad"(%arg0, %v1_fill) {edge_padding_low = array<i64: -1, 1>, edge_padding_high = array<i64: 1, -1>, interior_padding = array<i64: 0, 0>} : (tensor<3x4xui8>, tensor<ui8>) -> tensor<3x4xui8>
        |    func.return %v1 : tensor<3x4xui8>
        |  }
        |}"""
    )

  test("translating everything out gives the fill value everywhere"):
    val p = Program("t")(Input[U8]("v", Shape(_X := 4)))(_.translate(Offset(_X := 5)))
    assert(
      moduleOf(p).contains(
        """%v1 = "stablehlo.broadcast_in_dim"(%v1_fill) {broadcast_dimensions = array<i64>} : (tensor<ui8>) -> tensor<4xui8>"""
      ),
      moduleOf(p)
    )

  test("reduce: a reduce with its combining body and initial value"):
    val p = Program("r")(Input[I32]("m", Shape(_X := 3, _Y := 2)))(_.reduce(_X)(Sum))
    expect(
      p,
      """module {
        |  func.func @main(%arg0: tensor<2x3xi32>) -> (tensor<2xi32>) {
        |    %v1_init = "stablehlo.constant"() {value = dense<"0x00000000"> : tensor<i32>} : () -> tensor<i32>
        |    %v1 = "stablehlo.reduce"(%arg0, %v1_init) ({
        |    ^bb0(%v1_a: tensor<i32>, %v1_b: tensor<i32>):
        |      %v1_r = "stablehlo.add"(%v1_a, %v1_b) : (tensor<i32>, tensor<i32>) -> tensor<i32>
        |      "stablehlo.return"(%v1_r) : (tensor<i32>) -> ()
        |    }) {dimensions = array<i64: 1>} : (tensor<2x3xi32>, tensor<i32>) -> tensor<2xi32>
        |    func.return %v1 : tensor<2xi32>
        |  }
        |}"""
    )

  test("reduce: max starts from -inf and is written with comparisons; min of u8 starts from 255"):
    val f = moduleOf(Program("r")(Input[F32]("v", Shape(_X := 3)))(_.reduce(_X)(Max)))
    assert(f.contains("""dense<"0x000080FF"> : tensor<f32>""") && !f.contains("\"stablehlo.maximum\""), f)
    assert(f.contains("comparison_direction NE") && f.contains("\"stablehlo.select\""), f)
    val u = moduleOf(Program("r")(Input[U8]("v", Shape(_X := 3)))(_.reduce(_X)(Min)))
    assert(u.contains("""dense<"0xFF"> : tensor<ui8>""") && u.contains("\"stablehlo.minimum\""), u)

  test("cast: integers convert; floating point to integers is truncated, saturated and NaN to 0, with scalar bounds broadcast"):
    val i = moduleOf(Program("c")(Input[I32]("v", Shape(_X := 3)))(_.cast[F64]))
    assert(i.contains("""%v1 = "stablehlo.convert"(%arg0) : (tensor<3xi32>) -> tensor<3xf64>"""), i)
    val f = moduleOf(Program("c")(Input[F32]("v", Shape(_X := 3)))(_.cast[I32]))
    assert(f.contains("""dense<"0x0000004F"> : tensor<f32>"""), f) // 2^31: at and above, Int.MaxValue
    assert(f.contains("comparison_direction GE"), f)
    assert(f.contains("comparison_direction LT"), f) // -2^31 - 1 isn't an f32: below -2^31
    assert(f.contains("comparison_direction NE"), f) // NaN
    val u = moduleOf(Program("c")(Input[F64]("v", Shape(_X := 3)))(_.cast[U8]))
    assert(u.contains("""dense<"0x000000000000F0BF"> : tensor<f64>"""), u) // -1.0: at and below, 0
    assert(u.contains("comparison_direction LE"), u)

  test("gather: indices as i64, clamped; with Fill, out-of-range lanes masked"):
    val table = Const.fromArray[I32](Shape(_X := 4))(Array(10, 20, 30, 40))
    val fill  = moduleOf(Program("g")(Input[U8]("ix", Shape(_X := 3)))(ix => table.gather(ix, OutOfBounds.Fill(-1))))
    assert(fill.contains("\"stablehlo.convert\"(%arg0) : (tensor<3xui8>) -> tensor<3xi64>"), fill)
    assert(fill.contains("\"stablehlo.clamp\""), fill)
    assert(fill.contains("index_vector_dim = 1"), fill)
    assert(fill.contains("\"stablehlo.or\""), fill)
    val clamp = moduleOf(Program("g")(Input[I64]("ix", Shape(_X := 3)))(ix => table.gather(ix, OutOfBounds.Clamp)))
    assert(!clamp.contains("\"stablehlo.or\"") && !clamp.contains("\"stablehlo.convert\""), clamp)

  test("compare: a stablehlo.compare with its direction and comparison type"):
    val f = moduleOf(Program("c")(Input[F32]("v", Shape(_X := 3)))(_ < 0.5f))
    assert(f.contains("comparison_direction LT>, compare_type = #stablehlo<comparison_type FLOAT>"), f)
    assert(f.contains("-> tensor<3xi1>"), f)
    val u = moduleOf(Program("c")(Input[U8]("v", Shape(_X := 3)))(_ >= 200))
    assert(u.contains("comparison_direction GE>, compare_type = #stablehlo<comparison_type UNSIGNED>"), u)
    val i = moduleOf(Program("c")(Input[I64]("v", Shape(_X := 3)))(_ === 1L))
    assert(i.contains("compare_type = #stablehlo<comparison_type SIGNED>"), i)

  test("select: a stablehlo.select of a condition and two tensors"):
    val p = Program("s")(Input[U8]("v", Shape(_X := 2)))(x => (x > 1).select(x, 0))
    assert(moduleOf(p).contains("""= "stablehlo.select"("""), moduleOf(p))
    assert(moduleOf(p).contains("(tensor<2xi1>, tensor<2xui8>, tensor<2xui8>) -> tensor<2xui8>"), moduleOf(p))

  test("bool: i1, with constants written as true and false"):
    assertEquals(StableHlo.tensorType(Shape(_X := 2), ElemKind.Bool), "tensor<2xi1>")
    val c = Const.fromArray[Bool](Shape(_X := 3, _Y := 2))(Array(true, false, false, true, true, true))
    val m = moduleOf(Program("b")(Input[Bool]("v", Shape(_X := 3, _Y := 2)))(_.join(_Z, c)))
    assert(m.contains("dense<[[true, false, false], [true, true, true]]> : tensor<2x3xi1>"), m)
    val splat = moduleOf(Program("b")(Input[Bool]("v", Shape(_X := 3)))(_.translate(Offset(_X := 1))))
    assert(splat.contains("dense<false> : tensor<i1>"), splat)

  test("casts to bool compare with zero; casts from bool convert"):
    val to = moduleOf(Program("c")(Input[F64]("v", Shape(_X := 2)))(_.cast[Bool]))
    assert(to.contains("comparison_direction NE>, compare_type = #stablehlo<comparison_type FLOAT>"), to)
    val from = moduleOf(Program("c")(Input[Bool]("v", Shape(_X := 2)))(_.cast[I32]))
    assert(from.contains("""%v1 = "stablehlo.convert"(%arg0) : (tensor<2xi1>) -> tensor<2xi32>"""), from)

  test("bool reductions: or for Max, and for Min"):
    val any = moduleOf(Program("r")(Input[Bool]("v", Shape(_X := 3)))(_.reduce(_X)(Max)))
    assert(any.contains("\"stablehlo.or\"") && any.contains("dense<false> : tensor<i1>"), any)
    val all = moduleOf(Program("r")(Input[Bool]("v", Shape(_X := 3)))(_.reduce(_X)(Min)))
    assert(all.contains("\"stablehlo.and\"") && all.contains("dense<true> : tensor<i1>"), all)

  test("wrapped: slices of the edges concatenated along each dimension, then an optimization_barrier"):
    val m = moduleOf(Program("w")(Input[F32]("g", Shape(_X := 4, _Y := 3)))(_.wrapped(Offset(_X := 1, _Y := 1), Offset(_X := 2))))
    assert(m.contains(""""stablehlo.slice"(%arg0) {start_indices = array<i64: 0, 3>, limit_indices = array<i64: 3, 4>"""), m)
    assert(m.contains(""""stablehlo.slice"(%arg0) {start_indices = array<i64: 0, 0>, limit_indices = array<i64: 3, 2>"""), m)
    assert(m.contains("""dimension = 1 : i64} : (tensor<3x1xf32>, tensor<3x4xf32>, tensor<3x2xf32>) -> tensor<3x7xf32>"""), m)
    assert(m.contains("""dimension = 0 : i64} : (tensor<1x7xf32>, tensor<3x7xf32>) -> tensor<4x7xf32>"""), m)
    assert(m.contains("""%v1_barrier = "stablehlo.optimization_barrier"(%v1_1) : (tensor<4x7xf32>) -> tensor<4x7xf32>"""), m)

  test("a block-valued map: each result over the shape iterated over, shared nodes once, concatenated along the block"):
    val m = moduleOf(Program("b")(Input[F32]("g", Shape(_X := 4, _Y := 3)))(g => map(g)(a => { val s = a * a; Block(_F)(s + 1, s - 1) })))
    assertEquals(m.linesIterator.count(_.contains("\"stablehlo.multiply\"")), 1, m)
    assert(m.contains(""""stablehlo.reshape"(%v1_node3) : (tensor<3x4xf32>) -> tensor<1x3x4xf32>"""), m)
    assert(
      m.contains("""%v1 = "stablehlo.concatenate"(%v1_part1, %v1_part2) {dimension = 0 : i64} : (tensor<1x3x4xf32>, tensor<1x3x4xf32>) -> tensor<2x3x4xf32>"""),
      m
    )
    assert(!m.contains("optimization_barrier"), m)

  test("a result block along two dimensions, one below the iterated one: joined along each"):
    val m = moduleOf(Program("b")(Input[I32]("g", Shape(_Y := 3)))(g => map(g)(a => Block.tabulate(Shape(_X := 2, _Z := 2))(i => a + i(_X).toInt))))
    // _Z the outer axis, _X the inner: each result 1x3x1, joined along _Z, then along _X
    assertEquals(m.linesIterator.count(_.contains("-> tensor<1x3x1xi32>")), 4, m)
    assertEquals(m.linesIterator.count(_.contains("{dimension = 0 : i64} : (tensor<1x3x1xi32>, tensor<1x3x1xi32>) -> tensor<2x3x1xi32>")), 2, m)
    assert(m.contains("""%v1 = "stablehlo.concatenate"(%v1_part3, %v1_part6) {dimension = 2 : i64} : (tensor<2x3x1xi32>, tensor<2x3x1xi32>) -> tensor<2x3x2xi32>"""), m)

  private val k3 = Const.fromArray[F32](Shape(_X := 3, _Y := 3))(Array.fill(9)(1f))

  test("crossCorrelate: a pad with the fill, then a convolution at the highest precision, with no padding of its own"):
    val m = moduleOf(Program("c")(Input[F32]("g", Shape(_X := 4, _Y := 3)))(_.crossCorrelate(k3)))
    assert(m.contains("""%v2_pad = "stablehlo.pad"(%arg0, %v2_fill) {edge_padding_low = array<i64: 1, 1>, edge_padding_high = array<i64: 1, 1>"""), m)
    assert(m.contains("""%v2_lhs = "stablehlo.reshape"(%v2_pad) : (tensor<5x6xf32>) -> tensor<1x5x6x1xf32>"""), m)
    assert(m.contains("""%v2_rhs = "stablehlo.reshape"(%v1) : (tensor<3x3xf32>) -> tensor<3x3x1x1xf32>"""), m)
    assert(m.contains("""dimension_numbers = #stablehlo.conv<[b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f]>"""), m)
    assert(m.contains("""padding = dense<0> : tensor<2x2xi64>"""), m)
    assert(m.contains("""precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]"""), m)
    assert(m.contains("""-> tensor<1x3x4x1xf32>"""), m)
    assert(!m.contains("stablehlo.slice"), m)

  test("crossCorrelate: another fill pads with it; an offset off centre is a slice of the convolution"):
    val k = Const.fromArray[F32](Shape(_X := 3))(Array(1f, 2f, 3f))
    val filled = moduleOf(Program("c")(Input[F32]("g", Shape(_X := 4)))(_.crossCorrelate(k, fill = 2f)))
    assert(filled.contains("""%v2_fill = "stablehlo.constant"() {value = dense<"0x00000040"> : tensor<f32>}"""), filled)
    val off = moduleOf(Program("c")(Input[F32]("g", Shape(_X := 4)))(_.crossCorrelate(k, offset = Some(Offset(_X := 1)))))
    // a reach of 0 before and 3 after: the convolution is 4 long, and the result starts at 1
    assert(off.contains("""edge_padding_low = array<i64: 0>, edge_padding_high = array<i64: 3>"""), off)
    assert(off.contains("""%v2_slice = "stablehlo.slice"(%v2_unfold) {start_indices = array<i64: 1>, limit_indices = array<i64: 5>"""), off)

  test("crossCorrelate with wrap: the border behind a barrier, no pad"):
    val m = moduleOf(Program("c")(Input[F32]("g", Shape(_X := 4, _Y := 3)))(_.crossCorrelate(k3, wrap = true)))
    assertEquals(m.linesIterator.count(_.contains("\"stablehlo.optimization_barrier\"")), 1, m)
    assert(m.contains("""%v2_lhs = "stablehlo.reshape"(%v2_barrier) : (tensor<5x6xf32>) -> tensor<1x5x6x1xf32>"""), m)
    assert(!m.contains("stablehlo.pad"), m)

  test("crossCorrelate: the dimensions the kernel lacks fold into the batch, transposed there and back"):
    val k = Const.fromArray[F32](Shape(_Y := 3))(Array(1f, 2f, 3f))
    val m = moduleOf(Program("c")(Input[F32]("g", Shape(_X := 4, _Y := 5)))(_.crossCorrelate(k)))
    assert(m.contains("""%v2_t = "stablehlo.transpose"(%v2_pad) {permutation = array<i64: 1, 0>} : (tensor<7x4xf32>) -> tensor<4x7xf32>"""), m)
    assert(m.contains("""-> tensor<4x7x1xf32>"""), m)
    assert(m.contains("""dimension_numbers = #stablehlo.conv<[b, 0, f]x[0, i, o]->[b, 0, f]>"""), m)
    assert(m.contains("""%v2_back = "stablehlo.transpose"(%v2_unfold) {permutation = array<i64: 1, 0>} : (tensor<4x5xf32>) -> tensor<5x4xf32>"""), m)

  test("crossCorrelate of integers, and with a kernel of one element, is expanded"):
    val ints = moduleOf(Program("c")(Input[I32]("g", Shape(_X := 4)))(_.crossCorrelate(Const.fromArray[I32](Shape(_X := 3))(Array(1, 2, 3)))))
    assert(!ints.contains("convolution"), ints)
    val one = moduleOf(Program("c")(Input[F32]("g", Shape(_X := 4)))(_.crossCorrelate(Const.fromArray[F32](Shape.scalar)(Array(2f)))))
    assert(!one.contains("convolution"), one)

  test("windows that wrap around: one border, behind a barrier, and slices of it"):
    val m = moduleOf(Program("w")(Input[F32]("g", Shape(_X := 4, _Y := 3)))(_.windows(Shape(_X := 3, _Y := 3), into = Map(_X -> _U, _Y -> _V), wrap = true)))
    assertEquals(m.linesIterator.count(_.contains("\"stablehlo.optimization_barrier\"")), 1, m)
    assert(!m.contains("stablehlo.pad"), m)

  test("the lowering decides the barrier: cpu's and tpu's border is behind one, gpu's isn't"):
    val programs = List(
      Program("w")(Input[F32]("g", Shape(_X := 4, _Y := 3)))(_.wrapped(Offset(_X := 1, _Y := 1), Offset(_X := 2))),
      Program("c")(Input[F32]("g", Shape(_X := 4, _Y := 3)))(_.crossCorrelate(k3, wrap = true)),
      Program("v")(Input[F32]("g", Shape(_X := 4, _Y := 3)))(_.windows(Shape(_X := 3, _Y := 3), into = Map(_X -> _U, _Y -> _V), wrap = true))
    )
    programs.foreach { p =>
      assert(moduleOf(p, Lowering.cpu).contains("optimization_barrier"), p.name)
      assert(moduleOf(p, Lowering.tpu).contains("optimization_barrier"), p.name)
      val gpu = moduleOf(p, Lowering.gpu)
      assert(!gpu.contains("optimization_barrier"), gpu)
      assert(gpu.contains("\"stablehlo.concatenate\""), gpu)
    }

  test("without the barrier, the border feeds its readers directly"):
    val m = moduleOf(Program("c")(Input[F32]("g", Shape(_X := 4, _Y := 3)))(_.crossCorrelate(k3, wrap = true)), Lowering.gpu)
    assert(m.contains("""%v2_lhs = "stablehlo.reshape"(%v2_w1) : (tensor<5x6xf32>) -> tensor<1x5x6x1xf32>"""), m)

  test("a small reduceWindow: shifted copies padded with the fill, stacked and reduced"):
    val m = moduleOf(Program("w")(Input[U8]("g", Shape(_X := 4, _Y := 3)))(_.reduceWindow(Shape(_X := 3, _Y := 3))(Sum)))
    assert(!m.contains("reduce_window"), m)
    assertEquals(m.linesIterator.count(_.contains("\"stablehlo.pad\"")), 8, m)
    assert(
      m.contains("""%v1_0 = "stablehlo.pad"(%arg0, %v1_fill) {edge_padding_low = array<i64: 1, 1>, edge_padding_high = array<i64: -1, -1>"""),
      m
    )
    assert(m.contains("""%v1_4s = "stablehlo.reshape"(%arg0) : (tensor<3x4xui8>) -> tensor<1x3x4xui8>"""), m)
    assert(m.contains("-> tensor<9x3x4xui8>"), m)
    assert(m.contains("""%v1 = "stablehlo.reduce"(%v1_stack, %v1_init) ({"""), m)
    assert(m.contains("""}) {dimensions = array<i64: 0>} : (tensor<9x3x4xui8>, tensor<ui8>) -> tensor<3x4xui8>"""), m)

  test("a small reduceWindow with another fill pads with it"):
    val m = moduleOf(Program("w")(Input[I32]("v", Shape(_X := 4)))(_.reduceWindow(Shape(_X := 3), fill = Some(7))(Sum)))
    assert(m.contains("""%v1_fill = "stablehlo.constant"() {value = dense<"0x07000000"> : tensor<i32>}"""), m)
    assert(m.contains("""%v1_0 = "stablehlo.pad"(%arg0, %v1_fill) {edge_padding_low = array<i64: 1>, edge_padding_high = array<i64: -1>"""), m)

  test("a small reduceWindow along a dimension the input lacks: the fill there, reshapes on and off"):
    val m = moduleOf(Program("w")(Input[I32]("v", Shape(_X := 4)))(_.reduceWindow(Shape(_Y := 3))(Max)))
    assert(m.contains("""%v1_in = "stablehlo.reshape"(%arg0) : (tensor<4xi32>) -> tensor<1x4xi32>"""), m)
    assert(m.contains("""%v1_0 = "stablehlo.broadcast_in_dim"(%v1_fill)"""), m)
    assert(m.contains("""%v1 = "stablehlo.reshape"(%v1_w) : (tensor<1x4xi32>) -> tensor<4xi32>"""), m)

  test("a small reduceWindow with floating-point Max uses the written-out comparisons"):
    val m = moduleOf(Program("w")(Input[F64]("v", Shape(_X := 4)))(_.reduceWindow(Shape(_X := 3))(Max)))
    assert(!m.contains("reduce_window") && m.contains("comparison_direction NE") && !m.contains("stablehlo.maximum"), m)

  test("a large reduceWindow: a reduce_window, padded by the offset with the identity"):
    val m = moduleOf(Program("w")(Input[U8]("g", Shape(_X := 40)))(_.reduceWindow(Shape(_X := 33))(Sum)))
    assert(m.contains("""%v1 = "stablehlo.reduce_window"(%arg0, %v1_init) ({"""), m)
    assert(m.contains("window_dimensions = array<i64: 33>, window_strides = array<i64: 1>, padding = dense<[[16, 16]]> : tensor<1x2xi64>} : (tensor<40xui8>, tensor<ui8>) -> tensor<40xui8>"), m)

  test("a large reduceWindow with a step: the step as its strides"):
    val m = moduleOf(Program("w")(Input[U8]("g", Shape(_X := 40)))(_.reduceWindow(Shape(_X := 33), step = Shape(_X := 4))(Sum)))
    assert(m.contains("window_dimensions = array<i64: 33>, window_strides = array<i64: 4>, padding = dense<[[16, 16]]> : tensor<1x2xi64>} : (tensor<40xui8>, tensor<ui8>) -> tensor<10xui8>"), m)

  test("a small reduceWindow with a step: the shifted copies reduced, then strided"):
    val m = moduleOf(Program("w")(Input[I32]("v", Shape(_X := 8)))(_.reduceWindow(Shape(_X := 3), step = Shape(_X := 2))(Sum)))
    assert(m.contains("strides = array<i64: 2>") && m.contains("-> tensor<4xi32>") && !m.contains("reduce_window"), m)

  test("an expanded composite is its decomposition: no reduce_window, the windows' concatenation reduced"):
    val p = Program("w")(Input[U8]("g", Shape(_X := 40)))(_.reduceWindow(Shape(_X := 33))(Sum)).expandingComposites
    val m = moduleOf(p)
    assert(!m.contains("reduce_window") && m.contains("stablehlo.concatenate"), m)

  test("a large reduceWindow with another fill: a pad of the fill, then an unpadded reduce_window"):
    val m = moduleOf(Program("w")(Input[I32]("v", Shape(_X := 40)))(_.reduceWindow(Shape(_X := 33), fill = Some(7))(Sum)))
    assert(m.contains("""= "stablehlo.pad"(%arg0, %v1_fill) {edge_padding_low = array<i64: 16>, edge_padding_high = array<i64: 16>"""), m)
    assert(m.contains("padding = dense<[[0, 0]]> : tensor<1x2xi64>} : (tensor<72xi32>, tensor<i32>) -> tensor<40xi32>"), m)

  test("explain abbreviates large constants, and only those"):
    val small = """%v1 = "stablehlo.constant"() {value = dense<"0x0102"> : tensor<2xui8>} : () -> tensor<2xui8>"""
    val large = s"""%v2 = "stablehlo.constant"() {value = dense<"0x${"AB" * 100}"> : tensor<100xui8>} : () -> tensor<100xui8>"""
    val text  = StableHlo.abbreviated(s"$small\n$large")
    assert(text.contains(small), text)
    assert(text.contains("""dense<"0xABABABABABABABAB…"> /* 100 bytes */ : tensor<100xui8>"""), text)

  // --- loops ----------------------------------------------------------------------------

  private def loopModuleOf(loop: Loop[?]): String =
    StableHlo.loopModule(
      loop,
      Checks.bindShapes(loop.body, Sizing.empty),
      loop.condition.fold(Map.empty[Expr[?], Shape])(Checks.bindShapes(_, Sizing.empty))
    )

  private def assertLines(module: String, expected: String*): Unit =
    val lines = module.linesIterator.map(_.trim).toSet
    expected.foreach(l => assert(lines.contains(l), s"missing line: $l\nin:\n$module"))

  test("a loop of one tensor, with no condition: the body as a function, called from a while"):
    val m = loopModuleOf(LoopSuite.counter)
    assert(!m.contains("@condition"), m)
    assertLines(
      m,
      "func.func private @body(%arg0: tensor<i32>) -> (tensor<i32>) {",
      "func.func @main(%arg0: tensor<i32>, %steps: tensor<i64>) -> (tensor<i32>, tensor<i64>, tensor<i1>) {",
      """%held = "stablehlo.constant"() {value = dense<false> : tensor<i1>} : () -> tensor<i1>""",
      """%loop:4 = "stablehlo.while"(%zero, %steps, %held, %arg0) ({""",
      "^bb0(%k: tensor<i64>, %n: tensor<i64>, %h: tensor<i1>, %s0: tensor<i32>):",
      """%c = "stablehlo.and"(%more, %go) : (tensor<i1>, tensor<i1>) -> tensor<i1>""",
      "%next = func.call @body(%s0) : (tensor<i32>) -> tensor<i32>",
      """"stablehlo.return"(%k2, %n, %h2, %next) : (tensor<i64>, tensor<i64>, tensor<i1>, tensor<i32>) -> ()""",
      "}) : (tensor<i64>, tensor<i64>, tensor<i1>, tensor<i32>) -> (tensor<i64>, tensor<i64>, tensor<i1>, tensor<i32>)",
      "func.return %loop#3, %loop#0, %loop#2 : tensor<i32>, tensor<i64>, tensor<i1>"
    )

  test("a loop of two tensors, with a condition: checked before the while and after each iteration"):
    val m = loopModuleOf(LoopSuite.flipping)
    assertLines(
      m,
      "func.func private @body(%arg0: tensor<i64>, %arg1: tensor<i1>) -> (tensor<i64>, tensor<i1>) {",
      "func.func private @condition(%arg0: tensor<i64>, %arg1: tensor<i1>) -> (tensor<i1>) {",
      "%held = func.call @condition(%arg0, %arg1) : (tensor<i64>, tensor<i1>) -> tensor<i1>",
      """%loop:5 = "stablehlo.while"(%zero, %steps, %held, %arg0, %arg1) ({""",
      "%next:2 = func.call @body(%s0, %s1) : (tensor<i64>, tensor<i1>) -> (tensor<i64>, tensor<i1>)",
      "%h2 = func.call @condition(%next#0, %next#1) : (tensor<i64>, tensor<i1>) -> tensor<i1>",
      "func.return %loop#3, %loop#4, %loop#0, %loop#2 : tensor<i64>, tensor<i1>, tensor<i64>, tensor<i1>"
    )

end StableHloSpec
