package bmaso.tensoralg.pjrt

import munit.FunSuite

import bmaso.tensoralg.*

/** The StableHLO the translator writes. These tests need no plugin. */
class StableHloSpec extends FunSuite:

  private def moduleOf(program: Program[?, ?]): String =
    StableHlo.module(program, Checks.bindShapes(program, Sizing.empty))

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

  test("operations not translated yet are reported by name"):
    val in = Input[U8]("v", Shape(_X := 3))
    val programs = List(
      "translate" -> Program("p")(in)(_.translate(Offset(_X := 1))),
      "reduce"    -> Program("p")(in)(_.reduce(_X)(Sum)),
      "cast"      -> Program("p")(in)(_.cast[I32]),
      "gather"    -> Program("p")(in)(x => Const.fromArray[U8](Shape(_X := 2))(Array(7, 8)).gather(x))
    )
    programs.foreach { (op, p) =>
      val e = intercept[CompileException](moduleOf(p))
      assertEquals(e.getMessage, s"the PJRT executor can't run `$op` yet")
    }

  test("explain abbreviates large constants, and only those"):
    val small = """%v1 = "stablehlo.constant"() {value = dense<"0x0102"> : tensor<2xui8>} : () -> tensor<2xui8>"""
    val large = s"""%v2 = "stablehlo.constant"() {value = dense<"0x${"AB" * 100}"> : tensor<100xui8>} : () -> tensor<100xui8>"""
    val text  = StableHlo.abbreviated(s"$small\n$large")
    assert(text.contains(small), text)
    assert(text.contains("""dense<"0xABABABABABABABAB…"> /* 100 bytes */ : tensor<100xui8>"""), text)

end StableHloSpec
