package bmaso.tensoralg

import cats.effect.{IO, Resource}
import cats.syntax.all.*

import OperationTesting.bits

/** The map tests every executor must pass: every operation of the scalar-function language on
  * every element type it is defined for, at the types' edge values, against
  * [[ScalarReference]]; formulas written with the public API; operands through views; scalar
  * operands; loops; and the errors.
  */
abstract class MapSuite(executor: Resource[IO, Executor[IO]], bothWays: Boolean = false, rules: FloatRules = FloatRules.exact)
    extends OperationSuite(executor, bothWays):

  import MapSuite.*

  /** The values of `e`, which needs no inputs, in layout order. */
  def values(e: Expr[?], ex: Resource[IO, Executor[IO]] = executor): IO[List[Any]] =
    ex.use(_.compile(Program("p")(EmptyTuple)(_ => e), Sizing.empty).flatMap { c =>
      c.run(EmptyTuple).use { out =>
        val t = out.asInstanceOf[HostTensor[Any]]
        IO(t.toArray(using t.elemType).toList)
      }
    })

  /** Checks `formula`, one operation named `op`, over operands holding `columns` (one list per
    * operand, all one length), against the reference model: bit for bit where the rules make
    * `op` exact, otherwise within its ulp bound. Where the rules say `op` doesn't handle
    * subnormal values, results with a subnormal argument aren't checked, and a subnormal result
    * may be zero; nor are results with an argument outside the rules' `F64` limits. */
  def checkFormula(kinds: List[ElemKind], columns: List[List[Any]], op: String)(formula: List[Scalar[?]] => Scalar[?]): IO[Unit] =
    val operands = kinds.zip(columns).map((k, vs) => constOf(k, vs))
    val m        = Mapped.build[Any](operands, ps => formula(ps.asInstanceOf[List[Scalar[?]]]).asInstanceOf[Scalar[Any]]).asInstanceOf[Mapped[Any]]
    val kind     = m.elemType.kind
    val ulps     = rules.bound(op, kinds.head)
    values(m).map { actual =>
      val wrong = actual.indices.toList.flatMap { i =>
        val expected = ScalarReference.eval(m.formula, k => columns(k)(i))
        def ok(e: Any) = rules.agrees(kind, e, actual(i), ulps)
        val flushedOk = rules.flushesSubnormals(op) &&
          (columns.exists(c => FloatRules.isSubnormal(c(i))) || ok(FloatRules.flushed(expected)))
        val outside   = columns.exists(c => rules.outOfRange(c(i)))
        if ok(expected) || flushedOk || outside then None
        else Some(s"${columns.map(_(i)).mkString("(", ", ", ")")}: expected $expected, got ${actual(i)}")
      }
      assert(wrong.isEmpty, s"$op on ${kinds.map(_.name).mkString(", ")}, within $ulps ulps:\n  " + wrong.take(20).mkString("\n  "))
    }

  /** Checks a formula's floating-point results: exactly on the CPU executor, and by
    * the rules' formula tolerance relative to `scale`, its largest intermediate, elsewhere. */
  def assertFormula(actual: List[Any], expected: List[Any], scale: Double): Unit =
    if rules == FloatRules.exact then assertEquals(bits(actual), bits(expected))
    else
      assert(actual.zip(expected).forall((a, e) => rules.formulaAgrees(e, a, scale)), s"expected $expected, got $actual")

  // --- every operation, at the edges ---------------------------------------------------------

  ElemKind.values.foreach { kind =>
    val edges = ScalarReference.edgeValues(kind)
    val pairs = for a <- edges; b <- edges yield (a, b)

    ScalarReference.unaryOps(kind).foreach { op =>
      test(s"${op.name} on ${kind.name}, at the edge values"):
        checkFormula(List(kind), List(edges), op.name)(ps => new ScalarUnary[Any](op, ps(0).asInstanceOf[Scalar[Any]]))
    }

    ScalarReference.binaryOps(kind).foreach { op =>
      test(s"${op.name} on ${kind.name}, for every pair of edge values"):
        checkFormula(List(kind, kind), List(pairs.map(_._1), pairs.map(_._2)), op.name) { ps =>
          new ScalarBinary[Any](op, ps(0).asInstanceOf[Scalar[Any]], ps(1).asInstanceOf[Scalar[Any]])
        }
    }

    test(s"comparisons on ${kind.name}, for every pair of edge values"):
      Comparison.values.toList.foldLeft(IO.unit) { (acc, op) =>
        acc *> checkFormula(List(kind, kind), List(pairs.map(_._1), pairs.map(_._2)), "compare") { ps =>
          new ScalarCompare[Any](op, ps(0).asInstanceOf[Scalar[Any]], ps(1).asInstanceOf[Scalar[Any]])
        }
      }

    test(s"casts from ${kind.name} to every type, at the edge values"):
      ElemKind.values.toList.foldLeft(IO.unit) { (acc, to) =>
        acc *> checkFormula(List(kind), List(edges), "cast")(ps => new ScalarCast[Any](ps(0), ElemType.of(to).asInstanceOf[ElemType[Any]]))
      }

    test(s"select of ${kind.name}"):
      val flags = edges.indices.toList.map(_ % 3 == 0)
      checkFormula(List(ElemKind.Bool, kind, kind), List(flags, edges, edges.reverse), "select") { ps =>
        new ScalarSelect[Any](ps(0).asInstanceOf[Scalar[Bool]], ps(1).asInstanceOf[Scalar[Any]], ps(2).asInstanceOf[Scalar[Any]])
      }
  }

  // --- formulas written with the API -----------------------------------------------------

  test("the wave step's formula, with plain values"):
    val u    = f32(4)(1f, 2f, 3f, 4f)
    val prev = f32(4)(0f, 2f, 4f, 8f)
    val lap  = f32(4)(4f, 0f, -4f, 8f)
    values(map(u, prev, lap)((u, p, l) => u * 2.0 - p + l * 0.25)).map(assertEquals(_, List(3f, 2f, 1f, 2f)))

  test("Double and Int plain values in an F32 formula are rounded to F32"):
    values(map(f32(2)(1f, 2f))(a => a * 0.1 + 3)).map(assertFormula(_, List(1f * 0.1f + 3f, 2f * 0.1f + 3f), 3.2))

  test("Int plain values in an I64 formula"):
    values(map(i64(2)(5L, -5L))(a => a * 3 + 1L)).map(assertEquals(_, List(16L, -14L)))

  test("operands of different element types: an F32 field masked by a Bool"):
    val field = f32(4)(1f, 2f, 3f, 4f)
    val mask  = Const.fromArray[Bool](v(4))(Array(true, false, true, false))
    values(map(field, mask)((x, m) => m.select(x * 10, 0f))).map(assertEquals(_, List(10f, 0f, 30f, 0f)))

  test("comparisons, logic and select together"):
    val x = i32(6)(-3, -1, 0, 1, 5, 9)
    values(map(x)(a => (a > 0 && a < 6).select(a, (a === 9 || a === -3).select(100, -100))))
      .map(assertEquals(_, List(100, -100, -100, 1, 5, 100)))

  test("casts in a formula: U8 to F32 and back, saturating"):
    values(map(u8(4)(0, 100, 200, 255))(a => (a.cast[F32] * 1.5).cast[U8])).map(assertEquals(_, List(0, 150, 255, 255)))

  test("floating-point functions are StrictMath's, F32 computed in F64 and rounded once"):
    val xs = List(0.25f, 1f, 2f, 10f)
    values(map(f32(4)(xs*))(a => a.sqrt + a.exp.log - a.sin * a.cos + a.tanh + a.floor + a.pow(1.5))).map { r =>
      val expected = xs.map { x =>
        def f(g: Double => Double) = g(x.toDouble).toFloat
        f(StrictMath.sqrt) + f(d => StrictMath.log(StrictMath.exp(d).toFloat.toDouble)) - f(StrictMath.sin) * f(StrictMath.cos) +
          f(StrictMath.tanh) + f(StrictMath.floor) + StrictMath.pow(x.toDouble, 1.5).toFloat
      }
      assertFormula(r, expected, 22026.5) // exp(10), the largest intermediate
    }

  test("a shared subexpression is computed once per element, with the same result"):
    val a = f64(3)(1.0, 2.0, 3.0)
    val b = f64(3)(0.5, 0.5, 0.5)
    values(map(a, b) { (a, b) =>
      val d = a - b
      d * d + d
    }).map(assertEquals(_, List(0.75, 3.75, 8.75)))

  test("integer division and remainder by zero, and the most negative value divided by -1"):
    values(map(i32(3)(7, -7, Int.MinValue), i32(3)(0, 0, -1))((a, b) => a / b)).map(assertEquals(_, List(-1, -1, Int.MinValue))) *>
      values(map(i32(3)(7, -7, Int.MinValue), i32(3)(0, 0, -1))((a, b) => a % b)).map(assertEquals(_, List(7, -7, 0))) *>
      values(map(u8(2)(7, 0), u8(2)(0, 0))((a, b) => a / b)).map(assertEquals(_, List(255, 255)))

  test("NaN wins min and max, and -0.0 is smaller than 0.0"):
    values(map(f64(3)(Double.NaN, 0.0, -0.0), f64(3)(1.0, -0.0, 0.0))((a, b) => a.min(b))).map { r =>
      assertEquals(bits(r), bits(List(Double.NaN, -0.0, -0.0)))
    } *>
      values(map(f64(3)(Double.NaN, 0.0, -0.0), f64(3)(1.0, -0.0, 0.0))((a, b) => a.max(b))).map { r =>
        assertEquals(bits(r), bits(List(Double.NaN, 0.0, 0.0)))
      }

  test("an identity map copies its operand"):
    values(map(u8(3)(4, 5, 6))(a => a)).map(assertEquals(_, List(4, 5, 6)))

  // --- shapes, views and scalar operands -------------------------------------------------

  test("operands read through views: a five-point stencil over translations"):
    val s = Shape(_X := 5, _Y := 4)
    val cells: Index => Float = i => (i(_X) * 3 + i(_Y) * 7 % 5).toFloat
    result[F32](s)(s.indices.map(cells).toArray) { u =>
      map(u, u.translate(Offset(_X := 1)), u.translate(Offset(_X := -1)), u.translate(Offset(_Y := 1)), u.translate(Offset(_Y := -1))) {
        (c, l, r, d, t) => l + r + d + t - c * 4
      }
    }.map { r =>
      def at(x: Long, y: Long): Float = if x < 0 || y < 0 || x >= 5 || y >= 4 then 0f else cells(Index(_X := x, _Y := y))
      val expected = s.indices.toList.map { i =>
        val (x, y) = (i(_X), i(_Y))
        at(x - 1, y) + at(x + 1, y) + at(x, y - 1) + at(x, y + 1) - at(x, y) * 4
      }
      assertEquals(r, expected)
    }

  test("a scalar operand applies to every element"):
    val t = Const.scalar[F32](0.5f)
    values(map(f32(3)(1f, 2f, 3f), t)((x, t) => x + t)).map(assertEquals(_, List(1.5f, 2.5f, 3.5f))) *>
      values(map(t, f32(3)(1f, 2f, 3f))((t, x) => x * t)).map(assertEquals(_, List(0.5f, 1f, 1.5f)))

  test("a map of scalar operands only is a scalar"):
    val t = Const.scalar[F32](1.25f)
    val m = map(t, Const.scalar[F32](0.5f))((t, dt) => t + dt)
    assertEquals(m.shape, ShapeExpr.scalar)
    values(m).map(assertEquals(_, List(1.75f)))

  test("size variables: the result has the operands' symbolic shape"):
    val N = Size("n")
    val x = Input[I32]("x", ShapeExpr(_X := N))
    val y = Input[I32]("y", ShapeExpr(_X := N))
    val m = map(x, y, Const.scalar[I32](10))((a, b, c) => a * b + c)
    assertEquals(m.shape, ShapeExpr(_X := N))
    executor.use { ex =>
      ex.compile(Program("p")((x, y))((a, b) => map(a, b, Const.scalar[I32](10))((a, b, c) => a * b + c)), Sizing(N := 3)).flatMap { c =>
        (HostTensor.fromArray[IO, I32](v(3))(Array(1, 2, 3)), HostTensor.fromArray[IO, I32](v(3))(Array(4, 5, 6))).tupled.use { ins =>
          c.run(ins).use(out => IO(assertEquals(out.toArray.toList, List(14, 20, 28))))
        }
      }
    }

  test("tensors spanning many blocks and rows, with a strided operand"):
    val s = Shape(_X := 700, _Y := 9)
    val a: Index => Double = i => (i(_X) - 3 * i(_Y)).toDouble
    // the same values, stored with _X and _Y exchanged, read back through a pivot: stride 9
    val swapped = Const.tabulate[F64](Shape(_X := 9, _Y := 700))(i => a(Index(_X := i(_Y), _Y := i(_X))))
    result[F64](s)(s.indices.map(a).toArray) { x =>
      map(x, swapped.pivot(_X, _Y), x.translate(Offset(_X := 2), fill = 1.5))((u, w, t) => u * w - t)
    }.map { r =>
      val expected = s.indices.toList.map { i =>
        val t = if i(_X) >= 2 then a(Index(_X := i(_X) - 2, _Y := i(_Y))) else 1.5
        a(i) * a(i) - t
      }
      assertEquals(r, expected)
    }

  // --- loops ----------------------------------------------------------------------------

  test("a loop whose body and condition are maps, with a scalar time in its state"):
    val field = Input[F32]("field", v(3))
    val time  = Input[F32]("t", Shape.scalar)
    val loop = Loop("waves")((field, time)) { (f, t) =>
      (map(f, t)((x, t) => x + t), map(t)(t => t + 1))
    }.until((_, t) => map(t)(t => t >= 3))
    executor.use { ex =>
      ex.compileLoop(loop, Sizing.empty).flatMap { c =>
        (HostTensor.fromArray[IO, F32](v(3))(Array(0f, 10f, 20f)), HostTensor.fromArray[IO, F32](Shape.scalar)(Array(0f))).tupled.use { start =>
          c.stream(start, 1, None).map(s => (s.iteration, s.state._1.toArray.toList, s.state._2.toArray.head)).compile.last
        }
      }
    }.map(last => assertEquals(last, Some((3L, List(3f, 13f, 23f), 3f))))

  // --- printing and errors --------------------------------------------------------------

  test("show prints a map as one node, with its formula"):
    val u = Input[F32]("u", v(4))
    val p = Program("step")(u)(u => map(u, Const.scalar[F32](2f))((a, b) => a * 2.0 - b + (a - b) / 4))
    assertEquals(
      p.show,
      """program step
        |  %0 = input "u" : f32{_X: 4}
        |  %1 = const : f32{} = [2.0]
        |  %2 = map %0, %1 { a * 2.0 - b + (a - b) / 4.0 } : f32{_X: 4}
        |  out "out0" = %2""".stripMargin
    )

  test("formulas print at Scala's precedence, in method form, with shared parts as lets"):
    def printed[A](e: Expr[A]): String = Program.describe(e, _ => "%0")
    val x = Input[F32]("x", v(2))
    val b = Input[Bool]("b", v(2))
    assertEquals(printed(map(x)(a => (a + 1) * (a - -1.5))), "map %0 { (a + 1.0) * (a - -1.5) }")
    assertEquals(printed(map(x)(a => a - (a - 1) - a)), "map %0 { a - (a - 1.0) - a }")
    assertEquals(printed(map(x)(a => (a * a).sqrt.min(a.abs).pow(2))), "map %0 { (a * a).sqrt.min(a.abs).pow(2.0) }")
    assertEquals(printed(map(x)(a => -(a + 1) + -a)), "map %0 { -(a + 1.0) + -a }")
    assertEquals(printed(map(x, b)((a, b) => (!b && a > 0 || a === 2).select(a.cast[I32], 0))),
      "map %0, %0 { (!b && a > 0.0 || a === 2.0).select(a.cast[i32], 0) }")
    assertEquals(printed(map(x) { a =>
      val d = a - 1
      val e = d * d
      e + e / d
    }), "map %0 { let s1 = a - 1.0; let s2 = s1 * s1; s2 + s2 / s1 }")

  cpuTest("explain shows a map as one new tensor, its operands read through views"):
    val u = Input[F32]("u", v(4))
    executor.use(_.compile(Program("step")(u)(u => map(u, u.translate(Offset(_X := 1)))((a, b) => a + b)), Sizing.empty)).map { c =>
      assertEquals(
        c.explain,
        """compiled step on cpu
          |  %0 = input "u" : f32{_X: 4}                          caller's tensor, 16 B
          |  %1 = translate %0 by {_X: 1} fill 0.0 : f32{_X: 4}   view of %0, no memory
          |  %2 = map %0, %1 { a + b } : f32{_X: 4}               new tensor per run, 16 B (one pass, reading 2 operands)
          |  out "out0" = %2                                      copied into the output tensor, 16 B
          |  memory per run: 0 B for constants, 16 B for intermediates, 16 B for outputs (run only)""".stripMargin
      )
    }

  cpuTest("explain shows a block-valued map as one pass writing each result, and map2's results as views of it"):
    val u = Input[F32]("u", v(4))
    executor.use(_.compile(Program("pair")(u)(u => { val (a, b) = map2(u)(x => (x + 1, x * 2)); map(a, b)(_ - _) }), Sizing.empty)).map { c =>
      assertEquals(
        c.explain,
        """compiled pair on cpu
          |  %0 = input "u" : f32{_X: 4}                                                            caller's tensor, 16 B
          |  %1 = map %0 block {_Y: 2} { _Y := 0: a + 1.0; _Y := 1: a * 2.0 } : f32{_X: 4, _Y: 2}   new tensor per run, 32 B (one pass, reading 1 operand, writing 2 results)
          |  %2 = slice %1 from {} size {_X: 4} : f32{_X: 4}                                        view of %1, no memory
          |  %3 = slice %1 from {_Y: 1} size {_X: 4} : f32{_X: 4}                                   view of %1, no memory
          |  %4 = map %2, %3 { a - b } : f32{_X: 4}                                                 new tensor per run, 16 B (one pass, reading 2 operands)
          |  out "out0" = %4                                                                        copied into the output tensor, 16 B
          |  memory per run: 0 B for constants, 48 B for intermediates, 16 B for outputs (run only)""".stripMargin
      )
    }

  test("an invalid plain value is rejected when the formula is built"):
    assertEquals(intercept[IllegalArgumentException](map(u8(2)(1, 2))(a => a + 300)).getMessage, "300 is not a valid u8")
    assertEquals(intercept[IllegalArgumentException](map(u8(2)(1, 2))(a => a * -1)).getMessage, "-1 is not a valid u8")

  test("operands of different shapes are rejected when the node is built, by their positions"):
    val e = intercept[IllegalArgumentException](map(Const.scalar[I32](1), i32(3)(1, 2, 3), i32(2)(1, 2))((s, a, b) => a + b + s))
    assertEquals(e.getMessage, "map needs its operands to have the same shape, but operand 2 has size 3 along _X and operand 3 has 2")

  test("operands whose sizes differ once size variables are bound are rejected when compiling"):
    val N = Size("n")
    val M = Size("m")
    val x = Input[I32]("x", ShapeExpr(_X := N))
    val y = Input[I32]("y", ShapeExpr(_X := M))
    executor.use(_.compile(Program("p")((x, y))((a, b) => map(a, b)(_ + _)), Sizing(N := 3, M := 4)).intercept[CompileException]).map { e =>
      assertEquals(e.getMessage, "map needs its operands to have the same shape, but operand 1 has size 3 along _X and operand 2 has 4")
    }

  test("operations outside their types don't compile"):
    assert(compileErrors("map(MapSuite.ints)(a => a.sqrt)").nonEmpty)
    assert(compileErrors("map(MapSuite.flags)(a => a + a)").nonEmpty)
    assert(compileErrors("map(MapSuite.ints, MapSuite.floats)((a, b) => a + b)").nonEmpty)
    assert(compileErrors("map(MapSuite.flags)(a => a.select(1, 0))").nonEmpty)
    assert(compileErrors("map(MapSuite.flags)(a => a.select[U8](1, 0))").isEmpty)
    assert(compileErrors("map(MapSuite.ints, MapSuite.floats)((a, b) => a.cast[F32] + b)").isEmpty)

end MapSuite

object MapSuite:

  def v(n: Int): Shape = Shape(_X := n)

  def u8(n: Int)(vs: Int*): Const[U8]      = Const.fromArray[U8](v(n))(vs.toArray)
  def i32(n: Int)(vs: Int*): Const[I32]    = Const.fromArray[I32](v(n))(vs.toArray)
  def i64(n: Int)(vs: Long*): Const[I64]   = Const.fromArray[I64](v(n))(vs.toArray)
  def f32(n: Int)(vs: Float*): Const[F32]  = Const.fromArray[F32](v(n))(vs.toArray)
  def f64(n: Int)(vs: Double*): Const[F64] = Const.fromArray[F64](v(n))(vs.toArray)

  /** A vector constant of `kind` holding `values`. */
  def constOf(kind: ElemKind, values: List[Any]): Expr[?] =
    val et = ElemType.of(kind).asInstanceOf[ElemType[Any]]
    Const.tabulate[Any](v(values.size))(using et)(i => values(i(_X).toInt).asInstanceOf[et.Host])

  // Only for compile-time checks.
  val ints: Expr[I32]    = Input[I32]("i", v(2))
  val floats: Expr[F32]  = Input[F32]("f", v(2))
  val flags: Expr[Bool]  = Input[Bool]("b", v(2))

end MapSuite

/** The map tests on the CPU executor. */
class MapSpec extends MapSuite(CpuExecutor.resource[IO], bothWays = true)
