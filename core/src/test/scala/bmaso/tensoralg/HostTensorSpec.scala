package bmaso.tensoralg

import cats.effect.{IO, Resource}
import cats.syntax.all.*
import munit.CatsEffectSuite

import java.util.concurrent.Executors
import scala.concurrent.ExecutionContext

class HostTensorSpec extends CatsEffectSuite:

  private val s2x2 = Shape(_X := 2, _Y := 2)
  private val s2x3 = Shape(_X := 2, _Y := 3)

  // --- allocation and access ---------------------------------------------------------------

  test("a new tensor is zero-filled"):
    HostTensor.allocate[IO, I32](s2x3).use(t => IO(assertEquals(t.toArray.toList, List.fill(6)(0))))

  test("write then read, for every element type"):
    val i = Index(_X := 1, _Y := 1)
    (
      HostTensor.allocate[IO, U8](s2x2),
      HostTensor.allocate[IO, I32](s2x2),
      HostTensor.allocate[IO, I64](s2x2),
      HostTensor.allocate[IO, F32](s2x2),
      HostTensor.allocate[IO, F64](s2x2)
    ).tupled.use { (u8, i32, i64, f32, f64) =>
      IO {
        u8(i) = 255
        assertEquals(u8(i), 255)
        i32(i) = Int.MinValue
        assertEquals(i32(i), Int.MinValue)
        i64(i) = Long.MaxValue
        assertEquals(i64(i), Long.MaxValue)
        f32(i) = Float.NaN
        assert(f32(i).isNaN)
        f64(i) = 2.5
        assertEquals(f64(i), 2.5)
        assertEquals(f64(Index.origin), 0.0, "other elements are untouched")
      }
    }

  test("the host type is visible at the call site"):
    HostTensor.allocate[IO, U8](s2x2).use { t =>
      IO {
        val v: Int = t(Index.origin)
        assertEquals(v, 0)
      }
    }

  test("an invalid element value is rejected"):
    HostTensor.allocate[IO, U8](s2x2).use { t =>
      IO {
        intercept[IllegalArgumentException] { t(Index.origin) = 256 }
        assertEquals(t(Index.origin), 0)
      }
    }

  test("an index outside the shape is rejected"):
    HostTensor.allocate[IO, U8](s2x2).use { t =>
      IO {
        intercept[IndexOutOfBoundsException](t(Index(_X := 2)))
        intercept[IndexOutOfBoundsException](t(Index(_Z := 1)))
        intercept[IndexOutOfBoundsException] { t(Index(_Y := 5)) = 1 }
      }
    }

  // --- constructors ----------------------------------------------------------------------

  test("fill sets every element"):
    HostTensor.fill[IO, F64](s2x3)(2.5).use(t => IO(assertEquals(t.toArray.toList, List.fill(6)(2.5))))

  test("tabulate and toArray use layout order, _X varying fastest"):
    HostTensor
      .tabulate[IO, I32](s2x3)(i => (10 * i(_Y) + i(_X)).toInt)
      .use(t => IO(assertEquals(t.toArray.toList, List(0, 1, 10, 11, 20, 21))))

  test("fromArray then toArray gives back the same values"):
    val values = Array(1L, 2L, 3L, 4L, 5L, 6L)
    HostTensor.fromArray[IO, I64](s2x3)(values).use { t =>
      IO {
        assertEquals(t.toArray.toList, values.toList)
        assertEquals(t(Index(_X := 1, _Y := 2)), 6L)
      }
    }

  test("fromArray with the wrong number of values is rejected"):
    HostTensor
      .fromArray[IO, I64](s2x3)(Array(1L, 2L))
      .use_
      .intercept[IllegalArgumentException]
      .map(e => assertEquals(e.getMessage, "Shape{_X: 2, _Y: 3} has 6 elements, but 2 values were given"))

  test("tabulate rejects invalid values and propagates errors from its function"):
    HostTensor.tabulate[IO, U8](s2x2)(_ => 300).use_.intercept[IllegalArgumentException] *>
      HostTensor
        .tabulate[IO, U8](s2x2)(_ => throw new RuntimeException("boom"))
        .use_
        .intercept[RuntimeException]
        .map(e => assertEquals(e.getMessage, "boom"))

  // --- lifetime --------------------------------------------------------------------------

  test("using a tensor after release throws IllegalStateException"):
    HostTensor
      .allocate[IO, U8](s2x2)
      .use(t => IO.pure(t))
      .flatMap(t => IO(t(Index.origin)))
      .intercept[IllegalStateException]

  test("memory is released when the code using it fails"):
    for
      ref <- IO.ref(Option.empty[HostTensor[U8]])
      _ <- HostTensor
        .allocate[IO, U8](s2x2)
        .use(t => ref.set(Some(t)) *> IO.raiseError[Unit](new RuntimeException("boom")))
        .attempt
      t <- ref.get.map(_.get)
      _ <- IO(t(Index.origin)).intercept[IllegalStateException]
    yield ()

  test("a tensor can be released from a different thread than the one that allocated it"):
    Resource
      .make(IO(Executors.newSingleThreadExecutor()))(e => IO(e.shutdown()))
      .use { executor =>
        HostTensor.allocate[IO, U8](s2x2).allocated.flatMap { (t, release) =>
          release.evalOn(ExecutionContext.fromExecutor(executor)) *>
            IO(t(Index.origin)).intercept[IllegalStateException].void
        }
      }

  // --- toString --------------------------------------------------------------------------

  test("toString shows the element type and shape"):
    HostTensor.allocate[IO, U8](Shape(_X := 3, _Y := 3)).use { t =>
      IO(assertEquals(t.toString, "HostTensor[u8](Shape{_X: 3, _Y: 3})"))
    }

  // --- bytes ---------------------------------------------------------------------------------

  test("fromBytes and toBytes copy u8 elements in layout order"):
    val s = Shape(_X := 3, _Y := 2)
    HostTensor.fromBytes[IO](s)(Array[Byte](0, 1, 2, 3, -1, -128)).use { t =>
      IO {
        assertEquals(t(Index(_X := 2)), 2)
        assertEquals(t(Index(_Y := 1)), 3)
        assertEquals(t(Index(_X := 1, _Y := 1)), 255)
        assertEquals(t(Index(_X := 2, _Y := 1)), 128)
        assertEquals(t.toBytes.toList, List[Byte](0, 1, 2, 3, -1, -128))
      }
    }

  test("fromBytes rejects the wrong number of bytes"):
    HostTensor.fromBytes[IO](Shape(_X := 3, _Y := 2))(new Array[Byte](5)).use_.intercept[IllegalArgumentException].map { e =>
      assertEquals(e.getMessage, "fromBytes needs 6 bytes for {_X: 3, _Y: 2}, got 5")
    }

  test("toBytes is only for u8 tensors"):
    assert(compileErrors("HostTensorSpec.f32Tensor.toBytes").nonEmpty)
    assert(compileErrors("HostTensorSpec.u8Tensor.toBytes").isEmpty)

end HostTensorSpec

object HostTensorSpec:
  // Only for compile-time checks.
  def u8Tensor: HostTensor[U8]   = ???
  def f32Tensor: HostTensor[F32] = ???
