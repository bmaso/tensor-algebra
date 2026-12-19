package bmaso.tensoralg

import cats.effect.{IO, Resource}
import cats.syntax.all.*
import munit.CatsEffectSuite

import OperationTesting.bits

/** The device tensor tests every executor must pass.
  *
  * @param executor the executor the tests run on
  * @param exactF64 whether the executor computes `F64` as IEEE 754 doubles: not on a TPU, which
  *                 emulates it with float32's range and about 48 bits of precision (see the
  *                 guide's "Differences between platforms"), so its `F64` results are compared
  *                 within a tolerance there, and tests of `F64`'s edge cases are left out
  */
abstract class DeviceTensorSuite(executor: Resource[IO, Executor[IO]], exactF64: Boolean = true) extends CatsEffectSuite:
  private val v4  = Shape(_X := 4)

  // A program rotating a 4-element vector one step along _X: [1, 2, 3, 4] to [4, 1, 2, 3].
  private val shift = Program("rotate")(Input[I32]("in", v4))(x =>
    x.slice(Index(_X := 3), Shape.scalar).join(_X, x.slice(Index.origin, Shape(_X := 3)))
  )

  // Copies `values` to the device and back, through both forms of toHost.
  private def roundTrip[E](using et: ElemType[E])(values: Array[et.Host]): IO[(List[Any], List[Any])] =
    executor.use { ex =>
      HostTensor.fromArray[IO, E](Shape(_X := values.length))(values).use { t =>
        ex.toDevice(t).use { d =>
          val viaInto = HostTensor.allocate[IO, E](t.shape).use(into => ex.toHost(d, into) *> IO(into.toArray.toList))
          val viaNew  = ex.toHost(d).use(h => IO(h.toArray.toList))
          (viaInto, viaNew).tupled
        }
      }
    }

  private def checkRoundTrip[E](using et: ElemType[E])(values: Array[et.Host]): IO[Unit] =
    roundTrip[E](values).map { (viaInto, viaNew) =>
      assertEquals(bits(viaInto), bits(values.toList))
      assertEquals(bits(viaNew), bits(values.toList))
    }

  // --- copies ---------------------------------------------------------------------------

  test("u8 elements survive a round trip"):
    checkRoundTrip[U8](Array(0, 1, 254, 255))

  test("i32 elements survive a round trip"):
    checkRoundTrip[I32](Array(Int.MinValue, -1, 0, Int.MaxValue))

  test("i64 elements survive a round trip"):
    checkRoundTrip[I64](Array(Long.MinValue, -1L, 0L, Long.MaxValue))

  test("f32 elements survive a round trip, NaN and -0.0 included"):
    checkRoundTrip[F32](Array(Float.NaN, -0.0f, Float.MinPositiveValue, Float.NegativeInfinity))

  test("f64 elements survive a round trip, NaN and -0.0 included"):
    if exactF64 then checkRoundTrip[F64](Array(Double.NaN, -0.0, Double.MaxValue, Double.PositiveInfinity))
    else
      // emulated F64 (a TPU): float32's range, and close but not bit for bit
      val values = Array(Double.NaN, 0.1, -2.5e30, Double.PositiveInfinity)
      roundTrip[F64](values).map { (viaInto, viaNew) =>
        assert(OperationTesting.close(viaInto, values.toList), viaInto)
        assert(OperationTesting.close(viaNew, values.toList), viaNew)
      }

  test("a device tensor has its host tensor's shape and element type"):
    executor.use { ex =>
      HostTensor.fill[IO, F64](Shape(_X := 3, _Y := 2))(1.5).use { t =>
        ex.toDevice(t).use { d =>
          IO {
            assertEquals(d.shape, t.shape)
            assertEquals(d.elemType.kind, ElemKind.F64)
            assertEquals(d.byteSize, 48L)
            assertEquals(d.toString, s"DeviceTensor[f64](Shape{_X: 3, _Y: 2}) on $ex")
          }
        }
      }
    }

  test("changing or releasing the host tensor afterwards leaves the device tensor unchanged"):
    executor.use { ex =>
      HostTensor.fromArray[IO, I32](v4)(Array(1, 2, 3, 4)).allocated.flatMap { (t, release) =>
        ex.toDevice(t).use { d =>
          IO { t(Index(_X := 0)) = 99 } *> release *> ex.toHost(d).use(h => IO(assertEquals(h.toArray.toList, List(1, 2, 3, 4))))
        }
      }
    }

  test("two device tensors from one host tensor are independent"):
    executor.use { ex =>
      HostTensor.fromArray[IO, I32](v4)(Array(1, 2, 3, 4)).use { t =>
        (ex.toDevice(t), ex.toDevice(t)).tupled.use { (a, b) =>
          for
            fromA <- ex.toHost(a).use(h => IO(h.toArray.toList))
            fromB <- ex.toHost(b).use(h => IO(h.toArray.toList))
          yield
            assert(a ne b)
            assertEquals(fromA, fromB)
        }
      }
    }

  // --- running on the device ------------------------------------------------------------

  test("runOnDevice gives what run gives"):
    executor.use { ex =>
      ex.compile(shift, Sizing.empty).flatMap { c =>
        HostTensor.fromArray[IO, I32](v4)(Array(1, 2, 3, 4)).use { t =>
          for
            onHost   <- c.run(t).use(out => IO(out.toArray.toList))
            onDevice <- ex.toDevice(t).use(d => c.runOnDevice(d).use(out => ex.toHost(out).use(h => IO(h.toArray.toList))))
          yield
            assertEquals(onHost, List(4, 1, 2, 3))
            assertEquals(onDevice, onHost)
        }
      }
    }

  test("a program with two inputs and two outputs takes and gives tuples, in port order"):
    val a = Input[I32]("a", Shape(_X := 3, _Y := 2))
    val b = Input[I32]("b", Shape(_X := 3, _Y := 2))
    val p = Program("two")((a, b))((x, y) => (x.join(_Z, y), x.pivot(_X, _Y)))
    executor.use { ex =>
      ex.compile(p, Sizing.empty).flatMap { c =>
        val tensors =
          for
            ta <- HostTensor.fromArray[IO, I32](Shape(_X := 3, _Y := 2))(Array(1, 2, 3, 4, 5, 6))
            tb <- HostTensor.fromArray[IO, I32](Shape(_X := 3, _Y := 2))(Array(10, 20, 30, 40, 50, 60))
            da <- ex.toDevice(ta)
            db <- ex.toDevice(tb)
            out <- c.runOnDevice((da, db))
          yield out
        tensors.use { (joined, pivoted) =>
          for
            j <- ex.toHost(joined).use(h => IO(h.toArray.toList))
            t <- ex.toHost(pivoted).use(h => IO(h.toArray.toList))
          yield
            assertEquals(j, List(1, 2, 3, 4, 5, 6, 10, 20, 30, 40, 50, 60))
            assertEquals(t, List(1, 4, 2, 5, 3, 6))
        }
      }
    }

  test("runs can be chained, each output the next run's input"):
    executor.use { ex =>
      ex.compile(shift, Sizing.empty).flatMap { c =>
        HostTensor.fromArray[IO, I32](v4)(Array(1, 2, 3, 4)).use { t =>
          val twice =
            for
              d0 <- ex.toDevice(t)
              d1 <- c.runOnDevice(d0)
              d2 <- c.runOnDevice(d1)
            yield d2
          twice.use(d => ex.toHost(d).use(h => IO(assertEquals(h.toArray.toList, List(3, 4, 1, 2)))))
        }
      }
    }

  test("the device types follow the program's ports"):
    summon[DeviceInputData[Input[U8]] =:= DeviceTensor[U8]]
    summon[DeviceInputData[(Input[U8], Input[F32])] =:= (DeviceTensor[U8], DeviceTensor[F32])]
    summon[DeviceOutputData[Expr[I64]] =:= DeviceTensor[I64]]
    summon[DeviceOutputData[(Named[U8], Expr[F64])] =:= (DeviceTensor[U8], DeviceTensor[F64])]
    summon[InputData[(Input[U8], Input[F32])] =:= (HostTensor[U8], HostTensor[F32])]

  // --- misuse -------------------------------------------------------------------------------

  test("a released device tensor can't be copied back"):
    executor.use { ex =>
      HostTensor.fromArray[IO, I32](v4)(Array(1, 2, 3, 4)).use { t =>
        ex.toDevice(t).allocated.flatMap { (d, release) =>
          release *> interceptMessageIO[RunException]("the device tensor has already been released")(ex.toHost(d).use_)
        }
      }
    }

  test("a released device tensor can't be run on"):
    executor.use { ex =>
      ex.compile(shift, Sizing.empty).flatMap { c =>
        HostTensor.fromArray[IO, I32](v4)(Array(1, 2, 3, 4)).use { t =>
          ex.toDevice(t).allocated.flatMap { (d, release) =>
            release *> interceptMessageIO[RunException]("input \"in\" has already been released")(c.runOnDevice(d).use_)
          }
        }
      }
    }

  test("a released host tensor can't be copied to the device"):
    executor.use { ex =>
      HostTensor.fromArray[IO, I32](v4)(Array(1, 2, 3, 4)).allocated.flatMap { (t, release) =>
        release *> interceptMessageIO[RunException]("the host tensor has already been released")(ex.toDevice(t).use_)
      }
    }

  test("a device tensor can't be used with another executor"):
    (executor, executor).tupled.use { (ex, other) =>
      other.compile(shift, Sizing.empty).flatMap { c =>
        HostTensor.fromArray[IO, I32](v4)(Array(1, 2, 3, 4)).use { t =>
          ex.toDevice(t).use { d =>
            for
              copy <- interceptIO[RunException](other.toHost(d).use_)
              run  <- interceptIO[RunException](c.runOnDevice(d).use_)
            yield
              assert(copy.getMessage.startsWith("the device tensor belongs to another executor"), copy.getMessage)
              assert(run.getMessage.startsWith("input \"in\" belongs to another executor"), run.getMessage)
          }
        }
      }
    }

  test("a host tensor of the wrong shape, or already released, can't be copied into"):
    executor.use { ex =>
      HostTensor.fromArray[IO, I32](v4)(Array(1, 2, 3, 4)).use { t =>
        ex.toDevice(t).use { d =>
          val wrongShape = HostTensor.allocate[IO, I32](Shape(_X := 5)).use(into => ex.toHost(d, into))
          val released   = HostTensor.allocate[IO, I32](v4).allocated.flatMap((into, release) => release *> ex.toHost(d, into))
          for
            shape <- interceptIO[RunException](wrongShape)
            gone  <- interceptIO[RunException](released)
          yield
            assert(shape.getMessage.startsWith("cannot copy"), shape.getMessage)
            assert(gone.getMessage.contains("has already been released"), gone.getMessage)
        }
      }
    }

  test("a device input of the wrong shape is rejected"):
    executor.use { ex =>
      ex.compile(shift, Sizing.empty).flatMap { c =>
        HostTensor.fromArray[IO, I32](Shape(_X := 3))(Array(1, 2, 3)).use { t =>
          ex.toDevice(t).use { d =>
            interceptIO[RunException](c.runOnDevice(d).use_)
              .map(e => assert(e.getMessage.startsWith("input \"in\" should be"), e.getMessage))
          }
        }
      }
    }

  // --- many at once -------------------------------------------------------------------------

  test("200 device tensors, eight at a time, each copied there and back and released"):
    executor.use { ex =>
      IO.parTraverseN(8)((1 to 200).toList) { k =>
        HostTensor.fill[IO, I32](v4)(k).use { t =>
          ex.toDevice(t).use(d => ex.toHost(d).use(h => IO(h.toArray.toList)))
        }
      }.map(all => assertEquals(all, (1 to 200).toList.map(k => List.fill(4)(k))))
    }


  test("bool elements survive a round trip"):
    checkRoundTrip[Bool](Array(true, false, false, true))

end DeviceTensorSuite
