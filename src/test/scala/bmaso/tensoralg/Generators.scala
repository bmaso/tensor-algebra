package bmaso.tensoralg

import org.scalacheck.Gen

/** ScalaCheck generators for dimensions, shapes and indices. */
object Generators:

  /** Mostly low dimensions, sometimes high ones, occasionally ones near the maximum. */
  val genDim: Gen[Dim] =
    Gen
      .frequency(
        8 -> Gen.choose(0L, 12L),
        2 -> Gen.choose(13L, 1_000_000L),
        1 -> Gen.choose(Dim.MaxOrdinal - 3, Dim.MaxOrdinal)
      )
      .map(Dim(_))

  /** Up to `max` distinct dimensions. */
  def genDistinctDims(max: Int): Gen[List[Dim]] =
    Gen.choose(0, max).flatMap(n => Gen.listOfN(n, genDim)).map(_.distinct)

  /** Entries for a shape: 0 to 4 distinct dimensions with sizes 1 to 5, so that iterating
    * over every index stays cheap (at most 625 elements). */
  val genShapeEntries: Gen[List[DimEntry]] =
    for
      dims  <- genDistinctDims(4)
      sizes <- Gen.listOfN(dims.length, Gen.choose(1L, 5L))
    yield dims.zip(sizes).map((d, n) => d := n)

  val genShape: Gen[Shape] = genShapeEntries.map(es => Shape(es*))

  /** Entries for an index: 0 to 4 distinct dimensions with coordinates 0 to 5. */
  val genIndexEntries: Gen[List[DimEntry]] =
    for
      dims   <- genDistinctDims(4)
      coords <- Gen.listOfN(dims.length, Gen.choose(0L, 5L))
    yield dims.zip(coords).map((d, c) => d := c)

  val genIndex: Gen[Index] = genIndexEntries.map(es => Index(es*))

  /** A list together with a random permutation of it. */
  def withShuffle[A](gen: Gen[List[A]]): Gen[(List[A], List[A])] =
    for
      xs   <- gen
      seed <- Gen.long
    yield (xs, new scala.util.Random(seed).shuffle(xs))

end Generators
