package bmaso.tensoralg

// `map`, with one overload for each number of operands from 1 to 10. Each operand is a tensor
// or a blocked tensor (`x.over(dims…)`), with an element type of its own; the formula's
// parameters are a Scalar or a Block of each operand's type, by ArgOf.

/** A tensor computed element by element from its operands: each element is `f` of the
  * operands' elements at the same index. `f` is called once, with symbolic [[Scalar]]s, to
  * build the formula; see "The scalar-function language" in the operations reference.
  *
  * {{{
  * map(u, prev, lap)((u, p, l) => u * 2.0 - p + l * 0.25)
  * }}}
  *
  * The operands can have different element types. Those whose shape has no support are
  * *scalar operands*, applying to every element, such as a loop's time; the others must all
  * have one shape, which is the result's. With only scalar operands, the result is a scalar.
  *
  * An operand can also be *blocked*, `x.over(_X, _Y)`: it is iterated over the dimensions
  * named, which then must be the result's, and at each position the formula receives a
  * [[Block]] of `x`'s other dimensions there, such as each cell's neighbourhood from
  * [[windows]]. Inside the formula, [[position]] gives the current element's index.
  *
  * The formula can also return a [[Block]] of results, such as `Block(_W)(x, y, z)`: the
  * result then has the block's dimensions too, which must be new to the map, and one pass
  * computes every element of the block at each position. A result block has at most
  * [[Block.MaxResults]] elements, all of one type. For results wanted as separate tensors,
  * see [[map2]], [[map3]] and [[map4]].
  *
  * @throws IllegalArgumentException if a plain value in the formula isn't valid for its type,
  *   two operands that aren't scalar have different sizes along a dimension of known size
  *   (size variables are checked when the program is compiled), a block's sizes aren't known
  *   or it has more than [[Block.MaxElements]] elements, the formula uses `position` and
  *   every operand is scalar, or a result block has a dimension the map iterates over, more
  *   than [[Block.MaxResults]] elements, or elements of different types
  */

def map[O1 <: Expr[?] | Blocked[?], R](x1: O1)(
    formula: ArgOf[O1] => Scalar[R] | Block[R]
): Expr[R] =
  Mapped.build[R](List(x1), p => formula(p(0).asInstanceOf[ArgOf[O1]]))

/** A `map` of 2 operands; see the one-operand `map`. */
def map[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2)(
    formula: (ArgOf[O1], ArgOf[O2]) => Scalar[R] | Block[R]
): Expr[R] =
  Mapped.build[R](List(x1, x2), p => formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]]))

/** A `map` of 3 operands; see the one-operand `map`. */
def map[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], O3 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2, x3: O3)(
    formula: (ArgOf[O1], ArgOf[O2], ArgOf[O3]) => Scalar[R] | Block[R]
): Expr[R] =
  Mapped.build[R](List(x1, x2, x3), p => formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]], p(2).asInstanceOf[ArgOf[O3]]))

/** A `map` of 4 operands; see the one-operand `map`. */
def map[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], O3 <: Expr[?] | Blocked[?], O4 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2, x3: O3, x4: O4)(
    formula: (ArgOf[O1], ArgOf[O2], ArgOf[O3], ArgOf[O4]) => Scalar[R] | Block[R]
): Expr[R] =
  Mapped.build[R](List(x1, x2, x3, x4), p => formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]], p(2).asInstanceOf[ArgOf[O3]], p(3).asInstanceOf[ArgOf[O4]]))

/** A `map` of 5 operands; see the one-operand `map`. */
def map[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], O3 <: Expr[?] | Blocked[?], O4 <: Expr[?] | Blocked[?], O5 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2, x3: O3, x4: O4, x5: O5)(
    formula: (ArgOf[O1], ArgOf[O2], ArgOf[O3], ArgOf[O4], ArgOf[O5]) => Scalar[R] | Block[R]
): Expr[R] =
  Mapped.build[R](List(x1, x2, x3, x4, x5), p => formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]], p(2).asInstanceOf[ArgOf[O3]], p(3).asInstanceOf[ArgOf[O4]], p(4).asInstanceOf[ArgOf[O5]]))

/** A `map` of 6 operands; see the one-operand `map`. */
def map[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], O3 <: Expr[?] | Blocked[?], O4 <: Expr[?] | Blocked[?], O5 <: Expr[?] | Blocked[?], O6 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2, x3: O3, x4: O4, x5: O5, x6: O6)(
    formula: (ArgOf[O1], ArgOf[O2], ArgOf[O3], ArgOf[O4], ArgOf[O5], ArgOf[O6]) => Scalar[R] | Block[R]
): Expr[R] =
  Mapped.build[R](List(x1, x2, x3, x4, x5, x6), p => formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]], p(2).asInstanceOf[ArgOf[O3]], p(3).asInstanceOf[ArgOf[O4]], p(4).asInstanceOf[ArgOf[O5]], p(5).asInstanceOf[ArgOf[O6]]))

/** A `map` of 7 operands; see the one-operand `map`. */
def map[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], O3 <: Expr[?] | Blocked[?], O4 <: Expr[?] | Blocked[?], O5 <: Expr[?] | Blocked[?], O6 <: Expr[?] | Blocked[?], O7 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2, x3: O3, x4: O4, x5: O5, x6: O6, x7: O7)(
    formula: (ArgOf[O1], ArgOf[O2], ArgOf[O3], ArgOf[O4], ArgOf[O5], ArgOf[O6], ArgOf[O7]) => Scalar[R] | Block[R]
): Expr[R] =
  Mapped.build[R](List(x1, x2, x3, x4, x5, x6, x7), p => formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]], p(2).asInstanceOf[ArgOf[O3]], p(3).asInstanceOf[ArgOf[O4]], p(4).asInstanceOf[ArgOf[O5]], p(5).asInstanceOf[ArgOf[O6]], p(6).asInstanceOf[ArgOf[O7]]))

/** A `map` of 8 operands; see the one-operand `map`. */
def map[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], O3 <: Expr[?] | Blocked[?], O4 <: Expr[?] | Blocked[?], O5 <: Expr[?] | Blocked[?], O6 <: Expr[?] | Blocked[?], O7 <: Expr[?] | Blocked[?], O8 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2, x3: O3, x4: O4, x5: O5, x6: O6, x7: O7, x8: O8)(
    formula: (ArgOf[O1], ArgOf[O2], ArgOf[O3], ArgOf[O4], ArgOf[O5], ArgOf[O6], ArgOf[O7], ArgOf[O8]) => Scalar[R] | Block[R]
): Expr[R] =
  Mapped.build[R](List(x1, x2, x3, x4, x5, x6, x7, x8), p => formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]], p(2).asInstanceOf[ArgOf[O3]], p(3).asInstanceOf[ArgOf[O4]], p(4).asInstanceOf[ArgOf[O5]], p(5).asInstanceOf[ArgOf[O6]], p(6).asInstanceOf[ArgOf[O7]], p(7).asInstanceOf[ArgOf[O8]]))

/** A `map` of 9 operands; see the one-operand `map`. */
def map[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], O3 <: Expr[?] | Blocked[?], O4 <: Expr[?] | Blocked[?], O5 <: Expr[?] | Blocked[?], O6 <: Expr[?] | Blocked[?], O7 <: Expr[?] | Blocked[?], O8 <: Expr[?] | Blocked[?], O9 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2, x3: O3, x4: O4, x5: O5, x6: O6, x7: O7, x8: O8, x9: O9)(
    formula: (ArgOf[O1], ArgOf[O2], ArgOf[O3], ArgOf[O4], ArgOf[O5], ArgOf[O6], ArgOf[O7], ArgOf[O8], ArgOf[O9]) => Scalar[R] | Block[R]
): Expr[R] =
  Mapped.build[R](List(x1, x2, x3, x4, x5, x6, x7, x8, x9), p => formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]], p(2).asInstanceOf[ArgOf[O3]], p(3).asInstanceOf[ArgOf[O4]], p(4).asInstanceOf[ArgOf[O5]], p(5).asInstanceOf[ArgOf[O6]], p(6).asInstanceOf[ArgOf[O7]], p(7).asInstanceOf[ArgOf[O8]], p(8).asInstanceOf[ArgOf[O9]]))

/** A `map` of 10 operands; see the one-operand `map`. */
def map[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], O3 <: Expr[?] | Blocked[?], O4 <: Expr[?] | Blocked[?], O5 <: Expr[?] | Blocked[?], O6 <: Expr[?] | Blocked[?], O7 <: Expr[?] | Blocked[?], O8 <: Expr[?] | Blocked[?], O9 <: Expr[?] | Blocked[?], O10 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2, x3: O3, x4: O4, x5: O5, x6: O6, x7: O7, x8: O8, x9: O9, x10: O10)(
    formula: (ArgOf[O1], ArgOf[O2], ArgOf[O3], ArgOf[O4], ArgOf[O5], ArgOf[O6], ArgOf[O7], ArgOf[O8], ArgOf[O9], ArgOf[O10]) => Scalar[R] | Block[R]
): Expr[R] =
  Mapped.build[R](List(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10), p => formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]], p(2).asInstanceOf[ArgOf[O3]], p(3).asInstanceOf[ArgOf[O4]], p(4).asInstanceOf[ArgOf[O5]], p(5).asInstanceOf[ArgOf[O6]], p(6).asInstanceOf[ArgOf[O7]], p(7).asInstanceOf[ArgOf[O8]], p(8).asInstanceOf[ArgOf[O9]], p(9).asInstanceOf[ArgOf[O10]]))

// `map2`, `map3` and `map4`: a formula returning a tuple of 2 to 4 scalars of one type, and a
// tuple of tensors, from one pass. Each is a block-valued `map` along a scratch dimension,
// sliced once per result.

/** Like [[map]], with a formula giving 2 results at each element, of one type, and the
  * 2 tensors they make, computed in one pass:
  *
  * {{{
  * val (nextU, nextV) = map2(nearU.over(_X, _Y), nearV.over(_X, _Y)) { (nu, nv) => (…, …) }
  * }}}
  *
  * The operands' sizes must be known.
  * @throws IllegalArgumentException as [[map]] does, or if an operand has a size that isn't known
  */
def map2[O1 <: Expr[?] | Blocked[?], R](x1: O1)(
    formula: ArgOf[O1] => (Scalar[R], Scalar[R])
): (Expr[R], Expr[R]) =
  val o = Mapped.several[R](List(x1), 2, p => { val r = formula(p(0).asInstanceOf[ArgOf[O1]]); List(r._1, r._2) })
  (o(0), o(1))

/** A `map2` of 2 operands; see the one-operand `map2`. */
def map2[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2)(
    formula: (ArgOf[O1], ArgOf[O2]) => (Scalar[R], Scalar[R])
): (Expr[R], Expr[R]) =
  val o = Mapped.several[R](List(x1, x2), 2, p => { val r = formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]]); List(r._1, r._2) })
  (o(0), o(1))

/** A `map2` of 3 operands; see the one-operand `map2`. */
def map2[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], O3 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2, x3: O3)(
    formula: (ArgOf[O1], ArgOf[O2], ArgOf[O3]) => (Scalar[R], Scalar[R])
): (Expr[R], Expr[R]) =
  val o = Mapped.several[R](List(x1, x2, x3), 2, p => { val r = formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]], p(2).asInstanceOf[ArgOf[O3]]); List(r._1, r._2) })
  (o(0), o(1))

/** A `map2` of 4 operands; see the one-operand `map2`. */
def map2[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], O3 <: Expr[?] | Blocked[?], O4 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2, x3: O3, x4: O4)(
    formula: (ArgOf[O1], ArgOf[O2], ArgOf[O3], ArgOf[O4]) => (Scalar[R], Scalar[R])
): (Expr[R], Expr[R]) =
  val o = Mapped.several[R](List(x1, x2, x3, x4), 2, p => { val r = formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]], p(2).asInstanceOf[ArgOf[O3]], p(3).asInstanceOf[ArgOf[O4]]); List(r._1, r._2) })
  (o(0), o(1))

/** A `map2` of 5 operands; see the one-operand `map2`. */
def map2[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], O3 <: Expr[?] | Blocked[?], O4 <: Expr[?] | Blocked[?], O5 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2, x3: O3, x4: O4, x5: O5)(
    formula: (ArgOf[O1], ArgOf[O2], ArgOf[O3], ArgOf[O4], ArgOf[O5]) => (Scalar[R], Scalar[R])
): (Expr[R], Expr[R]) =
  val o = Mapped.several[R](List(x1, x2, x3, x4, x5), 2, p => { val r = formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]], p(2).asInstanceOf[ArgOf[O3]], p(3).asInstanceOf[ArgOf[O4]], p(4).asInstanceOf[ArgOf[O5]]); List(r._1, r._2) })
  (o(0), o(1))

/** A `map2` of 6 operands; see the one-operand `map2`. */
def map2[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], O3 <: Expr[?] | Blocked[?], O4 <: Expr[?] | Blocked[?], O5 <: Expr[?] | Blocked[?], O6 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2, x3: O3, x4: O4, x5: O5, x6: O6)(
    formula: (ArgOf[O1], ArgOf[O2], ArgOf[O3], ArgOf[O4], ArgOf[O5], ArgOf[O6]) => (Scalar[R], Scalar[R])
): (Expr[R], Expr[R]) =
  val o = Mapped.several[R](List(x1, x2, x3, x4, x5, x6), 2, p => { val r = formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]], p(2).asInstanceOf[ArgOf[O3]], p(3).asInstanceOf[ArgOf[O4]], p(4).asInstanceOf[ArgOf[O5]], p(5).asInstanceOf[ArgOf[O6]]); List(r._1, r._2) })
  (o(0), o(1))

/** A `map2` of 7 operands; see the one-operand `map2`. */
def map2[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], O3 <: Expr[?] | Blocked[?], O4 <: Expr[?] | Blocked[?], O5 <: Expr[?] | Blocked[?], O6 <: Expr[?] | Blocked[?], O7 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2, x3: O3, x4: O4, x5: O5, x6: O6, x7: O7)(
    formula: (ArgOf[O1], ArgOf[O2], ArgOf[O3], ArgOf[O4], ArgOf[O5], ArgOf[O6], ArgOf[O7]) => (Scalar[R], Scalar[R])
): (Expr[R], Expr[R]) =
  val o = Mapped.several[R](List(x1, x2, x3, x4, x5, x6, x7), 2, p => { val r = formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]], p(2).asInstanceOf[ArgOf[O3]], p(3).asInstanceOf[ArgOf[O4]], p(4).asInstanceOf[ArgOf[O5]], p(5).asInstanceOf[ArgOf[O6]], p(6).asInstanceOf[ArgOf[O7]]); List(r._1, r._2) })
  (o(0), o(1))

/** A `map2` of 8 operands; see the one-operand `map2`. */
def map2[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], O3 <: Expr[?] | Blocked[?], O4 <: Expr[?] | Blocked[?], O5 <: Expr[?] | Blocked[?], O6 <: Expr[?] | Blocked[?], O7 <: Expr[?] | Blocked[?], O8 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2, x3: O3, x4: O4, x5: O5, x6: O6, x7: O7, x8: O8)(
    formula: (ArgOf[O1], ArgOf[O2], ArgOf[O3], ArgOf[O4], ArgOf[O5], ArgOf[O6], ArgOf[O7], ArgOf[O8]) => (Scalar[R], Scalar[R])
): (Expr[R], Expr[R]) =
  val o = Mapped.several[R](List(x1, x2, x3, x4, x5, x6, x7, x8), 2, p => { val r = formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]], p(2).asInstanceOf[ArgOf[O3]], p(3).asInstanceOf[ArgOf[O4]], p(4).asInstanceOf[ArgOf[O5]], p(5).asInstanceOf[ArgOf[O6]], p(6).asInstanceOf[ArgOf[O7]], p(7).asInstanceOf[ArgOf[O8]]); List(r._1, r._2) })
  (o(0), o(1))

/** A `map2` of 9 operands; see the one-operand `map2`. */
def map2[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], O3 <: Expr[?] | Blocked[?], O4 <: Expr[?] | Blocked[?], O5 <: Expr[?] | Blocked[?], O6 <: Expr[?] | Blocked[?], O7 <: Expr[?] | Blocked[?], O8 <: Expr[?] | Blocked[?], O9 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2, x3: O3, x4: O4, x5: O5, x6: O6, x7: O7, x8: O8, x9: O9)(
    formula: (ArgOf[O1], ArgOf[O2], ArgOf[O3], ArgOf[O4], ArgOf[O5], ArgOf[O6], ArgOf[O7], ArgOf[O8], ArgOf[O9]) => (Scalar[R], Scalar[R])
): (Expr[R], Expr[R]) =
  val o = Mapped.several[R](List(x1, x2, x3, x4, x5, x6, x7, x8, x9), 2, p => { val r = formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]], p(2).asInstanceOf[ArgOf[O3]], p(3).asInstanceOf[ArgOf[O4]], p(4).asInstanceOf[ArgOf[O5]], p(5).asInstanceOf[ArgOf[O6]], p(6).asInstanceOf[ArgOf[O7]], p(7).asInstanceOf[ArgOf[O8]], p(8).asInstanceOf[ArgOf[O9]]); List(r._1, r._2) })
  (o(0), o(1))

/** A `map2` of 10 operands; see the one-operand `map2`. */
def map2[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], O3 <: Expr[?] | Blocked[?], O4 <: Expr[?] | Blocked[?], O5 <: Expr[?] | Blocked[?], O6 <: Expr[?] | Blocked[?], O7 <: Expr[?] | Blocked[?], O8 <: Expr[?] | Blocked[?], O9 <: Expr[?] | Blocked[?], O10 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2, x3: O3, x4: O4, x5: O5, x6: O6, x7: O7, x8: O8, x9: O9, x10: O10)(
    formula: (ArgOf[O1], ArgOf[O2], ArgOf[O3], ArgOf[O4], ArgOf[O5], ArgOf[O6], ArgOf[O7], ArgOf[O8], ArgOf[O9], ArgOf[O10]) => (Scalar[R], Scalar[R])
): (Expr[R], Expr[R]) =
  val o = Mapped.several[R](List(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10), 2, p => { val r = formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]], p(2).asInstanceOf[ArgOf[O3]], p(3).asInstanceOf[ArgOf[O4]], p(4).asInstanceOf[ArgOf[O5]], p(5).asInstanceOf[ArgOf[O6]], p(6).asInstanceOf[ArgOf[O7]], p(7).asInstanceOf[ArgOf[O8]], p(8).asInstanceOf[ArgOf[O9]], p(9).asInstanceOf[ArgOf[O10]]); List(r._1, r._2) })
  (o(0), o(1))

/** Like [[map2]], with 3 results; see the one-operand `map2`. */
def map3[O1 <: Expr[?] | Blocked[?], R](x1: O1)(
    formula: ArgOf[O1] => (Scalar[R], Scalar[R], Scalar[R])
): (Expr[R], Expr[R], Expr[R]) =
  val o = Mapped.several[R](List(x1), 3, p => { val r = formula(p(0).asInstanceOf[ArgOf[O1]]); List(r._1, r._2, r._3) })
  (o(0), o(1), o(2))

/** A `map3` of 2 operands; see the one-operand `map3`. */
def map3[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2)(
    formula: (ArgOf[O1], ArgOf[O2]) => (Scalar[R], Scalar[R], Scalar[R])
): (Expr[R], Expr[R], Expr[R]) =
  val o = Mapped.several[R](List(x1, x2), 3, p => { val r = formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]]); List(r._1, r._2, r._3) })
  (o(0), o(1), o(2))

/** A `map3` of 3 operands; see the one-operand `map3`. */
def map3[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], O3 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2, x3: O3)(
    formula: (ArgOf[O1], ArgOf[O2], ArgOf[O3]) => (Scalar[R], Scalar[R], Scalar[R])
): (Expr[R], Expr[R], Expr[R]) =
  val o = Mapped.several[R](List(x1, x2, x3), 3, p => { val r = formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]], p(2).asInstanceOf[ArgOf[O3]]); List(r._1, r._2, r._3) })
  (o(0), o(1), o(2))

/** A `map3` of 4 operands; see the one-operand `map3`. */
def map3[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], O3 <: Expr[?] | Blocked[?], O4 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2, x3: O3, x4: O4)(
    formula: (ArgOf[O1], ArgOf[O2], ArgOf[O3], ArgOf[O4]) => (Scalar[R], Scalar[R], Scalar[R])
): (Expr[R], Expr[R], Expr[R]) =
  val o = Mapped.several[R](List(x1, x2, x3, x4), 3, p => { val r = formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]], p(2).asInstanceOf[ArgOf[O3]], p(3).asInstanceOf[ArgOf[O4]]); List(r._1, r._2, r._3) })
  (o(0), o(1), o(2))

/** A `map3` of 5 operands; see the one-operand `map3`. */
def map3[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], O3 <: Expr[?] | Blocked[?], O4 <: Expr[?] | Blocked[?], O5 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2, x3: O3, x4: O4, x5: O5)(
    formula: (ArgOf[O1], ArgOf[O2], ArgOf[O3], ArgOf[O4], ArgOf[O5]) => (Scalar[R], Scalar[R], Scalar[R])
): (Expr[R], Expr[R], Expr[R]) =
  val o = Mapped.several[R](List(x1, x2, x3, x4, x5), 3, p => { val r = formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]], p(2).asInstanceOf[ArgOf[O3]], p(3).asInstanceOf[ArgOf[O4]], p(4).asInstanceOf[ArgOf[O5]]); List(r._1, r._2, r._3) })
  (o(0), o(1), o(2))

/** A `map3` of 6 operands; see the one-operand `map3`. */
def map3[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], O3 <: Expr[?] | Blocked[?], O4 <: Expr[?] | Blocked[?], O5 <: Expr[?] | Blocked[?], O6 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2, x3: O3, x4: O4, x5: O5, x6: O6)(
    formula: (ArgOf[O1], ArgOf[O2], ArgOf[O3], ArgOf[O4], ArgOf[O5], ArgOf[O6]) => (Scalar[R], Scalar[R], Scalar[R])
): (Expr[R], Expr[R], Expr[R]) =
  val o = Mapped.several[R](List(x1, x2, x3, x4, x5, x6), 3, p => { val r = formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]], p(2).asInstanceOf[ArgOf[O3]], p(3).asInstanceOf[ArgOf[O4]], p(4).asInstanceOf[ArgOf[O5]], p(5).asInstanceOf[ArgOf[O6]]); List(r._1, r._2, r._3) })
  (o(0), o(1), o(2))

/** A `map3` of 7 operands; see the one-operand `map3`. */
def map3[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], O3 <: Expr[?] | Blocked[?], O4 <: Expr[?] | Blocked[?], O5 <: Expr[?] | Blocked[?], O6 <: Expr[?] | Blocked[?], O7 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2, x3: O3, x4: O4, x5: O5, x6: O6, x7: O7)(
    formula: (ArgOf[O1], ArgOf[O2], ArgOf[O3], ArgOf[O4], ArgOf[O5], ArgOf[O6], ArgOf[O7]) => (Scalar[R], Scalar[R], Scalar[R])
): (Expr[R], Expr[R], Expr[R]) =
  val o = Mapped.several[R](List(x1, x2, x3, x4, x5, x6, x7), 3, p => { val r = formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]], p(2).asInstanceOf[ArgOf[O3]], p(3).asInstanceOf[ArgOf[O4]], p(4).asInstanceOf[ArgOf[O5]], p(5).asInstanceOf[ArgOf[O6]], p(6).asInstanceOf[ArgOf[O7]]); List(r._1, r._2, r._3) })
  (o(0), o(1), o(2))

/** A `map3` of 8 operands; see the one-operand `map3`. */
def map3[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], O3 <: Expr[?] | Blocked[?], O4 <: Expr[?] | Blocked[?], O5 <: Expr[?] | Blocked[?], O6 <: Expr[?] | Blocked[?], O7 <: Expr[?] | Blocked[?], O8 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2, x3: O3, x4: O4, x5: O5, x6: O6, x7: O7, x8: O8)(
    formula: (ArgOf[O1], ArgOf[O2], ArgOf[O3], ArgOf[O4], ArgOf[O5], ArgOf[O6], ArgOf[O7], ArgOf[O8]) => (Scalar[R], Scalar[R], Scalar[R])
): (Expr[R], Expr[R], Expr[R]) =
  val o = Mapped.several[R](List(x1, x2, x3, x4, x5, x6, x7, x8), 3, p => { val r = formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]], p(2).asInstanceOf[ArgOf[O3]], p(3).asInstanceOf[ArgOf[O4]], p(4).asInstanceOf[ArgOf[O5]], p(5).asInstanceOf[ArgOf[O6]], p(6).asInstanceOf[ArgOf[O7]], p(7).asInstanceOf[ArgOf[O8]]); List(r._1, r._2, r._3) })
  (o(0), o(1), o(2))

/** A `map3` of 9 operands; see the one-operand `map3`. */
def map3[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], O3 <: Expr[?] | Blocked[?], O4 <: Expr[?] | Blocked[?], O5 <: Expr[?] | Blocked[?], O6 <: Expr[?] | Blocked[?], O7 <: Expr[?] | Blocked[?], O8 <: Expr[?] | Blocked[?], O9 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2, x3: O3, x4: O4, x5: O5, x6: O6, x7: O7, x8: O8, x9: O9)(
    formula: (ArgOf[O1], ArgOf[O2], ArgOf[O3], ArgOf[O4], ArgOf[O5], ArgOf[O6], ArgOf[O7], ArgOf[O8], ArgOf[O9]) => (Scalar[R], Scalar[R], Scalar[R])
): (Expr[R], Expr[R], Expr[R]) =
  val o = Mapped.several[R](List(x1, x2, x3, x4, x5, x6, x7, x8, x9), 3, p => { val r = formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]], p(2).asInstanceOf[ArgOf[O3]], p(3).asInstanceOf[ArgOf[O4]], p(4).asInstanceOf[ArgOf[O5]], p(5).asInstanceOf[ArgOf[O6]], p(6).asInstanceOf[ArgOf[O7]], p(7).asInstanceOf[ArgOf[O8]], p(8).asInstanceOf[ArgOf[O9]]); List(r._1, r._2, r._3) })
  (o(0), o(1), o(2))

/** A `map3` of 10 operands; see the one-operand `map3`. */
def map3[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], O3 <: Expr[?] | Blocked[?], O4 <: Expr[?] | Blocked[?], O5 <: Expr[?] | Blocked[?], O6 <: Expr[?] | Blocked[?], O7 <: Expr[?] | Blocked[?], O8 <: Expr[?] | Blocked[?], O9 <: Expr[?] | Blocked[?], O10 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2, x3: O3, x4: O4, x5: O5, x6: O6, x7: O7, x8: O8, x9: O9, x10: O10)(
    formula: (ArgOf[O1], ArgOf[O2], ArgOf[O3], ArgOf[O4], ArgOf[O5], ArgOf[O6], ArgOf[O7], ArgOf[O8], ArgOf[O9], ArgOf[O10]) => (Scalar[R], Scalar[R], Scalar[R])
): (Expr[R], Expr[R], Expr[R]) =
  val o = Mapped.several[R](List(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10), 3, p => { val r = formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]], p(2).asInstanceOf[ArgOf[O3]], p(3).asInstanceOf[ArgOf[O4]], p(4).asInstanceOf[ArgOf[O5]], p(5).asInstanceOf[ArgOf[O6]], p(6).asInstanceOf[ArgOf[O7]], p(7).asInstanceOf[ArgOf[O8]], p(8).asInstanceOf[ArgOf[O9]], p(9).asInstanceOf[ArgOf[O10]]); List(r._1, r._2, r._3) })
  (o(0), o(1), o(2))

/** Like [[map2]], with 4 results; see the one-operand `map2`. */
def map4[O1 <: Expr[?] | Blocked[?], R](x1: O1)(
    formula: ArgOf[O1] => (Scalar[R], Scalar[R], Scalar[R], Scalar[R])
): (Expr[R], Expr[R], Expr[R], Expr[R]) =
  val o = Mapped.several[R](List(x1), 4, p => { val r = formula(p(0).asInstanceOf[ArgOf[O1]]); List(r._1, r._2, r._3, r._4) })
  (o(0), o(1), o(2), o(3))

/** A `map4` of 2 operands; see the one-operand `map4`. */
def map4[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2)(
    formula: (ArgOf[O1], ArgOf[O2]) => (Scalar[R], Scalar[R], Scalar[R], Scalar[R])
): (Expr[R], Expr[R], Expr[R], Expr[R]) =
  val o = Mapped.several[R](List(x1, x2), 4, p => { val r = formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]]); List(r._1, r._2, r._3, r._4) })
  (o(0), o(1), o(2), o(3))

/** A `map4` of 3 operands; see the one-operand `map4`. */
def map4[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], O3 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2, x3: O3)(
    formula: (ArgOf[O1], ArgOf[O2], ArgOf[O3]) => (Scalar[R], Scalar[R], Scalar[R], Scalar[R])
): (Expr[R], Expr[R], Expr[R], Expr[R]) =
  val o = Mapped.several[R](List(x1, x2, x3), 4, p => { val r = formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]], p(2).asInstanceOf[ArgOf[O3]]); List(r._1, r._2, r._3, r._4) })
  (o(0), o(1), o(2), o(3))

/** A `map4` of 4 operands; see the one-operand `map4`. */
def map4[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], O3 <: Expr[?] | Blocked[?], O4 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2, x3: O3, x4: O4)(
    formula: (ArgOf[O1], ArgOf[O2], ArgOf[O3], ArgOf[O4]) => (Scalar[R], Scalar[R], Scalar[R], Scalar[R])
): (Expr[R], Expr[R], Expr[R], Expr[R]) =
  val o = Mapped.several[R](List(x1, x2, x3, x4), 4, p => { val r = formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]], p(2).asInstanceOf[ArgOf[O3]], p(3).asInstanceOf[ArgOf[O4]]); List(r._1, r._2, r._3, r._4) })
  (o(0), o(1), o(2), o(3))

/** A `map4` of 5 operands; see the one-operand `map4`. */
def map4[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], O3 <: Expr[?] | Blocked[?], O4 <: Expr[?] | Blocked[?], O5 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2, x3: O3, x4: O4, x5: O5)(
    formula: (ArgOf[O1], ArgOf[O2], ArgOf[O3], ArgOf[O4], ArgOf[O5]) => (Scalar[R], Scalar[R], Scalar[R], Scalar[R])
): (Expr[R], Expr[R], Expr[R], Expr[R]) =
  val o = Mapped.several[R](List(x1, x2, x3, x4, x5), 4, p => { val r = formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]], p(2).asInstanceOf[ArgOf[O3]], p(3).asInstanceOf[ArgOf[O4]], p(4).asInstanceOf[ArgOf[O5]]); List(r._1, r._2, r._3, r._4) })
  (o(0), o(1), o(2), o(3))

/** A `map4` of 6 operands; see the one-operand `map4`. */
def map4[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], O3 <: Expr[?] | Blocked[?], O4 <: Expr[?] | Blocked[?], O5 <: Expr[?] | Blocked[?], O6 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2, x3: O3, x4: O4, x5: O5, x6: O6)(
    formula: (ArgOf[O1], ArgOf[O2], ArgOf[O3], ArgOf[O4], ArgOf[O5], ArgOf[O6]) => (Scalar[R], Scalar[R], Scalar[R], Scalar[R])
): (Expr[R], Expr[R], Expr[R], Expr[R]) =
  val o = Mapped.several[R](List(x1, x2, x3, x4, x5, x6), 4, p => { val r = formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]], p(2).asInstanceOf[ArgOf[O3]], p(3).asInstanceOf[ArgOf[O4]], p(4).asInstanceOf[ArgOf[O5]], p(5).asInstanceOf[ArgOf[O6]]); List(r._1, r._2, r._3, r._4) })
  (o(0), o(1), o(2), o(3))

/** A `map4` of 7 operands; see the one-operand `map4`. */
def map4[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], O3 <: Expr[?] | Blocked[?], O4 <: Expr[?] | Blocked[?], O5 <: Expr[?] | Blocked[?], O6 <: Expr[?] | Blocked[?], O7 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2, x3: O3, x4: O4, x5: O5, x6: O6, x7: O7)(
    formula: (ArgOf[O1], ArgOf[O2], ArgOf[O3], ArgOf[O4], ArgOf[O5], ArgOf[O6], ArgOf[O7]) => (Scalar[R], Scalar[R], Scalar[R], Scalar[R])
): (Expr[R], Expr[R], Expr[R], Expr[R]) =
  val o = Mapped.several[R](List(x1, x2, x3, x4, x5, x6, x7), 4, p => { val r = formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]], p(2).asInstanceOf[ArgOf[O3]], p(3).asInstanceOf[ArgOf[O4]], p(4).asInstanceOf[ArgOf[O5]], p(5).asInstanceOf[ArgOf[O6]], p(6).asInstanceOf[ArgOf[O7]]); List(r._1, r._2, r._3, r._4) })
  (o(0), o(1), o(2), o(3))

/** A `map4` of 8 operands; see the one-operand `map4`. */
def map4[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], O3 <: Expr[?] | Blocked[?], O4 <: Expr[?] | Blocked[?], O5 <: Expr[?] | Blocked[?], O6 <: Expr[?] | Blocked[?], O7 <: Expr[?] | Blocked[?], O8 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2, x3: O3, x4: O4, x5: O5, x6: O6, x7: O7, x8: O8)(
    formula: (ArgOf[O1], ArgOf[O2], ArgOf[O3], ArgOf[O4], ArgOf[O5], ArgOf[O6], ArgOf[O7], ArgOf[O8]) => (Scalar[R], Scalar[R], Scalar[R], Scalar[R])
): (Expr[R], Expr[R], Expr[R], Expr[R]) =
  val o = Mapped.several[R](List(x1, x2, x3, x4, x5, x6, x7, x8), 4, p => { val r = formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]], p(2).asInstanceOf[ArgOf[O3]], p(3).asInstanceOf[ArgOf[O4]], p(4).asInstanceOf[ArgOf[O5]], p(5).asInstanceOf[ArgOf[O6]], p(6).asInstanceOf[ArgOf[O7]], p(7).asInstanceOf[ArgOf[O8]]); List(r._1, r._2, r._3, r._4) })
  (o(0), o(1), o(2), o(3))

/** A `map4` of 9 operands; see the one-operand `map4`. */
def map4[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], O3 <: Expr[?] | Blocked[?], O4 <: Expr[?] | Blocked[?], O5 <: Expr[?] | Blocked[?], O6 <: Expr[?] | Blocked[?], O7 <: Expr[?] | Blocked[?], O8 <: Expr[?] | Blocked[?], O9 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2, x3: O3, x4: O4, x5: O5, x6: O6, x7: O7, x8: O8, x9: O9)(
    formula: (ArgOf[O1], ArgOf[O2], ArgOf[O3], ArgOf[O4], ArgOf[O5], ArgOf[O6], ArgOf[O7], ArgOf[O8], ArgOf[O9]) => (Scalar[R], Scalar[R], Scalar[R], Scalar[R])
): (Expr[R], Expr[R], Expr[R], Expr[R]) =
  val o = Mapped.several[R](List(x1, x2, x3, x4, x5, x6, x7, x8, x9), 4, p => { val r = formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]], p(2).asInstanceOf[ArgOf[O3]], p(3).asInstanceOf[ArgOf[O4]], p(4).asInstanceOf[ArgOf[O5]], p(5).asInstanceOf[ArgOf[O6]], p(6).asInstanceOf[ArgOf[O7]], p(7).asInstanceOf[ArgOf[O8]], p(8).asInstanceOf[ArgOf[O9]]); List(r._1, r._2, r._3, r._4) })
  (o(0), o(1), o(2), o(3))

/** A `map4` of 10 operands; see the one-operand `map4`. */
def map4[O1 <: Expr[?] | Blocked[?], O2 <: Expr[?] | Blocked[?], O3 <: Expr[?] | Blocked[?], O4 <: Expr[?] | Blocked[?], O5 <: Expr[?] | Blocked[?], O6 <: Expr[?] | Blocked[?], O7 <: Expr[?] | Blocked[?], O8 <: Expr[?] | Blocked[?], O9 <: Expr[?] | Blocked[?], O10 <: Expr[?] | Blocked[?], R](x1: O1, x2: O2, x3: O3, x4: O4, x5: O5, x6: O6, x7: O7, x8: O8, x9: O9, x10: O10)(
    formula: (ArgOf[O1], ArgOf[O2], ArgOf[O3], ArgOf[O4], ArgOf[O5], ArgOf[O6], ArgOf[O7], ArgOf[O8], ArgOf[O9], ArgOf[O10]) => (Scalar[R], Scalar[R], Scalar[R], Scalar[R])
): (Expr[R], Expr[R], Expr[R], Expr[R]) =
  val o = Mapped.several[R](List(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10), 4, p => { val r = formula(p(0).asInstanceOf[ArgOf[O1]], p(1).asInstanceOf[ArgOf[O2]], p(2).asInstanceOf[ArgOf[O3]], p(3).asInstanceOf[ArgOf[O4]], p(4).asInstanceOf[ArgOf[O5]], p(5).asInstanceOf[ArgOf[O6]], p(6).asInstanceOf[ArgOf[O7]], p(7).asInstanceOf[ArgOf[O8]], p(8).asInstanceOf[ArgOf[O9]], p(9).asInstanceOf[ArgOf[O10]]); List(r._1, r._2, r._3, r._4) })
  (o(0), o(1), o(2), o(3))
