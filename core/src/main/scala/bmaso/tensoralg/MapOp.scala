package bmaso.tensoralg

// `map`, with one overload for each number of operands from 1 to 10. Each operand has an
// element type of its own, and the formula's parameters have the operands' types.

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
  * @throws IllegalArgumentException if a plain value in the formula isn't valid for its type,
  *   or two operands that aren't scalar have different sizes along a dimension of known size
  *   (size variables are checked when the program is compiled)
  */
def map[A, R](x1: Expr[A])(
    formula: Scalar[A] => Scalar[R]
): Expr[R] =
  Mapped.build[R](List(x1), p => formula(p(0).asInstanceOf[Scalar[A]]))

/** A `map` of 2 operands; see the one-operand `map`. */
def map[A, B, R](x1: Expr[A], x2: Expr[B])(
    formula: (Scalar[A], Scalar[B]) => Scalar[R]
): Expr[R] =
  Mapped.build[R](List(x1, x2), p => formula(p(0).asInstanceOf[Scalar[A]], p(1).asInstanceOf[Scalar[B]]))

/** A `map` of 3 operands; see the one-operand `map`. */
def map[A, B, C, R](x1: Expr[A], x2: Expr[B], x3: Expr[C])(
    formula: (Scalar[A], Scalar[B], Scalar[C]) => Scalar[R]
): Expr[R] =
  Mapped.build[R](List(x1, x2, x3), p => formula(p(0).asInstanceOf[Scalar[A]], p(1).asInstanceOf[Scalar[B]], p(2).asInstanceOf[Scalar[C]]))

/** A `map` of 4 operands; see the one-operand `map`. */
def map[A, B, C, D, R](x1: Expr[A], x2: Expr[B], x3: Expr[C], x4: Expr[D])(
    formula: (Scalar[A], Scalar[B], Scalar[C], Scalar[D]) => Scalar[R]
): Expr[R] =
  Mapped.build[R](List(x1, x2, x3, x4), p => formula(p(0).asInstanceOf[Scalar[A]], p(1).asInstanceOf[Scalar[B]], p(2).asInstanceOf[Scalar[C]], p(3).asInstanceOf[Scalar[D]]))

/** A `map` of 5 operands; see the one-operand `map`. */
def map[A, B, C, D, E, R](x1: Expr[A], x2: Expr[B], x3: Expr[C], x4: Expr[D], x5: Expr[E])(
    formula: (Scalar[A], Scalar[B], Scalar[C], Scalar[D], Scalar[E]) => Scalar[R]
): Expr[R] =
  Mapped.build[R](List(x1, x2, x3, x4, x5), p => formula(p(0).asInstanceOf[Scalar[A]], p(1).asInstanceOf[Scalar[B]], p(2).asInstanceOf[Scalar[C]], p(3).asInstanceOf[Scalar[D]], p(4).asInstanceOf[Scalar[E]]))

/** A `map` of 6 operands; see the one-operand `map`. */
def map[A, B, C, D, E, F, R](x1: Expr[A], x2: Expr[B], x3: Expr[C], x4: Expr[D], x5: Expr[E], x6: Expr[F])(
    formula: (Scalar[A], Scalar[B], Scalar[C], Scalar[D], Scalar[E], Scalar[F]) => Scalar[R]
): Expr[R] =
  Mapped.build[R](List(x1, x2, x3, x4, x5, x6), p => formula(p(0).asInstanceOf[Scalar[A]], p(1).asInstanceOf[Scalar[B]], p(2).asInstanceOf[Scalar[C]], p(3).asInstanceOf[Scalar[D]], p(4).asInstanceOf[Scalar[E]], p(5).asInstanceOf[Scalar[F]]))

/** A `map` of 7 operands; see the one-operand `map`. */
def map[A, B, C, D, E, F, G, R](x1: Expr[A], x2: Expr[B], x3: Expr[C], x4: Expr[D], x5: Expr[E], x6: Expr[F], x7: Expr[G])(
    formula: (Scalar[A], Scalar[B], Scalar[C], Scalar[D], Scalar[E], Scalar[F], Scalar[G]) => Scalar[R]
): Expr[R] =
  Mapped.build[R](List(x1, x2, x3, x4, x5, x6, x7), p => formula(p(0).asInstanceOf[Scalar[A]], p(1).asInstanceOf[Scalar[B]], p(2).asInstanceOf[Scalar[C]], p(3).asInstanceOf[Scalar[D]], p(4).asInstanceOf[Scalar[E]], p(5).asInstanceOf[Scalar[F]], p(6).asInstanceOf[Scalar[G]]))

/** A `map` of 8 operands; see the one-operand `map`. */
def map[A, B, C, D, E, F, G, H, R](x1: Expr[A], x2: Expr[B], x3: Expr[C], x4: Expr[D], x5: Expr[E], x6: Expr[F], x7: Expr[G], x8: Expr[H])(
    formula: (Scalar[A], Scalar[B], Scalar[C], Scalar[D], Scalar[E], Scalar[F], Scalar[G], Scalar[H]) => Scalar[R]
): Expr[R] =
  Mapped.build[R](List(x1, x2, x3, x4, x5, x6, x7, x8), p => formula(p(0).asInstanceOf[Scalar[A]], p(1).asInstanceOf[Scalar[B]], p(2).asInstanceOf[Scalar[C]], p(3).asInstanceOf[Scalar[D]], p(4).asInstanceOf[Scalar[E]], p(5).asInstanceOf[Scalar[F]], p(6).asInstanceOf[Scalar[G]], p(7).asInstanceOf[Scalar[H]]))

/** A `map` of 9 operands; see the one-operand `map`. */
def map[A, B, C, D, E, F, G, H, I, R](x1: Expr[A], x2: Expr[B], x3: Expr[C], x4: Expr[D], x5: Expr[E], x6: Expr[F], x7: Expr[G], x8: Expr[H], x9: Expr[I])(
    formula: (Scalar[A], Scalar[B], Scalar[C], Scalar[D], Scalar[E], Scalar[F], Scalar[G], Scalar[H], Scalar[I]) => Scalar[R]
): Expr[R] =
  Mapped.build[R](List(x1, x2, x3, x4, x5, x6, x7, x8, x9), p => formula(p(0).asInstanceOf[Scalar[A]], p(1).asInstanceOf[Scalar[B]], p(2).asInstanceOf[Scalar[C]], p(3).asInstanceOf[Scalar[D]], p(4).asInstanceOf[Scalar[E]], p(5).asInstanceOf[Scalar[F]], p(6).asInstanceOf[Scalar[G]], p(7).asInstanceOf[Scalar[H]], p(8).asInstanceOf[Scalar[I]]))

/** A `map` of 10 operands; see the one-operand `map`. */
def map[A, B, C, D, E, F, G, H, I, J, R](x1: Expr[A], x2: Expr[B], x3: Expr[C], x4: Expr[D], x5: Expr[E], x6: Expr[F], x7: Expr[G], x8: Expr[H], x9: Expr[I], x10: Expr[J])(
    formula: (Scalar[A], Scalar[B], Scalar[C], Scalar[D], Scalar[E], Scalar[F], Scalar[G], Scalar[H], Scalar[I], Scalar[J]) => Scalar[R]
): Expr[R] =
  Mapped.build[R](List(x1, x2, x3, x4, x5, x6, x7, x8, x9, x10), p => formula(p(0).asInstanceOf[Scalar[A]], p(1).asInstanceOf[Scalar[B]], p(2).asInstanceOf[Scalar[C]], p(3).asInstanceOf[Scalar[D]], p(4).asInstanceOf[Scalar[E]], p(5).asInstanceOf[Scalar[F]], p(6).asInstanceOf[Scalar[G]], p(7).asInstanceOf[Scalar[H]], p(8).asInstanceOf[Scalar[I]], p(9).asInstanceOf[Scalar[J]]))
