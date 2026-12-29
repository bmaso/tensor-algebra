package bmaso.tensoralg

/** Writes a formula the way it is written in code: `a * 2.0 - b + c * 0.25`, with the
  * operands named `a`, `b`, `c`, … in order, infix operators at Scala's precedence with only
  * the parentheses needed, and the other operations in method form (`a.sqrt`, `a.min(b)`,
  * `p.select(x, y)`, `a.cast[f32]`). A node used more than once, other than a parameter or a
  * literal, is written once as a `let`: `let s1 = a - b; s1 * s1`. */
private[tensoralg] object ScalarPrinter:

  // Scala's operator precedence, by an operator's first character, lowest first; method calls
  // and prefix operators bind tighter than any infix operator.
  private val OrLevel     = 1 // |
  private val XorLevel    = 2 // ^
  private val AndLevel    = 3 // &
  private val EqualLevel  = 4 // = !
  private val OrderLevel  = 5 // < >
  private val AddLevel    = 6 // + -
  private val MulLevel    = 7 // * / %
  private val PrefixLevel = 8 // -x, !x
  private val AtomLevel   = 9 // names, literals, method calls

  /** The usual name of the `k`-th parameter: `a`, `b`, `c`, … */
  def letter(k: Int): String = ('a' + k).toChar.toString

  /** @param paramName the name each parameter index is written as */
  def render(formula: Scalar[?], paramName: Int => String = letter): String =
    renderAll(List((formula, "")), paramName)

  /** Several formulas, each after its label and a colon (or alone, for an empty label), with
    * the nodes they share, within one or between them, named once by `let`s before them all. */
  def renderAll(formulas: List[(Scalar[?], String)], paramName: Int => String = letter): String =
    val roots = formulas.map(_._1)
    val nodes = ScalarNodes.inOrderAll(roots)
    val uses  = new java.util.IdentityHashMap[Scalar[?], Integer]()
    def use(k: Scalar[?]): Unit = uses.put(k, Integer.valueOf(Option(uses.get(k)).fold(0)(_.intValue) + 1))
    nodes.foreach(_.kids.foreach(use))
    roots.foreach(use)
    def shared(s: Scalar[?]): Boolean =
      Option(uses.get(s)).exists(_.intValue > 1) && !roots.exists(_ eq s) && !s.isInstanceOf[ScalarParam[?]] &&
        !s.isInstanceOf[ScalarLiteral[?]] && !s.isInstanceOf[ScalarPosition]
    val names = new java.util.IdentityHashMap[Scalar[?], String]()
    val lets  = scala.collection.mutable.ArrayBuffer.empty[String]
    nodes.foreach { s =>
      if shared(s) then
        val name = s"s${lets.size + 1}"
        lets += s"let $name = ${expression(s, names, paramName)._1}"
        names.put(s, name)
    }
    val results = formulas.map { (f, label) =>
      val text = expression(f, names, paramName)._1
      if label.isEmpty then text else s"$label: $text"
    }
    (lets ++ results).mkString("; ")

  /** `s` written out, with its precedence level, using the names of shared nodes. */
  private def expression(
      s: Scalar[?], names: java.util.IdentityHashMap[Scalar[?], String], paramName: Int => String
  ): (String, Int) =
    def sub(t: Scalar[?]): (String, Int) =
      Option(names.get(t)).fold(expression(t, names, paramName))(n => (n, AtomLevel))
    def atLeast(t: Scalar[?], level: Int): String =
      val (text, l) = sub(t)
      if l >= level then text else s"($text)"
    def receiver(t: Scalar[?]): String = atLeast(t, AtomLevel)
    def infix(level: Int, op: String, a: Scalar[?], b: Scalar[?]): (String, Int) =
      // left-associative: an equal level on the right needs parentheses, as `a - (b - c)`
      (s"${atLeast(a, level)} $op ${atLeast(b, level + 1)}", level)

    s match
      case p: ScalarParam[?]    => (paramName(p.index), AtomLevel)
      case p: ScalarPosition    => (s"position(${p.dim.name})", AtomLevel)
      case l: ScalarLiteral[?] => literal(l.value)
      case u: ScalarUnary[?] =>
        u.op match
          case UnaryOp.Neg | UnaryOp.Not => (s"${u.op.name}${atLeast(u.a, AtomLevel)}", PrefixLevel)
          case other                     => (s"${receiver(u.a)}.${other.name}", AtomLevel)
      case b: ScalarBinary[?] =>
        b.op match
          case BinaryOp.Add | BinaryOp.Sub                => infix(AddLevel, b.op.name, b.a, b.b)
          case BinaryOp.Mul | BinaryOp.Div | BinaryOp.Rem => infix(MulLevel, b.op.name, b.a, b.b)
          case BinaryOp.And                               => infix(AndLevel, b.op.name, b.a, b.b)
          case BinaryOp.Or                                => infix(OrLevel, b.op.name, b.a, b.b)
          case BinaryOp.Xor                               => infix(XorLevel, b.op.name, b.a, b.b)
          case BinaryOp.Min | BinaryOp.Max | BinaryOp.Pow =>
            (s"${receiver(b.a)}.${b.op.name}(${sub(b.b)._1})", AtomLevel)
      case c: ScalarCompare[?] =>
        val (op, level) = c.op match
          case Comparison.Eq => ("===", EqualLevel)
          case Comparison.Ne => ("=!=", EqualLevel)
          case Comparison.Lt => ("<", OrderLevel)
          case Comparison.Le => ("<=", OrderLevel)
          case Comparison.Gt => (">", OrderLevel)
          case Comparison.Ge => (">=", OrderLevel)
        infix(level, op, c.a, c.b)
      case sel: ScalarSelect[?] =>
        (s"${receiver(sel.p)}.select(${sub(sel.onTrue)._1}, ${sub(sel.onFalse)._1})", AtomLevel)
      case c: ScalarCast[?] => (s"${receiver(c.a)}.cast[${c.elemType.name}]", AtomLevel)

  /** A literal as written in code; a negative number binds like a prefix operator. */
  private def literal(value: Any): (String, Int) =
    val text = value.toString
    if text.startsWith("-") then (text, PrefixLevel) else (text, AtomLevel)

end ScalarPrinter
