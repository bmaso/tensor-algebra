package bmaso.tensoralg.examples.harness

/** Just enough JSON for the harness's files: writing objects, arrays, strings, numbers,
  * booleans and nulls, and reading back flat objects, whose values are strings, numbers,
  * booleans or nulls.
  *
  * {{{
  * FlatJson.render(Obj("name" -> "linux-cpu", "cores" -> 16, "runs" -> List(Obj("ms" -> 13.6))))
  * // {"name": "linux-cpu", "cores": 16, "runs": [{"ms": 13.6}]}
  * }}}
  */
object FlatJson:

  /** A JSON object, its fields in order. Values are strings, `Int`s, `Long`s, `Double`s,
    * booleans, `None` or `null` (written as null), `Some` of a value, other `Obj`s, or
    * `List`s of values. */
  final case class Obj(fields: (String, Any)*)

  /** `value` as JSON, on one line. */
  def render(value: Any): String = value match
    case null | None        => "null"
    case Some(v)            => render(v)
    case s: String          => quote(s)
    case b: Boolean         => b.toString
    case i: Int             => i.toString
    case l: Long            => l.toString
    case d: Double          => if d.isNaN || d.isInfinite then "null" else BigDecimal(d).bigDecimal.stripTrailingZeros.toPlainString
    case o: Obj             => o.fields.map((k, v) => s"${quote(k)}: ${render(v)}").mkString("{", ", ", "}")
    case xs: List[?]        => xs.map(render).mkString("[", ", ", "]")
    case other              => throw new IllegalArgumentException(s"FlatJson can't write $other")

  /** `value` as JSON, an object's fields on lines of their own, for files people read. */
  def pretty(value: Any, indent: String = ""): String = value match
    case o: Obj if o.fields.nonEmpty =>
      val inner = indent + "  "
      o.fields.map((k, v) => s"$inner${quote(k)}: ${pretty(v, inner)}").mkString("{\n", ",\n", s"\n$indent}")
    case xs: List[?] if xs.nonEmpty =>
      val inner = indent + "  "
      xs.map(x => inner + pretty(x, inner)).mkString("[\n", ",\n", s"\n$indent]")
    case other => render(other)

  private def quote(s: String): String =
    val b = new StringBuilder("\"")
    s.foreach {
      case '"'  => b ++= "\\\""
      case '\\' => b ++= "\\\\"
      case '\n' => b ++= "\\n"
      case '\r' => b ++= "\\r"
      case '\t' => b ++= "\\t"
      case c if c < ' ' => b ++= f"\\u${c.toInt}%04x"
      case c    => b += c
    }
    b += '"'
    b.toString

  /** The fields of a flat JSON object: each value as a string (a string's contents, a
    * number's digits, `true`, `false`), or `None` for null.
    * @throws IllegalArgumentException if `text` isn't a flat object
    */
  def read(text: String): Map[String, Option[String]] =
    var i = 0
    def fail(what: String): Nothing = throw new IllegalArgumentException(s"FlatJson: $what at offset $i")
    def skip(): Unit = while i < text.length && text(i).isWhitespace do i += 1
    def expect(c: Char): Unit =
      skip()
      if i >= text.length || text(i) != c then fail(s"expected '$c'")
      i += 1
    def string(): String =
      expect('"')
      val b = new StringBuilder
      while i < text.length && text(i) != '"' do
        if text(i) == '\\' then
          i += 1
          if i >= text.length then fail("unfinished escape")
          text(i) match
            case 'n' => b += '\n'
            case 'r' => b += '\r'
            case 't' => b += '\t'
            case 'u' =>
              if i + 4 >= text.length then fail("unfinished \\u escape")
              b += Integer.parseInt(text.substring(i + 1, i + 5), 16).toChar
              i += 4
            case c => b += c
        else b += text(i)
        i += 1
      if i >= text.length then fail("unfinished string")
      i += 1
      b.toString
    def value(): Option[String] =
      skip()
      if i < text.length && text(i) == '"' then Some(string())
      else
        val start = i
        while i < text.length && !",}".contains(text(i)) && !text(i).isWhitespace do i += 1
        text.substring(start, i) match
          case "null"                                      => None
          case "true" | "false"                            => Some(text.substring(start, i))
          case n if n.nonEmpty && n.toDoubleOption.isDefined => Some(n)
          case _                                           => fail("expected a flat value")
    expect('{')
    val fields = Map.newBuilder[String, Option[String]]
    skip()
    if i < text.length && text(i) == '}' then i += 1
    else
      var more = true
      while more do
        val k = string()
        expect(':')
        fields += k -> value()
        skip()
        if i < text.length && text(i) == ',' then i += 1
        else
          expect('}')
          more = false
    fields.result()

end FlatJson
