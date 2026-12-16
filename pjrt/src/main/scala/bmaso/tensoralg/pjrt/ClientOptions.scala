package bmaso.tensoralg.pjrt

import java.lang.foreign.{Arena, MemorySegment}
import java.lang.foreign.ValueLayout.{ADDRESS, JAVA_BOOLEAN, JAVA_FLOAT, JAVA_INT, JAVA_LONG}
import java.nio.charset.StandardCharsets.UTF_8

import Layout.*

/** The value of one of a client's creation options. */
private[pjrt] enum OptionValue:
  case Text(value: String)
  case Integer(value: Long)
  case Decimal(value: Float)
  case Flag(value: Boolean)

/** Options passed to a plugin when a client is created: platform-specific settings such as the
  * CUDA plugin's `preallocate`, named as the plugin expects them.
  *
  * They come from the `TENSORALG_PJRT_CREATE_OPTIONS` environment variable, as comma-separated
  * `name=value` pairs: `preallocate=false,memory_fraction=0.5`. A value is typed by how it
  * looks: `true` or `false` is a boolean, a whole number an integer, a number with a point or
  * an exponent a float, and anything else a string. With the variable unset, a client gets no
  * options at all, which is what the CPU plugin expects.
  */
private[pjrt] object ClientOptions:

  /** The environment variable holding the options. */
  val EnvironmentVariable = "TENSORALG_PJRT_CREATE_OPTIONS"

  /** The options in `text`, or a message saying what's wrong with them. */
  def parse(text: String): Either[String, List[(String, OptionValue)]] =
    val pairs = text.split(",").toList.map(_.trim).filter(_.nonEmpty)
    val parsed = pairs.map { pair =>
      pair.split("=", 2) match
        case Array(name, value) if name.trim.nonEmpty => Right(name.trim -> typed(value.trim))
        case _ => Left(s"$EnvironmentVariable should be name=value pairs separated by commas, but has \"$pair\"")
    }
    parsed.collectFirst { case Left(problem) => problem }.toLeft(parsed.collect { case Right(option) => option })
      .flatMap { options =>
        options.groupBy(_._1).collectFirst { case (name, xs) if xs.size > 1 => name }
          .map(name => s"$EnvironmentVariable gives the option \"$name\" more than once").toLeft(options)
      }

  private def typed(value: String): OptionValue =
    value match
      case "true"                                                  => OptionValue.Flag(true)
      case "false"                                                 => OptionValue.Flag(false)
      case v if v.toLongOption.isDefined                           => OptionValue.Integer(v.toLong)
      case v if v.toFloatOption.isDefined && v.exists(".eE".contains(_)) => OptionValue.Decimal(v.toFloat)
      case v                                                       => OptionValue.Text(v)

  /** The options in the environment variable: none if it isn't set.
    * @throws IllegalArgumentException if the variable's value is malformed
    */
  def fromEnvironment: List[(String, OptionValue)] =
    sys.env.get(EnvironmentVariable).fold(List.empty[(String, OptionValue)]) { text =>
      parse(text).fold(problem => throw new IllegalArgumentException(problem), identity)
    }

  /** `options` as an array of `PJRT_NamedValue` structs in `arena`, for `PJRT_Client_Create`.
    * The names and strings are copied into `arena` too. */
  def namedValues(arena: Arena, options: List[(String, OptionValue)]): MemorySegment =
    if options.isEmpty then MemorySegment.NULL
    else
      val array = arena.allocate(PJRT_NamedValue_SIZE * options.size, 8L)
      options.zipWithIndex.foreach { case ((name, value), k) =>
        val v     = array.asSlice(k * PJRT_NamedValue_SIZE, PJRT_NamedValue_SIZE)
        val bytes = name.getBytes(UTF_8)
        v.set(JAVA_LONG, 0L, PJRT_NamedValue_SIZE)
        v.set(ADDRESS, PJRT_NamedValue_name, arena.allocateFrom(name, UTF_8))
        v.set(JAVA_LONG, PJRT_NamedValue_name_size, bytes.length.toLong)
        value match
          case OptionValue.Text(s) =>
            v.set(JAVA_INT, PJRT_NamedValue_type, PJRT_NamedValue_kString)
            v.set(ADDRESS, PJRT_NamedValue_string_value, arena.allocateFrom(s, UTF_8))
            v.set(JAVA_LONG, PJRT_NamedValue_value_size, s.getBytes(UTF_8).length.toLong)
          case OptionValue.Integer(n) =>
            v.set(JAVA_INT, PJRT_NamedValue_type, PJRT_NamedValue_kInt64)
            v.set(JAVA_LONG, PJRT_NamedValue_int64_value, n)
            v.set(JAVA_LONG, PJRT_NamedValue_value_size, 1L)
          case OptionValue.Decimal(f) =>
            v.set(JAVA_INT, PJRT_NamedValue_type, PJRT_NamedValue_kFloat)
            v.set(JAVA_FLOAT, PJRT_NamedValue_float_value, f)
            v.set(JAVA_LONG, PJRT_NamedValue_value_size, 1L)
          case OptionValue.Flag(b) =>
            v.set(JAVA_INT, PJRT_NamedValue_type, PJRT_NamedValue_kBool)
            v.set(JAVA_BOOLEAN, PJRT_NamedValue_bool_value, b)
            v.set(JAVA_LONG, PJRT_NamedValue_value_size, 1L)
      }
      array

end ClientOptions
