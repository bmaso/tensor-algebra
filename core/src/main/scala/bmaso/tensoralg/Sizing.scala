package bmaso.tensoralg

/** Values for a program's size variables, used when compiling it:
  * `Sizing(H := 10_000, W := 10_000)`.
  *
  * Variables are identified by the [[Size]] object itself, not by name.
  */
final class Sizing private (val values: Map[Size, Long]):

  /** `Sizing(h = 100, w = 200)`, in name order. */
  override def toString: String =
    values.toList
      .sortBy(_._1.name)
      .map((s, v) => s"${s.name} = $v")
      .mkString("Sizing(", ", ", ")")

/** Making sizings: `Sizing(H := 100, W := 200)`, or [[empty]] for a program with no size
  * variables. */
object Sizing:

  /** No values: for programs without size variables. */
  val empty: Sizing = new Sizing(Map.empty)

  /** `Sizing(H := 100, W := 200)`.
    * @throws IllegalArgumentException if a value is less than 1, or a size is given twice
    */
  def apply(bindings: SizeBinding*): Sizing =
    bindings.foreach { b =>
      if b.value < 1 then
        throw new IllegalArgumentException(s"size ${b.size.name} must be >= 1, got ${b.value}")
    }
    bindings.groupBy(_.size).find(_._2.size > 1).foreach { (s, _) =>
      throw new IllegalArgumentException(s"size ${s.name} is given more than once")
    }
    new Sizing(bindings.map(b => b.size -> b.value).toMap)
