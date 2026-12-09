package bmaso.tensoralg

/** Throws `IllegalArgumentException(message)` unless `condition` holds.
  *
  * Used in place of Scala's `require`, which prefixes every message with
  * "requirement failed: ", so that all of the library's error messages are plain sentences.
  */
private[tensoralg] def checkArg(condition: Boolean, message: => String): Unit =
  if !condition then throw new IllegalArgumentException(message)
