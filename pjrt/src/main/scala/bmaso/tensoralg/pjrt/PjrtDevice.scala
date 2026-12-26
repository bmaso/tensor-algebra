package bmaso.tensoralg.pjrt

/** One of a PJRT plugin's devices, as [[PjrtExecutor.devices]] lists them, for choosing the
  * one an executor runs on.
  *
  * @param id       the device's id, unique within its plugin's client
  * @param kind     the plugin's name for the kind of device: `cpu`, `NVIDIA L4`, `TPU v5 lite`, …
  * @param platform the plugin's platform: `cpu`, `cuda`, `tpu`, …
  */
final case class PjrtDevice(id: Int, kind: String, platform: String):

  override def toString: String = s"device $id ($kind)"

end PjrtDevice

object PjrtDevice:

  /** Chooses the device with id `id`. */
  def withId(id: Int): PjrtDevice => Boolean = _.id == id

  /** Chooses a device whose kind contains `text`, in any case: `ofKind("L4")`. */
  def ofKind(text: String): PjrtDevice => Boolean = _.kind.toLowerCase.contains(text.toLowerCase)

end PjrtDevice
