package bmaso.tensoralg.pjrt

import java.nio.file.Path

import cats.effect.{Resource, Sync}

/** A loaded PJRT plugin: the library that implements PJRT for one kind of hardware. */
private[pjrt] final class Plugin private (private[pjrt] val api: Api):

  /** The plugin library's path. */
  def path: Path = api.path

  /** The PJRT C API version the plugin implements. */
  def version: ApiVersion = api.version

  /** A new client of this plugin, created with `options` (see `ClientOptions`). */
  def client[F[_]: Sync](options: List[(String, OptionValue)] = Nil): Resource[F, Client] = Client.create(api, options)

end Plugin

private[pjrt] object Plugin:

  /** The environment variable holding the path of the plugin library to use. */
  val EnvironmentVariable = "TENSORALG_PJRT_PLUGIN"

  /** The plugin library at `path`, loaded and checked.
    *
    * The library is loaded once per path, and stays loaded until the JVM exits even after this
    * is released: a plugin runs threads of its own, which unloading it would pull out from under.
    *
    * @throws IllegalArgumentException if there is no plugin at `path`, it has a different major
    *   version of the PJRT C API, or it lacks a function the bindings call
    */
  def load[F[_]](path: Path)(using F: Sync[F]): Resource[F, Plugin] =
    Resource.eval(F.blocking(new Plugin(Api.load(path))))

  /** The plugin named by the `TENSORALG_PJRT_PLUGIN` environment variable.
    *
    * @throws IllegalStateException if the variable isn't set
    */
  def fromEnvironment[F[_]](using F: Sync[F]): Resource[F, Plugin] =
    Resource.eval(F.delay(pathFrom(sys.env.get(EnvironmentVariable)))).flatMap(path => load[F](path))

  /** The plugin path in `value`, the environment variable's value if it is set. */
  def pathFrom(value: Option[String]): Path =
    value.map(_.trim).filter(_.nonEmpty) match
      case Some(path) => Path.of(path)
      case None =>
        throw IllegalStateException(s"$EnvironmentVariable is not set: set it to the path of a PJRT plugin library")

end Plugin
