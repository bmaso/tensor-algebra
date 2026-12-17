package bmaso.tensoralg.examples.harness

import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Path}
import java.security.MessageDigest
import scala.util.Try

import FlatJson.Obj

/** What the harness records about the machine it runs on. Each field is `None` when it can't
  * be found out there.
  *
  * @param features the CPU's vector features that matter to XLA, such as `avx2` or `neon`
  */
final case class Environment(
    os: String,
    osVersion: String,
    arch: String,
    kernel: Option[String],
    distribution: Option[String],
    glibc: Option[String],
    cpu: Option[String],
    cores: Int,
    memoryBytes: Option[Long],
    features: List[String],
    jdk: String,
    plugin: Option[String],
    pluginSha256: Option[String],
    commit: String,
    host: String,
    gpu: Option[String] = None,
    cudaLibraries: Option[String] = None,
    tpu: Option[String] = None
):

  /** The fields as a JSON object. */
  def toJson: Obj =
    Obj(
      "os"            -> os,
      "os_version"    -> osVersion,
      "arch"          -> arch,
      "kernel"        -> kernel,
      "distribution"  -> distribution,
      "glibc"         -> glibc,
      "cpu"           -> cpu,
      "cores"         -> cores,
      "memory_bytes"  -> memoryBytes,
      "features"      -> features,
      "jdk"           -> jdk,
      "plugin"        -> plugin,
      "plugin_sha256" -> pluginSha256,
      "commit"        -> commit,
      "host"          -> host,
      "gpu"           -> gpu,
      "cuda_libraries" -> cudaLibraries,
      "tpu"           -> tpu
    )

  /** One line describing the machine, for `results.md`. */
  def describe: String =
    val memory = memoryBytes.fold("memory unknown")(b => f"${b / (1024.0 * 1024 * 1024)}%.0f GiB")
    val system = (distribution.getOrElse(s"$os $osVersion") :: kernel.map(k => s"kernel $k").toList ++ glibc.map(g => s"glibc $g").toList).mkString(", ")
    val vector = if features.isEmpty then "" else s"; vector features: ${features.mkString(", ")}"
    val device = gpu.fold("")(g => s"; GPU: **$g**${cudaLibraries.fold("")(c => s", $c libraries")}") +
      tpu.fold("")(t => s"; TPU: **$t**")
    s"**${cpu.getOrElse("unknown CPU")}**, $cores logical cores, $memory; $system; JDK $jdk$vector$device; commit `$commit`"

end Environment

/** Finding out about the machine, and the parsing that needs, kept separate for tests. */
object Environment:

  /** The vector features recorded, in this order, when the CPU has them. */
  val Features: List[String] =
    List("sse4_2", "avx", "avx2", "fma", "avx512f", "avx512bw", "avx512vl", "avx512_vnni", "avx512_bf16", "amx_tile")

  /** The first GPU in `nvidia-smi --query-gpu=name,memory.total,driver_version
    * --format=csv,noheader`'s output, such as `NVIDIA L4, 23034 MiB, driver 580.95.05`. */
  def gpuDescription(nvidiaSmi: String): Option[String] =
    nvidiaSmi.linesIterator.map(_.trim).find(_.nonEmpty).map(_.split(",").map(_.trim).toList).collect {
      case name :: memory :: driver :: _ => s"$name, $memory, driver $driver"
      case name :: _                     => name
    }

  /** The first `model name` in `/proc/cpuinfo`'s text. */
  def cpuModel(cpuinfo: String): Option[String] =
    field(cpuinfo, "model name")

  /** The recorded [[Features]] among the first `flags` line of `/proc/cpuinfo`'s text. */
  def cpuFeatures(cpuinfo: String): List[String] =
    field(cpuinfo, "flags").fold(List.empty[String]) { flags =>
      val have = flags.split("\\s+").toSet
      Features.filter(have)
    }

  /** `MemTotal` from `/proc/meminfo`'s text, in bytes. */
  def memTotal(meminfo: String): Option[Long] =
    field(meminfo, "MemTotal").flatMap(_.stripSuffix("kB").trim.toLongOption).map(_ * 1024L)

  /** The glibc version from the first line of `ldd --version`, such as `2.39`. */
  def glibcVersion(ldd: String): Option[String] =
    ldd.linesIterator.nextOption().flatMap(line => """(\d+\.\d+)\s*$""".r.findFirstMatchIn(line).map(_.group(1)))

  /** `PRETTY_NAME` from `/etc/os-release`'s text, such as `Ubuntu 24.04.1 LTS`. */
  def distributionName(osRelease: String): Option[String] =
    osRelease.linesIterator.collectFirst { case l if l.startsWith("PRETTY_NAME=") => l.stripPrefix("PRETTY_NAME=").stripPrefix("\"").stripSuffix("\"") }

  // The value of the first `name : value` line named `name`.
  private def field(text: String, name: String): Option[String] =
    text.linesIterator.collectFirst {
      case l if l.takeWhile(_ != ':').trim == name && l.contains(':') => l.dropWhile(_ != ':').drop(1).trim
    }

  private def read(path: String): Option[String] =
    Try(Files.readString(Path.of(path), StandardCharsets.UTF_8)).toOption

  private def command(args: String*): Option[String] =
    Try {
      val p   = new ProcessBuilder(args*).redirectErrorStream(true).start()
      val out = new String(p.getInputStream.readAllBytes(), StandardCharsets.UTF_8)
      if p.waitFor() == 0 then Some(out.trim) else None
    }.toOption.flatten

  /** The SHA-256 of the file at `path`, in hex. */
  def sha256(path: Path): String =
    MessageDigest.getInstance("SHA-256").digest(Files.readAllBytes(path)).map(b => f"${b & 0xff}%02x").mkString

  /** This machine, with `commit` the bundle's commit and `plugin` the PJRT plugin's path. */
  def current(commit: String, plugin: Option[Path]): Environment =
    val os    = System.getProperty("os.name")
    val linux = os == "Linux"
    val mac   = os.startsWith("Mac")
    val cpuinfo = if linux then read("/proc/cpuinfo") else None
    Environment(
      os = os,
      osVersion = System.getProperty("os.version"),
      arch = System.getProperty("os.arch"),
      kernel = command("uname", "-r"),
      distribution = if linux then read("/etc/os-release").flatMap(distributionName) else if mac then command("sw_vers", "-productVersion").map(v => s"macOS $v") else None,
      glibc = if linux then command("ldd", "--version").flatMap(glibcVersion) else None,
      cpu = if linux then cpuinfo.flatMap(cpuModel) else if mac then command("sysctl", "-n", "machdep.cpu.brand_string") else None,
      cores = Runtime.getRuntime.availableProcessors,
      memoryBytes = if linux then read("/proc/meminfo").flatMap(memTotal) else if mac then command("sysctl", "-n", "hw.memsize").flatMap(_.toLongOption) else None,
      features = if linux then cpuinfo.fold(List.empty[String])(cpuFeatures) else if mac && System.getProperty("os.arch") == "aarch64" then List("neon") else Nil,
      jdk = s"${System.getProperty("java.vendor")} ${System.getProperty("java.version")}",
      plugin = plugin.map(_.toString),
      pluginSha256 = plugin.flatMap(p => Try(sha256(p)).toOption),
      commit = commit,
      host = command("hostname").getOrElse("unknown"),
      gpu = command("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader").flatMap(gpuDescription),
      cudaLibraries = sys.env.get("TENSORALG_CUDA_LIBRARIES").filter(_.nonEmpty),
      tpu = sys.env.get("TENSORALG_TPU_TYPE").filter(_.nonEmpty)
    )

end Environment
