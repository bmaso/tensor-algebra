package bmaso.tensoralg.examples.reaction

import munit.FunSuite

import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Path}
import scala.jdk.CollectionConverters.*

/** docs/examples/reaction.md shows the example's real code: every code block marked
  * `<!-- from: path -->` must appear, line for line, in the file it names, so the page can't
  * fall behind the code.
  *
  * It reads the repository's files, so the harness bundle, which has none, leaves it out
  * (`SourceSuites` in build.sbt).
  */
class ReactionDocSpec extends FunSuite:

  /** The repository's root: the nearest directory up from here holding the page. */
  private lazy val root: Path =
    Iterator
      .iterate(Path.of("").toAbsolutePath)(_.getParent)
      .takeWhile(_ != null)
      .find(d => Files.exists(d.resolve("docs/examples/reaction.md")))
      .getOrElse(fail("can't find docs/examples/reaction.md above the working directory"))

  private def lines(p: Path): List[String] = Files.readAllLines(p, StandardCharsets.UTF_8).asScala.toList

  /** The page's marked blocks: the file each names, and its lines. */
  private def excerpts(page: List[String]): List[(String, List[String])] =
    val From = """\s*<!--\s*from:\s*(\S+)\s*-->\s*""".r
    page.zipWithIndex.collect { case (From(file), i) => (file, i) }.map { (file, i) =>
      val open = page.indexWhere(_.trim.startsWith("```"), i + 1)
      assert(open == i + 1, s"the line after the marker for $file must open a code block")
      val close = page.indexWhere(_.trim.startsWith("```"), open + 1)
      (file, page.slice(open + 1, close))
    }

  /** Whether `block` appears in `source` as consecutive lines, ignoring their indentation. */
  private def appears(block: List[String], source: List[String]): Boolean =
    val b = block.map(_.trim)
    val s = source.map(_.trim)
    s.indices.exists(i => s.slice(i, i + b.size) == b)

  test("the page's code blocks are copied from the example's source, line for line"):
    val blocks = excerpts(lines(root.resolve("docs/examples/reaction.md")))
    assert(blocks.size >= 5, s"expected the page's marked blocks, found ${blocks.size}")
    blocks.foreach { (file, block) =>
      val source = root.resolve(file)
      assert(Files.exists(source), s"the page quotes $file, which doesn't exist")
      assert(block.nonEmpty, s"an empty block from $file")
      assert(appears(block, lines(source)), s"this block isn't in $file any more:\n${block.mkString("\n")}")
    }

  test("a block that differs from its source is caught"):
    val source = List("  val a = 1", "  val b = 2", "  val c = 3")
    assert(appears(List("val b = 2", "val c = 3"), source))
    assert(!appears(List("val b = 2", "val c = 4"), source))
    assert(!appears(List("val a = 1", "val c = 3"), source))

end ReactionDocSpec
