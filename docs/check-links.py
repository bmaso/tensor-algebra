#!/usr/bin/env python3
"""Checks every relative link and image in README.md, the Markdown files under docs/ and
pjrt/native/README.md: that the file it names exists, and that its #anchor is a heading there,
by GitHub's rules for heading anchors. Prints each broken link and exits with 1 if there are any. Run from the repository
root: python3 docs/check-links.py"""

import pathlib
import re
import sys

FILES = ["README.md", "pjrt/native/README.md", *sorted(str(p) for p in pathlib.Path("docs").glob("**/*.md"))]
# the target of every link and image, also an image inside a link: [![alt](still.png)](video)
LINK = re.compile(r"\]\(([^)\s]+)\)")
FENCE = re.compile(r"^\s*(```|~~~)")


def prose(path):
    """The file's lines outside fenced code blocks, with their line numbers."""
    inside = False
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if FENCE.match(line):
            inside = not inside
        elif not inside:
            yield number, line


def anchors(path):
    """The anchors GitHub gives the file's headings."""
    seen, result = {}, set()
    for _, line in prose(path):
        m = re.match(r"^#{1,6}\s+(.*?)\s*#*\s*$", line)
        if not m:
            continue
        text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", m.group(1))  # a link's text only
        slug = re.sub(r"[^\w\- ]", "", text.lower()).replace(" ", "-")
        n = seen.get(slug, 0)
        seen[slug] = n + 1
        result.add(slug if n == 0 else f"{slug}-{n}")
    return result


def main():
    broken = []
    cache = {}
    for name in FILES:
        source = pathlib.Path(name)
        for number, line in prose(source):
            # inline code can hold brackets that aren't links
            for target in LINK.findall(re.sub(r"`[^`]*`", "", line)):
                if re.match(r"^[a-z]+:", target):
                    continue  # http:, https:, mailto:
                file, _, anchor = target.partition("#")
                path = (source.parent / file).resolve() if file else source.resolve()
                if not path.exists():
                    broken.append(f"{name}:{number}: {target}: no such file")
                    continue
                if anchor and path.suffix == ".md":
                    if path not in cache:
                        cache[path] = anchors(path)
                    if anchor not in cache[path]:
                        broken.append(f"{name}:{number}: {target}: no heading #{anchor}")
    for b in broken:
        print(b)
    print(f"{len(FILES)} files checked, {len(broken)} broken links")
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
