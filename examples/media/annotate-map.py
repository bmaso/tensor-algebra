"""Draws Pearson's map with its rates marked: the 1024 × 1024 still, scaled into a 1080 × 1080
image on the colormap's navy, the kill rate k along the bottom and the feed rate F up the left.

    python3 examples/media/annotate-map.py reaction-pearson-map.png reaction-pearson-map-axes.png [FONT]

The ranges are Scenarios.MapKill and Scenarios.MapFeed. FONT is a TrueType or OpenType file;
by default Inter (free, from rsms.me/inter), else DejaVu Sans, wherever either is installed.
"""
import glob
import sys

from PIL import Image, ImageDraw, ImageFont

KILL = (0.050, 0.068)  # Scenarios.MapKill, left to right
FEED = (0.01, 0.07)    # Scenarios.MapFeed, bottom to top
NAVY = (14, 22, 43)    # Colormap.Navy
CREAM = (250, 238, 200)
SIZE, MAP, LEFT, TOP = 1080, 920, 112, 28
K_TICKS = (0.050, 0.055, 0.060, 0.065)
F_TICKS = (0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07)


def font(path, size):
    candidates = [path] if path else (
        glob.glob("/usr/share/fonts/**/Inter-Regular.*", recursive=True)
        + glob.glob("/Library/Fonts/Inter*Regular*") + glob.glob("/Users/*/Library/Fonts/Inter*Regular*")
        + glob.glob("/usr/share/fonts/**/DejaVuSans.ttf", recursive=True)
    )
    for c in candidates:
        try:
            return ImageFont.truetype(c, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def main(src, dst, path=None):
    out = Image.new("RGB", (SIZE, SIZE), NAVY)
    out.paste(Image.open(src).convert("RGB").resize((MAP, MAP), Image.LANCZOS), (LEFT, TOP))
    draw = ImageDraw.Draw(out)
    small, label = font(path, 22), font(path, 26)
    bottom = TOP + MAP
    # ticks and values along the bottom: k, at each tick's cell
    for k in K_TICKS:
        x = LEFT + round((k - KILL[0]) / (KILL[1] - KILL[0]) * (MAP - 1))
        draw.line([(x, bottom), (x, bottom + 8)], fill=CREAM, width=2)
        draw.text((x, bottom + 12), f"{k:.3f}", font=small, fill=CREAM, anchor="mt")
    draw.text((LEFT + MAP // 2, SIZE - 14), "kill rate k  →", font=label, fill=CREAM, anchor="mb")
    # ticks and values up the left: F, the highest at the top
    for f in F_TICKS:
        y = bottom - 1 - round((f - FEED[0]) / (FEED[1] - FEED[0]) * (MAP - 1))
        draw.line([(LEFT - 8, y), (LEFT, y)], fill=CREAM, width=2)
        draw.text((LEFT - 12, y), f"{f:.2f}", font=small, fill=CREAM, anchor="rm")
    # the F axis's label, written upwards
    text = Image.new("RGBA", (MAP, 40), (0, 0, 0, 0))
    ImageDraw.Draw(text).text((MAP // 2, 20), "feed rate F  →", font=label, fill=CREAM, anchor="mm")
    text = text.rotate(90, expand=True)
    out.paste(text, (6, TOP), text)
    out.save(dst)


if __name__ == "__main__":
    main(*sys.argv[1:])
