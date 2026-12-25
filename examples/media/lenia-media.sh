#!/bin/sh
# Makes the Lenia example's media from LeniaMain's full-size videos and stills.
#
#   examples/media/lenia-media.sh IN OUT
#
# IN holds lenia-<scenario>.mp4, lenia-<scenario>.png and lenia-<scenario>-kernel.png for
# orbium, swarm and limus, as LeniaMain writes them with --stills. Into OUT go, for each scenario:
#
#   lenia-<scenario>-web.mp4       1024 × 1024, CRF 23 (raised if needed to stay under 10 MB), faststart
#   lenia-<scenario>-clip.mp4      about 15 seconds of its most striking stretch, encoded as the web copy
#   lenia-<scenario>.png           the still for the page, 1024 × 1024
#   lenia-<scenario>-square.png    1080 × 1080, for LinkedIn
#   lenia-<scenario>-wide.png      1200 × 630, for Substack and link previews
#   lenia-<scenario>-kernel.png    the kernel, or M limus's sheet of 15, as LeniaMain drew it
#
# Needs ffmpeg.
set -eu
IN=$1
OUT=$2
mkdir -p "$OUT"

# scenario, clip start (s), still (last: LeniaMain's still of the last frame; else seconds into
# the video), and the top row of the wide image's band of 538 rows
SCENARIOS="orbium 0 last 0
swarm 10 last 243
limus 0 last 243"

LIMIT=$((10 * 1000 * 1000))

encode() { # encode IN OUT CRF [ffmpeg input options…]
  src=$1; dst=$2; crf=$3; shift 3
  ffmpeg -nostdin -loglevel error -y "$@" -i "$src" -c:v libx264 -preset veryfast -crf "$crf" \
    -pix_fmt yuv420p -movflags +faststart -an "$dst"
}

size() { wc -c < "$1" | tr -d ' '; }

echo "$SCENARIOS" | while read -r name start still band; do
  video="$IN/lenia-$name.mp4"

  crf=23
  encode "$video" "$OUT/lenia-$name-web.mp4" $crf
  while [ "$(size "$OUT/lenia-$name-web.mp4")" -ge $LIMIT ]; do
    crf=$((crf + 1))
    encode "$video" "$OUT/lenia-$name-web.mp4" $crf
  done
  echo "$name: web copy at CRF $crf, $(size "$OUT/lenia-$name-web.mp4") bytes"

  encode "$video" "$OUT/lenia-$name-clip.mp4" $crf -ss "$start" -t 15
  echo "$name: clip from ${start} s, $(size "$OUT/lenia-$name-clip.mp4") bytes"

  if [ "$still" = last ]; then
    cp "$IN/lenia-$name.png" "$OUT/lenia-$name.png" && chmod u+w "$OUT/lenia-$name.png"
  else
    ffmpeg -nostdin -loglevel error -y -ss "$still" -i "$video" -frames:v 1 "$OUT/lenia-$name.png"
  fi
  ffmpeg -nostdin -loglevel error -y -i "$OUT/lenia-$name.png" -vf scale=1080:1080:flags=lanczos "$OUT/lenia-$name-square.png"
  ffmpeg -nostdin -loglevel error -y -i "$OUT/lenia-$name.png" -vf "crop=1024:538:0:$band,scale=1200:630:flags=lanczos" "$OUT/lenia-$name-wide.png"
  cp "$IN/lenia-$name-kernel.png" "$OUT/lenia-$name-kernel.png" && chmod u+w "$OUT/lenia-$name-kernel.png"
  echo "$name: still, post images and kernel"
done
