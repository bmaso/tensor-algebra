#!/bin/sh
# Makes the reaction–diffusion example's media from ReactionMain's full-size videos and stills.
#
#   examples/media/reaction-media.sh IN OUT
#
# IN holds reaction-<scenario>.mp4 and reaction-<scenario>.png for coral, pearson-map and
# spirals, as ReactionMain writes them. Into OUT go, for each scenario:
#
#   reaction-<scenario>-web.mp4       1024 × 1024, CRF 23 (raised if needed to stay under 10 MB), faststart
#   reaction-<scenario>-clip.mp4      about 15 seconds of its most striking stretch, encoded as the web copy
#   reaction-<scenario>.png           the still for the page, 1024 × 1024
#   reaction-<scenario>-square.png    1080 × 1080, for LinkedIn
#   reaction-<scenario>-wide.png      1200 × 630, for Substack and link previews
#
# and reaction-pearson-map-axes.png, the map's square image with its feed and kill rates marked
# (by annotate-map.py, which needs Pillow). Needs ffmpeg and python3.
set -eu
IN=$1
OUT=$2
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"

# scenario, clip start (s), still (last: ReactionMain's still of the last frame; else seconds
# into the video), and the top row of the wide image's band of 538 rows
SCENARIOS="coral 2 last 243
pearson-map 0 last 300
spirals 0 10 243"

LIMIT=$((10 * 1000 * 1000))

encode() { # encode IN OUT CRF [ffmpeg input options…]
  src=$1; dst=$2; crf=$3; shift 3
  ffmpeg -nostdin -loglevel error -y "$@" -i "$src" -c:v libx264 -preset veryfast -crf "$crf" \
    -pix_fmt yuv420p -movflags +faststart -an "$dst"
}

size() { wc -c < "$1" | tr -d ' '; }

echo "$SCENARIOS" | while read -r name start still band; do
  video="$IN/reaction-$name.mp4"

  crf=23
  encode "$video" "$OUT/reaction-$name-web.mp4" $crf
  while [ "$(size "$OUT/reaction-$name-web.mp4")" -ge $LIMIT ]; do
    crf=$((crf + 1))
    encode "$video" "$OUT/reaction-$name-web.mp4" $crf
  done
  echo "$name: web copy at CRF $crf, $(size "$OUT/reaction-$name-web.mp4") bytes"

  encode "$video" "$OUT/reaction-$name-clip.mp4" $crf -ss "$start" -t 15
  echo "$name: clip from ${start} s, $(size "$OUT/reaction-$name-clip.mp4") bytes"

  if [ "$still" = last ]; then
    cp "$IN/reaction-$name.png" "$OUT/reaction-$name.png" && chmod u+w "$OUT/reaction-$name.png"
  else
    ffmpeg -nostdin -loglevel error -y -ss "$still" -i "$video" -frames:v 1 "$OUT/reaction-$name.png"
  fi
  ffmpeg -nostdin -loglevel error -y -i "$OUT/reaction-$name.png" -vf scale=1080:1080:flags=lanczos "$OUT/reaction-$name-square.png"
  ffmpeg -nostdin -loglevel error -y -i "$OUT/reaction-$name.png" -vf "crop=1024:538:0:$band,scale=1200:630:flags=lanczos" "$OUT/reaction-$name-wide.png"
  echo "$name: still and post images"
done

python3 "$HERE/annotate-map.py" "$OUT/reaction-pearson-map.png" "$OUT/reaction-pearson-map-axes.png"
echo "pearson-map: annotated image"
