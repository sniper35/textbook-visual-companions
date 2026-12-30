#!/bin/bash
# Screenshot one figure of a companion page in headless Chrome.
#
#   tools/shot.sh <page.html> <figure-id> <query> <out.png> [width] [height]
#
#   tools/shot.sh ch05.html s-tiled step=3 /tmp/x.png          # end of step 4 (steps count from 0)
#   tools/shot.sh ch05.html s-tiled t=12.5 /tmp/x.png          # an exact time in seconds
#   tools/shot.sh ch05.html w-roofline x=1 /tmp/x.png 1320 620 # a widget; any query works
#   tools/shot.sh ch05.html top x=1 /tmp/x.png 1320 3000       # the whole page from the top
#
# A scene inside a closed fold needs open=all in the query (step=3&open=all), else the picture is blank.
# ?only=<id> hides everything except that element. Chrome will not lay out narrower than 500 px.
# Each run uses its own throwaway profile so several can run at once.
set -eu
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PROFILE="$(mktemp -d)"
trap 'rm -rf "$PROFILE"' EXIT
"$HERE/tools/chrome_wrapper.sh" --headless=new --disable-gpu --hide-scrollbars \
  --force-device-scale-factor=1 --user-data-dir="$PROFILE" --no-first-run \
  --window-size="${5:-1440},${6:-760}" --virtual-time-budget=4000 \
  --screenshot="$4" "file://$HERE/$1?only=$2&$3" >/dev/null 2>&1
